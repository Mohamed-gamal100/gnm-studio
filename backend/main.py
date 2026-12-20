"""GNM Studio API: GNM Head meshes over HTTP, plus the static front end."""

from __future__ import annotations

import struct
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import photo
from .gnm_service import COLOR_GROUPS, GNMModelService, vertex_colors

ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend"

service = GNMModelService()
app = FastAPI(title="GNM Studio", version="1.0.0")


# --------------------------------------------------------------------- models
class Pose(BaseModel):
    neck: dict[str, float] | None = None
    head: dict[str, float] | None = None
    left_eye: dict[str, float] | None = None
    right_eye: dict[str, float] | None = None


class MeshRequest(BaseModel):
    identity: list[float] | None = None
    expression: list[float] | None = None
    pose: Pose | None = None
    rotations: list[list[float]] | None = None
    translation: list[float] | None = None


class ExportRequest(MeshRequest):
    skin_tone: list[float] | None = None


class PresetRequest(BaseModel):
    label: str
    seed: int | None = None


class BlendRequest(BaseModel):
    weights: dict[str, float]
    seed: int | None = None


class IdentityRequest(BaseModel):
    gender: str = "Female"
    ethnicity: str = "Middle Eastern"
    seed: int | None = None


# ------------------------------------------------------------------ helpers
def _rotations(request: MeshRequest) -> np.ndarray | None:
    if request.pose is not None:
        pose = {name: value for name, value in request.pose.model_dump().items() if value}
        return service.pose_to_rotations(pose)
    if request.rotations is not None:
        return np.asarray(request.rotations, dtype=np.float32)
    return None


def _mesh_arrays(request: MeshRequest) -> tuple[np.ndarray, np.ndarray]:
    return service.mesh(
        identity=request.identity,
        expression=request.expression,
        rotations=_rotations(request),
        translation=request.translation,
    )


def _stamp() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


# --------------------------------------------------------------------- routes
@app.get("/api/health")
def health() -> dict[str, object]:
    return {"status": "ok"}


@app.get("/api/capabilities")
def capabilities() -> dict[str, object]:
    available, reason = photo.capability()
    return {"shape": True, "photo": available, "photo_reason": reason}


@app.get("/api/meta")
def meta() -> dict[str, object]:
    payload = service.meta()
    available, reason = photo.capability()
    payload["capabilities"] = {
        "shape": True,
        "photo": available,
        "photo_reason": reason,
    }
    payload["components"] = list(COLOR_GROUPS)
    return payload


@app.get("/api/topology")
def topology() -> Response:
    faces = service.faces
    payload = struct.pack("<II", faces.shape[0], 0) + faces.astype("<u4").tobytes()
    return Response(content=payload, media_type="application/octet-stream")


@app.get("/api/components")
def components() -> Response:
    ids = service.component_ids.astype(np.uint8)
    return Response(content=ids.tobytes(), media_type="application/octet-stream")


@app.post("/api/mesh")
def mesh(request: MeshRequest) -> Response:
    started = time.perf_counter()
    vertices, normals = _mesh_arrays(request)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    payload = (
        struct.pack("<II", vertices.shape[0], 0)
        + vertices.astype("<f4").tobytes()
        + normals.astype("<f4").tobytes()
    )
    return Response(
        content=payload,
        media_type="application/octet-stream",
        headers={"X-Mesh-Ms": f"{elapsed_ms:.1f}"},
    )


@app.post("/api/expression/preset")
def expression_preset(request: PresetRequest) -> dict[str, object]:
    try:
        vector = service.expression_preset(request.label, request.seed)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"label": request.label, "expression": vector.tolist()}


@app.post("/api/expression/blend")
def expression_blend(request: BlendRequest) -> dict[str, object]:
    try:
        vector = service.expression_blend(request.weights, request.seed)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"expression": vector.tolist()}


@app.post("/api/identity/sample")
def identity_sample(request: IdentityRequest) -> dict[str, object]:
    try:
        vector = service.identity_sample(
            request.gender, request.ethnicity, request.seed
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {
        "gender": request.gender,
        "ethnicity": request.ethnicity,
        "identity": vector.tolist(),
    }


def _export_mesh(request: ExportRequest):
    import trimesh

    vertices, _ = _mesh_arrays(request)
    tone = tuple(request.skin_tone or (0.82, 0.66, 0.55))
    colors = vertex_colors(service.component_ids, tone)
    return trimesh.Trimesh(
        vertices=vertices,
        faces=service.faces,
        vertex_colors=colors,
        process=False,
    )


@app.post("/api/export/obj")
def export_obj(request: ExportRequest) -> Response:
    mesh_object = _export_mesh(request)
    body = mesh_object.export(file_type="obj")
    if isinstance(body, bytes):
        body = body.decode("utf-8", "replace")
    filename = f"gnm-head-{_stamp()}.obj"
    return Response(
        content=body,
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.post("/api/export/glb")
def export_glb(request: ExportRequest) -> Response:
    mesh_object = _export_mesh(request)
    body = mesh_object.export(file_type="glb")
    filename = f"gnm-head-{_stamp()}.glb"
    return Response(
        content=body,
        media_type="model/gltf-binary",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.post("/api/fit/photo")
async def fit_photo(file: UploadFile = File(...)) -> dict[str, object]:
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty upload.")
    try:
        result = photo.fit_from_image(data)
    except photo.PhotoUnavailable as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"status": "ok", "params": result}


app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")
