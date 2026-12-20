"""Checks that the model works without starting the web server.

    python tools/smoke_test.py

Builds three meshes (neutral, smiling, head turned), exports one GLB, and
prints the timings. Exits non-zero if anything fails.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from backend.gnm_service import GNMModelService, vertex_colors


def main() -> int:
    service = GNMModelService()
    started = time.time()
    gnm = service.gnm
    print(
        f"model loaded in {time.time() - started:.2f}s "
        f"({gnm.num_vertices} verts, {np.shape(gnm.triangles)[0]} tris)"
    )

    identity = service.identity_sample("Female", "Middle Eastern", seed=7)
    expression = service.expression_preset("happy", seed=7)

    for label, params in (
        ("neutral", {}),
        ("happy", {"identity": identity, "expression": expression}),
        ("turned", {"identity": identity, "pose": {"head": {"yaw": 0.5}}}),
    ):
        pose = params.pop("pose", None)
        rotations = service.pose_to_rotations(pose) if pose else None
        started = time.time()
        vertices, normals = service.mesh(rotations=rotations, **params)
        elapsed = (time.time() - started) * 1000
        assert vertices.shape == (gnm.num_vertices, 3), vertices.shape
        assert normals.shape == vertices.shape
        print(
            f"{label:8s} {elapsed:6.1f} ms  bbox "
            f"{vertices.min(0).round(3)} .. {vertices.max(0).round(3)}"
        )

    import trimesh

    vertices, _ = service.mesh(identity=identity, expression=expression)
    mesh = trimesh.Trimesh(
        vertices=vertices,
        faces=service.faces,
        vertex_colors=vertex_colors(service.component_ids, (0.82, 0.66, 0.55)),
        process=False,
    )
    out = Path("/tmp/gnm_smoke.glb")
    mesh.export(out, file_type="glb")
    print(f"exported {out} ({out.stat().st_size / 1e6:.2f} MB)")
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
