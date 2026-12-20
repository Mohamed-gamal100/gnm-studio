"""Paints the iris and pupil onto the eye's outer surface.

GNM models each eye as an eyeball with an outer cornea. The iris and pupil sit
behind that cornea, so colouring them alone leaves a blank white eye in an
opaque renderer. This module projects the iris and pupil discs onto the cornea
using a spherical-cap test around the eyeball centre, which is how the eye
reads in a photo.

Run standalone to sanity check: `python -m backend.eye_paint`.
"""

from __future__ import annotations

import numpy as np


def _unit(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


def paint_cornea(
    vertices: np.ndarray,
    ids: np.ndarray,
    groups: dict[str, np.ndarray],
    eye_names: tuple[str, ...] = ("left_eye", "right_eye"),
    iris_name: str = "irises",
    pupil_name: str = "pupils",
    iris_id: int = 6,
    pupil_id: int = 7,
    margin: float = 1.04,
) -> np.ndarray:
    """Returns a copy of `ids` with iris/pupil painted onto each eyeball.

    Args:
      vertices: (V, 3) template vertex positions.
      ids: (V,) per-vertex colour-group ids.
      groups: name -> boolean mask over vertices.
      eye_names: the two eyeball groups.
      iris_name: group holding iris vertices.
      pupil_name: group holding pupil vertices.
      iris_id: id to paint on the iris cap.
      pupil_id: id to paint on the pupil cap.
      margin: angular slack, so the painted disc covers the modelled disc.
    """
    ids = ids.copy()
    if iris_name not in groups:
        return ids
    iris_vertices = np.flatnonzero(groups[iris_name])
    pupil_vertices = np.flatnonzero(groups[pupil_name]) if pupil_name in groups else np.array([], dtype=int)

    for eye_name in eye_names:
        if eye_name not in groups:
            continue
        eye_mask = groups[eye_name]
        eye_index = np.flatnonzero(eye_mask)
        centre = vertices[eye_index].mean(axis=0)

        # Split the (both-eyes) iris and pupil vertices by proximity.
        other_centre = None
        for other_name in eye_names:
            if other_name == eye_name or other_name not in groups:
                continue
            other_centre = vertices[np.flatnonzero(groups[other_name])].mean(axis=0)
            break
        if other_centre is not None:
            keep = np.linalg.norm(vertices[iris_vertices] - centre, axis=1) <= np.linalg.norm(
                vertices[iris_vertices] - other_centre, axis=1
            )
            eye_iris = iris_vertices[keep]
            keep_pupil = np.linalg.norm(vertices[pupil_vertices] - centre, axis=1) <= np.linalg.norm(
                vertices[pupil_vertices] - other_centre, axis=1
            ) if pupil_vertices.size else pupil_vertices
            eye_pupil = pupil_vertices[keep_pupil] if pupil_vertices.size else pupil_vertices
        else:
            eye_iris, eye_pupil = iris_vertices, pupil_vertices

        if not eye_iris.size:
            continue

        iris_direction = _unit(vertices[eye_iris].mean(axis=0) - centre)
        directions = _unit(vertices[eye_index] - centre)
        cos_angles = directions @ iris_direction

        iris_angles = np.arccos(np.clip(_unit(vertices[eye_iris] - centre) @ iris_direction, -1, 1))
        iris_radius = float(iris_angles.max()) if iris_angles.size else 0.0
        pupil_radius = 0.0
        if eye_pupil.size:
            pupil_angles = np.arccos(
                np.clip(_unit(vertices[eye_pupil] - centre) @ iris_direction, -1, 1)
            )
            pupil_radius = float(pupil_angles.max())

        angles = np.arccos(np.clip(cos_angles, -1.0, 1.0))
        ids[eye_index[angles <= iris_radius * margin]] = iris_id
        if pupil_radius:
            ids[eye_index[angles <= pupil_radius * margin]] = pupil_id

    return ids


if __name__ == "__main__":  # pragma: no cover - manual sanity check
    from backend.gnm_service import GNMModelService, COLOR_GROUPS

    service = GNMModelService(model_file="/workspace/models/v4_0/gnm_head.npz")
    counts = {
        COLOR_GROUPS[index] if index < len(COLOR_GROUPS) else "unassigned": int((service.component_ids == index).sum())
        for index in np.unique(service.component_ids)
    }
    print(counts)
