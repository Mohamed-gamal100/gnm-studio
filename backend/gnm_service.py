"""Loads the GNM Head model once and turns parameters into a mesh.

Everything here is a thin wrapper around `gnm.shape.gnm_numpy` (Google's GNM
Head v4, Apache-2.0). The model file is downloaded from the official
Hugging Face mirror on first use and cached on disk.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any

import numpy as np

# The six mesh components GNM ships, used to colour the mesh in the browser.
COMPONENT_NAMES = (
    "skin",
    "left_eye",
    "right_eye",
    "upper_teeth_and_gums",
    "lower_teeth_and_gums",
    "tongue",
)

# Finer detail on top of the six components above: the iris and pupil are
# painted after the eye, so they win where they overlap.
DETAIL_NAMES = ("irises", "pupils")
COLOR_GROUPS = COMPONENT_NAMES + DETAIL_NAMES


class GNMModelService:
    """Thread-safe, lazily loaded GNM Head model."""

    def __init__(
        self,
        cache_dir: str | None = None,
        model_file: str | None = None,
    ) -> None:
        self.cache_dir = cache_dir or os.environ.get("GNM_CACHE_DIR") or None
        self.model_file = model_file or os.environ.get("GNM_MODEL_FILE") or None
        self._lock = threading.Lock()
        self._gnm = None
        self._expression_sampler = None
        self._identity_sampler = None
        self._components: np.ndarray | None = None
        self.load_seconds: float | None = None

    # ------------------------------------------------------------------ load
    def _load(self) -> None:
        from gnm.shape import gnm_numpy  # imported late so the server boots fast

        started = time.time()
        version = gnm_numpy.GNMMajorVersion.V4
        variant = gnm_numpy.GNMVariant.HEAD
        if self.model_file:
            self._gnm = gnm_numpy.GNM.from_custom_file(self.model_file)
        elif self.cache_dir:
            self._gnm = gnm_numpy.GNM.from_remote(
                version=version, variant=variant, cache_dir=self.cache_dir
            )
        else:
            self._gnm = gnm_numpy.GNM.from_remote(
                version=version, variant=variant
            )
        self.load_seconds = round(time.time() - started, 2)

    @property
    def gnm(self):
        if self._gnm is None:
            with self._lock:
                if self._gnm is None:
                    self._load()
        return self._gnm

    @property
    def expression_sampler(self):
        if self._expression_sampler is None:
            from gnm.shape import semantic_sampler

            self._expression_sampler = semantic_sampler.ExpressionSampler()
        return self._expression_sampler

    @property
    def identity_sampler(self):
        if self._identity_sampler is None:
            from gnm.shape import semantic_sampler

            self._identity_sampler = semantic_sampler.IdentitySampler()
        return self._identity_sampler

    # ------------------------------------------------------------- constants
    @property
    def faces(self) -> np.ndarray:
        return np.asarray(self.gnm.triangles, dtype=np.uint32)

    @property
    def component_ids(self) -> np.ndarray:
        """Per-vertex component index into COMPONENT_NAMES (uint8)."""
        if self._components is None:
            from .eye_paint import paint_cornea

            gnm = self.gnm
            names = list(gnm.vertex_group_names)
            groups = np.asarray(gnm.vertex_groups) > 0.5
            ids = np.full(groups.shape[1], 255, dtype=np.uint8)
            # Forward order: each later group wins on overlap, so the iris and
            # pupil sit on top of the eye and the eyes sit on top of the skin.
            for index, name in enumerate(COLOR_GROUPS):
                if name not in names:
                    continue
                ids[groups[names.index(name)]] = index
            # The iris and pupil sit behind an opaque cornea, so paint them
            # onto the cornea as well or the eye renders blank white.
            masks = {name: groups[names.index(name)] for name in names}
            ids = paint_cornea(
                np.asarray(gnm.template_vertex_positions, dtype=np.float64),
                ids,
                masks,
                iris_id=COLOR_GROUPS.index("irises"),
                pupil_id=COLOR_GROUPS.index("pupils"),
            )
            self._components = ids
        return self._components

    def meta(self) -> dict[str, Any]:
        gnm = self.gnm
        labels = dict(self.expression_sampler.expression_label_mapping)
        return {
            "model": {
                "name": "GNM Head",
                "version": str(gnm.version),
                "variant": str(gnm.variant),
                "license": "Apache-2.0",
                "source": "github.com/google/GNM",
                "weights": "huggingface.co/google/gnm-v4",
            },
            "mesh": {
                "vertices": int(gnm.num_vertices),
                "triangles": int(np.shape(gnm.triangles)[0]),
                "identity_dim": int(gnm.identity_dim),
                "expression_dim": int(gnm.expression_dim),
                "joints": list(gnm.joint_names),
                "components": list(COLOR_GROUPS),
            },
            "expressions": [
                {"index": int(index), "label": str(label)}
                for index, label in sorted(labels.items())
            ],
            "identity_classes": {
                "gender": {"0": "Female", "1": "Male"},
                "ethnicity": {
                    "0": "Middle Eastern",
                    "1": "Asian",
                    "2": "White",
                    "3": "Black",
                },
            },
            "load_seconds": self.load_seconds,
        }

    # ----------------------------------------------------------------- mesh
    def pose_to_rotations(self, pose: dict[str, dict[str, float]]) -> np.ndarray:
        """Convert per-joint yaw/pitch/roll (radians) to axis-angle rotations."""
        from scipy.spatial.transform import Rotation

        gnm = self.gnm
        rotations = np.zeros((gnm.num_joints, 3), dtype=np.float32)
        for joint_index, joint_name in enumerate(gnm.joint_names):
            angles = pose.get(joint_name) or {}
            pitch = float(angles.get("pitch", 0.0))
            yaw = float(angles.get("yaw", 0.0))
            roll = float(angles.get("roll", 0.0))
            if pitch or yaw or roll:
                rotations[joint_index] = Rotation.from_euler(
                    "yxz", [yaw, pitch, roll]
                ).as_rotvec()
        return rotations

    def mesh(
        self,
        identity=None,
        expression=None,
        rotations=None,
        translation=None,
    ) -> tuple[np.ndarray, np.ndarray]:
        gnm = self.gnm
        identity = _vector(identity, gnm.identity_dim)
        expression = _vector(expression, gnm.expression_dim)
        rotations = (
            np.zeros((gnm.num_joints, 3), dtype=np.float32)
            if rotations is None
            else np.asarray(rotations, dtype=np.float32).reshape(-1, 3)
        )
        translation = _vector(translation, 3)
        vertices = np.asarray(
            gnm(
                identity=identity,
                expression=expression,
                rotations=rotations,
                translation=translation,
            ),
            dtype=np.float32,
        )
        normals = np.asarray(gnm.compute_vertex_normals(vertices), dtype=np.float32)
        return vertices, normals

    # ------------------------------------------------------------- samplers
    def _expression_labels(self) -> dict[str, int]:
        mapping = self.expression_sampler.expression_label_mapping
        return {str(name): int(index) for index, name in mapping.items()}

    def expression_preset(self, label: str, seed: int | None = None) -> np.ndarray:
        from gnm.shape import semantic_sampler

        labels = self._expression_labels()
        if label not in labels:
            raise KeyError(f"unknown expression {label!r}")
        rng = np.random.default_rng(seed) if seed is not None else None
        return self.expression_sampler.sample_expression(
            semantic_sampler.Expression(labels[label]), num_samples=1, rng=rng
        )[0].astype(np.float32)

    def expression_blend(
        self, weights: dict[str, float], seed: int | None = None
    ) -> np.ndarray:
        from gnm.shape import semantic_sampler

        labels = self._expression_labels()
        class_weights = {}
        for label, weight in weights.items():
            if label not in labels:
                raise KeyError(f"unknown expression {label!r}")
            class_weights[semantic_sampler.Expression(labels[label])] = float(weight)
        rng = np.random.default_rng(seed) if seed is not None else None
        return self.expression_sampler.blend_expressions(
            class_weights, rng=rng
        ).astype(np.float32)

    def identity_sample(
        self,
        gender: str = "Female",
        ethnicity: str = "Middle Eastern",
        seed: int | None = None,
    ) -> np.ndarray:
        from gnm.shape import semantic_sampler

        gender_key = gender.strip().lower()
        ethnicity_key = ethnicity.strip().lower().replace(" ", "_")
        genders = {member.name.lower(): member for member in semantic_sampler.Gender}
        ethnicities = {
            member.name.lower(): member for member in semantic_sampler.Ethnicity
        }
        if gender_key not in genders:
            raise KeyError(f"unknown gender {gender!r}")
        if ethnicity_key not in ethnicities:
            raise KeyError(f"unknown ethnicity {ethnicity!r}")
        rng = np.random.default_rng(seed) if seed is not None else None
        return self.identity_sampler.sample_identity(
            genders[gender_key],
            ethnicities[ethnicity_key],
            num_samples=1,
            rng=rng,
        )[0].astype(np.float32)


def _vector(values, size: int) -> np.ndarray:
    if values is None:
        return np.zeros(size, dtype=np.float32)
    array = np.asarray(values, dtype=np.float32).reshape(-1)
    if array.size == 0:
        return np.zeros(size, dtype=np.float32)
    if array.size != size:
        raise ValueError(f"expected {size} values, got {array.size}")
    return array


def vertex_colors(
    component_ids: np.ndarray, skin_tone: tuple[float, float, float]
) -> np.ndarray:
    """RGBA per vertex for the export files (uint8)."""
    palette = {
        0: skin_tone,
        1: (0.93, 0.93, 0.90),  # left eye
        2: (0.93, 0.93, 0.90),  # right eye
        3: (0.95, 0.95, 0.92),  # upper teeth
        4: (0.95, 0.95, 0.92),  # lower teeth
        5: (0.72, 0.33, 0.36),  # tongue
        6: (0.28, 0.19, 0.14),  # iris
        7: (0.03, 0.03, 0.03),  # pupil
    }
    colors = np.zeros((component_ids.size, 4), dtype=np.uint8)
    for component, color in palette.items():
        mask = component_ids == component
        colors[mask, :3] = (np.asarray(color) * 255).astype(np.uint8)
        colors[mask, 3] = 255
    unassigned = component_ids == 255
    colors[unassigned, :3] = (np.asarray(skin_tone) * 255).astype(np.uint8)
    colors[unassigned, 3] = 255
    return colors
