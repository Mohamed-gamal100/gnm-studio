"""Optional photo -> 3D path, using Google's GNM Prediction package.

`gnm.shape` (the model this app is built on) is purely parametric: it turns
numbers into a head, and never looks at a photo. The photo route lives in a
second Google package, `gnm.prediction`, which predicts GNM Head parameters
from an image with two neural networks (GLR landmarks, GMR mesh regressor).

That package is optional here because it is heavy: ~3.5 GB of weights and
several GB of RAM. When it is installed this module runs it for real. When it
is not, `capability()` explains why and the UI says so instead of pretending.
"""

from __future__ import annotations

import importlib
import io
import threading

import numpy as np

_REQUIRED_MODULES = (
    "ai_edge_litert",  # TFLite runtime used by GLR and GMR
    "jax",  # needed to import gnm.prediction.predictors
)

_lock = threading.Lock()
_state: dict[str, object] = {}


class PhotoUnavailable(RuntimeError):
    """Raised when the GNM Prediction stack is not installed."""


def capability() -> tuple[bool, str]:
    """Returns (available, human readable reason)."""
    missing = []
    for module in _REQUIRED_MODULES:
        try:
            importlib.import_module(module)
        except Exception:  # noqa: BLE001 - any import failure means "not usable"
            missing.append(module)
    try:
        importlib.import_module("gnm.prediction.predictors.gmr")
        importlib.import_module("gnm.prediction.predictors.landmarks")
    except Exception as exc:  # noqa: BLE001
        return False, f"gnm.prediction is not importable on this machine ({exc})."
    if missing:
        return False, (
            "gnm.prediction is installed but these packages are missing: "
            + ", ".join(missing)
            + ". Install them with: pip install -r requirements-photo.txt"
        )
    return True, "GNM Prediction is installed: photos are fitted on this machine."


def _models():
    """Loads (once) the landmark and mesh-regressor models."""
    if "landmark" in _state and "gmr" in _state:
        return _state["landmark"], _state["gmr"]
    with _lock:
        if "landmark" in _state and "gmr" in _state:
            return _state["landmark"], _state["gmr"]
        from gnm.prediction.models import catalog
        from gnm.prediction.predictors import gmr, landmarks
        from gnm.shape import gnm_numpy

        _state["landmark"] = landmarks.LandmarkModel.from_remote(
            version=gnm_numpy.GNMMajorVersion.V4,
            variant=gnm_numpy.GNMVariant.HEAD,
            preset=catalog.LandmarkModelPreset.VIT_LARGE,
        )
        _state["gmr"] = gmr.GMRModel.from_remote(
            version=gnm_numpy.GNMMajorVersion.V4,
            variant=gnm_numpy.GNMVariant.HEAD,
            preset=catalog.GMRModelPreset.VIT_LARGE,
            signature="inference_with_camera_to_image",
        )
    return _state["landmark"], _state["gmr"]


def fit_from_image(data: bytes) -> dict[str, object]:
    """Runs the GLR + GMR pipeline on an uploaded photo.

    Mirrors Google's own `gnm/prediction/examples/run_gmr_on_image.py`.
    """
    available, reason = capability()
    if not available:
        raise PhotoUnavailable(reason)

    import imageio.v3 as iio

    from gnm.prediction.predictors.core import camera
    from gnm.prediction.predictors.detectors import iterative_detector

    image = np.asarray(iio.imread(io.BytesIO(data)))
    if image.ndim == 4:  # e.g. a PNG with alpha
        image = image[..., :3]
    if image.dtype != np.uint8:
        peak = float(np.max(image)) if image.size else 0.0
        image = (np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8) if peak <= 1.0 else image.astype(np.uint8)
    height, width = image.shape[:2]

    landmark_model, gmr_model = _models()
    detector = iterative_detector.IterativeDetector(model=landmark_model)
    boxes = detector.predict_from_image(image)
    if not boxes:
        raise ValueError("No face detected in that photo. Try a clear, front-facing portrait.")

    roi = gmr_model.roi_from_box(boxes[0])
    intrinsics = camera.PinholeIntrinsics.from_image_sizes([(width, height)])
    prediction = gmr_model.predict_from_rois(
        [image], [roi], camera_to_image=intrinsics.crop([roi])
    )

    return {
        "identity": np.asarray(prediction.identity[0], dtype=np.float32).tolist(),
        "expression": np.asarray(prediction.expression[0], dtype=np.float32).tolist(),
        "rotations": np.asarray(prediction.rotations[0], dtype=np.float32).tolist(),
        "translation": np.asarray(prediction.translation[0], dtype=np.float32).tolist(),
        "image_size": [int(width), int(height)],
        "face_box": np.asarray(boxes[0], dtype=float).reshape(-1)[:4].tolist(),
    }
