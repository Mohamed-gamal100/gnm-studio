"""Downloads the GNM Head v4 weights ahead of time (about 54 MB).

    python tools/fetch_model.py

Weights land in ./models (or $GNM_CACHE_DIR) and the server reuses them.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def main() -> int:
    cache_dir = os.environ.get("GNM_CACHE_DIR") or str(
        Path(__file__).resolve().parent.parent / "models"
    )
    os.environ["GNM_CACHE_DIR"] = cache_dir
    from gnm.shape import gnm_numpy

    print(f"Downloading GNM Head v4 into {cache_dir} ...")
    gnm = gnm_numpy.GNM.from_remote(
        version=gnm_numpy.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.HEAD,
        cache_dir=cache_dir,
    )
    print(f"Ready: {gnm.num_vertices} vertices, {len(gnm.triangles)} triangles.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
