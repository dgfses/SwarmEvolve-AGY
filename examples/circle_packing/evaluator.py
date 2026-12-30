"""Deterministic evaluator for Circle Packing in the Unit Square (Appendix D.1)."""

from __future__ import annotations

import importlib.util
import json
import sys
import traceback
from pathlib import Path

import numpy as np

ALPHA_EVOLVE_REF = 2.635863
EPS = 1e-6


def evaluate(candidate_path: Path) -> dict:
    spec = importlib.util.spec_from_file_location("candidate", candidate_path)
    if spec is None or spec.loader is None:
        return {"score": 0.0, "valid": False, "feedback": "Could not load module."}

    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
        if not hasattr(module, "run_packing"):
            return {"score": 0.0, "valid": False, "feedback": "Missing run_packing() function."}
        result = module.run_packing()
        centers, radii, _ = result
    except Exception as exc:
        tb = traceback.format_exc(limit=3)
        return {"score": 0.0, "valid": False, "feedback": f"Runtime error: {exc}\n{tb}"}

    centers = np.asarray(centers, dtype=np.float64)
    radii = np.asarray(radii, dtype=np.float64)

    if centers.shape != (26, 2) or radii.shape != (26,):
        return {
            "score": 0.0,
            "valid": False,
            "feedback": f"Invalid shapes: centers={centers.shape}, radii={radii.shape}",
        }
    if not (np.all(np.isfinite(centers)) and np.all(np.isfinite(radii))):
        return {"score": 0.0, "valid": False, "feedback": "NaN or Inf values returned."}
    if np.any(radii < 0):
        return {"score": 0.0, "valid": False, "feedback": f"Negative radius: min={radii.min():.6g}"}

    # Boundary constraints with tolerance EPS
    x, y = centers[:, 0], centers[:, 1]
    max_wall_viol = max(
        float(np.max(radii - x)),
        float(np.max(x - (1.0 - radii))),
        float(np.max(radii - y)),
        float(np.max(y - (1.0 - radii))),
    )
    if max_wall_viol > EPS:
        return {
            "score": 0.0,
            "valid": False,
            "feedback": f"Boundary constraint violated by {max_wall_viol:.3e}",
        }

    # Pairwise non-overlap constraint
    diff = centers[:, None, :] - centers[None, :, :]
    dists = np.sqrt(np.sum(diff**2, axis=-1))
    req = radii[:, None] + radii[None, :]
    np.fill_diagonal(req, -1.0)
    max_overlap = float(np.max(req - dists))
    if max_overlap > EPS:
        return {
            "score": 0.0,
            "valid": False,
            "feedback": f"Circle overlap violation by {max_overlap:.3e}",
        }

    total_radii = float(np.sum(radii))
    normalized_score = total_radii / ALPHA_EVOLVE_REF
    return {
        "score": normalized_score,
        "valid": True,
        "feedback": f"Valid packing! sum_radii={total_radii:.6f} (ratio vs AlphaEvolve={normalized_score:.6f})",
    }


if __name__ == "__main__":
    path = Path(sys.argv[1])
    out = evaluate(path)
    print(json.dumps(out))
