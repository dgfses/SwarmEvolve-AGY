# Circle Packing in the Unit Square (n = 26)

Pack `n = 26` disjoint circles with centers `c_i = (x_i, y_i)` and individual radii `r_i >= 0` inside the unit square `[0, 1] x [0, 1]` to maximize the sum of radii `sum(r_i)`.

## Constraints (tolerance eps = 1e-6)
- Every circle must stay inside the unit square: `r_i <= x_i <= 1 - r_i` and `r_i <= y_i <= 1 - r_i`.
- Every pair `i != j` must be disjoint: `||c_i - c_j||_2 >= r_i + r_j`.
- All radii must be non-negative: `r_i >= 0`.

## Required Function Signature
Define `run_packing()` that returns `(centers, radii, sum_radii)`:
- `centers`: `np.ndarray` of shape `(26, 2)`
- `radii`: `np.ndarray` of shape `(26,)`
- `sum_radii`: `float` (sum of radii)

## Reference Target & Runtime Environment
- AlphaEvolve published value: `2.635863`
- Best known value: `2.635983`
- Keep execution fast (under 15 seconds on CPU).
- Available packages: **Python standard library and `numpy` ONLY** (do NOT import `scipy` or external libraries).
