## What I'm testing

**Hypothesis:** The SA solver is bottlenecked by (a) slow MSE evaluation (10K rows) limiting iterations, and (b) single starting point trapping it in one local minimum basin.

**Approach:**
1. Subsample data to 1000 rows → ~10x speedup per iteration
2. Run 20K iterations per start (vs current 5K)
3. Multiple starts: current best + random perturbations of it
4. Periodically validate on full data for accurate tracking
5. Also try different temperature schedules

**Why subsampling should work:** With 1000 samples, MSE estimates have ~3% relative noise (sqrt(10K/1K)). This is enough accuracy for SA's comparative decisions, and the noise actually helps exploration (equivalent to slightly higher effective temperature).

## Script
`scripts/fast_multistart_sa.py`

## Results
(Pending)

## What this means
(Pending)

## What to try next
(Pending)
