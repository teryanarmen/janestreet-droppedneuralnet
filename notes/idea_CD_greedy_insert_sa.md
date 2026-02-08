## What I tested

Combined Ideas C + D: SA with pairing mutations + targeted local search.

## Scripts
- `scripts/sa_solver.py` — SA with block swap, inp swap, out swap, subsequence reversal
- `scripts/sa_v2.py` — SA focused on ordering (relocation-heavy), didn't improve
- `scripts/local_search.py` — systematic sweeps: swap, pairing, relocation
- `scripts/analyze_solution.py` — per-block MSE analysis
- `scripts/pairing_signals.py` — tests pairing discriminators (spectral, trace, etc.)

## Results

### SA Run 1: 5K iters from oracle greedy (MSE=1.986)
- **t_start=0.5, t_end=0.0001, seed=42. Result: MSE=0.440. Time: 328s.**
- Big early drop (0.769 at iter 100), steady improvement through 0.496 (iter 3400), to 0.440 (iter 4700). Still improving when temp froze.

### SA Reheating: 3 rounds × 5K iters from 0.440
- t_start=0.5: **0 improvements** (too hot, destroys structure)
- t_start=0.25: **0 improvements** (still too hot)
- t_start=0.125: **11 improvements → MSE=0.408** (gentle enough to work)

### SA Run 3: 10K iters at t_start=0.08 from 0.408
- 0 improvements in 1700 iters before killed. Still too hot.

### SA v2: 20K iters at t_start=0.03 (relocation-focused) from 0.409
- 0 improvements in 8000 iters before killed. Temperature miscalibrated again.

### Pairing signal analysis (all 2304 inp×out pairs)
- `trace(W_out @ W_inp)`: best discriminator, mean_rank=20.7/48, top5=12/48
- `mse_first` (as first block): mean_rank=20.0, top5=10/48
- `spectral`, `frobenius`, `corr_norm`, `corr_ratio`: all ~random (~25 mean rank)
- **Cross-signal elimination fails.** Even with K=20, plausible sets are 0-2 items.

### Local search sweeps (from MSE=0.396)
- **Swap sweep: 0 improvements.** Already at local minimum for block swaps.
- **Pairing sweep: 0 improvements.** Already at local minimum for pairing changes.
- **Relocation sweep: 5 improvements → MSE=0.392.**
  - relocate 6→13, 8→10, 6→9, 33→35, 9→12

### Solution analysis (at MSE=0.408)
- ||x|| grows monotonically 5.5 → 38.6 across blocks
- Correction ratio ||f(x)||/||x|| varies 0.10–0.69
- Worst blocks (biggest MSE increase): pos 37 (+0.503), pos 44 (+0.474), pos 32 (+0.260)

## What this means

1. **SA with pairing mutations works.** 1.986 → 0.440 in one pass.
2. **Reheating is fragile.** Only very gentle temperatures (well below original t_start) find improvements. High temperatures destroy good structure and can't recover in the cooling schedule.
3. **At MSE ~0.4, the solution is a deep local minimum.** Single-element moves (swap, pairing change) find 0 improvements. Only relocation (a more powerful ordering move) finds a few improvements.
4. **Pairing signals from weight matrices are too noisy.** trace() is slightly above random but not enough to actually determine pairings. Cross-signal elimination produces empty sets.
5. **Temperature calibration is the #1 SA failure mode.** Three separate runs wasted compute on wrong temperatures. The right temperature puts acceptance at 10-40%; this is hard to predict without measuring deltas first.
6. **Relocation > swap** for ordering optimization. Relocation found improvements where swaps couldn't.

## Retrospective: Wrong pairings may be the bottleneck

Key insight: pairing is the easy part — once paired correctly, SA converges rapidly.

This suggests the MSE ~0.39 plateau is NOT an ordering problem — it's a **pairing problem**.
The SA solver searched over both pairing and ordering simultaneously, but the pairing mutations
(swap inp between blocks, swap out between blocks) may not have been powerful enough to fix
fundamentally wrong pairings. If the blocks themselves are incorrectly constructed (wrong inp
matched with wrong out), no amount of reordering will get MSE below ~0.3.

**Implication**: Solve pairing FIRST as a separate problem (data-driven cost matrix + Hungarian
algorithm), THEN run SA over ordering only. With correct pairings, the ordering landscape
should be much smoother and SA should converge to ~0.015.

See `notes/idea_Q_data_driven_pairing.md` for the pairing-first approach.

## Stopping point

Reached the same MSE ~0.39-0.40 plateau from multiple angles. All single-element neighborhoods are exhausted. Further progress requires either coordinated multi-position moves (LNS, cyclic permutations) or a fundamentally different approach (differentiable relaxation, backward beam search). Wrapping up.
