## What I tested

**Hypothesis:** Correct (inp, out) pairings have smaller `||W_out @ W_inp||` (spectral/Frobenius norm) than incorrect pairings.

Computed spectral and Frobenius norms of `W_out @ W_inp` for all 2304 combos. Checked oracle greedy's 48 pairings against these. Also tested Hungarian matching on norms and on position-0 MSE.

## Results

### Spectral/Frobenius norms are NOT discriminative for pairing
- Oracle greedy pairings have **mean spectral rank 26.4/48** (expected random: 24.5). Slightly *worse* than random.
- Oracle greedy pairings have **mean Frobenius rank 25.7/48**. Also ~random.
- Only 1/48 OG pairs are spectral rank 1, only 3/48 in top 5.
- **Hypothesis falsified.** Norms of W_out @ W_inp do not discriminate correct pairings.

### Hungarian matching results
| Method | MSE (OG order) | MSE (norm-sorted) | Agreement w/ OG |
|--------|----------------|--------------------| ---------------|
| Spectral Hungarian | 9.45 | **1.22** | 0/48 |
| Frobenius Hungarian | 8.45 | 7.24 | 1/48 |
| Pos-0 MSE Hungarian | **0.88** | — | 2/48 |

- Spectral and Frobenius Hungarian agree on only 6/48 pairings
- Zero pairings agreed across all three methods
- **Position-0 MSE Hungarian with OG ordering gave MSE=0.883** — would've been a new best, but the SA solver (Ideas C+D) already achieved 0.458 by the time this ran.

### Position-0 MSE matrix
- Very narrow range: min=0.698, max=0.885, mean=0.777
- OG first pair ranks 3rd at position 0 (reasonable — close to best)
- Overall OG pair pos-0 ranks: mean=21.9/48 (~random) — expected since most pairs belong at other positions

## What this means

1. **Spectral norm is not a useful pairing signal.** The product `W_out @ W_inp` doesn't encode pairing information in its norm. The blocks' residual corrections are shaped by ReLU nonlinearity and data distribution, not just the linear product. This eliminates Idea E as originally conceived.

2. **Norm-sorted ordering has weak signal.** Sorting by spectral norm (1.22 MSE) is better than random (~8-16) but worse than oracle greedy (1.986). Interesting that it's in the right ballpark at all — may suggest some correlation between norm magnitude and block position, just not strong enough.

3. **Position-0 MSE is a decent first-block detector** (rank 3 for OG's first pair) but not useful for pairing in general since it only measures compatibility with position 0, not the pair's actual position.

4. **The SA solver (MSE=0.458) has overtaken all static pairing approaches.** Dynamic search (SA) is clearly the way forward. Static pairing signals (spectral, Frobenius, pos-0 MSE) are too weak.

## What to try next

1. **Feed these pairings as STARTING POINTS to SA** — the pos-0 Hungarian pairing (0.883) or spectral norm-sorted (1.22) could be alternative SA initializations. Different starting points may converge to different local minima, and the best could beat 0.458.
2. **Multi-position MSE matrix** — instead of just position 0, compute MSE at multiple positions (using OG's chain as context). This gives a richer signal per pair.
3. **Abandon pure pairing approaches** — focus on improving SA (more iterations, better mutation strategies, multi-start).
