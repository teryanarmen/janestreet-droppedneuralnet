## What I tested
Multi-context backward peeling (Idea M) using fixed pairings from `best_solution.txt`.

Script: `scripts/backward_peeling_multicontext.py`
Command:
`python3 scripts/backward_peeling_multicontext.py --samples 2000 --contexts 10 --swaps 6 --topk 10 --max-positions 1 --seed 0 --require-consensus`

At position 47 (last block), I generated 10 randomized prefix contexts (swap-perturbed reorderings of remaining pairs). For each context, I scored all remaining pairs at position 47 using full-chain scoring (prefix + candidate + fixed suffix + LastLayer), then tracked rank statistics across contexts. Required a consensus winner (rank #1 in all contexts) to lock.

## Results
No consensus at position 47. Best-per-context candidates varied widely, and the chosen pair by average rank was not stable:

Best per context (pos 47):
1. (61,40) mse=0.592811
2. (94,93) mse=0.515959
3. (91,52) mse=0.583969
4. (23,57) mse=0.557437
5. (68,47) mse=0.546762
6. (81,12) mse=0.484247
7. (42,6) mse=0.566032
8. (95,80) mse=0.594890
9. (61,40) mse=0.596767
10. (65,55) mse=0.481348

Chosen by average rank (not consensus):
- (42,6) | avg_rank=13.90 | win=1/10 | top10=3/10 | avg_mse=0.673318

## What this means
With fixed pairings and randomized prefix reordering, the top candidate at position 47 is highly context-sensitive. This likely means:
1. The context randomization is too strong (prefixes are too far from a plausible chain), or
2. Using fixed pairings only is insufficient for this position, or
3. We need more contexts and/or more structured contexts to find stability.

## What to try next
1. Reduce context randomness: fewer swaps (e.g., 1-2) or contexts generated from nearby solutions (window K=5 perturbations) rather than random swaps.
2. Increase contexts (e.g., 30-50) and use a softer consensus rule (e.g., rank-1 in ≥80% of contexts).
3. Build contexts from multiple reference solutions (e.g., best_solution + reverse greedy suffix agreement) instead of random reorders.
