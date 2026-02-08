## What I tested

**Reverse greedy** — build the chain from position 47 backward to position 0 (opposite of oracle greedy). Two variants:
1. Use SA solution's prefix activations at each position (positions 0..k-1 approximated by SA chain)
2. Use raw data X as prefix (no transformation)

## Results

### Approach 1: SA prefix (MSE = 0.984, 20/48 match SA)

**High-confidence zone (positions 28-47):** 18/20 match SA solution. MSE stays at 0.392 through these positions. The reverse greedy independently confirms that positions 28-47 of the SA solution are very likely correct.

**Two disagreements in confident zone:**
- Position 47: reverse greedy chose **(5,38)**, SA has (13,11). Reverse greedy's choice gave MSE=0.392 (better than SA's 0.396 at time of run). This is a concrete candidate for improvement.
- Position 41: reverse greedy chose **(1,33)**, SA has (41,82). MSE stayed at 0.392.

**Divergence zone (positions 0-27):** 2/28 match SA. MSE degrades rapidly from 0.455 to 0.984. The SA prefix becomes unreliable for earlier positions (SA itself has errors there), creating a cascade of bad choices.

### Approach 2: Raw X prefix (MSE = 3.639, 0/48 match SA)

Complete failure. Raw X doesn't approximate the transformed data well enough. 0/48 agreement with either SA or Approach 1. Not useful.

## What this means

1. **Positions 28-47 are high-confidence.** Both forward SA and reverse greedy independently agree on 18/20 placements. These positions are very likely correct and should be considered fixed constraints for future search.

2. **Positions 0-27 are the problem zone.** Reverse greedy can't solve these (prefix is too approximate), and forward SA/greedy also struggle here (greedy trap). The ~0.4 MSE comes mainly from errors in this zone.

3. **The two reverse greedy disagreements (pos 47 and 41) are specific, testable hypotheses.** Try substituting (5,38) at position 47 and (1,33) at position 41 in the SA solution and measure MSE.

4. **Building from both ends simultaneously** might work: fix positions 28-47 (confident), fix positions 0-5 (forward greedy), search only the uncertain middle (positions 6-27). This reduces the problem from 48 positions to ~22.

## What to try next

1. **Test the pos-47 substitution**: replace (13,11) with (5,38) in the current best and measure MSE. If it improves, this is a concrete fix.
2. **Constrained search**: Fix positions 28-47 from reverse greedy consensus, fix positions 0-5 from forward greedy, search only positions 6-27 with SA/window search.
3. **Bidirectional greedy**: simultaneously build from both ends, meeting in the middle. At each step, pick the direction (forward or backward) where the best candidate has lower MSE.
