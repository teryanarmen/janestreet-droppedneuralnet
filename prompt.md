# Agent Exploration Prompt

You're working on a neural network reassembly puzzle.

Read `CLAUDE.md` for full context — the puzzle, what's been tried, what worked,
what didn't, and ideas to explore.

Check `notes/` to see what other agents are currently exploring. Pick an idea
from the "Ideas to Explore" section of `CLAUDE.md` that nobody's working on yet
(i.e., no matching `notes/idea_X.md` file exists). Or propose your own idea if
you have a better one based on the evidence so far.

## Rules

- Write a script in `scripts/` for your experiment. Keep it self-contained and runnable.
- Log your exploration to `notes/idea_X.md` where X matches the idea letter/name
  from CLAUDE.md (e.g., `notes/idea_A_constraint_elimination.md`,
  `notes/idea_C_annealing.md`). If it's your own new idea, name it clearly.
- Use this format in your notes file:

```
## What I tested
(Exact description of experiment)

## Results
(Numbers: MSE values, matrix stats, timings — not vibes)

## What this means
(Interpretation, clearly labeled as interpretation)

## What to try next
(Concrete follow-ups this result suggests)
```

- Check `best_solution.txt` for current best MSE. If you beat it, update it
  manually (NOT from your script — scripts must never write to this file).
  Validate the permutation first (97 unique values 0-96, no duplicates, piece 85 last).
  Add an entry to the history section at the bottom of the file.
- When done, update `CLAUDE.md`: move your idea from "unexplored" to having
  concrete results. Be specific about what you tested and the numbers.
- Don't use Jupyter notebooks. Write `.py` scripts.
- Don't make overly definitive claims. Say what you tested and what the numbers
  were, not what "works" or "doesn't work" in general.
- Use `python3` (not `python`) to run scripts.
- `scripts/oracle_greedy.py` is the baseline solver. Read it for patterns
  on loading pieces, data, running forward passes, and saving solutions.
