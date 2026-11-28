# Divergence tolerance

Written before any GPU traces. The project limit is **UNSET**. Sudarshan has not chosen it. Do not lock the plan's example of 1e-3 as the rule.

When a limit exists, the intended policy is:

- Greedy tokens should match.
- Warn if the largest absolute logprob gap on matched tokens is past the chosen limit.
- Look at the first token that differs.
- Retry with another attention backend and record whether that first index moves.

A laptop demo may print a first mismatch using a number labeled **demo**, not this rule.
