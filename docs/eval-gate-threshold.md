# Eval gate thresholds

Written before any GPU score. Every cutoff below is **UNSET**. Sudarshan has not chosen the numbers. Do not fill them in to make a run look good, and do not treat an example from the plan as a locked rule.

| Check | Limit |
| --- | --- |
| Same config, two runs, GSM8K disagreements | UNSET |
| vLLM vs TensorRT-LLM mismatches on the fixed prompts | UNSET |
| 7B FP8 vs BF16 greedy token agreement | UNSET |
| 7B TP1 vs TP2 greedy token agreement | UNSET |

The official 50 GSM8K item IDs are also **UNSET**. `eval/gsm8k_subset.json` is a local fixed list so the script can load a file. It is not the locked exam slice.

`lm-eval` on the laptop vs only in the cloud is **UNSET**. The script is a small local runner with the same idea: greedy answers, two passes, a report. It must not print PASS or FAIL while any limit is UNSET.
