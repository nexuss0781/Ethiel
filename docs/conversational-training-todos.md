# Ethiel conversational training: three gated steps

1. **Seen vs. unseen diagnostic (completed; evaluation only).** Run archived untuned Stage 1B and final whole-model SFT through the same native chat path. Use exact SQuAD training prompts and length/type-matched held-out SQuAD prompts from hash-verified splits. Modify a single answer-bearing number or named entity in selected passages to test whether the answer follows the input. Report greedy and fixed-seed sampled exact match, first-reference-token rank, end-of-turn behavior and raw outputs. Treat the small sample as diagnosis, not a benchmark or release gate. These are SFT-unseen cases; there is no claim they were unseen in pretraining.
2. **32-example fitting test (approved).** Start from a disposable copy of untuned Stage 1B. Train eight examples each of entity QA, numeric QA, exact-output instructions, and unanswerable questions. Check free-running greedy answers every 32 updates. The pre-registered pass rule is at least 30/32 exact answers followed by EOT at two consecutive checks; otherwise stop at 256 updates or the elapsed budget. If it fails to fit, audit first-token loss, update correctness, and compare a tiny dense control.
3. **Conversational curriculum (not started).** Only after the fitting test works, try short grounded QA, then one-turn instruction following, then multi-turn dialogue. Use held-out answer-level gates, preserve prose capability, compare against the existing SFT baseline at a comparable budget, and keep the final test untouched by checkpoint choice. No publication decision or architecture expansion on loss alone.

## Step 1 result

[Verified Actions run](https://github.com/nexuss0781/Ethiel/actions/runs/51651002747) · [Full report artifact](https://github.com/nexuss0781/Ethiel/actions/runs/51651002747/artifacts/17795605571)

Both complete native splits matched their pinned SHA-256 hashes (5,000 train / 200 test) before the evaluator selected 12 seen/unseen SQuAD pairs and 8 edited prompts. The prepared chat prompts use genuine newline separators; `\n` is the serialized representation, not the tokenized prompt. The same native CLI cross-check and cached/full forward parity passed for both checkpoints.

| Group | Base exact match (greedy / sample 42 / sample 137) | Final SFT exact match (same modes) | Median reference first-token rank, base → SFT |
|---|---|---|---|
| Seen | 0 / 0 / 0 of 12 | 0 / 0 / 0 of 12 | 725 → 90 |
| SFT-unseen | 0 / 0 / 0 of 12 | 0 / 0 / 0 of 12 | 201 → 32 |
| Edited seen | 0 / 0 / 0 of 4 | 0 / 0 / 0 of 4 | 25.5 → 26.5 |
| Edited unseen | 0 / 0 / 0 of 4 | 0 / 0 / 0 of 4 | 22 → 22 |

All final SFT outputs stopped at EOT within 24 tokens in the three decoding modes, while none of the base outputs did. No counterfactual pair was answered correctly on both variants. On one exact training example the final model answered `1833` instead of `L.A. Reid`; after replacing that name with `Ari Vale`, greedy decoding still answered `1833`.

**Decision:** answer generation failed even on exact seen prompts, so this is not only an unseen-generalization problem. The next approved experiment should be the small fitting diagnostic, not another large SFT run. This evaluation did not start Steps 2 or 3.
