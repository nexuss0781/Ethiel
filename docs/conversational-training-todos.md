# Ethiel conversational training: three gated steps

1. **Seen vs. unseen diagnostic (completed; evaluation only).** Run archived untuned Stage 1B and final whole-model SFT through the same native chat path. Use exact SQuAD training prompts and length/type-matched held-out SQuAD prompts from hash-verified splits. Modify a single answer-bearing number or named entity in selected passages to test whether the answer follows the input. Report greedy and fixed-seed sampled exact match, first-reference-token rank, end-of-turn behavior and raw outputs. Treat the small sample as diagnosis, not a benchmark or release gate. These are SFT-unseen cases; there is no claim they were unseen in pretraining.
2. **32-example fitting test (completed; gate not met).** Start from a disposable copy of untuned Stage 1B. Train eight examples each of entity QA, numeric QA, exact-output instructions, and unanswerable questions. Check free-running greedy answers every 32 updates. The pre-registered pass rule is at least 30/32 exact answers followed by EOT at two consecutive checks; otherwise stop at 256 updates or the elapsed budget. If it fails to fit, audit first-token loss, update correctness, and compare a tiny dense control.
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

## Step 2 result

[Verified Actions run](https://github.com/nexuss0781/Ethiel/actions/runs/51655647891) · [Per-example report and update log](https://github.com/nexuss0781/Ethiel/actions/runs/51655647891/artifacts/17796569224)

The one-run CPU job verified the pinned untuned Stage 1B weights and tokenizer, then trained the entire model on a disposable copy. Each 32-update pass covered 131 assistant targets. The diagnostic checked assistant masking and cached/full logit agreement, and matched production greedy chat on the baseline and final spot checks. The run reached all 256 planned updates in 1,387 seconds (controller elapsed time), not an infrastructure or elapsed-budget stop.

| Updates | Seen token NLL | Exact greedy + EOT | Median reference first-token rank |
|---:|---:|---:|---:|
| 0 | 7.7306 | 0/32 | 78 |
| 32 | 3.6168 | 1/32 | 7 |
| 64 | 2.3664 | 4/32 | 6 |
| 96 | 1.6414 | 8/32 | 4 |
| 128 | 1.2804 | 8/32 | 3.5 |
| 160 | 1.0405 | 9/32 | 3 |
| 192 | 0.7552 | 13/32 | 2 |
| 224 | 0.6096 | 13/32 | 2 |
| 256 | 0.5228 | 16/32 | 1 |

At step 256, 32/32 generations emitted EOT, but only 18/32 reference first tokens ranked first. Exact answers with EOT by group: unanswerable **8/8** (all share `Not stated.`), entity **4/8**, numeric **3/8**, exact-output instructions **1/8**. All 256 update records passed the controller's finite-loss and positive-gradient checks; the last window's reported gradient norms ranged from 0.0342 to 32.88. This verifies that the trainer recorded updates, not that the first-answer-position gradient or optimizer implementation has been independently validated. Aggregates were verified in the Actions annotations; the artifact upload succeeded, but downloading the ZIP from this workspace returned EOF, so the per-answer breakdown beyond those annotations was not independently reviewed here.

**Decision:** zero checks met the pre-registered 30/32 threshold. This recipe learned to stop and learned some seen responses, but it did not reliably fit even this fixture within the cap. Before increasing the budget, audit first-answer-position labels and NLL by group (separately from EOT), verify first-position gradient contributions and representative weight changes, and use a tiny dense control on the same fixture to test the shared masking and training path. No checkpoint was published, and Step 3 remains on hold.
