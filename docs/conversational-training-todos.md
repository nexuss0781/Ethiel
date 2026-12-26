# Ethiel conversational training TODO

## Native Ethiel 135M: fresh pretraining proposal

The 10M checkpoint finished evaluation and [missed the base promotion gate](ethiel-135m-10m-base-scorecard.md). Do not continue it as the route to a competitive base. The [fresh 135M pretraining proposal](ethiel-135m-fresh-pretraining-proposal.md) defines the independent Ethiel Grounded English corpus, a fresh full-size run, and a predeclared win against the original SmolLM-135M Base. The active preparation path is [native CPU-only on GitHub Actions](../configs/ethiel-grounded-135m-native-cpu.json): 3B targets, 20 owners, no replay. The earlier 1T accelerator implementation is superseded for this campaign. No approved production intake or corpus lock exists and no new training has started.

## Archived native Ethiel 135M pilot roadmap

**The locked 10M pretraining pilot passed its completion checks.** Step 1’s [34-cell CPU scorecard](ethiel-cpu-reference-scorecard.md) and [sealed final suite commitment](../configs/ethiel-final-eval-commitment.json) remain frozen. Step 2’s [pilot data audit](ethiel-135m-data-audit.md) and [hash lock](../configs/ethiel-135m-pilot-lock.json) are verified. The 20-owner campaign processed exactly **9,999,914 targets** and the final checkpoint was privately read back. Qualification is now complete; preserve the results below as historical evidence.

1. [x] **Freeze benchmarks and validation.** Use the [benchmark manifest](../configs/smollm2-shaped-english-eval.json) to pin dataset splits, reference checkpoints, prompts, scoring, few-shot examples, and decoding limits. Rerun the reference models on the same protocol. Author a separate development suite and seal the final conversational cases before any optimizer update. Keep cloze MMLU separate from MMLU-Pro and local MT-Bench scores separate from the published scores.
2. [x] **Prepare and audit data; then run the CPU preflight.**
   - [x] **Bounded pilot data preparation and audit.** Use the [training manifest](../configs/smollm2-shaped-english-data.json) and [pilot lock](../configs/ethiel-135m-pilot-lock.json) for source provenance, group splits, benchmark overlap checks, a train-only native tokenizer, mixture shares, and output hashes. Verified 9,999,914 pretraining targets and 499,996 SFT targets.
   - [x] **64-update CPU preflight.** Rebuild in an isolated runner, verify the locked hashes and the 20-way data split, then check checkpoint/resume, throughput, memory, and disk requirements. The [preflight and 20-job readiness report](ethiel-135m-cpu-preflight.md) records 20 balanced data shards, a successful midpoint resume, and 83.48 targets/second on one two-thread CPU runner.
3. [ ] **Train and evaluate the fresh base.**
   - [x] **Complete the locked 10M pilot.** [Run 51844825596](https://github.com/nexuss0781/Ethiel/actions/runs/51844825596) processed 9,999,914 targets. The final private revision `ac240a9014f344e18715fb25aa471e19931edc28` passed readback. On the same 128 validation records, NLL fell from 11.0133415 (Round 1) to 10.8797163 (Round 6). This is not a benchmark or promotion pass.
   - [x] **Qualify the 10M checkpoint.** See the [native base scorecard](ethiel-135m-10m-base-scorecard.md) for held-out prose NLL, all nine frozen benchmarks, and the promotion-gate result.
   - **Superseded:** The proposed 100M → 1B → 3B continuation of this checkpoint will not be scheduled. The existing 2-point base promotion gate is retained for any replacement checkpoint.
4. [ ] **Fine-tune in two bounded stages.** Run the **500K assistant-target pilot**. Require **8/8 seen fact-flip pairs** correct with clean end-of-turn at two consecutive checks; check held-out answers and prose retention. Only then use the full **3M unique assistant-target** mixture, capped at **6M consumed targets**. Select the checkpoint on development behavior, not training loss or the sealed suite.
5. [ ] **Run the final evaluation and decide once.** Report all **eight instruction benchmarks**, including the **+3 percentage-point target** on IFEval prompt-level strict accuracy versus the same-protocol SmolLM2-135M-Instruct rerun. On the sealed suite require **≥80%** of 100 fact-flip pairs, **≥80%** of 50 unanswerable cases, and **≥75%** of 100 whole multi-turn dialogues using generated history. Require prose NLL to rise by **no more than 0.15 nats/token** versus Ethiel's own base. Claim a conversation win only with **≥5 points** on the equal-weight composite and a paired confidence interval above zero. If the gates pass, deliver the native checkpoint, tokenizer, C++ chat instructions, and scorecard. If they fail, report the shortfall and stop without scaling or changing the benchmark.

See the [full training plan](ethiel-conversational-training-plan.md) for architecture and data details. The [100M capacity estimate](ethiel-135m-100m-cost-estimate.md) uses the measured 20-owner job times and artifact sizes.

## Archived Stage 1B: three gated steps

1. **Seen vs. unseen diagnostic — closed, evidence collected.** Both checkpoints failed exact answer generation on the audited SQuAD examples, including exact training prompts. The final SFT improved ranks and stopping; this was not solely a generalization problem.
2. **32-example fitting and follow-up — closed, gate not met.** Untuned Stage 1B reached 16/32 on the seen fixture. The label and update spot checks found no defect. The dense controls did not clear the gate, and increasing first-answer weight did not reliably solve paired answer selection.
3. **Conversational curriculum — closed as no-go; not run.** The prerequisite was a verified Stage 1B fitting pass. No curriculum, bulk SFT, or Wikipedia Stage 2 was launched. A future reopening requires a new bounded recipe to clear the established seen-fitting gate first; any curriculum would still need held-out answer-level gates, prose retention, an equal-budget baseline, and an untouched final test.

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

**Decision:** zero checks met the pre-registered 30/32 threshold. This recipe learned to stop and learned some seen responses, but it did not reliably fit even this fixture within the cap. Before increasing the budget, audit first-answer-position labels and NLL by group (separately from EOT), verify first-position gradient contributions and representative weight changes, and use a tiny dense control on the same fixture to test the shared masking and training path. No checkpoint was published, and Step 3 did not start.

### Step 2 follow-up: first-answer audit and tiny dense control

[Verified CPU run](https://github.com/nexuss0781/Ethiel/actions/runs/51660543824) · [Audit and dense update log](https://github.com/nexuss0781/Ethiel/actions/runs/51660543824/artifacts/17798237606)

- **Original failure localized:** the follow-up runner successfully downloaded the original Step 2 artifact, reproduced the exact native dataset hash (`568f8f616df5494bb31c2bfbf0f8c0c4884895b93b6e5b309a8795444e81b23b`), and verified all 256 logged updates. At step 256, **14 of 16 wrong answers** had a canonical first-answer token ranked below first; the other two had the correct first-token rank but still failed exact match. **0/8** entity and numeric contrast pairs were exact on both variants.
- **Serialized labels and loss:** all 32 records matched their independently encoded answer tokens after the production chat prefix. The 131 targets included answer tokens plus EOT, with all prompt tokens masked. The sum of first-token, answer-tail and EOT losses from shifted logits matched the native training loss for every record on the pinned base.
- **Gradient and weight spot checks:** on the isolated first answer position of the first fixture row, analytical versus finite-difference gradients were `−0.2958154` vs `−0.2958007` (final norm) and `0.0249596` vs `0.0250049` (last expert down projection). Both representative AdamW moment updates and weight deltas agreed with an independent first-step calculation, and the weight changes were not explainable by decay alone. That disposable in-memory step lowered isolated first-token NLL `4.4079 → 4.2791`. This checks two coordinates and a fresh optimizer step, not all routed gradients, resumed moments, or the original final checkpoint weights.
- **Dense control came close but did not pass:** a randomly initialized **399,840-parameter** dense model used the same byte-for-byte dataset and pinned tokenizer, the same greedy rule, and a separately specified positive-control recipe (peak LR `0.003`, up to 1,024 updates; not a matched architecture comparison). Exact + EOT was `9/32` at 256, `27/32` at 992 and `29/32` at 1,024, with all 32 ending cleanly at the cap. Only numeric answers missed at the cap (`5/8`; the other groups were `8/8`). Even then numeric first-token NLL averaged `0.6003` while numeric EOT NLL was `0.00053`.

**Decision:** there is no evidence of an off-by-one label error or a broken first update in the checks performed. The repeated pattern is correct stopping without reliably selecting the answer, particularly across contrast pairs. Before any bulk run, use a matched small control that changes only the weight on the first answer token and require both variants of each contrast pair to be correct; report first-token and EOT losses separately. The dense run demonstrates near-fitting, not a gate pass, and does not identify an architecture effect. No weights were published; Step 3 did not start.

### Final Step 2 experiment: matched first-answer weighting

[Verified CPU comparison](https://github.com/nexuss0781/Ethiel/actions/runs/51662717265) · [Per-check predictions and losses](https://github.com/nexuss0781/Ethiel/actions/runs/51662717265/artifacts/17799319106)

Both arms used the same 399,840-parameter initialization, verified Stage 1B tokenizer and exact 32-row fixture, shuffled order, AdamW schedule and 1,024-update budget. The treatment multiplied the first answer token's weight by four, normalizing by total target weight per example. It did not directly reweight answer-tail or EOT targets relative to one another. At fixed 32-update checks, the gate required ≥30 exact greedy answers with EOT and all eight entity/numeric contrast pairs correct on both variants, at two consecutive checks.

| First-answer weight | Final exact + EOT | Best exact + EOT | Final intact pairs | Final first-token NLL | Final EOT NLL |
|---:|---:|---:|---:|---:|---:|
| 1× | 23/32 | 25/32 | 1/8 | 0.5605 | 0.00059 |
| 4× | 24/32 | 24/32 | 1/8 | 0.8054 | 0.00362 |

Both arms emitted EOT on all 32 final generations. Neither met the gate at any check. The unweighted arm matched the native trainer's predictions and loss at step 32 on the same runner. It did **not** reproduce the earlier standalone dense control's 29/32 endpoint. The initial comparison flagged that discrepancy; the successful rerun reproduced both matched trajectories and verified native parity at the first check. The cause of the historical endpoint difference was not isolated, so the older dense result is not the baseline for this comparison. The experiment does not establish that all first-token weighting schemes fail or that a dense result transfers to Stage 1B.

## Closure decision

**Stop here.** Step 1 diagnosed a seen-answer problem despite better stopping. Step 2 did not clear the preregistered fitting threshold, and the matched follow-up did not show a reliable remedy. Step 3 is therefore closed as **no-go, not executed**. No production checkpoint was changed or published. The one-time workflow was removed; the fixture, diagnostic code, and reports remain available if the research is explicitly reopened.

## Reopened once: native conversational readiness before scaling

The earlier three-step decision remains on record above. The approved follow-up is a single conditional CPU run, not an open-ended retry or a size increase. Protocol (`scripts/hub/run-native-chat-canary.mjs`):

1. **16 seen prompts, eight contrast pairs.** A pair has the same question and wording except for one changed fact. Eight exact answers each occur twice across the 16 examples. A pair earns credit only if both greedy replies exactly match and emit EOT within 12 generated tokens. Require **8/8 pairs at two consecutive 32-update checks**. Start with a random-init tiny dense control (cap 1,024 updates); only a dense pass unlocks one attempt on pinned untuned 351M Stage 1B (cap 256 updates, batch 1, peak LR 0.0003). A valid miss stops the experiment.
2. **Conditional one-turn pilot.** If Stage 1B passes, run 192 updates on 48 new short grounded/instruction examples, from the scratch fitting checkpoint. Keep 16 synthetic validation prompts with distinct facts, labels or wording out of training. Require at least 6/8 in each category and at least 3/4 grounded contrast pairs, with EOT. Relative to untuned Stage 1B, the mean token NLL on a fixed 16-record prefix of the hash-verified prose validation split must not rise by more than 0.15. This is a small retention check, not a claim about overall prose quality.
3. **Conditional multi-turn pilot.** If the one-turn pilot passes, run 144 updates on 36 scripted dialogues and score a separate set of 12 dialogues using the production interactive CLI with its generated history. Require at least 3/4 whole dialogues each for remembering, correction, and clarification, no generation caps, and retention of the one-turn and prose gates. A pass would justify comparing data and compute at the same size, not scaling by itself. No checkpoint is published; only diagnostics are retained.

### Final pre-scale decision: no-go

[Completed CPU experiment](https://github.com/nexuss0781/Ethiel/actions/runs/51667493970) · [Full report and raw update log](https://github.com/nexuss0781/Ethiel/actions/runs/51667493970/artifacts/17800904899) · [Independent readback and rescoring (no training)](https://github.com/nexuss0781/Ethiel/actions/runs/51670596915)

The pinned-tokenizer fixture contained **16 records / 44 assistant targets**. The dense positive control got all **16/16** replies and **8/8** pairs right at steps **352 and 384**, the first two consecutive passing checks. This establishes that the fixture is learnable through the native training and decoding path under the dense recipe; it is not a matched architecture comparison.

| Stage 1B updates | Exact greedy + EOT | Both variants correct | EOT | Seen token NLL |
|---:|---:|---:|---:|---:|
| 0 | 0/16 | 0/8 | 0/16 | 7.8687 |
| 32 | 4/16 | 0/8 | 16/16 | 1.5362 |
| 64 | 4/16 | 0/8 | 16/16 | 1.1523 |
| 96 | 8/16 | 2/8 | 16/16 | 0.4371 |
| 128 | 8/16 | 2/8 | 16/16 | 0.3016 |
| 160 | 12/16 | 4/8 | 16/16 | 0.2269 |
| 192 | 12/16 | 4/8 | 16/16 | 0.1799 |
| 224 | 13/16 | 5/8 | 16/16 | 0.1500 |
| 256 | 13/16 | 5/8 | 16/16 | 0.2125 |

Stage 1B completed the full update budget. It never reached 8/8 pairs, so the held-out one-turn and multi-turn pilots did not run. On this bounded recipe, even reliable stopping and improved seen loss did not yield reliable fact-sensitive answers. The experiment does not establish that the architecture is at fault or that all other recipes fail. **Close this reopening: do not scale, do not launch bulk SFT, and do not treat the archived checkpoint as conversationally ready.** Both one-time triggers were removed; no production weights were changed or published.
