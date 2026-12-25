# First native 135M pretraining matrix round

[Live training run 51839669453](https://github.com/nexuss0781/Ethiel/actions/runs/51839669453)

This is an actual pretraining run, not a worker availability test. The first round assigns all 20 verified data shards to 20 GitHub CPU jobs. Each job starts from the same fresh Ethiel weights, validates its shard and base against the locked plan, and trains only its assigned set of whole tensors for 64 local updates. The native assembler requires all 20 distinct owners and data identities, with the same base and schedule. This is tensor ownership and assembly, not synchronized data-parallel AdamW.

The workflow executes one round (1,280 local optimizer updates across the matrix). It does not dispatch another round, consume the full 10M targets, run SFT, or promote a production model. The assembled weights have no shared optimizer state. A later round or continuation must explicitly choose the schedule and validate the privately retained candidate on held-out prose.

## Custody

The private-custody setup must pass before the training jobs launch. Only custody steps receive the configured Hub credential; workers receive an `age` public recipient and do not receive the private identity or any Hub credential. Every worker rehydrates the pinned data locally. Public GitHub artifacts contain metadata and authenticated encrypted partitions, not readable training data, tokenizers, or checkpoint bytes. Custody opens all partitions, stores the assembled candidate only in the dedicated private training repository, and verifies its immutable revision by SHA-256 readback. The dedicated custody repository must remain private, including its history. Neither the sealed final suite nor the older production model path is used.

## Complete the prepared pretraining pass in one workflow

[Ethiel 135M — complete the locked pretraining pass](../.github/workflows/ethiel-135m-complete-pilot.yml) continues from the verified first round, pinned to its private **revision and checkpoint SHA-256** in the [campaign specification](../configs/ethiel-135m-matrix-campaign.json). It is a single workflow run with five dependent matrix rounds, not five manual dispatches. All 20 jobs in each round train; the following round starts automatically only after all 20 partitions assemble and the checkpoint's private immutable readback succeeds.

| Round | Per-owner record window, half-open | Records per owner |
|---|---:|---:|
| 1 (already complete) | `[0, 64)` | 64 |
| 2 | `[64, 576)` | 512 |
| 3 | `[576, 1088)` | 512 |
| 4 | `[1088, 1600)` | 512 |
| 5 | `[1600, 2112)` | 512 |
| 6 | `[2112, 2353)` | 241 |

All windows use seed 42 and the original verified assignment. Native `record-window` predicts the exact update target count using the trainer's shuffle; each job reconciles actual logged targets to its window. The first round is counted, not repeated. Completion requires exactly **47,060 records / 9,999,914 targets** across the original shards. Staging the shards privately once avoids rebuilding the entire text corpus on each of the 100 continuation workers. Round-local Adam state is reinitialized at assembly boundaries, not shared or averaged across workers; continuation uses a constant `0.000075` LR matching the first round's ending LR. After the full pass, a fixed 128-record held-out prose check compares the round-1 base with the final private checkpoint. That check does not publish weights or authorize a 100M+ milestone, SFT, or a benchmark claim.

### Credential and recovery

Set the GitHub Actions repository secret `ETHIEL_135M_TRAINING_READ_TOKEN` to a **Hugging Face fine-grained token with read access to only the model repository `Nexuss0781/ethiel-135m-private-training`**. Do not enable account-wide, organization-wide, gated, or write access. Configure it in GitHub Settings, never in chat or source. The workflow checks the token's declared scope before building the matrix. It is supplied only to download steps; optimizer steps get no Hub credential. The existing write credential is used only in custody steps. The sealed evaluation is never accessed.

If any worker or private readback fails, no subsequent round starts. Use **Re-run failed jobs** on the original campaign run to keep its run ID and reuse successful artifacts. Do not start a fresh campaign to retry a failed round. Encrypted worker artifacts expire after 14 days; completed checkpoints and their cursor metadata are durable in private custody. The workflow uses no automatic reattempt loop and has a hard final round.
