# Native Ethiel 135M CPU preflight and 20-job readiness

[Data lock](../configs/ethiel-135m-pilot-lock.json) · [Data audit](ethiel-135m-data-audit.md) · [Preflight workflow](../.github/workflows/ethiel-135m-cpu-preflight.yml)

The preflight rebuilds only the locked pretraining dataset and its train-only tokenizer, independently checks every serialized split against the lock, and prepares **20** balanced native training shards. `verify-shards` compares every token and target mask to its reference record, checks exact-once coverage and a maximum target gap of 256, and requires validation and test to remain outside the worker data. The shard audit contains record counts, target counts, file hashes, and the assignment-map hash. Neither corpus rows nor checkpoint bytes are uploaded as workflow artifacts.

The optimizer measurement uses **one two-thread CPU runner** to get a clean baseline. It initializes all 134,515,008 parameters from Ethiel's seed, measures held-out prose NLL, runs updates 1–32, exits, resumes with optimizer state for updates 33–64, and measures the same 32 validation records again. The reported training throughput includes checkpoint writing and resume loading. The sampled NLL is a sanity check, not a comparison against SmolLM2 and not a model quality gate.

## Verified result

[Successful CPU run 51837807198](https://github.com/nexuss0781/Ethiel/actions/runs/51837807198) · [Metrics and 20-shard hash manifest](https://github.com/nexuss0781/Ethiel/actions/runs/51837807198/artifacts/17867794486)

| Check | Result |
|---|---:|
| Fresh native dense parameters | 134,515,008 |
| Verified worker shards | 20; 499,995–499,996 targets each |
| Exact-once coverage | 47,060 records; 9,999,914 targets; zero missing, duplicate, or changed records |
| Native CPU updates | 32 fresh + 32 resumed; 12,491 targets |
| Training and checkpoint I/O | 149.62 seconds; 83.48 targets/second |
| Peak process RSS | 2,158,548 KiB (2.06 GiB) |
| Resumable checkpoint | 1,614,180,224 bytes (1.50 GiB) |
| Mean NLL, same 32 validation records | 11.3170 → 10.4322 |

At this observed rate one pass through the prepared train data projects to **33.3 hours** on one two-thread runner, excluding setup, transfer, longer validation, and changes in throughput over the full pass. Do not put that run in one ordinary GitHub-hosted job. Multiple sequential jobs could preserve the same optimizer and data cursor with a durable private checkpoint handoff, but they do not reduce total compute time. A 20-way parallel training claim still needs its own same-profile test. The 10M pass was not launched by this preflight.

## What a verified 20-way split does and does not establish

- It establishes that the dataset can be assigned to 20 jobs without any dropped, duplicated, or changed training records. It does not turn an independent optimizer run on each shard into one coherently trained model.
- The older WikiText workflow was a whole-tensor ownership/assembly experiment, **not** synchronous data parallelism. Its success on the small WikiText model is not a 20-worker measurement on the new dense 135M profile. Dividing the one-runner wall-clock estimate by 20 would be unjustified.
- Before a 20-worker optimizer run, require a pinned 135M worker protocol, shared base checkpoint identity, a verified synchronization or assembly step, a bounded restart test, and isolated checkpoint custody. Before a full 10M run, measure the budget against this CPU baseline and judge the chosen training method on held-out prose. Neither SFT nor the sealed final suite is part of the preflight.
