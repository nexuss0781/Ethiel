# Ethiel Grounded 135M: corpus preparation and one-submission training

The production entry point is the [3B native CPU recipe](../configs/ethiel-grounded-135m-native-cpu.json). The Slurm instructions further down are historical. For the GitHub-only path, use `ethiel-grounded-native-cpu-private-pack.yml` with `input_kind: reviewed`. Populate the [reviewed input draft](../examples/grounded-native-3b-reviewed-inputs.draft.json) privately at `grounded-native-cpu-3b/intake/reviewed-inputs.json`, together with six ordered `sources/<bucket>/` UTF-8 train shard lists, one `holdout/` prose file, and five external `audit/` reports. File facts are `path`, `bytes`, and SHA-256, relative to the intake directory. `tokenizer_sample_from` lists train-shard paths from each bucket (in sample order); nominate varied files with enough text for the compiler's 24 MiB sample divided by the production shares. The checked-in draft is deliberately rejected; a real reviewer must approve the inventory for this recipe. Exact-file checks are not a substitute for provenance, benchmark exclusion, near-duplicate removal, or holdout isolation evidence.

Dispatch once with the reviewed inventory revision and SHA-256, and supply a fresh `pass_id` to prepare random weights as part of the same workflow. The workflow prechecks every reviewed file without downloading the full corpus, fits the fresh native tokenizer, compiles the holdout after tokenizer fitting, creates and verifies the derived intake, then packs and verifies all exact round bundles. With the pass ID it also initializes the model and writes a private `capacity.draft.json` already bound to that pass. It never optimizes weights. The original `prebuilt` input kind remains available for an already complete approved intake. Train separately only after capacity approval and an explicit authorized round range (maximum 16 per dispatch). Use the same code commit that initialized the pass. After a worker failure, re-run failed jobs while the encrypted artifacts exist, or dispatch the same uncommitted round. After successful publication, resume from the next round.

**Download, verify, then free.** Packing retrieves one immutable raw shard at a time, removes it after encoding, then uploads and reads back each bounded bundle batch before releasing its local copies. Owners fetch only the current bundle, fresh tokenizer and exact parent. An optimizer never receives the validator, a future round, or a custody credential. Every job deletes its scratch copies and temporary caches. The repository keeps the canonical approved sources and bundles; it does not delete them to free runner disk.

Intermediate full checkpoints are encrypted short-lived Actions artifacts, not new Hub weight commits. The next round reads only the committed artifact ID and hashes; a separate runner verifies the uploaded candidate before advancing the private pointer. After successful commit, cleanup releases the old parent and owner artifacts; round 1 uses the private initialization and round 1,172 archives the final checkpoint privately before releasing both transient checkpoints. A failed round keeps the previous parent live. Worker artifacts expire after one day (retry failed jobs within that window or redo the uncommitted wave); the live checkpoint has up to 90 days depending on repository retention. Resume before it expires or is manually deleted: the system intentionally will not replay a committed round or silently recover from an older checkpoint. Successful cleanup retains only the current intermediate remotely; an unsuccessful cleanup can be retried and orphaned encrypted artifacts have bounded TTL.

Capacity receipt: have the repository owner complete the private `capacity.draft.json` and store it as `grounded-native-cpu-3b/passes/<pass-id>/capacity.json` in private custody. It must have schema `ethiel.grounded-native-capacity.v1`, `status: approved`, `repository: nexuss0781/Ethiel`, `runner: ubuntu-24.04`, an exact copy of the initialized state's `binding`, `github_usage_confirmed: true`, the owner's `approval_reference`, and approved integer `runner_hours`, `round_queue_slots`, `private_storage_bytes`, and `actions_artifact_storage_bytes` meeting the runtime minimums. Pin the receipt revision and SHA-256 on dispatch. These minimums are planning reserves, not confirmation from a provider. On-demand cleanup reduces retained storage, not traffic: expect roughly 12.6 TB of parent checkpoint reads by owners alone, now predominantly on GitHub Actions. Production use still needs owner confirmation of Actions capacity, artifacts/retention policy, and private corpus storage/transfer budget. No production optimization is launched by preparation CI.


**Infrastructure staged; production data and site approval are still required.** This is a separate from-scratch campaign against the original SmolLM-135M Base. It does not access the old checkpoint, old training data, the comparator's weights, or the sealed conversation suite. The [corpus design and targets](ethiel-135m-fresh-pretraining-proposal.md) govern the intake. No real training or corpus lock has been created by the readiness checks.

## Exact plan

| Stage | Job matrix | Behavior |
|---|---|---|
| Audited intake | Six source buckets | A site operator/materializer supplies reviewed immutable document shards, per-source rights and coverage evidence, a freshly fitted training-only native tokenizer, and independent native prose validation. |
| Pack | Six independent CPU jobs | C++ encodes each approved input with the frozen native tokenizer, inserts document EOS boundaries, and writes little-endian uint16 records. A completed input shard has a digest-bound receipt and can be reused. |
| Lock | One CPU job, `afterok` all six packs | Checks source completeness, tokenizer identity, all packed bytes and unique/consumed capacity. A single corpus-lock SHA-256 binds training. |
| Training | 100 sequential Slurm rounds, eight synchronized GPU ranks per round | Each round consumes exactly **10B targets / 5M rows / 12,500 optimizer updates**. The held first job starts only after all dependencies have been submitted. Each update consumes 400 disjoint rows × 2,000 supervised targets. All ranks update the same 134,515,008-parameter model; there are no tensor-owner weights to assemble. |
| Readback | One CPU job, `afterok` round 100 | Verifies all 100 receipts, the final weight digest, C++ native weight readback, and the full approved held-out prose split. Writes `complete.json`, not a benchmark or promotion claim. |

A record holds 2,001 tokens for 2,000 next-token targets; row boundaries replay the last token as **input context only**, not as another target. The final incomplete tail per input shard is counted and discarded rather than padded. Packed contexts may cross an EOS boundary within a row; this is continuous causal packing, not a block-diagonal attention mask. The 100-row mixing cycle preserves the six quotas exactly in every round. A bucket consumes its packed rows once before any wraparound and may not exceed its exposure cap. Cross-bucket uniqueness is an audited upstream fact: file hashing and duplicate-shard detection do not substitute for document-level deduplication. The lock checks both proposal floors and exposure caps (so the single-exposure Workbench bucket at the proposed share actually requires **10B** unique targets). A shortfall needs a reviewed, re-locked recipe change, not an automatic repeat or source substitution.

## Intake contract and commands

Use a shared filesystem accessible to Slurm compute and login nodes. Under `$DATA_ROOT`, stage `intake.json`, the six buckets of **approved UTF-8 plain text** (one nonempty document per line, ≤1 MiB per record), the locked `tokenizer.ethtok`, and a separate `validation.ethdata` built with the same tokenizer. Natural paragraph boundaries may be flattened or represented with a reviewed normalization policy before this contract; do not accidentally create one training record per scraped line. The preparer does not download arbitrary URLs, mint permission, invent source revisions, or implement human review. Supply out-of-band evidence from the independent intake process; the corpus root must remain immutable/read-only to training workers after locking.

`intake.json` fields:

- `schema: "ethiel.grounded-intake.v1"`, `status: "approved"`, `recipe_sha256`: exact digest of the committed `configs/ethiel-grounded-135m.json` bytes.
- `tokenizer`: artifact fact for the **fresh** native tokenizer (`path`, positive `bytes`, lowercase `sha256`). `validation`: same fact plus positive `records` and `targets` from native `dataset-info`. Use an independent prose split; do not use the sealed suite.
- `audits`: six artifact facts under `rights`, `deduplication`, `benchmark_exclusion`, `human_review`, `tokenizer_training_split`, `holdout_isolation`. These facts bind real externally reviewed reports; the code must not create approval reports on behalf of an operator.
- `sources`: ordered, nonempty arrays of file facts keyed by `practical`, `reference`, `quantitative`, `narrative`, `manuals`, and `workbench`. Source order is the predeclared training order; shuffle accepted document membership reproducibly before packing, optionally at the document-cluster rather than passage level. The materializer's immutable lineage/selection receipts belong in the audited reports.

Build `build/ethiel`; install a site venv on shared storage (`torch==2.6.0` with site CUDA support, `numpy==1.26.4`, `safetensors==0.5.3`). Site JSON fields: `python`, `native_binary` (absolute executable paths), `account`, `cpu_partition`, `gpu_partition`, `gpu_type` (Slurm GRES label), `cpu_minutes`, `gpu_minutes`, `cpu_per_gpu`, and `aggregate_targets_per_second` (site-approved sustained capacity, not an estimate inferred from the old CPU run). Submit requires a clean committed checkout. The scheduler check includes 25% wall-time headroom per round. Ensure the account accepts the full held dependency chain and the allocation has eight BF16-capable GPUs on one node.

```sh
# Local and CI verification: no production data or cluster required
make -j2 build/ethiel
python3 -B tests/grounded_campaign.py
python3 -B scripts/fresh/campaign.py plan --out grounded-plan.json
# Optional in a PyTorch CPU environment: tiny synthetic software fixture, not an Ethiel pilot
python3 -B tests/grounded_campaign.py --ddp

# Prepare only, on the Slurm login node: inspect, then submit the six CPU jobs
python3 -B scripts/fresh/submit.py prepare --root "$DATA_ROOT" --site "$SITE_JSON"
python3 -B scripts/fresh/submit.py prepare --root "$DATA_ROOT" --site "$SITE_JSON" --submit

# After the lock job succeeds, read the digest and review supply and compute receipts
sha256sum "$DATA_ROOT/corpus.lock.json" configs/ethiel-grounded-135m.json "$SITE_JSON"
```

A separate external approval JSON must have schema `ethiel.grounded-launch-approval.v1`, `approve_full_training: true`, the exact `recipe_sha256`, `lock_sha256`, `code_revision` (full Git SHA), and `site_sha256`. The workflow never creates this approval. Use a new shared run directory outside code and corpus.

```sh
# Dry run performs full lock/shard verification, without launching any optimizer
python3 -B scripts/fresh/submit.py train --root "$DATA_ROOT" --site "$SITE_JSON" \
  --run "$RUN_DIR" --approval "$APPROVAL_JSON" --lock-sha256 "$LOCK_SHA256"
# One explicit submission for all training rounds and the final readback
python3 -B scripts/fresh/submit.py train --root "$DATA_ROOT" --site "$SITE_JSON" \
  --run "$RUN_DIR" --approval "$APPROVAL_JSON" --lock-sha256 "$LOCK_SHA256" --submit
```

Submission stages an immutable copy of committed trainer code; the scheduler begins only after every dependent job has an ID. A failed submit cancels the partially queued chain. The synced optimizer, exact global step and data cursor are atomically saved every 250 steps and at round boundaries; `torchrun` allows three in-allocation worker restarts. Slurm is asked to permit requeue on sites that support it. A permanently failed or timed-out allocation blocks later jobs (`afterok`); recovery requires the operator to diagnose the failed allocation and requeue that job using the same storage and inputs. No failed round is skipped and no silently shortened run is considered complete.

The GitHub workflow only generates the planning artifact and runs software fixtures. It has no GPU runner mapping, private corpus access, release credentials or training trigger. Production paths, approved source material and throughput evidence cannot be substituted with placeholder examples. Base benchmark comparison is an independent post-training operation on the final native export; the existing SFT promotion gate is not part of this submission.
