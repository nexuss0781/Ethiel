# Ethiel 135M: measured CPU budget for a possible 100M milestone

This is a capacity estimate, not a launch decision. Reaching 100M **cumulative** targets from 9,999,914 requires **90,000,086 additional targets**. No additional training was started for this estimate.

## Measurements from the 10M campaign

Sources: [Round 1](https://github.com/nexuss0781/Ethiel/actions/runs/51839669453), [Rounds 2–6](https://github.com/nexuss0781/Ethiel/actions/runs/51844825596), and the [targeted retry](https://github.com/nexuss0781/Ethiel/actions/runs/51935596467). Job times are from the Actions start and completion timestamps, not estimates from single-runner training throughput. They include checkout, build, transfers and artifact upload for that job.

| Round | Records per owner | Successful owner jobs | Sum of owner-job times | Median owner job | Slowest owner job | Assembly job |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 64 | 20 | 89.3 min | 4.6 min | 5.3 min | 3.1 min |
| 2 | 512 | 20 | 282.7 min | 14.8 min | 19.9 min | 1.1 min |
| 3 | 512 | 20 | 337.3 min | 17.1 min | 22.0 min | 1.2 min |
| 4 | 512 | 20 | 326.6 min | 17.1 min | 25.1 min | 1.0 min |
| 5 | 512 | 20 | 326.8 min | 16.5 min | 20.5 min | 1.3 min |
| 6 | 241 | 20 | 169.7 min | 8.8 min | 10.8 min | 1.4 min |

The 120 successful owner jobs used **25.5 runner-hours** in total. With all 20 owners available, the 512-record rounds took **19.9–25.1 minutes** for the owner matrix in active time, plus about **1.0–1.3 minutes** for checkpoint assembly. Round 4's first attempt had one private-read failure, 45 seconds into the job. The [single-owner rerun](https://github.com/nexuss0781/Ethiel/actions/runs/51844825596/job/160574346273) completed in **17m 39s**, including **16m 36s** of training; the other 19 results were reused. Recovery waited roughly **13 hours** before the rerun began, which is not part of the active CPU estimate. One failure in 100 continuation owner jobs is an observation, not an estimate of the probability of future failures.

Actions reported **2,691,874,980 bytes** (2.69 GB decimal) for the 100 continuation owner artifacts, or **about 0.538 GB per wave**. Individual uploaded artifacts ranged from **22.1 MB to 113.3 MB**. The assembled model is weights-only (134,515,008 FP32 parameters, about **0.538 GB** before header overhead); this is not the separate **1.614 GB** optimizer-bearing [preflight checkpoint](ethiel-135m-cpu-preflight.md).

## Budget if scaling is approved separately

- **Work:** about **42 waves / 840 owner jobs** at 512 records per owner. This assumes the new data has the pilot's roughly 212 supervised targets per record, the same 256-token packing, and the same 20-way assignment. Recalculate from the new data lock before scheduling.
- **CPU capacity:** about **230 runner-hours** including assembly at the measured mean, with **200–240 runner-hours** as a planning range using the fastest and slowest measured full-wave aggregate job totals. At two configured training threads per owner, budget approximately **400–480 nominal thread-hours of runner capacity** if reserved throughout. These are not measured CPU utilization or billable minutes. With 20 slots continuously available, allow **15–19 hours of active elapsed time**; queueing, data build, expanded validation, throttling, and recovery are extra. Less concurrency increases elapsed time.
- **Storage and transfer:** plan about **23 GB of owner artifact uploads** and **23 GB of private full checkpoints** if retaining every wave. This is logical storage before provider deduplication or expiration. Each owner fetches a full parent, so budget about **450 GB of private parent reads** across the matrix, before assembly and readback. One assembler needs roughly **2.7 GB** just for the parent cache and local copy, one wave of encrypted and decrypted parts, and the new checkpoint; the measured workflow does not expose peak disk usage. Provision **at least 5 GB free scratch for workspace payloads, in addition to the runner image, tooling and dependency caches**, and verify the peak during a bounded first wave. Control retention before launch.
- **Recovery:** allow **20–26 minutes of owner-runner time** per full-window owner retry, plus transfers and queueing; budget **5% spare runner capacity** until a larger sample exists. Pin and verify the parent, keep the completed 19 receipts, and retry only the missing owner. Exercise automatic recovery and verify quota, artifact retention and readback before committing a full 100M schedule.

The concrete go/no-go inputs remain the 10M base scorecard, held-out prose trend, the newly locked corpus and the available CPU/storage quota. This estimate does not authorize promotion, SFT, or access to sealed data.
