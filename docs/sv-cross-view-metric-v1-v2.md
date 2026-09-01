# Cross-view SV metric development v1/v2

## Final decision

```text
CROSS_VIEW_BOUNDED_METRIC_NO_ROBUST_CANDIDATE
candidate_eligible_for_new_fresh_holdout = false
promotion_status = BLOCKED_FRESH_HOLDOUT_REQUIRED
secondary_resolver_unlock_allowed = false
```

The local public audio is now usable as a synchronized cross-view training
set, but neither learned metric is eligible for a Fresh Holdout or the main
inference path.

## Correct HI-MIA synchronization rule

HI-MIA's four-digit utterance suffix is globally offset by microphone blocks.
It cannot be compared directly across microphones. The synchronized local
capture slot is:

```text
slot = ((utterance_index - 1) mod 80) + 1
```

The speed field provides an integrity check: F occupies slots 21--40, S slots
41--60, and N the remaining slots. This rule aligns mic04 and mic15 without
renaming or modifying raw audio.

The validated training pool contains:

| source | groups | views |
|---|---:|---:|
| HI-MIA dev synchronized mic04/mic15 | 962 | 1,924 |
| MAGICDATA public_train six conditions | 280 | 1,680 |
| total | 1,242 | 3,604 |

Dataset mass is 50/50. Within each dataset it is balanced by speaker, distance
stratum, original capture and acoustic view. Thus six MAGICDATA augmentations
do not receive three times the mass of a two-microphone HI-MIA capture.

## Unbounded rank-8 metric: rejected

The first residual projection fit its training objective very strongly, but
destroyed unseen-speaker geometry:

| metric | result |
|---|---:|
| coverage | 91.15% |
| cFAR | 17.26% |
| cFRR | 20.16% |
| decided accuracy | 79.05% |

Training loss fell from about 0.24 to 0.027 while the residual spectral norm
grew to 15--17. This is representation overfit, not a threshold problem.

## Bounded rank-8 metric: stable improvement, still rejected

The follow-up was structurally constrained before execution. Each embedding's
low-rank residual direction is normalized and its magnitude fixed at 0.05.
There was no scale, epoch or threshold-policy sweep.

| metric | frozen baseline | bounded metric |
|---|---:|---:|
| coverage | 52.28% | 57.70% |
| cFAR | 0.064% | 0.127% |
| cFRR | 0.632% | 0.893% |
| decided accuracy | 99.19% | 98.94% |

Coverage improved in nearly every condition, but the frozen per-condition
gates still fail:

| condition | coverage | cFAR | cFRR |
|---|---:|---:|---:|
| clean | 82.72% | 0.80% | 0.36% |
| mic04 point2 | 60.33% | 0.76% | 0.00% |
| mic04 point5 | 26.16% | 0.00% | 2.38% |
| mic04 point6 | 24.92% | 0.00% | 4.17% |
| mic15 point2 | 58.73% | 0.00% | 0.00% |
| mic15 point5 | 26.09% | 0.00% | 1.79% |
| mic15 point6 | 21.50% | 0.00% | 0.00% |
| noise 10 dB | 69.88% | 0.00% | 0.00% |
| noise 5 dB | 66.42% | 0.00% | 1.43% |
| real RIR | 81.23% | 0.00% | 0.00% |
| real RIR + noise 5 dB | 61.73% | 0.00% | 1.43% |
| simulated RIR | 80.49% | 0.00% | 0.36% |

The result demonstrates that the synchronized audio carries useful invariance
information, but 42 HI-MIA and 14 MAGICDATA development speakers are not enough
to learn a transferable embedding transform that satisfies the far-distance
gate. Further residual scale or epoch tuning on these folds is stopped.

## Safety boundary

- AliMeeting was not read or fit.
- MAGICDATA public_test was not read or fit.
- DatasetA was not read or fit.
- Existing encoder embeddings were used; no encoder forward or download ran.
- Raw public audio was not modified.
- Main inference and gray-zone fail-closed behavior are unchanged.
- Both score files were independently recomputed from their fold models.

The next direction should keep the encoder and embedding geometry fixed and
use the cross-view pool for training-data quality control or enrollment
selection. A new learned transform is not justified without more independent
development speakers.
