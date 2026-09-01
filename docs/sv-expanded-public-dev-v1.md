# Expanded public SV development v1

## Decision

```text
EXPANDED_DEVELOPMENT_NO_ROBUST_CANDIDATE
candidate_eligible_for_new_fresh_holdout = false
promotion_status = BLOCKED_FRESH_HOLDOUT_REQUIRED
secondary_resolver_unlock_allowed = false
```

The expanded speaker-disjoint development experiment does not justify spending
another Fresh Holdout. No threshold or candidate from this run may enter the
main inference path.

## Development boundary

The pool contains only already-local development data:

- 42 HI-MIA dev speakers;
- 14 MAGICDATA `public_train` speakers;
- no AliMeeting rows, scores, labels or embeddings;
- no MAGICDATA `public_validation` or `public_test` evaluation rows;
- no DatasetA;
- no new model, download, encoder forward, or main-inference change.

MAGICDATA enrollment centroids are explicitly restricted to its 14
`public_train` speakers. An initial boundary check detected that the source
enrollment manifest also listed other splits; that intermediate output was
discarded and the pool was regenerated with the strict filter.

## Pool construction

| item | count |
|---|---:|
| speakers | 56 |
| source groups | 1,288 |
| acoustic views | 2,688 |
| target + hard-negative trial rows | 16,128 |

HI-MIA focuses on mic 04 and mic 15 at points 2, 5 and 6. MAGICDATA retains
all six frozen conditions. Each source uses one target owner and the five
highest-scoring wrong owners selected from the same development dataset.

Five-fold OOF is strict: a scored row is retained only when both the claimed
owner and test speaker belong to the held-out fold. Cross-fold nontarget pairs
are discarded.

## Candidate family

Three lightweight scores were crossed with global, two-bin SNR and
short-duration-by-SNR threshold policies:

1. five-enrollment normalized centroid cosine;
2. median of the five individual enrollment similarities;
3. equal centroid/individual-median fusion.

The selected fallback was `centroid_median_fusion + snr2`. It is not an eligible
candidate because it fails the condition gates.

## OOF result

Overall:

| coverage | cFAR | cFRR |
|---:|---:|---:|
| 52.28% | 0.064% | 0.632% |

By development dataset:

| dataset | coverage | cFAR | cFRR |
|---|---:|---:|---:|
| HI-MIA dev | 29.49% | 0.122% | 0.992% |
| MAGICDATA public_train | 69.42% | 0.000% | 0.417% |

Critical condition results:

| condition | coverage | cFAR | cFRR |
|---|---:|---:|---:|
| clean | 80.49% | 0.00% | 0.00% |
| real_rir_noise_5db | 56.54% | 0.00% | 1.43% |
| HI-MIA mic04 point2 | 56.33% | 0.76% | 0.00% |
| HI-MIA mic04 point5 | 19.54% | 0.00% | 2.38% |
| HI-MIA mic04 point6 | 17.05% | 0.00% | 2.98% |
| HI-MIA mic15 point2 | 53.97% | 0.00% | 0.00% |
| HI-MIA mic15 point5 | 16.05% | 0.00% | 0.60% |
| HI-MIA mic15 point6 | 13.36% | 0.00% | 0.00% |

For point 5/6, the median target fusion score is approximately 0.37--0.38,
while the median high-accept threshold is approximately 0.46. The median hard
negative score is approximately 0.22, while the low-reject threshold is near
0.14. Both classes therefore accumulate in the gray zone. This is a genuine
cross-distance score-scale/separation problem, not a single threshold tail.

The four-bin duration/SNR policy did not repair it and usually reduced total
coverage. Additional threshold enumeration on these same speakers is stopped.

## Interpretation

The expanded pool changes the diagnosis in an important way:

- hard-negative cFAR can be kept low;
- target cFRR is near the limit;
- but far-distance decided coverage collapses;
- observable SNR does not align HI-MIA distance shifts with MAGICDATA
  noise/reverb shifts.

Therefore the next useful work is not another scalar threshold. It requires a
development-side representation or score normalization change that can be
trained without holdout labels, such as owner-conditioned normalization from
enrollment statistics or lightweight far-field contrastive adaptation. Any such
candidate must first pass this 56-speaker OOF before receiving a new Fresh
Holdout.

Large speaker networks, AliMeeting-specific fitting, and main-chain changes
remain out of scope.
