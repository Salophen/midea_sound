# SV source-group / enrollment-consistency development v1

## Decision

`DEVELOPMENT_NO_ROBUST_OOF_CANDIDATE`

The best fallback passes the already separate `public_validation` audit, but it
fails the stricter speaker-disjoint OOF selection. OOF failure has veto
priority, so the candidate is not eligible for a new Fresh Holdout and cannot
unlock the secondary resolver.

Current safety state remains:

```text
promotion_status = BLOCKED_FRESH_HOLDOUT_REQUIRED
secondary_resolver_unlock_allowed = false
grey_zone.final_decision = route
```

## Boundary

- Selection uses only MAGICDATA `public_train`.
- The candidate is written and hash-bound before `public_validation` is read.
- Consumed `public_test` is never read by this experiment.
- AliMeeting manifests, labels and scores are not used for fitting or selection.
- DatasetA, the speaker encoder, main inference, and Overall=0.81 are unchanged.
- The six conditions derived from one original utterance retain one source-group
  identity and are never split across folds.

The strict OOF rule holds out both `owner_speaker_id` and `test_speaker_id`.
Nontarget rows crossing the train/held-speaker boundary are excluded rather than
allowing the same speaker identity on both sides.

## Candidates

Four fixed, lightweight scores are crossed with global and two-bin observable
SNR threshold policies:

1. frozen five-enrollment centroid;
2. diverse-five centroid;
3. median of five individual enrollment similarities;
4. equal fusion of frozen centroid and diverse-five individual median.

No encoder forward pass, neural resolver, calibration network, or new download is
required. Existing frozen embedding shards are reused.

## Speaker-disjoint OOF result

The selected fallback is:

```text
score = 0.5 * frozen5_centroid + 0.5 * diverse5_individual_median
threshold_policy = two bins split by observable SNR proxy
```

Combined OOF metrics:

| coverage | cFAR | cFRR |
|---:|---:|---:|
| 83.10% | 0.21% | 0.77% |

Six-condition result:

| condition | coverage | cFAR | cFRR | gate |
|---|---:|---:|---:|---|
| clean | 96.67% | 1.25% | 0.36% | FAIL |
| noise_10db | 81.11% | 0.00% | 0.71% | PASS |
| noise_5db | 74.44% | 0.00% | 0.71% | PASS |
| real_rir | 94.17% | 0.00% | 0.71% | PASS |
| real_rir_noise_5db | 64.44% | 0.00% | 1.79% | FAIL |
| simulated_rir | 87.78% | 0.00% | 0.36% | PASS |

Source-group-aware risk is higher than the row micro-average suggests:

- any-condition confident FA: 1.25% of nontarget source groups;
- any-condition confident FR: 2.86% of target source groups;
- all six conditions decided: 56.39% of source groups.

This reproduces the AliMeeting diagnosis without using AliMeeting: the low-SNR
bin helps average calibration, but speaker-specific clean impostor tails and
real-RIR+5 dB target degradation remain.

## Prelocked public-validation audit

After the fallback and thresholds were written, the audit produced:

| coverage | cFAR | cFRR | all six conditions |
|---:|---:|---:|---|
| 80.14% | 0.00% | 0.00% | PASS |

The worst-condition coverage is 68.33% on `real_rir_noise_5db`. This apparently
good audit is not accepted as a candidate success because OOF already failed.
The OOF/audit disagreement is direct evidence that three validation speakers are
too small or favorable to support promotion decisions.

## Protocol guard added

The new pre-freeze subgroup audit requires every promoted meeting/channel to
contain both target and nontarget source groups. A score-free replay against the
frozen AliMeeting manifests returns `pre_freeze_feasibility_pass=false` because
`R8009_M8018` has 40 target source groups and zero nontarget source groups.

Future locked evaluations must also record authorization and the one-shot claim
in a separate immutable artifact. A frozen pre-evaluation protocol should not be
left as the only state record after performance evaluation.

## Next development direction

Do not add more threshold variants to the current 20-speaker MAGICDATA split.
The next useful development data must add speaker and session diversity. On that
new development set, test only:

1. hard-negative speaker-pair sampling across sessions/devices;
2. short and low-SNR target augmentation with route-preserving objectives;
3. enrollment/test score consistency evaluated at source-group level.

A subsequent Fresh Holdout must be speaker-, utterance-, noise- and RIR-independent,
contain both classes in every promoted subgroup, use source groups for uncertainty,
and remain unused until one candidate is frozen.
