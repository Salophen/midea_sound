# Balanced public SV training data v1

## Outcome

The public development audio is now exposed through a reproducible weighted
training manifest. It is safe for development-side fitting, but the first
quality-aware calibration candidate did not pass the robust OOF gate and must
not enter the main inference path.

```text
training manifest validation = PASS
candidate status = BALANCED_QUALITY_NO_ROBUST_CANDIDATE
promotion status = BLOCKED_FRESH_HOLDOUT_REQUIRED
secondary resolver unlock = false
```

## Training-pool contract

`data/manifests/sv_metric_training_v1.csv` contains 16,128 pair rows derived
from 1,288 original speech groups and 56 development speakers. Its sample
weights enforce the following hierarchy:

1. HI-MIA dev and MAGICDATA public_train each receive 50% total mass.
2. Speakers receive equal mass within their own dataset.
3. Original source utterances receive equal mass within a speaker.
4. Target and nontarget each receive 50% of a source's mass.
5. RIR/noise views and multiple hard negatives divide existing mass; they do
   not multiply it.

This prevents MAGICDATA's six acoustic views and five hard negatives from
overwhelming the clean or far-field speaker data merely because they create
more CSV rows. The manifest also carries the frozen speaker folds and marks
the rows eligible for strict OOF evaluation.

The independent validator checks the source hash, row identity and order,
every weight component, dataset/speaker/source/class balance, fold binding,
and the exclusion of AliMeeting, MAGICDATA public_test and DatasetA.

## One preregistered lightweight fit

The encoder and all embeddings remained frozen. A 10-feature logistic model
used claimant-to-enrollment score statistics, enrollment consistency,
duration and the existing SNR proxy. The model has 11 fitted parameters and
requires no additional encoder forward.

Five-fold evaluation retained a trial only when both the claimed owner and
test speaker were held out. Thresholds and the model for each fold were fit
only from the other speakers.

| result | baseline fusion + snr2 | balanced quality model |
|---|---:|---:|
| overall coverage | 52.28% | 56.15% |
| overall cFAR | 0.064% | 0.892% |
| overall cFRR | 0.632% | 0.670% |

Far-field coverage increased, but remained below the frozen 65% condition
minimum:

| condition | baseline coverage | quality-model coverage |
|---|---:|---:|
| mic04 point5 | 19.54% | 32.12% |
| mic04 point6 | 17.05% | 32.13% |
| mic15 point5 | 16.05% | 30.10% |
| mic15 point6 | 13.36% | 30.29% |

The gain is not robust. Clean MAGICDATA cFAR rose to 4.0% and real-RIR cFAR
to 2.4%. This is evidence that the observable quality variables partly learn
the far-field score shift but cannot distinguish that shift from an impostor
score increase across domains. Re-fitting thresholds or trying more feature
subsets on these same OOF results would be development overfitting, so this
candidate is closed as a negative result.

## Data boundaries

- Allowed fitting data: HI-MIA `dev`, MAGICDATA `public_train`.
- Excluded: AliMeeting, MAGICDATA `public_test`, DatasetA.
- No raw audio was renamed, moved or modified.
- No new audio, model or dependency was downloaded.
- No Fresh Holdout was read.
- Gray-zone fail-closed behavior and the main inference path are unchanged.

The next useful experiment should add genuinely independent far-field owner
and impostor variability on the development side, or improve the frozen
embedding representation with an explicitly distance-invariant objective.
It should not reuse AliMeeting holdout labels or tune another scalar threshold.
