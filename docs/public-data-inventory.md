# Public data inventory v1

This inventory is intentionally isolated from the competition data and the
existing model assets. The builder reads only `data/raw_public/` and writes
only `data/manifests/`; it does not inspect, copy, relabel, or modify
`dataset/datasetA/`.

Rebuild with the existing local environment (no download required):

```bash
PYTHONDONTWRITEBYTECODE=1 .venv-mac/bin/python scripts/build_public_data_inventory.py
```

The machine-readable source of truth is
`data/manifests/public_data_inventory.json`. Its artifact SHA-256 values seal
the generated indexes; individual audio content is not hashed to keep the
inventory lightweight.

## Actual on-disk layout

- HI-MIA audio is present in `dev/SPEECHDATA/wav/` and `test/wav/`.
  `filename_mapping/` is present. There is no `test_v2/` directory and no
  separate `downloads/` directory in the current extraction.
- MAGICDATA audio is present only in `dev/<speaker_id>/`; `dev/TRANS.txt` and
  `metadata/{SPKINFO.txt,dev.scp,train.scp,test.scp}` are present. The train and
  test SCP files are metadata-only on this machine. There is no separate
  `downloads/` directory in the current extraction.
- RIRS_NOISES is present below `RIRS_NOISES/` with
  `pointsource_noises/`, `real_rirs_isotropic_noises/`, and
  `simulated_rirs/{smallroom,mediumroom,largeroom}/`. There is no separate
  `downloads/` directory in the current extraction.

These differences are handled in the generated indexes. No source directory
was moved or renamed.

## HI-MIA

- 329,760 valid mono WAV files: 164,640 dev and 165,120 test.
- 42 dev speakers (`SV0255`-`SV0296`) and 44 test speakers
  (`SV0297`-`SV0340`), with zero speaker overlap.
- All filenames parse as
  `<speaker>_<point>_<mic>_<speed><utterance>.wav`.
- The dev and test SCP files both have exact 100% audio coverage.
- Point 2/5/6 audio is 16 kHz (322,880 files). Point 7 HI-FI audio is
  44.1 kHz (6,880 files), so a 16 kHz speaker model must resample it in a
  processed pipeline rather than editing the raw WAVs.
- `trials_mic` has 14,061 rows (7,022 target / 7,039 nontarget), and
  `trials_1m` has 14,065 rows (7,025 target / 7,040 nontarget). Every exact or
  16-microphone wildcard reference resolves. This is sufficient for official
  same-speaker/different-speaker validation.
- `train_filename_mapping.txt` contains 993,083 metadata rows, but matching
  train audio is not present. It is not emitted as usable audio.

Recommended boundary: use dev for speaker training/calibration and keep test
plus its official trials as independent public validation.

## MAGICDATA Mandarin

- 11,793 valid 16 kHz mono WAV files from 20 speakers.
- `TRANS.txt` has exactly 11,793 unique rows. Audio, utterance ID, speaker
  directory, transcript, and SPKINFO agree with zero missing/mismatched rows.
- The local dev SCP resolves all 11,793 files. The train SCP has 573,480 rows
  and test SCP has 24,279 rows, but neither has local audio in the current
  extraction; the inventory marks both as metadata-only.
- Text length after NFKC normalization and removal of whitespace/punctuation:
  min 1, median 9, p90 16, p95 20, max 71, mean 9.904.
- Length bins: 1-4: 850; 5-8: 4,889; 9-12: 3,616; 13-16: 1,311;
  17-20: 577; 21-30: 429; >30: 121.
- 11,231 rows satisfy the broad short-Chinese rule (2-20 semantic characters,
  CJK ratio at least 0.9). A documented fixed command/domain-term heuristic
  narrows this to 2,735 command-like candidates. These are candidates, not
  semantic ground truth.
- A deterministic speaker-disjoint experimental split is embedded in the
  manifest: 14/3/3 speakers and 8,254/1,762/1,777 audio rows for
  public_train/public_validation/public_test.

## RIRS_NOISES

- 61,260 valid WAV files, all 16 kHz and 16-bit.
- 60,000 simulated RIRs: 20,000 each for small, medium, and large rooms
  (200 rooms x 100 RIRs per room for each size).
- 325 real RIRs: AIR 107, RWCP 182, and REVERB2014 36.
- 935 noise files: 843 point-source MUSAN/Freesound noises and 92 isotropic
  noises. The official annotation identifies 37 point-source background
  noises; the remaining 806 are foreground noises.
- 60,881 files are mono. Real assets also include 2/8/16/30-channel files.
- Under the conservative direct-use rule (mono 16 kHz 16-bit; noise at least
  one second), 60,000 simulated RIRs, 38 real RIRs, and 796 point-source noises
  are directly usable. The other 287 real RIRs and all 92 isotropic noises need
  an explicit channel-selection policy; 47 point-source noises are too short.

All RIR/noise rows default to `train_augmentation_only`. The manifest retains
room/source logical groups so a later experiment can create group-disjoint
held-out augmentation assets without leaking a room across splits.

## Generated artifacts

- `data/manifests/himia_manifest.csv`: file-level HI-MIA audio inventory.
- `data/manifests/himia_pairs.csv`: compact official trial references and
  target/nontarget labels; wildcard trials are not needlessly expanded.
- `data/manifests/magicdata_manifest.csv`: aligned audio/text/speaker metadata,
  text filters, and speaker-disjoint experimental split.
- `data/manifests/rirs_manifest.csv`: RIR/noise classification, grouping,
  audio format, and direct-use eligibility.
- `data/manifests/public_data_inventory.json`: counts, integrity checks,
  policies, and manifest hashes.

## Safe next experiment

Do not join these manifests to Dataset-A. The first small validation should be
two independent pilots:

1. Speaker verification: train/calibrate only on HI-MIA dev, evaluate only on
   the official HI-MIA test trials, and report EER/ROC plus owner/non-owner
   accept/reject operating points before integrating a speaker gate.
2. Public ASR robustness: use only MAGICDATA public_train and a bounded subset
   of train-only RIR/noise assets; select on public_validation and report once
   on public_test. Only after this public-data experiment improves its locked
   metrics should the unchanged competition pipeline be evaluated for CER, RR,
   and Overall.
