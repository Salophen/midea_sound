# Public-data pilot results

Date: 2026-08-31

These experiments are isolated from `dataset/datasetA/`. They use frozen local
models, perform no downloads, do not update the existing ASR or speaker model
weights, and do not change the production inference path.

## HI-MIA speaker verification

### Protocol

- Frozen local WeSpeaker Chinese ResNet34, 256-dimensional normalized
  embeddings, CPU, VAD disabled.
- Development threshold calibration uses HI-MIA dev only.
- Independent evaluation uses a deterministic balanced slice of the official
  HI-MIA test trials: for each of `trials_mic` and `trials_1m`, 500 target and
  500 nontarget rows.
- The official `{}` microphone wildcard is fixed to mic 01 for this lightweight
  pilot. This is not a claim about the full 16-channel protocol.
- No HI-MIA test score or label is used to tune a threshold.

### V1: one global threshold

The test ranking remains strong (combined AUC 0.9757, combined EER 8.3%; each
individual protocol has EER 5.8%), but a single dev threshold shifts badly on
`trials_1m`:

| Result | FAR | FRR | Accuracy |
|---|---:|---:|---:|
| Combined locked threshold | 14.5% | 3.5% | 91.0% |
| `trials_mic` | 6.4% | 5.4% | 94.1% |
| `trials_1m` | 22.6% | 1.6% | 87.9% |

Cause: `trials_mic` compares HI-FI enrollment to far-field test audio, whereas
`trials_1m` uses far-field enrollment and test audio. The score distributions
have different centers; a global threshold is not calibrated across the two
capture conditions.

### V2: protocol-matched dev calibration

V2 constructs two dev-only calibration sets that mirror the two capture
conditions, then locks one threshold pair for each condition.

| Result | FAR | FRR | Accuracy |
|---|---:|---:|---:|
| Combined condition-aware threshold | **5.0%** | 6.8% | **94.1%** |
| `trials_mic` | 6.8% | 5.2% | 94.0% |
| `trials_1m` | 3.2% | 8.4% | 94.2% |

Compared with V1, combined FAR falls by 9.5 percentage points and accuracy
rises by 3.1 points. FRR rises by 3.3 points, which is preferable to silently
accepting non-owners but still requires routing rather than unconditional
promotion.

The V2 dual gate uses low-reject/high-accept thresholds calibrated to at most
1% confident error per class on dev. On the independent test slice:

- decided coverage: 76.4%;
- difficult-route rate: 23.6%;
- decided accuracy: 98.63%;
- confident false accept rate: 0.7%;
- confident false reject rate: 1.4%.

Decision: V2 is a promising standalone speaker gate and demonstrates why a
single global threshold should not be used. It is not wired into the main
system yet. Before integration, run the full 16-microphone protocol and replace
the protocol name with observable runtime features such as enrollment channel,
sample rate, duration, and quality.

Artifacts:

- `configs/himia_sv_pilot_v1.json`
- `configs/himia_sv_pilot_v2.json`
- `output/public_himia_sv_v1/summary.json`
- `output/public_himia_sv_v2/summary.json`
- `output/public_himia_sv_v2/{dev_scores.csv,test_scores.csv,embeddings.npz}`

## MAGICDATA + RIRS ASR robustness

### Protocol

- 30 deterministic command-like samples: 10 from each of the three speakers in
  the MAGICDATA derived public-test split.
- Frozen local `dataset/asr_seaco_paraformer`; no fine-tuning.
- Four paired conditions per sample: clean, simulated RIR, background noise,
  and simulated RIR plus background noise.
- Three RIRs (one each from small/medium/large rooms) and three annotated
  background noises are reserved as evaluation-only assets. Future augmentation
  training must exclude them.
- Generated WAVs are written only below `data/synthetic/`; raw public audio is
  unchanged.

### Results

| Condition | CER | Delta vs clean | Exact match |
|---|---:|---:|---:|
| Clean | 6.06% | - | 66.67% |
| RIR only | 4.55% | -1.52 pp | 73.33% |
| Noise 10 dB | 7.58% | +1.52 pp | 63.33% |
| RIR + noise 10 dB | 7.95% | +1.89 pp | 63.33% |
| Noise 5 dB | 7.58% | +1.52 pp | 63.33% |
| RIR + noise 5 dB | 8.71% | +2.65 pp | 63.33% |

No condition produced empty output. On this bounded public-test slice, the
existing ASR model is already fairly robust at 5-10 dB, and RIR-only audio does
not expose a weakness. These results do not justify broad domain adaptation or
large-scale augmented training. The next ASR data experiment should target
harder conditions only: lower SNR, non-stationary foreground noise, real
multi-channel RIRs with an explicit channel policy, and examples identified by
paired clean/augmented CER regression.

Artifacts:

- `configs/magicdata_rirs_asr_pilot_v1.json`
- `configs/magicdata_rirs_asr_pilot_v2.json`
- `data/manifests/magicdata_rirs_pilot_v1.jsonl`
- `data/manifests/magicdata_rirs_pilot_v2_5db.jsonl`
- `data/synthetic/magicdata_rirs_pilot_v1/`
- `data/synthetic/magicdata_rirs_pilot_v2_5db/`
- `output/public_magicdata_rirs_v1/summary.json`
- `output/public_magicdata_rirs_v2_5db/summary.json`

## Reproduction

```bash
MODELSCOPE_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
  .venv-mac/bin/python scripts/run_himia_sv_pilot.py \
  --config configs/himia_sv_pilot_v2.json \
  --output-dir output/public_himia_sv_v2 --reuse-cache

MODELSCOPE_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
  .venv-mac/bin/python scripts/run_magicdata_rirs_asr_pilot.py \
  --config configs/magicdata_rirs_asr_pilot_v2.json
```

Run the focused tests with:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv-mac/bin/python -m pytest -q \
  tests/test_public_data_inventory.py \
  tests/test_himia_sv.py \
  tests/test_magicdata_rirs_pilot.py
```
