# XH-202615 目标说话人语音命令识别系统

> **谛听智控** —— 复杂场景下「是不是主人在说、说了什么、该不该回答」的整体决策系统。

这是 XH-202615（复杂场景语音命令识别）竞赛的代码仓库。系统不是单一的 ASR 模型，而是一条完整的 **目标说话人验证 → 多路识别 → 拒识决策** 链路：先判断音频中是否是目标人物（「主人」）在说话，再用多路 ASR 候选识别命令文本，最后依据置信度决定「接受该文本」还是「拒识（输出空串）」。

## 1. 任务与评分

- **输入**：一条唤醒音频（目标说话人 enrollment）+ 一条命令音频（可能带背景噪声、混响、他人干扰与重叠语音）。
- **输出**：识别出的命令文本；若判定命令并非目标人物所说，输出空串表示拒识。

评测指标：

```text
Overall = ((1 - CER) + RR) / 2
```

- **CER**（Character Error Rate）：识别质量；正样本被误拒同样计入 deletion 错误。
- **RR**（Rejection Rate）：对负样本的正确拒识率。
- 最终评分权重：CER 40% + RR 40% + 效率 20%。

## 2. 系统架构

```text
命令音频 + 唤醒音频(enrollment)
        │
        ├── 目标人物语音证据
        │       ├── pVAD（FireRedChat）：目标人物是否正在说话
        │       └── 声纹验证（WeSpeaker / ECAPA）：说话人相似度
        │
        ├── 多路 ASR 候选
        │       ├── primary    ：SeacoParaformer 主路
        │       ├── energy     ：assistant-hotword 增强路
        │       ├── tse        ：目标语音提取后的识别
        │       ├── r3         ：R3 时序头辅助预测
        │       ├── sensevoice ：SenseVoice 候选
        │       └── whisper    ：Whisper large-v3-turbo（选择性覆盖）
        │
        └── 决策栈
                ├── gate   ：接受 / 拒识（target_present + 校准）
                └── router ：在多路候选中选择最佳文本
                        ↓
                 最终文本 / 空串（拒识）
```

系统把问题拆成三个可独立优化的决策：

1. **Presence（该不该接受）** —— 由 pVAD、声纹验证与 gate 决定；
2. **Routing（接受后哪一路文本最好）** —— 由多路候选 router 决定；
3. **Compute（这条样本值得跑多少计算）** —— 只有困难/灰区样本才触发 TSE、增强、Whisper 等高成本支路。

最终输出并非简单的 ASR 文本，而是：**目标人物判断 → 候选选择 → 文本 presence/路由 → CER 与拒识决策 → Overall**。

## 3. 代码结构

| 目录 | 说明 |
|---|---|
| `xh202615/` | 核心决策栈（Python 包）：数据契约、pVAD、声纹、TSE、R3 时序头、gate、router、评估与导出 |
| `scripts/` | 170+ 可执行流程脚本：ASR、声纹、增强、评估、提交、环境医生等 |
| `configs/` | JSON/YAML 配置：V0–V4 版本、R 系列实验、公开数据/声纹方案 |
| `tests/` | pytest 测试套件（111 个文件 / 1000+ 用例），覆盖数据契约、增强边界、路由、门控、评估与提交校验 |
| `docs/` | 设计、实验、执行与冻结文档 |
| `submission/` | 竞赛提交镜像（Dockerfile + `run_test.py` + 离线依赖） |

## 4. 快速开始

### 4.1 环境

比赛可复现环境为 Windows（`.venv`，CUDA 12.1）：

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements-runtime-windows.txt
```

本地 macOS（CPU/MPS）开发使用：

```bash
python -m venv .venv-mac
.venv-mac/bin/pip install -r requirements-runtime-macos.txt
```

### 4.2 运行测试

```bash
python -m pytest -q
```

（`pytest.ini` 已排除 `dataset/`、`output/`、`.venv*` 等本地目录。）

### 4.3 推理与评估

准备好本地 Dataset-A 音频与 ASR/声纹产物后，运行管线：

```bash
python -m xh202615.run_inference \
  --dataset-root datasetA/datasetA \
  --splits pos,neg \
  --config configs/v4_balanced_058.json \
  --asr-map output/asr/v4_auto_energy_robust_merged.jsonl \
  --speaker-scores output/speaker/wespeaker_scores_full.csv \
  --output output/predictions/v4_auto_energy_robust_full.jsonl

python -m xh202615.evaluate_predictions \
  --dataset-root datasetA/datasetA \
  --splits pos,neg \
  --predictions output/predictions/v4_auto_energy_robust_full.jsonl \
  --output output/metrics/v4_auto_energy_robust_full_metrics.json
```

更完整的 V4 鲁棒性工作流（选择增强候选 → 增强 → 双路 ASR 融合 → 阈值扫描 → 多候选融合）见 `docs/V4_ROBUSTNESS_WORKFLOW.md`。

## 5. 生成比赛提交

```bash
python scripts/make_submission.py \
  --predictions output/predictions/v4_auto_energy_robust_full.jsonl \
  --dataset-root datasetA/datasetA \
  --splits pos,neg \
  --format competition_json \
  --id-source command_audio_name \
  --duration 338.0 \
  --output output/submissions/v4_stable_submission.json
```

提交前用校验器检查（`--official` 要求真实运行时长，不接受 replay 时长）：

```bash
python scripts/validate_competition_submission.py \
  --submission path/to/submission.json \
  --dataset-root datasetA \
  --trace path/to/real_trace.json --official
```

## 6. 提交镜像（submission/）

`submission/` 是面向评测框架的离线镜像，加载 `run_test.py` 的 `load_model()` / `infer_model()` 两个接口，逐条返回识别文本，**空串 = 拒识**：

```bash
bash demo_run_test.sh <data-root> <test.json> <result 输出路径>
# 或
python3 run_test.py --data-root <data-root> --test-json <test.json> \
                    --model-path /workspace/model --device cuda:0 -o result.json
```

输出格式：

```json
{"result": {"results": [{"id": "<test id>", "content": "<识别文本|空串>"}]}}
```

全程离线（`HF_HUB_OFFLINE=1`）；目标人 enrollment 在运行时从每条样本的唤醒音频现算，不依赖训练集缓存。

## 7. 数据与防泄漏

- 仓库**不包含**：Dataset-A/B 音频、私有标签、group 文件、模型权重、缓存与 `output/` 产物（由 `.gitignore` 排除）。
- Dataset-A/B 只作评测与格式核查，**不进入**训练、微调、阈值拟合、校准器训练或命令模板学习。
- 公开数据（AISHELL-1/2/3/4、CN-Celeb、HI-MIA、MAGICDATA、DNS/RIRS_NOISES、WenetSpeech 等）仅用于 ASR / 声纹 / 增强，且须 speaker-disjoint 划分。清单见 `docs/public-data-inventory.md`。
- `internal_test` 只在全部选择冻结后评估一次，不得用作调参集。

## 8. 实验与主线状态

系统按版本与 R 系列实验迭代：V0 ASR-only → V1 声纹保守拒识 → V2 动态路由+TSE → V3 BSS 消融 → V4 鲁棒性工作流 → R12 训练发布 → R14 五路路由 → R15 Whisper 选择性覆盖 → 后续公开数据/声纹扩展。

关键纪律：

- **RR 双地板**：raw RR ≥ 0.95 且 bootstrap RR p05 ≥ 0.93，永不放松；
- **一次实验只改一个主要变量**；
- **不用 Dataset-A/B 标签训练 ASR 本体**；
- 所有实验结果落盘，验收只认可复现的 validation 指标。

历史与当前主线的具体结论、冻结边界与回退版本，分别见 `R14_Overall突破与后续修改实施说明.md`、`docs/r15/next-steps.md`、`docs/himia-v3-freeze.md` 等文档。

## 9. 目录总览

```text
midea_sound/
├── xh202615/                 # 核心决策栈（Python 包）
├── scripts/                  # 流程脚本
├── configs/                  # 版本与实验配置
├── tests/                    # pytest 测试套件
├── docs/                     # 设计与执行文档
├── submission/               # 竞赛提交镜像
├── README.md
├── README_SOLO_BASELINE.md
├── R14_Overall突破与后续修改实施说明.md
├── requirements-runtime-windows.txt
├── requirements-runtime-macos.txt
└── pytest.ini
```

## 当前进展：Speaker Verification 新开发阶段（2026-09-01）


更新时间：2026-09-01

本文是当前 Speaker Verification 工作的续作入口。接手者应先读完本文，再读文中列出的冻结产物；不要根据文件名推测实验状态，也不要从 AliMeeting 相关目录或产物开始调查。

### 1. 当前唯一可信状态

```text
validation_status = PASS_FROZEN_FEATURE_AND_SCORE_AUDIT
four_dataset_status = READY_CONFLICT_AWARE_OOF_PROTOCOL
candidate_trained = false
candidate_training_allowed_by_current_audit = false
threshold_tuned = false
secondary_resolver_unlock_allowed = false
main_inference_modified = false
speaker_encoder_modified = false
AliMeeting performance accessed in current phase = false
promotion_status = BLOCKED_FRESH_HOLDOUT_REQUIRED
```

这表示数据清点、冻结协议、特征提取、描述性 score-space 审计和 AISHELL-5 enrollment-domain 消融已经完成；第一版跨数据集轻量候选还没有实现或训练。现有 `independent_validation.json` 只授权已完成的冻结特征/分数审计，没有直接授权训练。必须先产生并独立校验新的 preregistration/preflight 证据，才可首次拟合。当前没有任何结果允许 secondary resolver 对灰区执行 accept/reject。

当前结论不是 `SPEAKER_GATE_PASS`。在新的候选完成 conflict-aware OOF、通过既有晋级门槛并接受后续独立外部验证之前，系统必须保持锁定。

### 2. 不可违反的边界

1. 不读取、枚举、打分或重新验证以下 AliMeeting 路径：
   - `data/fresh_holdout_raw/alimeeting_v1`
   - `data/raw_public/alimeeting_v1`
2. 不运行 `prepare_alimeeting_*`、`freeze_alimeeting_*`、`run_alimeeting_*` 或 `validate_alimeeting_*` 脚本。
3. 项目历史中已经存在 AliMeeting 相关脚本/产物，因此不能再宣称它是可证明“从未访问”的 holdout。不要删除历史来制造 untouched 结论，也不要用其中标签、分数或错误分析拟合新候选。
4. 不使用 `dataset/datasetA/` 训练、调参或构造新验证；不修改它的路径和既有读取方式。
5. 不移动或改写 `data/raw_public/` 内的原始音频、speaker ID、转录、metadata 或官方层级。
6. 不下载模型或数据，不引入大型 speaker network、TSE、BSS、SepReformer，也不更换 ASR 主模型。
7. 不修改当前 Overall≈0.81 主系统、speaker encoder、official thresholds 或主推理链路。
8. 灰区 capability gate 必须继续 fail-closed：

   ```python
   if secondary_resolver.validated is False:
       grey_zone.final_decision = "route"
   ```

   config、CLI、环境变量、debug/fallback 均不得绕过。
9. 当前工作树包含大量用户已有的修改和未跟踪文件。不要执行 `git reset --hard`、`git checkout --`、批量删除或“清理工作树”；只修改本轮明确相关文件。

### 3. 数据和冻结协议已经完成到哪里

#### 3.1 HI-MIA-CW

- 实际入口：`data/raw_public/hi_mia_cw/16k_wav_file`
- 16,343 个 WAV，35 个 filename-level speaker ID，约 6.645 小时，全部 16 kHz。
- 数据内重复音频为 0；与旧 development 的 exact audio hash collision 为 0。
- 没有本地官方 identity map 能证明它与旧 HI-MIA 的真人身份无重合，因此 human identity overlap 仍为 `UNKNOWN_NO_OFFICIAL_MAPPING`。
- 安全处理方式：验证 HI-MIA 时排除全部 HI-MIA-CW 训练 speaker；验证 HI-MIA-CW 时排除全部旧 HI-MIA 训练 speaker。
- 冻结协议：35 speakers ×（6 enrollment + 24 test）= 1,050 行，fast/normal/slow 平衡。

#### 3.2 AISHELL-5 Dev

- 实际入口：`data/fresh_holdout_raw/aishell_5/Dev`
- 18 sessions，6 speakers，120 个 mono 16 kHz recordings，108 个 TextGrid，约 26.314 小时。
- 4,155 个唯一 far speech intervals；原始 inventory 扩展出 19,414 个 far microphone views。
- 冻结主协议共 968 行：
  - 72 个 near-clean enrollment intervals；
  - 448 个 far-clean test views；
  - 448 个 far-overlap test views；
  - 192 个 session-disjoint test view groups。
- 只有有自身标注的 DX01–DX04 可进入候选。DX05/06 没有自身 TextGrid，且实测 AUC 低于随机方向，必须保持 diagnostic-only。
- session017 的 DX03 TextGrid 与 DX01/02/04 只相差一个 transcript 字符，时间和 speaker 结构一致；inventory 已使用多数版本作为同步 canonical annotation，并保留 variance 记录，原始文件未改。

#### 3.3 Speaker registry 与 OOF

- 97 个 filename-level speaker keys：旧 HI-MIA 42、MAGICDATA 14、HI-MIA-CW 35、AISHELL-5 6。
- HI-MIA、MAGICDATA、HI-MIA-CW 各 5 folds。
- AISHELL-5 使用 3-fold leave-one-speaker-pair-out；每折 2 个验证 speaker，避免 singleton fold 无法计算 impostor/cFAR。
- 已冻结 18 个 `fold × validation_dataset` conflict-aware OOF units。
- 97 个 speaker 都恰好验证一次；membership 为 1,746 行：train 1,085、excluded 564、validation 97。
- 验证一个 unit 时，owner 和 test speaker 都必须属于该 unit 的同一 role；不能只按 owner 过滤。
- hard impostor 必须只从该 unit 的 training speakers 内挖掘。

关键文件：

- `data/manifests/sv_new_dev_v1/speaker_registry.csv`
- `data/manifests/sv_new_dev_v1/conflict_aware_oof_units.csv`
- `data/manifests/sv_new_dev_v1/conflict_aware_oof_membership.csv`
- `output/sv_new_dev_v1/folds/conflict_aware_oof_validation.json`

### 4. 冻结特征

- Encoder：本地 WeSpeaker `chinese` ResNet34，256-D。
- Checkpoint SHA-256：`e44852f375b6e22de812f64dc8dad17d2634ed44b90098b5da6c36e0a076cc30`。
- 主协议 embeddings：2,018 samples，41 new speakers，8 shards。
- AISHELL far-enrollment 描述性消融：276 views；69 个 near enrollment groups 能精确映射到 DX01–04，3 个不能映射并已如实记录。
- 未 finetune encoder，未做 encoder domain adaptation，未用分数重新抽样协议。

关键文件：

- `output/sv_new_dev_v1/features/new_frozen_embeddings_v1/summary.json`
- `output/sv_new_dev_v1/features/new_frozen_embeddings_v1/embedding_index.csv`
- `output/sv_new_dev_v1/features/new_frozen_embeddings_v1/embeddings-*.npz`
- `output/sv_new_dev_v1/features/aishell_far_enrollment_ablation_v1/`
- `output/sv_new_dev_v1/protocol/protocol_freeze.json`

### 5. 已确认的实验结论

#### 5.1 旧 development 冻结 OOF 参考

旧 56-speaker development 的 selected fallback 为 `centroid_median_fusion+snr2`，共有 4,258 个严格 OOF rows：

| coverage | cFAR | cFRR | decided accuracy |
|---:|---:|---:|---:|
| 52.2781% | 0.0637% | 0.6324% | 99.1914% |

该结果只用于冻结参考，不能代表新增 41 speakers 的 OOF 性能，也不能因此解锁 resolver。

#### 5.2 HI-MIA-CW raw score-space

| 指标 | 结果 |
|---|---:|
| ROC AUC | 0.999533 |
| descriptive EER | 1.057% |
| closed-set rank error | 0 / 840 |

fast/normal/slow 均保持高 separability。HI-MIA-CW 增加 speaker diversity，但没有复现真实远场失效。

#### 5.3 AISHELL-5 near enrollment → far test

| 范围 | AUC | descriptive EER |
|---|---:|---:|
| 所有 view | 0.856516 | 21.480% |
| far clean | 0.879306 | 19.123% |
| far overlap | 0.832542 | 23.819% |

view-level closed-set rank error 为 30.692%。单通道结果：

| channel | AUC |
|---|---:|
| DX01 | 0.8971 |
| DX02 | 0.9100 |
| DX03 | 0.9178 |
| DX04 | 0.9274 |
| DX05 | 0.4455 |
| DX06 | 0.4536 |

同步 group 只聚合 DX01–04 后：

| 聚合 | AUC | descriptive EER | rank error |
|---|---:|---:|---:|
| mean | 0.9371 | 14.010% | 16.146% |
| median | 0.9310 | 13.958% | 18.229% |
| max | 0.9421 | 11.354% | 17.188% |

`window/channel max` 虽然 EER 最好，但 rank error 并不最好，不能只看平均 EER 就选 max。

#### 5.4 AISHELL-5 enrollment-domain 消融

以下均使用相同 session-disjoint DX01–04 test groups，未训练模型、未调阈值：

| enrollment representation | mean-score AUC | mean-score EER | mean-score rank error |
|---|---:|---:|---:|
| near session-balanced | 0.93845 | 13.125% | 15.625% |
| far session-balanced | 0.94824 | 11.504% | 13.542% |
| near/far equal fusion | 0.95149 | 12.305% | 12.500% |

far enrollment 能改善 domain mismatch，但 overlap 仍是主要难点：最佳已观察到的 overlap rank error 仍约 20.83%。far/fused enrollment 当前只是能力上限消融；除非生产 enrollment 路径确实能取得同类远场多通道音频，否则不能作为可部署候选输入。

#### 5.5 当前错误归因

目前的数据支持三个相互独立的原因：

1. DX05/06 不是可用 speaker channels，naive all-channel aggregation 会污染分数。
2. near enrollment 与 far test 的设备/距离域错配造成明显 target-score downshift。
3. overlapping speech 在移除无效通道、进行 enrollment-domain 对齐后仍保持高 rank error。

因此问题不是单一 threshold/calibration 问题。阈值移动不能修复已经发生的排序错误；下一步应先评估轻量 score-space quality calibration，而不是继续枚举 scalar threshold。

### 6. 当前准确的断点

尚不存在以下计划中的实现：

- `configs/sv_lightweight_conflict_oof_v1.json`
- `xh202615/sv_lightweight_oof.py`
- `scripts/run_sv_lightweight_conflict_oof_v1.py`
- `scripts/validate_sv_lightweight_conflict_oof_v1.py`
- `tests/test_sv_lightweight_oof.py`
- `output/sv_new_dev_v1/lightweight_conflict_oof_v1/`

也就是说，上一轮只完成了候选设计前的输入表、旧 OOF 接口和 OOF membership 检查；没有运行 Logistic Regression，没有生成概率，没有选择新阈值。

### 7. 下一位接手者应按此顺序继续

#### Step 1：先写 preregistration，不看任何外部 holdout

在第一次拟合前创建 `configs/sv_lightweight_conflict_oof_v1.json`，至少冻结：输入 artifact hashes、共享特征列表、18 个 OOF units、缺失值策略、标准化策略、分类器超参数、sample weighting、hard-negative 数量、候选自己的置信区间、报告指标和安全 policy。

同时先实现一个不拟合模型的 preflight validator。它应验证 config schema、artifact hashes、18-unit membership、禁止数据边界和 runtime feature availability，并单独输出 `READY_PREREGISTERED_CONFLICT_AWARE_OOF`。不要编辑或重写现有 `output/sv_new_dev_v1/audit/independent_validation.json` 中的 `candidate_training_allowed=false`；那是上一阶段的冻结事实，不是待手工切换的配置位。

建议第一候选只使用一套简单模型，避免在同一 development 上进行候选海选：

```text
model = LogisticRegression
C = 1.0
class_weight = balanced
max_iter = 2000
random_state = fixed
imputation = training-unit median + missing indicators
scaling = training-unit only
candidate reject probability <= 0.10
candidate accept probability >= 0.90
otherwise = route
```

上述数值目前是待落盘的 preregistration 建议，不是已冻结配置，也不是实验结果。创建 config 并记录其 hash 后，才可首次运行。

#### Step 2：构建统一的 development-only score-space 表

统一字段建议为：

- `score_mean`
- `score_median`
- `score_min`
- `score_max`
- `score_std`
- `max_minus_mean`
- `valid_channel_ratio`
- `vad_coverage`
- `speech_duration`
- `snr_proxy_db`
- enrollment pairwise mean/min/std
- 缺失值 indicators

数据映射：

1. 旧 HI-MIA/MAGICDATA：从 `output/sv_new_dev_v1/features/score_space_features.csv` 读取 4,258 rows；旧 gate 的 frozen score/low/high/decision 可从 `output/sv_expanded_public_dev_v1/oof_scores.csv` 按完整 identity fields 对齐。
2. HI-MIA-CW：从 `output/sv_new_dev_v1/baseline_new_score_space_v1/raw_scores.csv` 读取单 score trials；mean/median/min/max 可同值表达，std=0，并连接 enrollment quality。
3. AISHELL-5：从 `synchronized_group_scores.csv` 读取 `*_mic01_04` 字段，只使用 DX01–04；quality 需从 raw rows 按 `view_group_id` 聚合。
4. 第一版 deployable candidate 只用 near enrollment。far/fused enrollment 必须作为单独的 capability-conditional ablation 报告，不能混入主候选。
5. `far_overlap` 是评估 condition，不是运行时可直接获得的 feature。除非已有独立 runtime overlap proxy，否则不得把真值 condition 输入模型。
6. 不输入 dataset ID 或 speaker ID 作为特征，避免模型学习数据集捷径。

仓库里已有 `scripts/run_sv_lightweight_calibration.py` 和更早的 balanced calibration 实现，但它们不等于本阶段候选：它们没有使用当前冻结的四数据集、18-unit conflict-aware protocol。可以复用纯工具函数，不能直接把旧输出当作本阶段结果。

#### Step 3：严格执行 18-unit conflict-aware OOF

对每个 unit：

1. 从 membership 表读取 train/validation/excluded speaker keys。
2. fit rows 必须满足 owner 与 test speaker 都是 train。
3. evaluation rows 必须满足 owner 与 test speaker 都是 validation，并且 row dataset 等于该 unit 的 `validation_dataset`。
4. excluded speaker 的任何 trial 不得进入 fit 或 evaluation。
5. imputer、scaler、hard-negative mining、sample weights 和任何概率校准都只能使用该 unit 的 train rows。
6. 每个 speaker 的 OOF prediction 只能出现一次；输出独立 leakage audit。

#### Step 4：同时报告 resolver-only 与 frozen-gate composition

- 对新增 HI-MIA-CW/AISHELL-5，只报告 development stress-test separability、candidate coverage、cFAR/cFRR、FAR/FRR、per-condition 和 worst-condition；不要伪称为 official promotion。
- 对旧数据，额外报告：
  - resolver 单独作用于所有 OOF rows 的指标；
  - resolver 只作用于 frozen gate 的 `decision=route` rows 后的组合指标；
  - 原有 accept/reject 不得被候选改写。
- 输出 unit、dataset、condition、speaker、quality bin 和 worst-condition 明细，不能只给平均值。
- 即使 development 指标改善，`secondary_resolver_unlock_allowed` 仍必须为 `false`。

#### Step 5：独立验证与回归测试

建议输出目录：`output/sv_new_dev_v1/lightweight_conflict_oof_v1/`，至少包含：

- `preregistration_snapshot.json`
- `unified_feature_rows.csv`
- `oof_scores.csv`
- `unit_models.json`
- `metrics_by_dataset_condition.csv`
- `leakage_audit.json`
- `summary.json`
- `REPORT.md`

独立 validator 必须重新计算 hashes、membership isolation、OOF exact-once coverage、metrics 和 fail-closed flags，不能只信 producer 的 summary。

新增测试至少覆盖：

- owner/test 双边 membership 过滤；
- HI-MIA 与 HI-MIA-CW counterpart exclusion；
- AISHELL DX05/06 永不进入候选；
- fold-local imputation/scaling；
- train-only hard-impostor mining；
- 缺失/NaN/单一类别时 fail-closed；
- 未经 Fresh Holdout 验证的 resolver 永远返回 `route`；
- 环境变量不能解锁 capability gate。

### 8. 当前验证与复现命令

必须使用项目环境；系统 `python3` 当前缺少 numpy、pytest 和 scikit-learn。

```bash
.venv-mac/bin/python scripts/validate_sv_new_dev_v1.py

.venv-mac/bin/python -m pytest -q \
  tests/test_sv_new_dev.py \
  tests/test_sv_difficult_router.py \
  tests/test_sv_balanced_calibration.py \
  tests/test_sv_cross_domain.py \
  tests/test_sv_cross_view_metric.py \
  tests/test_sv_grouped_development.py \
  tests/test_sv_score_normalization.py
```

2026-09-01 最近一次实跑结果：

```text
independent validation: 17 / 17 checks PASS
pytest: 45 passed in 0.50s
numpy: 1.26.4
scikit-learn: 1.9.0
```

部分 producer 脚本没有标准 `--help` 分支，传入 `--help` 仍会直接执行。不要用 `--help` 探测这些脚本；先阅读源码。冻结 manifest 已存在时，不应为了“确认”而重新生成。

### 9. 阅读顺序和 artifact 入口

建议按以下顺序阅读：

1. `output/sv_new_dev_v1/NEXT_STAGE_DECISION.md`
2. `output/sv_new_dev_v1/audit/independent_validation.json`
3. `output/sv_new_dev_v1/protocol/protocol_freeze.json`
4. `output/sv_new_dev_v1/folds/conflict_aware_oof_validation.json`
5. `output/sv_new_dev_v1/baseline_new_score_space_v1/summary.json`
6. `output/sv_new_dev_v1/aishell_enrollment_domain_ablation_v1/summary.json`
7. `xh202615/sv_new_dev.py`
8. `scripts/validate_sv_new_dev_v1.py`
9. `tests/test_sv_new_dev.py`

生产/审计脚本对应关系：

| 阶段 | 脚本 |
|---|---|
| inventory、registry、folds | `scripts/build_sv_new_dev_v1.py` |
| 冻结媒体协议 | `scripts/freeze_sv_new_protocol_v1.py` |
| 冻结 embedding | `scripts/extract_sv_new_features_v1.py` |
| raw/channel/group score audit | `scripts/audit_sv_new_score_space_v1.py` |
| far enrollment protocol | `scripts/prepare_aishell_far_enrollment_ablation_v1.py` |
| far enrollment embedding | `scripts/extract_aishell_far_enrollment_ablation_v1.py` |
| enrollment-domain audit | `scripts/audit_aishell_enrollment_domain_ablation_v1.py` |
| 独立总验证 | `scripts/validate_sv_new_dev_v1.py` |

### 10. 接手后的停止条件

出现下列任一情况时应停止并输出失败/阻塞，而不是补数据或放宽 gate：

- 无法保证 owner/test speaker 双边隔离；
- 需要读取 AliMeeting 或 DatasetA 才能选候选；
- 需要用 validation fold 计算 imputer、scaler、hard negatives 或 threshold；
- 只有平均指标改善，worst condition 或 overlap 明显恶化；
- cFAR 降低只能以 cFRR/coverage 快速恶化为代价；
- 输入 feature 在生产时不可获得；
- 需要改变 official promotion gate 才能 PASS；
- fail-closed 回归测试失败。

截至本文更新时间，最终状态应继续写为：

```text
BLOCKED_FRESH_HOLDOUT_REQUIRED
SECONDARY_RESOLVER_LOCKED
```

下一步唯一合理动作是：先冻结一套轻量、可解释、runtime-available 的 score-space Logistic Regression preregistration，然后在 18 个 conflict-aware OOF units 上执行一次 development-only 评估。不要先碰 AliMeeting，也不要修改主推理链路。
