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
