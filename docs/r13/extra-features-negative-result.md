# R13 E4/E5 特征实验：探针阳性 → 门控阴性（完整留档防复测）

**结论一句话**：ASR 解码置信度（E4）与唤醒-命令说话人相似度（E5）在**边际**上对误拒难例可分
（探针验证通过），但加入 gate 特征空间后 **validation Overall 反而下降**——两轮验收均失败，
**v2（thr=0.3273, w=0.25, validation 0.7702）仍是唯一 champion**。这批特征的边际信息已被
pvad+e0 的 104 维空间条件性覆盖。

日期：2026-08-27/28。run root = `output/r12_dataa_augmented_internal_mac1`。

## 1. 探针（阳性，决策门通过）

对象：validation 43 条误拒正样本 + 70 条负样本（113 条 ×3 路解码）。
前置校验：validation RR 复算 0.971429 与 artifact 精确一致；解码文本 parity **0/113 失配**
（置信度捕获只读性端到端坐实）。

关键特征（FR vs 近阈值负样本 AUC；gate 分数本身在近阈段仅 0.532=随机）：

| 特征 | FR vs 全部负样本 | FR vs 近阈负样本 |
|---|---:|---:|
| spk_wake_command_sim | 0.8146 | **0.6512** |
| tse_entropy_mean | 0.7254 | **0.7250** |
| energy_entropy_mean | 0.7409 | 0.6759 |
| primary_entropy_mean | 0.7272 | 0.6730 |
| tse_low_conf_ratio | 0.6418 | 0.6805 |

方向解读：误拒正样本的唤醒-命令相似度反而**更高**（同人异工况命令被拒），解码分布熵更**高**
（声学更不确定）——与远场/多说话人误拒假设一致。

## 2. 门控接入（阴性，两轮验收失败）

全量导出：`extra_cache_v1`（4414 行 ×47 原始特征，覆盖率 99.4%，parity 零失配，fail-closed 三件套）。

| 实验 | extra 特征面 | validation Overall | CER | RR | FR(43 基准) | 判定 |
|---|---|---:|---:|---:|---:|---|
| v2（champion） | 无 | **0.7702** | 0.4309 | 0.9714 | 43 | 采纳 |
| v3 全量 | 47 原始→94 拟合列 | 0.7645 | 0.4424 | 0.9714 | 50（另误收 2 负） | **否决** |
| v3 最小子集 | 探针 top5→10 列 | 0.7663 | 0.4388 | 0.9714 | — | **否决** |

**关键诊断**：train 侧 OOF AUC（leaf15）v2=0.9726 → v3=0.9720。加 94 列后模型在训练分布上的
排序能力**没有提升**——探针的单特征 AUC 是边际可分性；在 pvad+e0 已有特征（时长、三路余弦、
文本形状/距离）条件下，新特征的条件信息量≈0。HistGBM 在 1288 行上无法从中提取增量，反而
稀释了分裂预算并改变了阈值前沿（v3 选点 thr=0.3174 下移，误拒恶化到 50）。

## 3. 资产与代码状态（全部保留，v2 语义零影响）

- **留档产物**：`extra_cache_v1/`（特征缓存本体）、`r13_probe/`（features.jsonl + probe_report.md
  + probe_summary.json）、`selection_artifact_v3.json`（**未采纳**的实验 artifact，勿用于下游）。
- **代码**（全部向后兼容、1048 测试绿，未来若换特征面可直接复用）：
  - `xh202615/asr_confidence.py`：SeACo 解码置信度只读捕获（跨 VAD 分段累积）；
  - `xh202615/speaker_sequence.py`：唤醒-命令 WeSpeaker 相似度序列统计；
  - `xh202615/r13_extra_features.py`：schema/缓存契约/共享提取器；
  - `JoinedPvadRow.extra`（默认空 dict）、`fit_train_calibrated_gate(extra_schema=)`、
    internal_eval / export_decision_bundle 的 `--extra-cache-root`（digest 互检 fail-closed）；
  - `scripts/r13_separability_probe.py`、`r13_export_extra_features.py`、`r13_live_consistency.py`。
- **live 引擎**：extra 仅在 bundle schema 需要时激活；v2 bundle 下引擎行为与重构前逐条一致
  （`r13_live_consistency.py` 8 条边界样本全对齐：10/1016 历史案例 + 3 误拒 + 2 最高分负样本
  5260/1081 + 接受正样本 16）。

## 4. 对后续的启示

1. 误拒难例的可分性瓶颈不是"缺特征"，而是**现有特征空间内正负样本条件分布本就重叠**；
   下一维度增量更可能来自**解码侧质量**（更强 ASR/域适配）或**训练面结构**（如对 FR 难例的
   重加权/两阶段门控），而非继续堆统计特征。
2. 若复测本方向：先读本文档 §2 的 OOF 证据；任何"换子集/换权重"的重试都必须给出新的
   train 侧 OOF 改善证据，否则视为验证集过拟合式挣扎。
3. 探针管线（probe/export/consistency 三脚本）可整体复用于未来任何新特征族的
   "边际可分性 → 门控增益"两段式验收。
