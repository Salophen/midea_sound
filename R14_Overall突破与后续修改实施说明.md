# XH-202615「谛听智控」R14：Overall 突破与后续修改实施说明

> **给后续 AI / 开发者的执行文档。** 先完整读完本文件，再修改代码。不要从“再堆一个模型/再扫一遍阈值”开始。
>
> 用户当前口头反馈的最佳 Overall 约为 **0.78**；本次代码包中可追溯、已冻结的 v2 champion 记录为 **validation Overall = 0.7702，CER = 0.4309，RR = 0.9714，FRR = 20.9%（43/206）**。若本地已有更新到 0.78 的 artifact，以最新**可复现 artifact + 日志**为基线，但必须保留 v2 作为回退版本。

---

## 0. 先明确：这次真正要突破的是什么

当前系统的主要矛盾已经不是“ASR 完全听不清”，而是三个系统级问题：

1. **候选利用不充分**：SenseVoice 已经生成并参与部分 presence 特征，但部署 candidate router 仍然只有 4 路，最终无法选中 SenseVoice。
2. **已有特征放错模块**：R13 的 ASR decoder confidence / speaker similarity 加入全局 gate 后无增益，不代表这些特征对“候选排序”无效。它们更适合回答“哪一路 ASR 更可信”，而不是“这个人是不是主人”。
3. **gate 的学习目标与比赛代价不完全一致**：当前 gate 主要学习 `target_present` 二分类，但比赛真正关心的是“接受/拒绝这个样本对 Overall 的净收益”。误拒一个长正样本的代价远高于误拒一个很短样本。

因此，本轮不要优先做：

- 继续全局堆几十维统计特征；
- 无目的扫更多 threshold；
- 再做频次热词、smart-cleanup；
- 直接更换大模型；
- 先把 BSS/TSE 扩成全量固定前处理。

**本轮核心路线：先把已有 5 路候选价值兑现，再做候选质量建模，最后专门攻 gray-zone false reject。**

---

# 1. 不可破坏的实验纪律

后续 AI 必须遵守以下规则。

## 1.1 保留 champion，所有改动单独分支/版本

至少保留：

- `v2`：现有 champion；
- `r14_fiveway_router`；
- `r14_router_conf`；
- `r14_joint_calibrator`；
- `r14_grayzone_rescue`；
- 最后才允许合并为 `r14_candidate`。

任何新方案不允许覆盖已有 artifact。

## 1.2 选择只看 validation

现有文档已经明确：`internal_test` 已经被读取过，不能把它继续当调参集。

新实验顺序必须是：

```text
train / OOF 拟合
    ↓
validation 选模型、阈值、策略
    ↓
只有 validation 明确成为新 champion
    ↓
才允许做一次提交前 internal_test 确认
```

## 1.3 RR 地板不能为了 CER 放松

保持现有纪律：

```text
raw RR >= 0.95
bootstrap RR p05 >= 0.93
```

任何“CER 大幅下降但 RR 地板失守”的方案直接否决。

## 1.4 每次实验只改一个主要变量

禁止一次同时：

- 改 router；
- 改 gate；
- 改 threshold；
- 改 ASR；
- 改后处理。

否则无法知道增益来源。

---

# 2. 先做一个基线一致性检查

在改代码之前，先确认当前本地 champion 到底是用户口头的约 0.78，还是代码包中的 v2=0.7702。

需要输出一份新的基线报告，例如：

```text
output/r14_baseline_replay/
    baseline_summary.json
    baseline_predictions.jsonl
    baseline_metrics.json
    baseline_artifact_digest.txt
```

报告至少记录：

```json
{
  "validation_overall": 0.7702,
  "cer": 0.4309,
  "rr": 0.9714,
  "false_reject_count": 43,
  "positive_count": 206,
  "accepted_positive_cer": 0.2848,
  "router_actions": ["primary", "r3", "tse", "energy"],
  "git_commit": "...",
  "artifact_digest": "..."
}
```

若实际已经有 0.78 的新版 artifact，则把它作为 `current_champion`，但仍保留上述 v2 复现结果。

---

# 3. P0-A：先完成真正的 Five-way Candidate Router

这是第一优先级，先做它，不要先碰 gate。

## 3.1 当前明确存在的问题

目前：

`xh202615/r10_selector.py`

已经有：

```python
ACTION_ORDER = ["reject", "r3", "primary", "energy", "tse", "sensevoice"]
CANDIDATE_ACTIONS = ["r3", "primary", "energy", "tse", "sensevoice"]
```

`CandidateRow` 也已经有：

```python
sensevoice_text: str = ""
```

但：

`xh202615/r12_candidate_router.py`

仍是：

```python
ROUTER_ACTIONS = ("primary", "r3", "tse", "energy")
```

这意味着 SenseVoice 即使是最佳文本，也**永远不能成为最终 router action**。

现有项目报告给出的关键证据是：

```text
SenseVoice validation 单路 CER = 0.3871
在 38/206 ≈ 18% validation 正样本上独占最优
```

因此必须优先兑现这一候选价值。

## 3.2 修改文件

至少检查并修改：

```text
xh202615/r12_candidate_router.py
tests/test_r12_candidate_router.py
xh202615/model_export.py
scripts/r12_dataa_internal_eval.py
scripts/export_decision_bundle.py
xh202615/live_inference.py
```

若其他测试/序列化代码对 action order 有固定断言，也同步更新。

## 3.3 最小修改

把：

```python
ROUTER_ACTIONS = ("primary", "r3", "tse", "energy")
```

改为明确、固定的五路顺序，例如：

```python
ROUTER_ACTIONS = ("primary", "r3", "tse", "energy", "sensevoice")
```

**不要仅改常量后直接使用旧 router pickle。**

Router 的 feature schema、action one-hot、模型 digest 都会变化，所以必须：

```text
重新 build_router_matrix
→ 重新 fit_train_candidate_router
→ 重新做 validation selection
→ 重新 export decision bundle
→ 重新做 live/offline consistency
```

## 3.4 测试不要继续写死 4 路

当前：

```python
assert ROUTER_ACTIONS == ("primary", "r3", "tse", "energy")
```

需要更新。更推荐验证语义，而不是未来再次被硬编码卡死，例如：

```python
assert set(ROUTER_ACTIONS) == {
    "primary", "r3", "tse", "energy", "sensevoice"
}
assert len(ROUTER_ACTIONS) == 5
```

如果 action 顺序本身决定 deterministic tie-break，则另加一条专门测试固定顺序。

## 3.5 必须增加的诊断输出

Five-way router 跑完后，不只打印 Overall，还要输出：

```text
每一路被选择次数
每一路在正样本中的平均 CER
每一路 unique-best 数量
router 选中 oracle-best 的命中率
router regret = selected CER - oracle candidate CER
SenseVoice：
    被选择多少次
    其中真正优于原 four-way 多少次
    被错误选择导致退化多少次
```

推荐 JSON：

```json
{
  "action_counts": {
    "primary": 0,
    "r3": 0,
    "tse": 0,
    "energy": 0,
    "sensevoice": 0
  },
  "router_oracle_hit_rate": 0.0,
  "mean_router_regret": 0.0,
  "sensevoice_unique_best_recovered": 0
}
```

## 3.6 P0-A 验收

先保持 gate 完全不变。

只比较：

```text
four-way router + v2 gate
vs
five-way router + v2 gate
```

满足以下条件才进入下一步：

- 测试全绿；
- validation RR 地板不破；
- Overall 不低于当前 champion；
- router regret 有下降；
- SenseVoice 确实被选中过，且不是因为 schema 错误/默认值造成假选择。

若 Five-way router 直接明显提升，则冻结该版本作为新的 router baseline。

---

# 4. P0-B：把 R13 的 Decoder Confidence 从 Gate 移到 Candidate Router

这是第二优先级。

## 4.1 为什么要这样改

R13 已经证明：

```text
把 E4/E5 全量塞入全局 gate：validation 下降
v2 = 0.7702
v3 full = 0.7645
v3 top5 = 0.7663
```

所以：

**不要再把这批特征全量塞回 gate。**

但 E4 的本质是“某一路 ASR 对自己的输出有多确定”，天然更适合 candidate ranking。

换句话说：

```text
speaker gate：这个样本该不该接受？
candidate router：接受后，五个文本哪个最靠谱？
```

E4 应优先服务第二个问题。

## 4.2 不要一次加入 47/94 列

先做一个小特征面，建议只放 candidate-specific 的 4~6 个特征：

```text
candidate_has_confidence
candidate_entropy_mean
candidate_top1_mean
candidate_margin_mean
candidate_low_conf_ratio
candidate_token_count / emitted_length（若已有）
```

其中 primary / energy / tse 可以从现有 R13 extra cache 按 action 前缀读取。

对于当前没有 decoder confidence 的 action（例如 r3 / sensevoice），必须显式放：

```text
candidate_has_confidence = 0
其他值 = 0
```

不能用 NaN 静默传播，也不能伪造 confidence。

## 4.3 推荐的实现方式

不要污染 `CandidateRow` 的基础文本契约。

优先从 `JoinedPvadRow.extra` 中读取已有 extra family，然后在 router `_features(...)` 中按 action 映射。

示例思路：

```python
def _candidate_conf_features(joined: JoinedPvadRow, action: str) -> dict[str, float]:
    prefix = {
        "primary": "primary",
        "energy": "energy",
        "tse": "tse",
    }.get(action)

    if prefix is None:
        return {
            "candidate_has_confidence": 0.0,
            "candidate_entropy_mean": 0.0,
            "candidate_top1_mean": 0.0,
            "candidate_margin_mean": 0.0,
            "candidate_low_conf_ratio": 0.0,
        }

    extra = joined.extra or {}
    return {
        "candidate_has_confidence": 1.0,
        "candidate_entropy_mean": _finite(extra.get(f"{prefix}_entropy_mean", 0.0)),
        "candidate_top1_mean": _finite(extra.get(f"{prefix}_top1_mean", 0.0)),
        "candidate_margin_mean": _finite(extra.get(f"{prefix}_margin_mean", 0.0)),
        "candidate_low_conf_ratio": _finite(extra.get(f"{prefix}_low_conf_ratio", 0.0)),
    }
```

然后：

```python
features.update(_candidate_conf_features(joined, action))
```

注意：字段真实命名以 `xh202615/asr_confidence.py`、`xh202615/r13_extra_features.py` 的实际 schema 为准，不要凭示例名称硬写。

## 4.4 必须做 OOF 对比

先比较 train OOF：

```text
five-way router（无 confidence）
five-way router + candidate confidence
```

重点看：

- OOF candidate-CER MAE；
- router oracle hit rate；
- mean router regret；
- validation Overall。

如果 train OOF 都没有改善，直接否决，不要靠 validation 小涨硬收。

## 4.5 如果直接回归 CER 仍无提升，再尝试 Pairwise Ranker

当前 `HistGradientBoostingRegressor` 是预测每个候选 CER：

```python
predicted_error(action)
→ argmin
```

如果这一步到顶，可以尝试 pairwise：

```text
candidate A vs candidate B
预测 A 是否比 B CER 更低
```

训练 target：

```python
y_ab = int(cer_a < cer_b)
```

推理时对五路做两两比较，按胜场/累计概率排序。

**Pairwise 是第二阶段实验，不要和 confidence 接入同时完成。**

---

# 5. P0-C：补上真正的 Joint Calibrator 候选

这是低成本实验，建议在 Five-way router 之后单独做。

## 5.1 当前实现存在的结构不一致

`fit_train_calibrated_gate()` 中 calibrator 的训练输入是：

```python
calibration_input = np.column_stack([leaf7_oof, leaf15_oof])
calibrator.fit(calibration_input, target)
```

也就是 calibrator 学的是二维联合关系：

```text
f(leaf7, leaf15)
```

但是 `_validation_calibrated_scores()` 当前主要构造的是：

```python
calibrator([leaf7, 0])
calibrator([0, leaf15])
```

然后再做 blend。

因此需要单独测试真正的：

```python
joint = calibrator.predict_proba(
    np.column_stack([leaf7, leaf15])
)[:, 1]
```

## 5.2 不要只在 selection 里临时加，必须保证部署语义一致

建议新增统一公共函数，例如：

```python
def score_with_selection(...):
    """返回当前 frozen selection 对每行的连续 score。"""
```

然后：

```python
def predict_with_selection(...):
    score = score_with_selection(...)
    return (score >= threshold).astype(np.int64)
```

`live_inference.py` 也调用同一个 `score_with_selection()`。

原因：当前 live trace 中存在手工重算：

```python
score = (1.0 - fw) * cal[leaf15] + fw * text_presence
```

这实际上默认了当前 frozen selection 一定是 text-fusion。

如果将来 selection 选中了 joint / base / blend，这段手工逻辑可能与最终 `predict_texts()` 不一致。

**这次顺便消除这种语义漂移。**

## 5.3 Joint 候选示例

可新增：

```python
_JOINT_MODEL_NAME = "joint"
```

`_validation_calibrated_scores()` 返回：

```python
{
    "leaf7": ...,
    "leaf15": ...,
    "joint": calibrator.predict_proba(np.column_stack([s7, s15]))[:, 1],
}
```

然后让 `select_on_validation()` 把 joint 当成一个独立候选进入同样的 RR-floor frontier。

## 5.4 验收

这个实验不需要新增模型资产，不需要新增特征。

如果 validation 无增益，直接留档即可；不要为了它再调一套特别阈值规则。

---

# 6. P1：真正攻 FRR —— Gray-zone Rescue，而不是重做整个 Gate

如果经过 Five-way router + router confidence 后仍在 0.78 左右，那么下一突破点就是现有 20% 左右的 false reject。

注意：R13 的负结果只说明“把 extra 全局塞进 gate”无效，**没有否定局部灰区二阶段模型**。

## 6.1 核心结构

保留 v2 / 当前 champion gate 作为第一阶段：

```text
Base Gate
    ├─ 明确 accept → accept
    ├─ 明确 reject → reject
    └─ threshold 附近的 reject → Rescue Model 再判一次
```

只处理：

```text
base_score < threshold
且
base_score 距 threshold 不远
```

不要让 Rescue Model 接管全量样本。

## 6.2 建议新文件

```text
xh202615/r14_grayzone_rescue.py
tests/test_r14_grayzone_rescue.py
```

不要直接把现有 `r12_calibrated_gate.py` 改得不可回退。

## 6.3 Rescue Model 输入

第一版只用少量高价值字段：

```text
base_gate_score
distance_to_gate_threshold
text_presence_score
wake-command speaker similarity
candidate agreement / disagreement
router predicted best error（如果已可用）
best candidate confidence / entropy
pVAD 的少量核心分数
```

不要再次把 94 列全量扔进去。

## 6.4 训练目标不要简单复制 target_present

推荐做“接受带来的净收益”建模。

比赛质量项：

```text
Overall_quality = ((1 - CER) + RR) / 2
```

对正样本 i：

- 若 reject：整句 deletion，错误数约为参考字符长度 `L_i`；
- 若 accept：错误数为 router 输出与 reference 的 edit errors `E_i`。

因此正样本被救回的收益近似：

```text
L_i - E_i
```

负样本被错误救回则直接损伤 RR。

更严格可以用归一化 utility：

```python
if positive:
    utility_accept_vs_reject = 0.5 * (L_i - E_i) / total_positive_chars
else:
    utility_accept_vs_reject = -0.5 / total_negative_count
```

> 这里只是质量 80% 部分的相对形式；若最终把效率加入统一决策，再额外扣除推理成本项。

Rescue Model 可以回归这个 utility，也可以预测“utility > 0 且足够安全”的概率。

## 6.5 必须避免训练泄漏

`E_i` 不能用同一训练样本上 in-sample router 的过拟合选择结果。

必须使用：

```text
group-disjoint OOF router prediction
+
group-disjoint OOF gate score
```

再构建 rescue training rows。

## 6.6 Gray-zone 范围怎么选

不要手拍一个固定宽度。

可设候选：

```text
threshold - delta <= score < threshold
```

`delta` 只在 validation 的有限网格中选，例如：

```python
DELTA_GRID = [0.02, 0.04, 0.06, 0.08]
```

但真正 selection 仍必须满足：

```text
raw RR >= 0.95
bootstrap RR p05 >= 0.93
```

若 rescue 只是降低 RR 换 CER，则否决。

## 6.7 Rescue 需要单独输出的指标

至少记录：

```text
gray-zone 样本总数
其中正/负数量（仅分析时可见）
原误拒正样本救回数
新增误接受负样本数
救回样本平均 reference 长度
救回样本 ASR CER
净 CER 字符减少量
RR 下降量
Overall 净变化
```

最重要的是：

```text
每救回 1 个 false reject，付出了多少 false accept？
```

---

# 7. P1-B：用 Oracle Decomposition 决定下一刀砍哪里

每轮新 champion 都要生成 oracle decomposition，不要盲目继续。

至少算 4 个上限：

## 7.1 Gate Oracle

保持现有 router，不误拒任何正样本，同时完美拒绝负样本时，Overall 能到多少？

回答：**gate 还值多少分。**

## 7.2 Router Oracle

保持现有 gate，对已接受的正样本总能从五路中选最小 CER 候选时，Overall 能到多少？

回答：**router 还值多少分。**

## 7.3 Candidate-set Oracle

即使 router 完美，在现有五路候选下最小 CER 仍是多少？

回答：**是否必须引入新 ASR / 新增强候选。**

## 7.4 Joint Oracle

完美 gate + 五路 oracle router 的上限是多少？

如果 joint oracle 仍低于目标，例如 0.80/0.83，则说明必须改善候选本身，不能继续只打决策侧。

建议生成：

```text
output/r14_oracle_decomposition/report.md
```

示意：

```markdown
| 情形 | CER | RR | Overall | 相对 champion 潜在增益 |
|---|---:|---:|---:|---:|
| current | ... | ... | ... | - |
| gate oracle | ... | ... | ... | +... |
| router oracle | ... | ... | ... | +... |
| 5-way candidate oracle | ... | ... | ... | +... |
| joint oracle | ... | ... | ... | +... |
```

**后续所有研发资源按照潜在增益最大的那一项分配。**

---

# 8. P2：质量稳定后，再做真正的 Dynamic Early Exit 提升比赛效率分

项目技术路线要求“简单样本直通、困难样本增强”，但当前 `live_inference.py::infer()` 的实际顺序大致是：

```text
primary ASR
→ TSE
→ energy ASR
→ enhanced/TSE ASR
→ SenseVoice
→ R3
→ pVAD
→ gate/router
```

即使样本明显应该拒识或 primary 已经非常确定，重模块也基本都已经跑完。

这和项目原本的“动态路由”并不一致，而且官方还有约 20% 效率评分。

## 8.1 不要直接凭规则跳模型

正确做法是先让当前完整 champion 当 teacher。

在 validation 上记录完整系统每条样本：

```text
final accept/reject
final router action
final recognition_text
gate margin
各候选 agreement
各阶段耗时
```

然后寻找**能高置信复现 teacher 决策**的 early-exit 条件。

## 8.2 推荐三级 cascade

### Stage 0：廉价身份/声学判断

```text
wake + command
→ pVAD / speaker similarity / cheap audio features
```

仅对“极高置信非主人”做 early reject。

验收要求应非常保守：validation 上几乎不新增 positive false reject。

### Stage 1：轻量 ASR

先跑：

```text
primary + SenseVoice
```

如果：

```text
两路高度一致
+ gate/presence 高置信
+ teacher 历史上几乎总选择 primary 或 sensevoice
```

则直接输出，跳过 TSE / energy / R3。

### Stage 2：完整困难支路

只有真正灰区：

```text
TSE + energy + enhanced ASR + R3 + full gate/router
```

## 8.3 Early Exit 首先优化 teacher agreement，再看真实指标

先统计：

```text
early-exit coverage
tacher decision disagreement rate
text disagreement rate
平均耗时下降
P50 / P90 / P95 latency
```

再跑真实 CER/RR。

不要为了速度引入不可控质量回退。

---

# 9. 当前建议的执行顺序

严格按以下顺序，不要跳着做。

```text
R14-0  基线复现 / artifact 锁定
  ↓
R14-A  Four-way → Five-way Router
  ↓
R14-B  Candidate-specific Decoder Confidence → Router
  ↓
R14-C  Joint Calibrator 候选 + 统一 score_with_selection
  ↓
生成 Oracle Decomposition
  ↓
如果主要剩余瓶颈仍是 FRR：
R14-D  Gray-zone Utility-aware Rescue
  ↓
如果主要剩余瓶颈变成 Candidate Oracle：
再考虑新 ASR / 更强 TSE / 域适配
  ↓
质量 champion 冻结
  ↓
R14-E  Dynamic Early Exit / 效率优化
  ↓
最终 submission bundle + live/offline consistency
```

---

# 10. 每一步统一验收模板

每个实验都生成一个独立 `experiment_summary.md`，格式统一：

```markdown
# Experiment: r14_xxx

## 只改了什么
- ...

## 没改什么
- gate 保持 v2
- ASR 权重不变
- threshold selection 规则不变

## Train OOF
- router MAE: ...
- router regret: ...
- gate AUC: ...

## Validation
- CER: ...
- RR: ...
- Overall: ...
- FR count: ...
- FA count: ...
- accepted-positive CER: ...

## Robustness
- raw RR floor: PASS/FAIL
- bootstrap RR p05: ...

## 与 champion 差异
- ΔCER: ...
- ΔRR: ...
- ΔOverall: ...

## 决策
ADOPT / REJECT

## 原因
...
```

---

# 11. 代码质量要求

后续 AI 修改时同时满足：

1. **不要复制一份评测逻辑到 live inference。** 尽量让 offline / live 调同一个公共函数。
2. 任何新 feature schema 必须有 digest / fail-closed 检查。
3. 老 artifact 与新 schema 不兼容时必须明确报错，不能静默补错位字段。
4. 新增 action 后，序列化 bundle 必须记录 action order。
5. 新模型/新选择必须有 `pytest`。
6. live/offline 至少抽边界样本做逐条一致性验证。
7. 所有实验结果写文件，不允许只在终端看一次后口头判断。
8. 不得使用 Dataset A / internal labels 训练 ASR 本体。

---

# 12. 最重要的停止条件

后续 AI 不要无限试验。

出现以下情况应停止当前方向：

### Five-way router

如果：

```text
SenseVoice 被正常加入
但 OOF router regret 不降
且 validation Overall 不升
```

则停止继续围绕 action order 调参，进入 router quality features。

### Router confidence

如果：

```text
train OOF 无改善
```

则停止，不允许通过反复换 10 个 feature subset 去“碰 validation”。

### Gray-zone rescue

如果：

```text
救回 false reject 的同时，RR bootstrap floor 守不住
```

则否决，不允许放松 RR 地板。

### 决策侧整体

如果 oracle decomposition 显示：

```text
router oracle + gate oracle 的剩余潜在增益已经很小
```

则停止 gate/router 调参，转向 candidate quality（ASR/TSE/域适配）。

---

# 13. 本轮预期的真正“突破口”总结

不要把目标理解为“找一个神奇参数把 0.78 调成 0.80”。

真正要做的是把当前系统拆成三个可独立优化的决策：

```text
1. Presence：该不该接受？
2. Routing：接受后哪一路文本最好？
3. Compute：这条样本值得跑多少计算？
```

对应本轮研发：

```text
Presence  → Gray-zone utility-aware rescue
Routing   → Five-way + candidate confidence / ranking
Compute   → teacher-guided dynamic early exit
```

其中**第一刀必须是 Five-way Router**，因为它属于当前代码中已经存在、证据明确、但尚未兑现的候选价值；随后再决定 0.80 的主要增量来自 router 还是 false-reject rescue。

如果后续 AI 要直接开始写代码，请先完成 **R14-0 + R14-A**，跑出完整对比报告后再继续 R14-B，避免一次改动过多导致无法归因。
