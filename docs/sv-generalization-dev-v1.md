# SV 轻量跨域泛化开发实验 v1

## 结论

本轮不具备晋级条件。在 `public_validation` 上锁定的
`diverse5_mean + raw` 虽然六条件数值通过，但在随后仅执行一次的已消耗
`public_test` audit 上，`real_rir_noise_5db` 的 coverage 为 62.50%，
cFRR 为 5.00%，同时违反 coverage >= 65% 和 cFRR <= 1% 门槛。

当前状态严格保持为：

```text
BLOCKED_FRESH_HOLDOUT_REQUIRED
secondary_resolver_unlock_allowed = false
```

`public_test` 是已消耗的 development audit，不是 Fresh Holdout；它可以否决候选，
不能用于重新选参或宣告晋级。

## 实验边界

- 未使用 `dataset/datasetA/`。
- 未修改 speaker encoder，未下载新模型。
- 未重复已失败的 adaptive s-norm；先前 validation cFAR 为
  14.17%--16.39%。
- 阈值只在 `public_train` 校准，候选只由 `public_validation` 选择。
- 锁定候选及 enrollment manifest 哈希后，才读取 `public_test` 标签做
  一次 audit。
- 所有灰区结果仍为 `route`，本实验不提供 capability unlock 证据。

## Enrollment 构造与泄漏审计

在 MAGICDATA 20 个当前开发 speaker 中，对每人构造：

| scheme | 每人条数 | 总条数 | 方法 |
|---|---:|---:|---|
| frozen5 | 5 | 100 | 现有 enrollment |
| diverse5 | 5 | 100 | 跨日期确定性 round-robin |
| diverse10 | 10 | 200 | 跨日期确定性 round-robin |

共产生 400 条 enrollment 索引。独立校验确认：

- enrollment 与全部 pair 的 test utterance ID 交集为 0；
- speaker ID、路径、split 和 session date 均可回溯到原 MAGICDATA manifest；
- 720 条 audit 记录与冻结的 `public_test` 六条件行集完全相等；
- 10/20 个 speaker 的 `diverse10` 在当前可用样本中实际覆盖了多个
  录音日期。

这些检查只证明当前 development 实验的 utterance 隔离，不能替代
speaker-independent Fresh Holdout。

## Enrollment 消融（public_validation）

| enrollment | coverage | cFAR | cFRR | worst condition | worst coverage | worst cFRR | 六条件 |
|---|---:|---:|---:|---|---:|---:|---|
| frozen5 mean | 75.69% | 0.00% | 1.11% | real RIR + noise 5 dB | 68.33% | 6.67% | FAIL |
| diverse5 mean | 77.78% | 0.00% | 0.00% | simulated RIR | 80.83% | 0.00% | PASS |
| diverse10 mean | 79.44% | 0.00% | 1.39% | real RIR + noise 5 dB | 74.17% | 8.33% | FAIL |
| diverse10 trimmed | 77.36% | 0.00% | 1.11% | real RIR + noise 5 dB | 75.00% | 6.67% | FAIL |
| diverse10 session-balanced | 78.19% | 0.00% | 1.39% | real RIR + noise 5 dB | 71.67% | 8.33% | FAIL |

`diverse5` 优于简单增加到 10 条。当 enrollment 数增加时，强噪声目标分数
尾部反而造成更高 confident FRR，说明“更多 enrollment 必然更好”在当前域
不成立。

## Cohort 尾部分数归一化消融（public_validation）

| score | coverage | cFAR | cFRR | worst condition | 六条件 |
|---|---:|---:|---:|---|---|
| raw | 77.78% | 0.00% | 0.00% | simulated RIR | PASS |
| cohort top-3 residual | 74.72% | 0.00% | 0.00% | simulated RIR | PASS |
| cohort max margin | 71.94% | 0.28% | 0.00% | clean（cFAR 1.67%） | FAIL |

cohort 归一化没有改善 validation：top-3 residual 损失 3.06 个百分点
coverage，max margin 则引入 confident false accept。因此保留原始 cosine 分数。

## 锁定候选

```text
enrollment = diverse5_mean
score = raw
low_reject_threshold = 0.2862261534
high_accept_threshold = 0.5791826248
```

Validation 合并指标：coverage 77.78%，cFAR 0.00%，cFRR 0.00%。

## 已消耗 development audit

| condition | coverage | cFAR | cFRR | gate |
|---|---:|---:|---:|---|
| clean | 71.67% | 0.00% | 0.00% | PASS |
| noise 10 dB | 75.00% | 0.00% | 0.00% | PASS |
| noise 5 dB | 70.83% | 0.00% | 0.00% | PASS |
| real RIR | 80.83% | 0.00% | 0.00% | PASS |
| real RIR + noise 5 dB | 62.50% | 0.00% | 5.00% | FAIL |
| simulated RIR | 76.67% | 0.00% | 0.00% | PASS |
| combined | 72.92% | 0.00% | 0.83% | FAIL（存在单条件失败） |

这一结果说明，跨日期 enrollment 能抑制当前 confident false accept，但没有解决
real RIR + 5 dB 强噪声下的 owner 分数下沉。问题已从单一的 cFAR 尾部变成
“安全拒识和 owner 覆盖率之间的跨域可分性”，不应继续用同一 validation/audit
反复微调阈值。

## 产物与复现

主要产物位于 `output/sv_generalization_dev_v1/`：

- `enrollment_manifest.csv`
- `enrollment_embedding_shards/`
- `selection_summary.json`
- `locked_candidate.json`
- `audit_scores.csv`
- `summary.json`
- `validation_report.json`

独立校验：

```bash
.venv-mac/bin/python scripts/validate_sv_generalization_dev.py
```

当前校验结果为 `artifact_validation = PASS`。这只代表行集、决策、哈希和安全
边界可复现，不代表性能 PASS。

## 下一步

1. 停止使用已消耗的 MAGICDATA `public_test` 继续选参。
2. 补充与当前 20 人无交集的 owner/non-owner speaker，并冻结 speaker、utterance、
   noise 和 RIR 四重独立的 Fresh Holdout。
3. 在 Fresh Holdout 上只比较已锁定的现行基线与
   `diverse5_mean + raw`；不重新校准阈值，不回流标签。
