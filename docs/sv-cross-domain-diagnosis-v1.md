# SV 跨域 cFAR 诊断、窗口消融与轻量校准 v1

## 执行边界

本轮固定原 WeSpeaker Chinese ResNet34 speaker encoder，不增加 TSE、BSS、SepReformer 或大型模型。所有 MAGICDATA 结果均来自已经观察过的数据，只能用于 diagnosis/development，不能用于 promotion。`dataset/datasetA/` 未使用，主推理逻辑未修改。

正式六条件沿用项目已有定义：`clean`、`noise_10db`、`noise_5db`、`real_rir`、`real_rir_noise_5db`、`simulated_rir`。没有把既有 `simulated_rir` 改名，也没有临时加入 `real_rir_noise_10db` 来改变协议。

## Fresh Holdout 审计

当前磁盘没有满足 speaker、utterance、noise、RIR 四重独立的 Fresh Holdout：

| 独立性 | 是否满足 | 证据 |
|---|---:|---|
| speaker independent | 否 | MAGICDATA 本地 20 名 speaker 已全部被观察；HI-MIA dev/test 均已消耗；AISHELL-1 WAV 数为 0 |
| utterance independent | 否 | 没有来自全新 speaker/session 的本地原始 utterance |
| noise independent | 是 | 36 个可直接使用的 background noise 中尚余 28 个未使用 |
| RIR independent | 是 | 38 个可直接使用的 real RIR 尚余 30 个；60,000 个 simulated RIR 尚余 59,992 个 |

因此未生成 Fresh Holdout manifest，审计状态为：

```text
BLOCKED_FRESH_HOLDOUT_DATA_INSUFFICIENT
```

缺少的是：未观察 speaker 的音频、这些 speaker 的未观察原始 utterance，以及独立 enrollment session。只有更多 RIR/noise 不能解决 speaker/utterance 泄漏。

## 10.96% cFAR 的直接归因

锁定外部评估共有 2,400 个 nontarget trial，263 个 false accept，即 cFAR 10.958%。逐样本表完整保留 global/window/VAD/质量/增强资产/阈值字段。

| 条件 | False accepts / nontarget | cFAR |
|---|---:|---:|
| clean | 61 / 400 | 15.25% |
| noise_10db | 38 / 400 | 9.50% |
| noise_5db | 34 / 400 | 8.50% |
| real_rir | 53 / 400 | 13.25% |
| real_rir_noise_5db | 20 / 400 | 5.00% |
| simulated_rir | 57 / 400 | 14.25% |

直接原因是 HI-MIA 开发域阈值迁移后低于 MAGICDATA nontarget 的右尾：2,327/2,400 个外部 nontarget 使用的 high threshold 为 0.400381，其中 235 个被错误接受；另 69 个使用 0.405179，其中 27 个被错误接受。MAGICDATA clean、real RIR、simulated RIR nontarget 的 p95 分别为 0.4940、0.4648、0.4755，均明显高于约 0.40 的迁移阈值。

这解释了为什么 HI-MIA development 能满足 cFAR 门槛，而真正跨语料评估达到 10.96%。MAGICDATA 域适配的 high threshold 提升到 0.583253 后，开发 audit cFAR 才降到 0%；两个结果使用的校准域和阈值不同，并不矛盾。

但问题不只是 threshold：统一阈值提高到 0.530792 才能把总体 FAR 压到 1%，此时总体 FRR 已为 14.21%，`real_rir_noise_5db` FRR 为 42.50%。这是 target/nontarget 分布在强退化条件下缺乏共同安全间隔的证据。

辅助归因结果：

- clean + real/simulated RIR 占 171/263 个 false accept；强噪声不是 false accept 的主要来源。
- `real_rir_noise_5db` 主要压低 target score，是 FRR/worst-condition 的来源。
- 低 VAD coverage 组的 FA 率为 9.85%，非低 VAD 组为 12.13%；没有证据表明低 VAD 是本轮 cFAR 主因。
- isolated window-max spike 组的 FA 率为 10.22%，其余为 11.07%；没有 false-accept 富集。
- 23/263 个 false accept 同时具有 window-max spike flag，但 flag 仅作诊断，不被误写为最终因果类型。

结论：主要是 **跨语料 calibration shift + speaker-specific nontarget tail**；强 RIR+5 dB noise 进一步造成 target separability 下降。不是单纯的 window-max、短语音或 VAD 问题。

## Global / Window 聚合消融

窗口协议在实验前冻结为 1.5 s window、0.75 s hop、最短 0.5 s；使用能量 VAD 过滤 coverage <30% 的窗口。共补算 2,400 条音频、15,232 个窗口 embedding，encoder 和 frontend 与原 global score 完整重放一致。

阈值只用 `public_train` 拟合；下表是已观察 `public_test` development audit，不能用于 promotion。

| 聚合 | low / high | coverage | cFAR | cFRR | worst condition（coverage / cFAR / cFRR） | embedding forwards |
|---|---:|---:|---:|---:|---|---:|
| Global only | 0.2841 / 0.5833 | 71.81% | 0% | 0.56% | real_rir_noise_5db（56.67% / 0% / 3.33%） | 1.00× |
| Window max | 0.2869 / 0.5620 | 71.39% | 0% | 0.28% | real_rir_noise_5db（60.00% / 0% / 1.67%） | 6.31× |
| Window mean | 0.2314 / 0.5098 | 68.61% | 0% | 1.11% | real_rir_noise_5db（57.50% / 0% / 6.67%） | 6.31× |
| Window median | 0.2153 / 0.5212 | 66.67% | 0% | 0.83% | real_rir_noise_5db（57.50% / 0% / 5.00%） | 6.31× |
| Window top-k robust mean | 0.2069 / 0.5123 | 65.42% | 0% | 0.56% | real_rir_noise_5db（53.33% / 0% / 3.33%） | 6.31× |
| Global + Window median | 0.2921 / 0.5485 | 73.33% | 0% | 0.56% | real_rir_noise_5db（58.33% / 0% / 3.33%） | 7.31× |

六种方案均未通过六条件门槛。Window max 没有造成原 cFAR，因为原 gate 根本未使用 window max；把它作为新聚合后也不能满足最差条件。Global only 仍是当前最合理的轻量基准，窗口计算带来约 6.31–7.31 倍 embedding forward 数，却没有稳定通过。

每个候选的 validation/public_test、combined/六条件、binary FAR/FRR 和 dual cFAR/cFRR 完整值位于 `aggregation_ablation.csv` 和 `summary.json`。

## Threshold sweep 与 Pareto

对原 external global similarity 执行统一 binary threshold sweep，并导出每个条件的 ROC/DET 与 cFAR–cFRR Pareto 数据。

| 约束点 | threshold | 总体 cFAR | 总体 cFRR | worst condition |
|---|---:|---:|---:|---|
| cFAR ≤1% 的最小 cFRR 点 | 0.530792 | 1.00% | 14.21% | real_rir_noise_5db：FRR 42.50% |
| cFRR ≤1% 的最小 cFAR 点 | 0.315130 | 22.88% | 1.00% | clean：FAR 31.00% |

不存在六条件同时满足 FAR≤1%、FRR≤1% 的统一阈值。因此不能通过小幅提高阈值解决；继续在这批已观察数据上寻找“最优阈值”没有晋级意义。

## Lightweight calibration

固定聚合和阈值均失败后，按协议只用 `public_train` 拟合一次 Logistic Regression。特征为：global similarity、window median/p25/std、valid-window ratio、VAD coverage、speech duration、SNR proxy。没有使用 overlap score，因为本次外部链路没有可靠 overlap 输出。

### Validation 六条件

| 条件 | coverage | cFAR | cFRR |
|---|---:|---:|---:|
| clean | 86.67% | 0% | 0% |
| noise_10db | 80.00% | 0% | 0% |
| noise_5db | 77.50% | 0% | 0% |
| real_rir | 82.50% | 0% | 0% |
| real_rir_noise_5db | 80.83% | 0% | 13.33% |
| simulated_rir | 85.83% | 0% | 1.67% |
| combined | 82.22% | 0% | 2.50% |

Validation 明确失败。已观察 public_test audit 的 combined coverage/cFAR/cFRR 为 80.69%/0%/0.28%，但不能越过 validation 失败，也不能作为 Fresh Holdout 证据。Calibration 说明质量特征有一定路由价值，却没有稳定解决 `real_rir_noise_5db` 的 target separability。

## 安全能力门

灰区解锁已从普通字段检查加强为 sealed capability：只有 schema 正确、manifest frozen、leakage audit PASS、六条件 PASS、Fresh Holdout PASS 且 SHA-256 seal 匹配的验证报告，才能构造 secondary capability。普通 dataclass 字段、config、CLI 风格参数、环境变量或 debug 名称均不能解锁。

当前：

```text
promotion_status = BLOCKED_FRESH_HOLDOUT_REQUIRED
secondary_resolver_unlock_allowed = false
grey_zone.final_decision = route
```

## 产物

- `output/sv_fresh_holdout_audit_v1/audit_report.json`
- `output/sv_cross_domain_diagnosis_v1/external_scores_enriched.csv`
- `output/sv_cross_domain_diagnosis_v1/false_accept_attribution.csv`
- `output/sv_cross_domain_diagnosis_v1/attribution_groups.csv`
- `output/sv_cross_domain_diagnosis_v1/score_distributions.csv`
- `output/sv_cross_domain_diagnosis_v1/roc_det.csv`
- `output/sv_cross_domain_diagnosis_v1/aggregation_ablation.csv`
- `output/sv_cross_domain_diagnosis_v1/threshold_sweep.csv`
- `output/sv_cross_domain_diagnosis_v1/cfar_cfrr_pareto.csv`
- `output/sv_cross_domain_diagnosis_v1/summary.json`
- `output/sv_cross_domain_diagnosis_v1/validation_report.json`
- `output/sv_lightweight_calibration_v1/calibrator.json`
- `output/sv_lightweight_calibration_v1/scores.csv`
- `output/sv_lightweight_calibration_v1/summary.json`

## 最终结论与下一步

```text
BLOCKED_FRESH_HOLDOUT_REQUIRED
```

最值得做的后续实验：

1. 提供新的 speaker/session/utterance 音频，配合当前尚未使用的 noise/RIR 构造并冻结真正四重独立 holdout。
2. 在 development 上做 speaker-specific cohort/score normalization 的单变量实验，重点压制 clean/real/simulated RIR 的 nontarget 右尾；不再微调当前 MAGICDATA public_test。
3. 针对 `real_rir_noise_5db` 做 enrollment 多 session/多条件 centroid 或质量感知 score normalization，目标是恢复 target separability，而不是继续提高统一阈值。
