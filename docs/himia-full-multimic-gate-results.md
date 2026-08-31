# HI-MIA 16 麦克风双阈值 Gate 全量验证

## 结论

数据与路由产物完整性校验通过，但当前 gate 不应直接晋级为所有麦克风都满足 1% confident error 的线上策略。双阈值在总体上将已决样本准确率提到 **98.56%**，代价是将 **27.27%** 样本路由到困难样本处理器。

`trials_1m` 泛化较好，但 `trials_mic` 的 confident FAR/FRR 分别为 1.58%/1.29%，超过 dev 设定的 1% 目标。因此当前产物定位是“已验证的困难样本路由基线”，不是已可上线的最终 gate。

## 验证设计

- 冻结本地 WeSpeaker Chinese ResNet34，全程离线，没有下载新模型。
- 仅用 HI-MIA dev 校准阈值，test 不参与选择。
- 对 `trials_mic` / `trials_1m` 与 16 路麦克风的 32 个组合分别锁定单阈值、拒绝阈值和接受阈值。
- 中间开区间 `low < score < high` 始终输出 `route`；边界点分别归入 `reject` 和 `accept`。
- 覆盖 181,962 条唯一音频：16,842 条 dev 音频、165,120 条 test 音频。
- dev 校准 64,512 对；test 全量 450,016 对。

## 全量结果

| 协议 | 单阈值 FAR | 单阈值 FRR | 单阈值 Accuracy | 灰区率 | 已决覆盖率 | 已决 Accuracy | Confident FAR | Confident FRR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `trials_1m` | 4.08% | 9.99% | 92.97% | 31.03% | 68.97% | 99.03% | 0.36% | 0.98% |
| `trials_mic` | 7.31% | 6.55% | 93.07% | 23.51% | 76.49% | 98.13% | 1.58% | 1.29% |
| 总体 | 5.69% | 8.27% | 93.02% | 27.27% | 72.73% | 98.56% | 0.97% | 1.13% |

总体决策分布为：164,219 条 `accept`、163,095 条 `reject`、122,702 条 `route`。

## 麦克风风险

- 32 个协议/麦克风组中，只有 10 组在 test 上同时满足 confident FAR 和 FRR 均不高于 1%；均来自 `trials_1m`。
- `trials_1m` 通过 10/16 组；`trials_mic` 通过 0/16 组。
- 最高灰区率：`trials_1m`, mic 12，36.30%。
- 最高 confident FAR：`trials_mic`, mic 15，2.26%。
- 最高 confident FRR 与最低已决准确率：`trials_mic`, mic 04，2.16% / 97.36%。

这说明 dev 上的 1% 约束是校准目标，不是未见 test 上的统计保证。后续优先处理 `trials_mic` 的跨设备/跨距离分布偏移，并对 mic 04、15 做针对性误差分析。

## 灰区路由合约

[`gray_zone_routes.csv`](../output/public_himia_sv_full_multimic_v1/gray_zone_routes.csv) 是 [`test_scores.csv`](../output/public_himia_sv_full_multimic_v1/test_scores.csv) 中所有且仅有 `low_threshold < cosine_score < high_threshold` 的行。每行保留协议、麦克风、注册/测试引用、speaker、官方标签、分数、锁定阈值和路由原因，可直接作为后续强 SV、多注册融合或 ASR 一致性处理器的输入清单。

独立验证器已确认：产物 hash、trial ID 唯一性、阈值锁定、决策互斥完备、灰区严格开区间、路由清单精确子集和 test 未参与阈值选择，全部通过。

## 复现

```bash
MODELSCOPE_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
  .venv-mac/bin/python scripts/run_himia_sv_full_multimic.py

PYTHONDONTWRITEBYTECODE=1 \
  .venv-mac/bin/python scripts/validate_himia_sv_full_artifacts.py
```

本次没有使用或修改 `dataset/datasetA/`，没有改动原始 HI-MIA 数据，也没有更改现有主系统推理逻辑。
