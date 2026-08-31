# Speaker gate 验证重置与后续执行边界

## 当前结论

截至 2026-08-31，HI-MIA 多麦克风双阈值 gate、MAGICDATA 外部迁移检查和 RIRS 条件增强均已执行。现阶段结论是：**开发产物有效，但不允许晋级主推理链路**。

原因不是实现失败，而是两项独立门禁未满足：

1. HI-MIA test 已用于 mic 04/15 风险识别与 v3 迭代，不能再作为新策略的正式晋级证据。
2. MAGICDATA 原始外部 holdout 已被执行并观察；其后进行的 MAGICDATA 域适配只能作为开发实验，不能重新包装成 fresh holdout。

## 已执行流程

| 阶段 | 数据边界 | 结果 | 结论 |
|---|---|---:|---|
| HI-MIA v3 冻结 | HI-MIA dev/test | Overall coverage 68.42%，decided accuracy 99.25%，cFAR 0.58%，cFRR 0.45% | 历史回归基线；test 已消耗 |
| metadata-free 内层 CV | HI-MIA dev，5-fold speaker-disjoint | `raw_quality`：coverage 76.78%，decided accuracy 99.00%，cFAR 0.77%，cFRR 0.78% | 可进入一次外部评估 |
| 锁定外部评估 | MAGICDATA + RIRS，4,800 trials | coverage 82.83%，decided accuracy 93.31%，cFAR 10.96%，cFRR 0.13% | **FAIL**；HI-MIA 原始 cosine 阈值不可跨语料迁移 |
| MAGICDATA 域适配 | train/validation/test 原官方 speaker split | validation coverage 73.89%，cFAR 0%，cFRR 0.28%；development audit coverage 70.69%，cFAR 0%，cFRR 0.28% | 仅开发证据，不可晋级 |
| 独立产物校验 | manifests、hash、split、pair、decision、metrics | `PASS` | 只证明产物一致性 |

MAGICDATA development audit 中，`noise_10db`、`noise_5db`、`real_rir_noise_5db` 没有同时达到每条件 coverage ≥65%、cFAR ≤1%、cFRR ≤1%。其中 `real_rir_noise_5db` coverage 为 50.83%，cFRR 为 1.67%。因此即使忽略 holdout 已消耗问题，也不能按当前条件门槛晋级。

## 灰区困难样本路由

双阈值的开区间始终保留为 `route`。已新增 fail-closed 路由契约：

- 主 gate 的 `accept`/`reject` 原样通过；
- 灰区在没有二级 resolver 时继续输出 `route`；
- 二级 resolver 只有在全新 holdout 上通过 cFAR/cFRR 门槛并明确标记 `PASS` 后，才可将灰区改成 `accept` 或 `reject`；
- 已观察、污染、失败或缺失的证据不能覆盖灰区。

当前没有合格二级 resolver，所以不在 MAGICDATA public_test 上继续训练困难样本路由，也不改主系统推理逻辑。

## 下一次正式验证所需数据

下一步需要一份从未参与训练、阈值选择、错误分析或候选筛选的新音频集。优先选择以下任一方案：

### 方案 A：补全现有 AISHELL-1

当前 `data/raw_public/aishell_1/` 只有 `resource_aishell`、词典、speaker 信息和资源压缩包，没有语音与 transcript。若已有完整数据，可按官方层级放入：

```text
data/raw_public/aishell_1/
├── data_aishell/
│   ├── wav/
│   │   ├── train/
│   │   ├── dev/
│   │   └── test/
│   └── transcript/
│       └── aishell_transcript_v0.8.txt
└── resource_aishell/
```

保留官方文件名、speaker ID、目录和 transcript，不移动到 `datasetA`，也不修改 raw data。

### 方案 B：提供新的私有 holdout

建议至少 12–20 名从未出现过的 speaker，每名 speaker：

- 5 条 enrollment 音频，来自独立 session；
- 至少 30 条 target 测试音频；
- 对应构造至少 30 条 non-target trial；
- 覆盖近场、远场、不同设备、安静、噪声和混响；
- 16 kHz、单声道 WAV，保留原始文件不改名。

若要在某个条件、某个类别中以“零观测错误”证明 95% 单侧二项置信上界不高于 1%，至少需要 299 个 trial。考虑同 speaker 内样本并非完全独立，实际设计应优先增加 speaker、session 和设备数量，而不是只重复同一人的录音。

建议新数据放在独立入口，例如 `data/raw_holdout/sv_fresh_v1/`，不要放进 `dataset/datasetA/` 或混入 `data/raw_public/` 的现有公开数据。统一索引仍写入 `data/manifests/`，增强音频仍写入 `data/synthetic/`。

## 收到新数据后的锁定流程

1. 只做 inventory 和 manifest 校验，不查看 gate 错误标签。
2. 冻结 speaker/session/device/distance 划分及 SHA-256。
3. 用已经锁定的候选执行一次评估，不调阈值。
4. 同时检查总体与每条件 cFAR ≤1%、cFRR ≤1%、coverage ≥65%。
5. 只有 gate 通过后，才在独立 development split 训练二级灰区 resolver，并再用另一份未见 split 做一次锁定评估。
6. 通过后再评估 RR、CER、Overall，最后决定是否接入主推理链路。

## 可复现入口

```bash
.venv-mac/bin/python scripts/validate_magicdata_sv_external.py
.venv-mac/bin/python scripts/validate_magicdata_sv_domain_adapt.py
.venv-mac/bin/python -m pytest -q \
  tests/test_magicdata_sv_validation.py \
  tests/test_sv_difficult_router.py
```

对应校验报告为 `output/magicdata_sv_domain_adapt_v1/validation_report.json`。整个流程未下载模型或数据，未使用或修改 `dataset/datasetA/`，未修改 `data/raw_public/`，也未改变现有主系统推理逻辑。
