# 项目现状与下一步计划（截至 2026-08-28）

> **R15-B 更新(2026-08-29)**:Whisper 六路联合 router 失败后,定位到全局
> `CANDIDATE_ACTIONS` 还隐式扩容了 E0/gate schema,导致 R15-A 的“gate 不动”前提不成立。
> 现已将 gate 永久冻结为 R14 五路,并在五路 champion 之后增加专用
> selective Whisper override。Train OOF 净省 101 个字符,group-bootstrap p05=+54;
> validation CER **0.413669→0.410072**,RR 0.971429 不变,Overall
> **0.778880→0.780678**,R15-B 已 ADOPT 为新 champion。Internal-test 未读取。

> **一句话现状**：R12 流水线已在本机（macOS/CPU）从零完整重建并跑通"冻结划分 → 全量特征 → 冻结选择 → 一次性内部测试"协议；
> 通过两个已采纳的决策侧改进，内部测试 Overall 从 **0.7361 提升到 0.7434**。
> R13 特征工程（E4 ASR 置信度 / E5 说话人相似度）两轮验收**未过线**（详见 `docs/r13/extra-features-negative-result.md`），
> **v2 仍是 champion**，方向转打包收尾。
>
> **R14 更新(2026-08-28)**:按 `R14_Overall突破与后续修改实施说明.md` 完成 R14-0 基线锁定
> (`output/r14_baseline_replay/`,逐位复现 v2=0.7702)与 **R14-A Five-way Router**:
> `ROUTER_ACTIONS` 扩为五路(+sensevoice),gate 不动,validation Overall **0.7702 → 0.7789**、
> CER 0.4309 → 0.4137、RR/FR/FA 不变、RR 双地板 PASS,已 ADOPT 冻结
> (`output/r14_fiveway_router/`,含 experiment_summary.md 与 router 诊断)。
> v2 保留为回退版本;旧 4 路 bundle 在新代码下加载会 fail-closed 报错(设计行为)。
>
> **R14-B + Oracle(2026-08-28 续)**:**decoder confidence → router 已执行并否决**
> (`output/r14_router_conf/`):train OOF 微改善(regret 0.0400→0.0388)获准进 validation,
> 但 validation Overall 0.7717 < champion 0.7789(CER +0.0144,r3 误选膨胀),判 REJECT,
> 方向关闭不再复测;conf 通路(`--router-confidence-features`)留作基建但默认关。
> **Oracle Decomposition**(`output/r14_oracle_decomposition/`,r14a champion 上):
> gate oracle 0.8183(+0.0395)> router oracle 0.7987(+0.0198),joint/候选天花板 **0.8442**
> 高于 0.80/0.83 目标 → 剩余增益主要在 **gate 侧的 43 个误拒**。
>
> **R14-D(2026-08-28 终)**:**gray-zone utility-aware rescue 已执行并否决**
> (`output/r14_grayzone_rescue/`,含 experiment_summary.md):utility 目标(Overall 边际)+
> OOF 防泄漏 + delta 网格 {0.02..0.08},四个 delta 全部撞 RR 双地板(delta 0.02 仅多放 1 个 FA
> RR 就掉到 0.9571;0.06 的 Overall 0.7794 刚超 champion 但 RR 0.9286),按 §12 关闭,RR 地板未放松。
> CER 单调下降(0.4137→0.3698)证明 utility 目标有效,败因是**灰区正负在当前特征空间不可分**。
> R13/R14-B/R14-D 三连否决合并结论:extra 特征族在决策侧三处(gate/router/rescue)均无增益,
> 43 个 FR 不可判别,gate oracle +0.0395 的兑现需要新判别维度。
> **决策侧实验收官,champion = r14_fiveway_router(0.778880),全量测试 1064 绿。**
> 剩余路径:R14-C(低成本待办,joint calibrator + 统一 score_with_selection)/
> 候选质量(更强 ASR/域适配,抬升 0.8442 天花板)/ 打包收尾(P1 Docker)。

---

## 1. 先弄懂评分：我们在优化什么

官方分：`Overall = ((1 − CER) + RR) / 2`（CER 正样本字错误率占 40%，RR 负样本拒识率占 40%，另有效率分约 20%）。

关键换算（记住这一个数字就够）：

| 若 RR 保持 | 要到 Overall 0.83 需要 CER |
|---|---|
| ≈ 0.97 | **≤ 0.31** |

我们当前内部测试 CER = **0.4845**。所以任务本质是：**在拒识纪律一毫米不放松的前提下，把 CER 再压掉约 0.17**。
拆开看 CER 的构成，最大单项是"正样本被门控误拒造成的整句删除"——基线时误拒率 31.9%，已压到 19.6%，仍有下降空间。

## 2. 当前成绩单（本机重建 `r12_dataa_augmented_internal_mac1`）

| 实验 | validation Overall | internal_test Overall | 备注 |
|---|---:|---:|---|
| 基线（原始决策代码） | 0.7494 | 0.7361 | CER 0.4993 / RR 0.9714 / FRR 31.9% |
| 杠杆1+2（四路文本+权重网格） | 0.7681 | 0.7434 | FRR 19.6% |
| **v2（VAD+SenseVoice 五路）** | **0.7702** | 未读（纪律保留） | CER 0.4309 / thr 0.3273 / w 0.25 |

**v2 误差分解**（validation 冻结选点）：被接受正样本 CER 已降至 **0.2848**；
残余瓶颈是 **误拒 20.9%（43/206）**，且其 gate 分数（中位 0.277）与负样本最高分段完全重叠——
这是特征可分性上限，靠调参无法突破，需要新的判别特征维度（ASR 置信度/唤醒-命令相似度序列等）。

已采纳的改动（都在 git 工作区，尚未 commit）：

| 文件 | 改动 |
|---|---|
| `xh202615/r12_text_presence.py` | presence 模型输入从 2 路文本扩为 4 路（primary/r3/energy/tse）|
| `xh202615/r12_calibrated_gate.py` | 文本融合权重从硬编码 0.5 改为五档选优网格（自动选中 w=0.25）|
| `scripts/r12_strict_holdout.py` 等 | 校验逻辑适配网格语义 |
| `xh202615/artifact_publish.py`、`pvad_cache.py` 及 6 个测试文件 | 修复 19 个上游红测（Windows-only 注入点、硬编码路径等），现全量 **1017 通过 / 0 失败** |
| `scripts/build_local_group_manifest.py`（新增）| 分组清单替代生成器（原 wake-component 清单未随数据包提供）|

已被 validation **否决**的方案（留档防复测浪费，详见 `mac1-rebuild-and-levers-report.md` §4）：
私有频次热词第三路、smart-cleanup。

## 3. 新探针结果（决定下一步方向的关键证据）

在 validation 正样本上做的两个小实验：

| 探针 | 单路 CER | 对比现有主路 0.4072 | 结论 |
|---|---:|---:|---|
| **VAD+标点开启**的解码 | **0.3964** | −0.011 | 有效：无 VAD 时解码器会产出"新闻联播式幻觉长文本" |
| **SenseVoice** 异构模型 | **0.3871** | −0.020 | **最强单路**，且在 **18%（38/206）** 的正样本上独占最优 |

这两条证据说明：之前四路候选 oracle 天花板低（本地只有 0.373），是因为候选太同质（全是 Paraformer 变体）。
把 SenseVoice 作为第五路加入候选集 + 全链路上 VAD，是当前理论收益最大的组合拳。

## 4. 进行中/中断的事情（接手必读）

1. **三路 VAD 版全量解码中断**：目标产物 `output/r12_dataa_augmented_internal_mac1/sources_v2/{primary,energy,tse_asr}_raw.jsonl`
   目前是空文件。根因已查明：编排脚本用 4 并发 × 每进程加载 ASR+VAD+标点三个模型，16GB 内存压力下 worker 被
   静默杀掉（日志无异常栈）。**单进程已验证完全正常**。→ 重启时把 `-P 4` 改成 `-P 2` 即可（脚本在
   `output/r12_dataa_augmented_internal_mac1/tmp/run_vad_decode.sh`，已完成的部分会因 `--resume` 自动跳过）。
2. **五路候选 schema 扩展**：只完成了触点调研，**代码尚未改动**。需要改的点：
   - `xh202615/r10_selector.py`：`CANDIDATE_ACTIONS` 加 `"sensevoice"`；`CandidateRow` 加带默认值的
     `sensevoice_text` 字段（保持旧调用兼容）；`texts` 属性加映射；装配函数加可选参数
   - `scripts/r11_pvad_oracle_oof.py::load_canonical_rows`：canonical 列改为可选缺失（旧产物可继续加载）
   - `xh202615/r12_dataa_canonical.py`：行字典加 `sensevoice_text` 键并入 digest；CLI 加 `--sensevoice-asr`
   - `xh202615/r12_text_presence.py`：`_INPUT_FIELDS` 加入第 5 路
   - 受影响的固定断言型测试需同步更新
3. **SenseVoice 全量解码**：探针已过，全量 4414 行未启动（排在五路扩展完成后和 VAD 解码一起排队）。
4. **打包工程（Docker 提交物）**：完全未开始。前置依赖见 P1。

## 5. 下一步路线图

### P0 —— 把 validation Overall 推上 0.80（预计一个工作日内）

按顺序执行，每步都有明确的验收标准：

| # | 动作 | 验收标准 |
|---|---|---|
| 1 | 修好五路 schema 扩展（§4.2 清单），全量 pytest 绿 | 1017+ 全部通过 |
| 2 | 降并发重启三路 VAD 解码（改 `-P 2`） | sources_v2 三个 jsonl 各 4414 行、id 无重复 |
| 3 | SenseVoice 全量 4414 行解码（同样注意并发 ≤2） | id 全覆盖 |
| 4 | 重算 candidate_fusion（primary_vad + energy_vad）→ R3 时序头重推理 | r3_predictions v2 就绪 |
| 5 | attest ×4 + canonical v2 拼装 | join/digest 全校验通过 |
| 6 | 用现有 select 在 canonical v2 上重跑选择 | **validation Overall > 0.7681 记为有效进步** |

判断分支：若 validation ≥ 0.80 → 进入 P1 打包准备，同时用该冻结配置做一次性的 internal 确认（见 §6 纪律声明）；
若 < 0.78 → 回到决策侧找增量（LR 第三基模型、router 置信度特征都是备选项，但预期收益 < 0.01/项）。

### ✅ P1 已基本完成（2026-08-27 深夜更新）

- `xh202615/model_export.py`：SubmissionBundle 导出/加载/校验 + predict_texts；单测覆盖回环等价、篡改/损坏 fail-closed。
- `xh202615/live_inference.py`：LiveInferenceEngine 单条全链引擎（五路 ASR→TSE→pVAD→R3→冻结门控），
  带逐阶段 trace（engine.last_trace）。
- **一致性已验证**：对 id=10/1016，live 引擎判定与离线 evaluate 口径完全一致。
  调试中发现两处实质偏差并已修复：① 引擎未挂 VAD/PUNC 导致文本形态漂移污染 TF-IDF 输入；
  ② TSE 官方缓存函数对"旧合法 payload"整体复用会漏新键——live 改为逐样本独立 enrollment 缓存。
- `scripts/export_decision_bundle.py`：从 canonical_v2 + selection_artifact_v2 一键产出 `/tmp/xh_assets/decision_bundle.pkl`(7.8MB) 冒烟通过。
- `submission/` 三件套齐备：run_test.py（主办方模板合并版 + 接口实现 + 上游语法修复）、demo_run_test.sh、Dockerfile(cuda12.4-base)。

### P1 —— 剩余事项

主办方要求的形态：Linux + Docker（CUDA ≤ 12.4）、统一脚本骨架里实现两个接口、禁止运行时联网下载。

| # | 动作 | 说明 |
|---|---|---|
| 1 | **新增 `xh202615/model_export.py`**：把 router/gate/text-presence 按 evaluate 口径 refit(train+val) 后整体 pickle 到 `model/` | 当前只有摘要 digest 没有序列化本体，评测机上没有 A 标签不能重训，这是硬缺口 |
| 2 | 写 `submission/run_test.py` 实装 `load_model()/infer_model()` | 返回字符串、空串=拒识；唤醒音频要在运行时现算 enrollment（不能依赖 A 的缓存 embedding）|
| 3 | 内置一份**修复版 harness** 并上报组织方：官方下发的 `dataset/test/run_test.py` 第 187–188 行存在语法错误（`if i % 100 == 0 \n\t\tor ...:` 跨行断裂，原样必然 SyntaxError）| 我们容器内用修好的副本跑通自测 |
| 4 | Dockerfile（nvidia/cuda:12.4-base-ubuntu20.04）+ 构建期装齐全部模型资产 | FireRed/Wespeaker/Paraformer 权重全部烧进镜像 |
| 5 | 本机冒烟：拿 datasetA 当伪 B 集（去掉标签字段）端到端跑通 result.json | 输出 id 全覆盖、耗时统计合理 |
| 6 | 方案说明 PDF（方法设计+创新点）放 `doc/` | 可用文档技能生成初稿再人工润色 |

### P2 —— R13 特征工程已执行并否决（2026-08-28，详见 `docs/r13/extra-features-negative-result.md`）

- E4（SeACo 解码置信度）/ E5（唤醒-命令说话人相似度）：探针边际可分性阳性（近阈 AUC 0.65–0.73，
  解码 parity 0/113 失配），但门控接入后 **validation 0.7645（全量 94 列）/ 0.7663（top5 子集）**，均低于 v2 的 0.7702——
  train OOF 无提升，边际信息被 pvad+e0 条件性覆盖。**v2 保持 champion，勿复测**（复测前置条件见负结果文档 §4）。
- 基础设施保留且向后兼容（置信度捕获/说话人序列/extra 缓存契约/引擎条件激活），测试网 **1048 passed / 0 failed**。
- live 引擎经重构后用 `scripts/r13_live_consistency.py` 重证：8 条边界样本（含 10/1016）live == offline 逐条一致。

### P2' —— 有余力再做（预期 < 0.01）

- 效率优化：声学高置信早退跳过后两次解码（`avg_dur` 直接关系效率分）
- gate 基模型家族扩展（第三方 LR base）
- 误拒难例重加权 / 两阶段门控（R13 负结果后的下一个决策侧假设，需先给 train OOF 证据）

## 6. 纪律与风险（不可越线）

1. **internal_test 标签在本机划分下已累计读取 2 次**（baseline 与 lever12 各一次）。后续任何新配置想读第三次，
   必须是"validation 充分胜出后的提交前确认"，且不再允许据此回调任何东西。
2. **A/B 分布有差异**：所有选择只看 validation；拒绝过度贴合 A 的花招（热词整句表就是因此被否决的典型例子）。
3. RR 双地板（raw ≥ 0.95 / bootstrap p05 ≥ 0.93）永不放松来换 CER。
4. 不使用 A 标签微调 ASR 本体（主办方明确的高风险审核线）；`experimental/model.pt.ep150` 永不进提交链路。

## 7. 常用命令速查

```bash
PY=.venv-mac/bin/python
RUN=output/r12_dataa_augmented_internal_mac1

# 重启 VAD 三路解码（先编辑 tmp/run_vad_decode.sh 把两处 xargs -P 4 改成 -P 2）
$RUN/tmp/run_vad_decode.sh

# SenseVoice 全量（等上面结束后）
for i in 0 1 2 3; do … --ids-file $RUN/tmp/vad_shards/all_$i.ids --model SenseVoiceSmall \
  --output $RUN/sources/sensevoice_part$i.jsonl --resume … done   # 参照 vad 编排脚本的分片方式

# 选择（validation 选优，出冻结 artifact）
$PY scripts/r12_dataa_internal_eval.py select --canonical-input-jsonl … --selection-output …

# 一次性内部测试（每个实验名只许一次！）
$PY scripts/r12_dataa_internal_eval.py evaluate … --evaluation-output <新目录>

# 全量回归
$PY -m pytest -q        # 当前应输出 1017 passed
```

完整实验背景另见：`docs/r12/mac1-rebuild-and-levers-report.md`（本轮重建细节）、
`docs/r12/dataa-augmented-internal-runbook.md`（原版协议手册）、
`docs/V4_ROBUSTNESS_WORKFLOW.md` 与 `docs/r11-router-literature-decision.md`(历史决策上下文)。
