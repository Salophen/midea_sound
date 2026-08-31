# R15 whisper 第七路:解码完成后的续作清单

> **2026-08-29 最新结论**:R15-A 六路联合 router 已 REJECT (`0.777441`),
> 但随后发现该实验被全局 `CANDIDATE_ACTIONS` 污染:Whisper 同时隐式进入了
> E0/gate schema,所以并非真正的“只改 router”。污染已修复,gate 永久冻结为五路;
> 新建 **R15-B selective Whisper override** 在 group-aware train OOF 上净省 101 字符
> (bootstrap p05 `+54`),validation Overall **`0.778880 → 0.780678`**,
> CER `0.413669 → 0.410072`,RR 不变,已 **ADOPT**。详见
> `output/r15b_whisper_override/experiment_summary.md`。下文保留为原始执行记录,
> 不再代表当前进度。

> 接手者(人或巡检 AI)必读。当前阶段:whisper large-v3-turbo 全量解码进行中
> (`output/r12_dataa_augmented_internal_mac1/sources_v3/whisper_turbo_s{0,1,2}.jsonl`,
> 目标合计 4414 行,单进程 ~5s/行,巡检 automation-03f332b0 每小时守护)。
> 本文档说明解码全部完成后的固定动作序列与验收纪律。**逐步执行,不要跳步。**

## 背景(为什么做第七路)

R15-0 探针(`output/r15_candidate_quality_probe/experiment_summary.md`)证明:
候选组合曲线 4 路饱和(energy 边际为零)、ROVER 融合零增益,唯一出路是异构新 ASR。
whisper turbo 探针(114 行,`output/r15_svlarge_probe/eval_turbo/probe_eval.json`):
**六路 oracle 0.5675 → 0.5076(gain 0.0598,判定线 0.005),硬行救回 11/64**,判定 PROCEED。
理论外推:五路候选天花板 0.3115 → ~0.281(joint oracle 0.8442 → ~0.86)。
champion 仍为 r14_fiveway_router(validation Overall 0.778880);v2 保留回退。

## 已就绪(无需重做)

- 第七路 schema:CandidateRow.whisper_text、CANDIDATE_ACTIONS/ROUTER_ACTIONS 6 路、
  canonical 恒写 whisper_text、`load_canonical_rows` 兼容旧 canonical、
  `rebuild_features canonical --whisper-asr`;全量 pytest 1064 绿。
- gate(v2 calibrated gate)与 text_presence **一字未动**;RR 双地板机制原样。
- 七路语义下 `scripts/r14_baseline_replay.py` 会拒绝重放旧 artifact(action order 校验),属预期。

## 解码完成后的固定动作序列

### 1. 合并校验(巡检可能已做)

```bash
RUN=output/r12_dataa_augmented_internal_mac1
cat $RUN/sources_v3/whisper_turbo_s0.jsonl $RUN/sources_v3/whisper_turbo_s1.jsonl \
    $RUN/sources_v3/whisper_turbo_s2.jsonl > $RUN/sources_v3/whisper_turbo_raw.jsonl
wc -l $RUN/sources_v3/whisper_turbo_raw.jsonl        # 必须 4414
.venv-mac/bin/python - <<'EOF'
import json
ids = [json.loads(l)["id"] for l in open("output/r12_dataa_augmented_internal_mac1/sources_v3/whisper_turbo_raw.jsonl", encoding="utf-8")]
lineage = {json.loads(l)["id"] for l in open("output/r12_dataa_augmented_internal_mac1/derived_dataset/augmentation_manifest.jsonl", encoding="utf-8")}
assert len(ids) == len(set(ids)) == 4414 and set(ids) == lineage, "id coverage broken"
print("id coverage OK")
EOF
```

### 2. attest(绑定 lineage 音频字节,fail-closed)

```bash
.venv-mac/bin/python scripts/r12_dataa_rebuild_features.py attest \
  --lineage $RUN/derived_dataset/augmentation_manifest.jsonl \
  --source $RUN/sources_v3/whisper_turbo_raw.jsonl \
  --output $RUN/sources_v3/whisper_attested.jsonl
```

### 3. canonical v3 拼装(不覆盖 v2)

```bash
.venv-mac/bin/python scripts/r12_dataa_rebuild_features.py canonical \
  --lineage $RUN/derived_dataset/augmentation_manifest.jsonl \
  --candidate-fusion $RUN/sources_v2/candidate_fusion_attested.jsonl \
  --tse-asr $RUN/sources_v2/tse_asr_attested.jsonl \
  --audio-map $RUN/sources_v2/audio_map_attested.jsonl \
  --r3-predictions $RUN/sources_v2/r3_predictions.jsonl \
  --pvad-manifest $RUN/pvad_cache_cpu/pvad_manifest.json \
  --sensevoice-asr $RUN/sources_v2/sensevoice_attested.jsonl \
  --whisper-asr $RUN/sources_v3/whisper_attested.jsonl \
  --canonical-output $RUN/canonical_input_v3.jsonl
```

抽查:`head -1 canonical_input_v3.jsonl` 的 whisper_text 非空且来自 turbo 输出;
繁体转简已在评估探针用 zhconv 验证过,解码本身未转——router 特征(length/similarity)对繁简不敏感,
保留原始输出以保证与 attest 的字节链一致。

### 4. 七路 select(validation 选型,唯一变量=router 多一路)

```bash
RUN=output/r12_dataa_augmented_internal_mac1
.venv-mac/bin/python scripts/r12_dataa_internal_eval.py select \
  --canonical-input-jsonl $RUN/canonical_input_v3.jsonl \
  --lineage $RUN/derived_dataset/augmentation_manifest.jsonl \
  --split-manifest $RUN/split_manifest.json \
  --cache-root $RUN/pvad_cache_cpu \
  --train-labels $RUN/private/train_labels.json \
  --validation-labels $RUN/private/validation_labels.json \
  --bootstrap-count 2000 \
  --selection-output output/r15_whisper_route/selection_artifact_r15a.json \
  --router-diagnostics-output output/r15_whisper_route/router_diagnostics_r15a.json
```

注意:**不传** `--extra-cache-root`(gate 保持 v2 语义)、**不传** `--router-confidence-features`
(R14-B 已否决)。输出目录必须不存在(fail-closed)。

### 5. 验收(预写判定,与 r14a champion 0.778880 对比)

| 条件 | 通过线 |
|---|---|
| 全量 pytest | 1064 全绿 |
| raw RR | ≥ 0.95 |
| bootstrap RR p05 | ≥ 0.93 |
| validation Overall | ≥ 0.778880 |
| whisper 真实被选中 | action_counts.whisper > 0 且无空文本假选择 |

全过 → **ADOPT**,`selection_artifact_r15a.json` 冻结为新 champion(r14a/v2 保留回退);
任一不过 → **REJECT** 留档(`output/r15_whisper_route/experiment_summary.md`,§10 模板),
尤其 RR 地板失守时**绝不允许放松地板换 CER**(R14-D 前车之鉴)。

### 6. ADOPT 之后的动作

1. `output/r15_whisper_route/experiment_summary.md` + router 诊断(§3.5 字段);
2. oracle decomposition 刷新(`scripts/r14_oracle_decomposition.py`,--predictions 需要新的 per-row
   七路预测,可仿 `r14a_router_comparison.py` 生成),量化天花板实际抬升;
3. `docs/r12/status-and-next-steps.md` 与记忆文件更新;
4. 打包(若 r15a 为提交 champion):live 引擎需接 whisper 路实时解码(`live_inference.py` 现将
   whisper 槽留空,须补),重新 `export_decision_bundle` + `r13_live_consistency` 一致性重证;
5. internal_test 纪律:标签已读 2 次,只有 validation 充分胜出后的提交前确认才允许第 3 次。

## 红线(任何时候)

- RR 双地板(raw ≥ 0.95 / bootstrap p05 ≥ 0.93)永不放松;
- 一次实验只改一个主要变量(本轮唯一变量 = router 多一路 whisper);
- 16GB 机器:**绝不并行大模型进程**(R15 曾因 3×large-v3 并行打爆内存);
- 不用 Dataset-A 标签训练 ASR 本体(whisper 仅推理,合规);
- 所有实验结果落盘,不允许只看终端。
