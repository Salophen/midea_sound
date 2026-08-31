# MAC1 本机重建与提分杠杆实验记录（r12_dataa_augmented_internal_mac1）

日期：2026-08-27。环境：macOS arm64 / Python 3.12 / CPU 推理（torch 2.4.1 + onnxruntime CPU + FunASR 1.4.1）。
本实验是 R12 dataa-augmented 链路在数据拥有者本机的首次完整重建，并叠加两个被 validation 采纳的决策侧改进。

## 1. 与原协议的偏差（必须先读）

- **分组依据替换**：原冻结 wake-component 清单未随数据包提供。改用 `scripts/build_local_group_manifest.py`
  的确定性替代：正样本按归一化命令文本分组（同句永不跨 split）、负样本按 id 单例。
  因此 split 为 1288/276/274（原 1286/275/277），与历史数字不可直接比较。
- **FireRed pVAD 资产**：通过 pin 版本 `74561b17…` 从 HF 重新下载校验（含 ECAPA），CPUExecutionProvider 运行。
- **解码配置**：FunASR 使用本地 `dataset/asr_seaco_paraformer` 目录，`--vad-model none --punc-model none`；
  energy 路 = 同模型 + assistant hotword preset（与 runbook 语义一致）。
- **internal_test 标签累计读取 = 2 次**（baseline 实验一次、lever12 终版确认一次），
  高于 runbook 单次理想值。两次均为"select 冻结后一次性 evaluate"，未据其回调任何参数；
  但后续实验应视该划分为半污染，优先以 Dataset-B 或新盲划分做最终确认。

## 2. 采纳的代码改动

| 文件 | 改动 |
|---|---|
| `xh202615/r12_text_presence.py` | 输入从 `(r3_text, primary_text)` 扩为四路 `(primary,r3,energy,tse)`；新增公开常量 `TEXT_PRESENCE_INPUT_FIELDS` |
| `xh202615/r12_calibrated_gate.py` | `TEXT_FUSION_WEIGHT=0.5` 常量改为 `TEXT_FUSION_WEIGHTS=(0,.25,.5,.75,1)` 选优网格；apply 路径改读冻结的 `selected_blend_weight`（向后兼容旧 artifact） |
| `scripts/r12_strict_holdout.py` | 校验逻辑适配网格与新输入字段 |
| `scripts/build_local_group_manifest.py`（新） | 分组清单替代生成器 + 测试 |
| 测试 | 更新 4 个夹具/断言到网格语义；平台可移植性修复（见 §6） |

## 3. 结果

### Validation（选择依据）

| 配置 | CER | RR | Overall | median | rr_p05 |
|---|---:|---:|---:|---:|---:|
| baseline（两路文本 + 固定 w=0.5） | 0.4727 | 0.9714 | 0.7494 | 0.7493 | 0.9355 |
| lever12（四路文本 + 权重网格选中 w=0.25, thr=0.2868） | **0.4353** | 0.9714 | **0.7681** | 0.7677 | 0.9355 |

### Internal_test（各自一次性读取）

| 配置 | CER | RR | FRR | Overall | median | rr_p05 |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0.4993 | 0.9714 | 0.3186 | 0.7361 | 0.7380 | 0.9365 |
| lever12（终版） | **0.4845** | 0.9714 | **0.1961** | **0.7434** | 0.7453 | 0.9365 |

结论：validation 增益 +0.0187 在 internal 收敛为 +0.0073（方向一致、幅度收敛符合选择过拟合预期）。
结构性变化在误拒：FRR 31.9%→19.6%（约 65→40 条正样本免于整句 deletion）。RR 双 floor 全程未放松。

## 4. 被 validation 否决的杠杆（保留证据防复测浪费）

| 杠杆 | validation 正样本 CER | 结论 |
|---|---:|---|
| 私有频次热词 cap10 / cap25（相对同 id 集 primary 0.4072 / energy 0.4050） | 0.4201 / 0.4115 | 不采纳：模型已掌握领域词，整句热词反而劣化 |
| smart-cleanup 事后消融 | 四路文本归一化后零变化 | 维持默认关闭 |

## 5. 产物位置

```
output/r12_dataa_augmented_internal_mac1/
├── private/{labels,groups,{train,validation,internal_test}_labels}.json   # 私有，勿外传
├── split_manifest.json                  # sha256 adaeb2ca…
├── derived_dataset/                     # 4414 行派生集（train-only 增强）
├── pvad_cache_cpu/                      # FireRed pVAD 特征缓存 + manifest
├── sources/*_raw.jsonl / *_attested.jsonl   # 三路签名特征源
├── canonical_input.jsonl                # sha256 6efcae62…
├── selection_artifact_baseline.json     # 冻结选择（旧决策代码语义）
├── selection_artifact_lever12.json      # 冻结选择（最终采纳）
├── internal_test_result_baseline/       # 四文件评估包
└── internal_test_result_lever12/        # 四文件评估包
hotwords/private/domain_hotwords.json    # 未采用，留档
```

## 6. 平台可移植性修复（随本次附带）

上游快照有 19 个在 macOS 上失败的单测，修复后全量 1017 通过：

- `xh202615/artifact_publish.py`：抽出 `_posix_rename_noreplace` 共享内核实现，
  使发布接缝（`_rename_no_replace`）与清理接缝（`_rename_no_replace_native`）可独立捕获。
- 对应测试注入点从 Windows-only 的 `os.rename` monkeypatch 迁移到上述两个模块接缝
  （test_artifact_publish ×8、test_r11_gate_oracle ×4）。
- `tests/test_r12_rebuild_contract.py`：硬编码 `F:\...python.exe` 改为 `sys.executable`。
- resume 记录的内容性 ValueError 补充 "resume …" 上下文前缀，匹配既有契约断言。

## 7. 复现命令骨架

```bash
PY=.venv-mac/bin/python
$PY scripts/build_local_group_manifest.py --dataset-root dataset/datasetA --output <run>/local_group_manifest.json
$PY scripts/r12_dataa_prepare_private_maps.py --dataset-root dataset/datasetA \
  --group-manifest <run>/local_group_manifest.json \
  --labels-output <run>/private/labels.json --groups-output <run>/private/groups.json
# … 其余按 docs/r12/dataa-augmented-internal-runbook.md 顺序执行；
# 大批量解码可用 --ids-file 分片并行后拼接（ attest 前保证 id 无重复）
```
