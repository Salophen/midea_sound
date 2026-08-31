# R97 public-only ASR 训练执行协议

## 状态

R97 从 R93-A 开发 champion 出发，只提升 ASR 候选覆盖。R93-A 的非空输出安全规则和
拒识逻辑在首轮训练中保持冻结。R92 validation 继续封存，不得被本流程读取、解码、调参
或用于模型选择。

机器只负责协议、数据审计、manifest、dry-run 和推理。当前 FunASR 训练入口要求显式
`cuda:N`，实际训练必须转移到 CUDA 主机。

## P0：协议冻结

执行：

```bash
.venv-mac/bin/python scripts/r97_bootstrap_protocol.py
```

输出 `output/r97_public_asr_bootstrap/protocol_seal.json`。输出目录不可覆盖；新的协议必须
使用新的 run ID 和目录。seal 只盘点环境和公开数据目录，不接触 R92 资产。

## P1：公开数据元数据契约

AISHELL-1 官方包解压后，先生成严格元数据：

```bash
.venv-mac/bin/python scripts/r97_prepare_aishell1.py \
  --corpus-root /private/path/data_aishell \
  --output-root /private/path/r97_aishell1_metadata
```

适配器逐文件验证 16kHz、mono、PCM16，并把音频时长换算成 FunASR 使用的 10ms 帧数。
任何缺失 transcript、重复 key、非标准音频或未配对 transcript 都会终止发布。

输入为 UTF-8 JSONL，每行必须且只能包含：

```text
key, source, target, dataset, speaker_id, template_group, parent_id,
augmentation_id, sampling_class, source_len, target_len
```

- `dataset` 必须出现在 `configs/r97_public_asr_plan.json` 的 allowlist。
- `source` 必须存在且位于 `--public-root` 内。
- `sampling_class` 仅允许 `general`、`command`、`hard`。
- `target_len` 必须等于 NFKC 归一化后的字符数。
- 同一音频路径不得用于多个 key。
- key 不允许使用保留片段 `__repeat`。

`source_len` 使用 FunASR 的声学长度单位，由语料适配器在音频探测后填写；不得用文件字节数
代替。音频进入元数据前必须统一为 16 kHz、mono，并在语料适配器报告中记录时长、声道和
采样率分布。

## P2：分组划分与加权采样

执行：

```bash
.venv-mac/bin/python scripts/r97_prepare_public_asr.py \
  --metadata /private/path/public_metadata.jsonl \
  --public-root /private/path/raw_public \
  --output-root /private/path/r97_bundle
```

划分前对共享 `speaker_id`、`parent_id` 的样本做 connected-component 合并；对 command
和 hard 样本额外合并共享 `template_group` 的样本。整个 component 只能进入一个 split。
训练权重通过显式 `__repeatN` 行实现，valid/test 永不重复。summary 对所有 manifest、
audit、数据分配和源元数据做 SHA-256 固定。

## P3：CUDA dry-run 与训练

先 dry-run：

```bash
python scripts/r97_asr_train.py \
  --bundle-summary /private/path/r97_bundle/summary.json \
  --output-dir /private/path/r97_train/M1_lr1e-4_seed20260831 \
  --model /private/path/asr_seaco_paraformer \
  --device cuda:0
```

确认命令、hash、CUDA 环境和输出目录后，原命令增加 `--execute`。训练入口会重新验证 plan、
summary、manifest、audit、源文件范围和 split 身份隔离；任何文件被改动都会 fail closed。

FunASR 1.4.1 实际读取 `train_data_set_list` 和 `valid_data_set_list`。R97 使用这两个顶层参数，
不沿用旧 R12 的 `dataset_conf.data_list` 写法。

## 晋级规则

具体阈值固定在 `configs/r97_public_asr_plan.json`。未达到任一阶段门槛即停止该分支；不允许
根据外层 OOF 或封存 validation 结果追加超参数。M0–M3 首轮仅使用单 seed，胜出配置才扩展
为三 seed。
