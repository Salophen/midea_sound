# R61 FireRedASR2 CTC 模型配置

当前下一个识别能力探针需要官方 FireRedASR2 CTC int8 模型。所有文件都应保留在本项目中，不要放入 `sound-main`。

官方模型包：

`https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25.tar.bz2`

在本项目的 `dataset` 目录下下载并解压（命令不会删除压缩包）：

```bash
cd dataset
curl -L -o sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25.tar.bz2 \
  https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25.tar.bz2
tar -xjf sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25.tar.bz2
cd ..
```

解压后应存在：

```text
dataset/sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25/model.int8.onnx
dataset/sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25/tokens.txt
```

模型放好后，R61 首先只解码既定的 112 条 hard/negative/control 探针，使用最多 2 个 CPU 线程：

```bash
.venv-mac/bin/python scripts/r61_firered_ctc_probe.py decode \
  --model-dir dataset/sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25 \
  --selection output/r48_qwen_no_hotword_probe/selection.json \
  --dataset-root dataset/datasetA \
  --output output/r61_firered_ctc_probe/decode.jsonl \
  --num-threads 2
```

再对 hard64 执行容量门控：

```bash
.venv-mac/bin/python scripts/r61_firered_ctc_probe.py evaluate \
  --selection output/r48_qwen_no_hotword_probe/selection.json \
  --labels output/r41_combined_development/private/combined_labels.json \
  --canonical-input-jsonl output/r12_dataa_augmented_internal_mac1/canonical_input_v3.jsonl \
  --qwen-hot output/r42_combined_qwen_fold_oof/decode.jsonl \
  --qwen-nohot output/r49_qwen_no_hotword_full/decode.jsonl \
  --qwen-cap25 output/r55_combined_qwen_cap25_oof/decode.jsonl \
  --decode-output output/r61_firered_ctc_probe/decode.jsonl \
  --output output/r61_firered_ctc_probe/evaluation.json
```

只有当 hard64 相对当前九候选 oracle 净降至少 8 个字符、且至少改善 4 条时，才进入全量 group-disjoint OOF。
