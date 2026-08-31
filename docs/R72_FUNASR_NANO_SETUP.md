# R72 FunASR Nano INT8 setup

R72 uses the official sherpa-onnx INT8 archive. Keep every command inside the project root. The commands below do not delete or overwrite files.

Official archive:

`https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-funasr-nano-int8-2025-12-30.tar.bz2`

From `/Users/salophen/其他/challenger_midea_sound/sound`, download and extract with:

```bash
curl -L --fail --output dataset/sherpa-onnx-funasr-nano-int8-2025-12-30.tar.bz2 \
  https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-funasr-nano-int8-2025-12-30.tar.bz2

tar -xvf dataset/sherpa-onnx-funasr-nano-int8-2025-12-30.tar.bz2 -C dataset
```

Keep the archive in place. Do not run cleanup commands.

Expected model directory:

`dataset/sherpa-onnx-funasr-nano-int8-2025-12-30/`

Required contents:

- `encoder_adaptor.int8.onnx`
- `llm.int8.onnx`
- `embedding.int8.onnx`
- one tokenizer directory containing `tokenizer.json` (normally `Qwen3-0.6B/`)

R72 fixes inference to one CPU thread and at most 64 generated tokens for the first 112-sample probe.
