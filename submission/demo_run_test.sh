#!/bin/bash
# 提交版启动脚本：设置环境变量后执行主办方框架（run_test.py 的框架部分）。
# 用法: demo_run_test.sh <data-root> <test-json> <output-result.json>
set -e
cd "$(dirname "$0")"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export TOKENIZERS_PARALLELISM=false
# 全部模型资产已烧进镜像，禁止运行时联网：
export HF_HUB_OFFLINE=1
export MODELSCOPE_CACHE=/workspace/model/modelscope
export WESPEAKER_HOME=/workspace/model/wespeaker

DEVICE="${XH_DEVICE:-cpu}"
MODEL_DIR="/workspace/model"
DATA_ROOT="$1"; TEST_JSON="$2"; OUTPUT="${3:-/workspace/result.json}"

python3 run_test.py \
  --data-root "$DATA_ROOT" \
  --test-json "$TEST_JSON" \
  --model-path "$MODEL_DIR" \
  --device "$DEVICE" \
  -o "$OUTPUT"
