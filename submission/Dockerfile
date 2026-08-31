# XH-202615 提交镜像
# 基础镜像 CUDA ≤ 12.4（评测环境兼容线）；构建期烧入全部模型资产与依赖，
# 运行期完全离线（HF_HUB_OFFLINE=1）。
FROM nvidia/cuda:12.4.0-base-ubuntu20.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.10 python3.10-dev python3-pip ffmpeg sox libsndfile1 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.10 1

WORKDIR /workspace

COPY requirements-submission.txt /workspace/requirements-submission.txt
RUN python3 -m pip install --no-cache-dir -r /workspace/requirements-submission.txt

# 代码：决策栈与统一推理脚本（含主办方接口实现 + 语法修复）
COPY xh202615/ /workspace/xh202615/
COPY scripts/ /workspace/scripts/
COPY run_test.py /workspace/run_test.py
COPY demo_run_test.sh /workspace/demo_run_test.sh
RUN chmod +x /workspace/demo_run_test.sh

# 模型资产：冻结决策包 + 全部第三方权重（构建期 COPY，运行时零下载）
COPY model/ /workspace/model/

ENV PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=4 \
    HF_HUB_OFFLINE=1 \
    MODELSCOPE_CACHE=/workspace/model/modelscope \
    WESPEAKER_HOME=/workspace/model/wespeaker

ENTRYPOINT ["/bin/bash", "/workspace/demo_run_test.sh"]
