# /workspace 镜像内容说明（XH-202615）

复杂场景语音命令识别提交镜像。评测框架加载本目录 `run_test.py` 的
`load_model()` / `infer_model()` 两个接口，逐条返回识别文本；**空串 = 拒识**。

## 目录

```
/workspace/
├── run_test.py            # 统一推理脚本（主办方模板 + 已实现的两个接口；
│                          #   内置对模板第187行跨行断句的修复）
├── demo_run_test.sh       # 启动脚本：设置离线环境变量后调用 python3 run_test.py
├── xh202615/              # 决策栈代码（与训练同源）
│   ├── live_inference.py  # 单条样本引擎：五路冠军 + selective Whisper override
│   ├── model_export.py    # SubmissionBundle 加载/校验/推理
│   └── ...
├── scripts/               # 引擎复用的官方批处理实现（TSE/temporal 等）
├── model/
│   ├── decision_bundle.pkl          # 冻结决策包：gate/router/text-presence + 阈值
│   ├── asr_seaco_paraformer/        # SeacoParaformer 主 ASR（目录不可拆分）
│   ├── tse_r7_joint/best.pt         # TSE 增强模型
│   ├── r3_temporal_head/best.pt     # R3 时序头
│   ├── FireRedChat-pvad/            # pVAD ONNX + ECAPA enrollment 资产
│   ├── whisper/large-v3-turbo.pt    # R15-B 选择性覆盖路
│   └── (modelscope/wespeaker 缓存)  # SenseVoiceSmall 与 WeSpeaker 'chinese'
└── doc/参赛方案说明.pdf
```

## 调用方式

```bash
bash demo_run_test.sh <data-root> <test.json> <result 输出路径>
# 或自行调用：
python3 run_test.py --data-root <data-root> --test-json <test.json> \
                    --model-path /workspace/model --device cuda:0 \
                    -o result.json
```

- `XH_DEVICE=cuda:0 bash demo_run_test.sh …` 可覆盖设备（默认 cpu）。
- 全程离线：`HF_HUB_OFFLINE=1`，权重均烧入 `model/`。

## 输出格式

`{"result": {"results": [{"id": "<test id>", "content": "<识别文本|空串>"}, ...]}}`

## 备注

- 目标人 enrollment 在运行时从每条样本的 **唤醒音频** 现算，不依赖训练集缓存。
- R15-B bundle 仅在预测字符收益高于冻结 margin 时才用 Whisper 覆盖五路结果；
  gate 决策不变，因此不改变 RR。
- 推理随机性已固定种子；单条内部失败会安全回落为拒识（保 RR）。
