# HI-MIA v3 实验冻结边界

HI-MIA v3 已冻结为历史回归基线。HI-MIA test 已参与 mic 04/15 风险识别和迭代评估，不再用于新候选策略选择、阈值调整或正式晋级结论。

后续候选只能在 HI-MIA dev 的 speaker-disjoint 内层分割中开发，然后对锁定的 MAGICDATA + RIRS 外部 holdout 进行一次评估。

冻结 bundle 记录 v1/v2/v3 配置、阈值、路由、验证报告和实现代码的 SHA-256。`freeze_seal.json` 记录 bundle 自身的 hash，任何后续改动都会导致 seal 不匹配。

未经新 holdout 验证，不将当前 gate 接入主推理链路。
