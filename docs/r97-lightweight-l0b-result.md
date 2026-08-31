# R97 轻量化 L0-B：独立盲测与选择器结论

## 最终结论

- 冻结的三路本地 ASR + 短片段混淆通道，在全新 80 条合成盲测上通过候选覆盖门槛。
- 同一通道在真实 combined development 的 fold-safe 候选上增加了 29 字 oracle 容量。
- 仅使用文本一致性特征的五折嵌套 OOF 选择器无法可靠识别这些收益，五个外层 fold 均回退为零切换。
- 因此不采用 R99，当前冠军继续保持 R93-A：Overall 0.841999、CER 0.262110、RR 0.946108。
- 全流程未下载模型或数据，未访问 R92 sealed validation，Dataset-A/B 未用于训练或模板生成。

## 协议与结果

| 阶段 | 协议 | 结果 | 决策 |
|---|---|---:|---|
| 本地 Nano 补充 | 旧 200 条仅作开发 | 三路 raw oracle CER：train 0.0821、valid 0.0972、test 0.1070 | 保留三路候选 |
| L0-B 开发选择 | 按旧 train/valid/test 留一的三折 OOF | 172 → 151 错字，节省 21 字，19/200 条改善，bootstrap 三折均为正 | 冻结 v2 |
| 新盲测 | 3 个未使用音色、4 个全新模板族、5 种条件各 16 条；只打开一次 | 182 → 160 错字，节省 22 字；相对下降 12.09%；17/80 条改善；bootstrap p05=14 | 通过候选门控 |
| 真实开发容量 | R94 fold-safe 候选 + 外部冻结通道 | 额外 29 字、29 条；bootstrap p05=21；总 oracle headroom 309 → 338 | 进入选择器试验 |
| R99 嵌套 OOF | 五个外层 fold；每个外层内用其余四折选模型和阈值；accepted 状态固定 | 所有外层 fold 的内层安全配置为空，最终 0 次切换 | 拒绝选择器 |

盲测分条件增益：clean 2 字、echo 2 字、overlap 7 字、pink noise 6 字、white noise 5 字。通道的价值主要集中在受扰动音频，这与“候选覆盖不足”的诊断一致。

## 更新后的训练思维

当前瓶颈已经从“有没有更好的候选”转为“能否在无参考文本时识别更好的候选”。继续增加规则、树深或降低切换阈值只会扩大 oracle 与可部署结果之间的差距。

下一轮轻量路线应优先增加候选质量信号，而不是继续扩候选：

1. 从现有本地 Seaco、FireRed、Nano 提取可复现的 token/序列置信度、平均熵、blank 比例、长度归一化分数；不下载新模型。
2. 把已经消耗的 280 条合成数据转成 pairwise candidate-utility 训练池，训练小型线性模型或浅层 GBDT；通道规则支持度和跨模型一致性只作为辅助特征。
3. 在真实 combined development 上继续使用严格 nested OOF；保持 R93-A 的 accepted 状态不变，先只验证文本切换是否可学习。
4. 只有开发 OOF 的 Overall 提升、RR 不低于 0.94、分组 bootstrap 下界为正时，才生成下一批全新音色/模板盲测并冻结一次性门槛。
5. R92 永久保持封存；后续最终验证必须使用新建、未被选择过程看过的评估集。

## 关键产物

- L0-B v2 冻结件：`output/r97_lightweight_l0b_freeze_v2/`
- 80 条盲测及一次性报告：`output/r97_lightweight_l0b_blind_80/`
- 真实开发容量报告：`output/r98_external_channel_capacity_oof/oof_result.json`
- 被拒绝的嵌套选择器：`output/r99_lightweight_channel_selector_oof/oof_result.json`

## L1 后续审计与停止结论

在用户批准继续后，又执行了两条预先冻结、结构不同的轻量选择路线：

1. R100 provenance ranker：为候选补充纠错来源、规则支持度、上下文命中、跨源生成次数，以及现有 R69/R77/R83/R89 的 OOF 分数。五个外层 fold 仍全部找不到 bootstrap 下界为正的内层配置，最终零切换。
2. R101 rule-safety selector：放弃连续收益预测，只在外层训练区学习重复、净收益为正且纯度达标的具体编辑规则，再应用到 held fold。五个外层 fold 同样均无安全规则，最终零切换。

本地置信度接口也已实际审计：FireRed 与 Nano 的结果对象包含 token、时间戳和 `ys_log_probs` 字段，但当前 greedy ONNX 配方的 `ys_log_probs` 为空；Seaco 返回 token 时间戳但不返回序列分数。因此没有把缺失值包装成所谓“ASR 置信度”，也没有为此下载或更换模型。

R99、R100、R101 三种选择结构得到一致结论：29 字真实开发 oracle 增益是稀疏且不可跨 fold 安全识别的个例。继续降低阈值、最小次数、纯度或 bootstrap 门槛没有统计依据。轻量 selector 路线正式停止，R93-A 保持不变，且不生成新的盲测集。

新增审计产物：

- R100 provenance selector：`output/r100_lightweight_provenance_selector_oof/oof_result.json`
- R101 rule safety selector：`output/r101_lightweight_rule_safety_oof/oof_result.json`

## R102 去相关字符级 ROVER

R99–R101 停止后，按独立方向实现了字符级 ROVER：先将高度相关来源合并成 base、Qwen、FunASR、Whisper、SenseVoice、FireRed 六个家族；每个家族只产生一个 medoid，随后与 R93-A 锚点做字符级插入、删除、替换对齐和加权投票。平票、票差不足、独立家族不足或输出离锚点过远时均保留 R93-A。

权重模式、锚点权重、最小票差和最大编辑距离在运行前写入 `configs/r102_decorrelated_rover.json`，再执行五外折、四内折 nested OOF。五个外层 fold 的内层都没有找到同时满足 bootstrap 下界为正且 harmful 不多于 helpful 的配置，因此协议自动零切换并给出 `REJECT_ROVER`。

R102 没有改变 R93-A 指标，没有访问 R92，也没有触发新盲测生成。结果位于 `output/r102_decorrelated_rover_oof/oof_result.json`。

## R103 受限领域字符语言模型

随后实现了不依赖完整候选选择器的受限领域 LM。模型监督严格限制为已消耗的 280 条本地合成目标文本；真实 combined development 只在每个训练 fold 中提供“至少三个独立 ASR 家族完全一致”的无标签共识文本，真实标签仅用于 nested OOF 的内层策略选择。

R103 使用二元/三元字符 LM 对 R94 fold-safe 候选和冻结 L0-B 局部候选评分，并通过独立家族一致度、与 R93-A 的编辑距离、分数优势和最大改写距离限制切换。所有语料权重、约束和门槛均在运行前冻结于 `configs/r103_constrained_domain_lm.json`。

五个外层 fold 的内层均未找到 bootstrap 下界为正且 harmful 不多于 helpful 的配置，因此结果为 `REJECT_DOMAIN_LM`，最终零切换。R93-A 指标保持不变，未访问 R92、未下载、未生成新盲测。结果位于 `output/r103_constrained_domain_lm_oof/oof_result.json`。
