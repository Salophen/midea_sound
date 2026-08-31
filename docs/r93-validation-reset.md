# R93：冻结 validation 复盘与训练思路重置

## 结论

R92 已完成唯一一次冻结 validation：Overall `0.816701`、CER `0.323741`、
RR `0.957143`。开发 OOF 的 `0.840502` 没有复现，差值为 `-0.023801`。
RR 高于开发集且守住 `0.94` 地板，问题集中在识别泛化，不在负样本拒识。

R92 的 `final_seal.json` 继续有效。此后不允许用这 276 条 validation 标签选择
模型、阈值、hotword、特征或聚合方式，也不允许用同一 validation 声称 R93 获得提升。
本文只做错误归因；R93 的模型选择必须回到开发数据的嵌套 OOF，最终提升只能由新的
盲测集或比赛测试集确认。

## 当前错误结构

450 个字符错误可拆成：

| 来源 | 字符错误 | 解释 |
|---|---:|---|
| 正样本被拒绝 | 159 | 25 条正样本没有进入识别输出 |
| 候选覆盖不足 | 212 | 已接收样本即使对 13 路候选取 oracle 仍然错误 |
| 候选排序错误 | 79 | 候选中已有正确答案，但 router 没选中 |

所有已有候选的 oracle Overall 为 `0.845118`，只比目标高约 0.5 个百分点。这意味着
继续堆 selector 的收益上限很窄；下一阶段应先抬候选天花板和正样本召回。

另外有 3 条 accepted 样本输出空文本。这在打开标签前的 prelabel audit 已经作为警告
出现，是与标签无关的结构性缺陷。后续任何 override 必须先通过非空候选不变量。

## 为什么现有训练思路失效

1. R47 到 R89 连续在同一份 1,288 行、5-fold OOF 上迭代候选和阈值。单轮均为严格
   OOF，但数十轮实验选择复用了同一评估噪声，最终 OOF 已承担了隐性 validation 的角色。
2. Qwen、FireRed、FunASR hot50、FunASR cap25 由多个二分类器/回归器级联。后级模型
   的输入分布依赖前级错误，跨域时校准误差累积。
3. validation 正样本全部是未见 reference；其中 199/206（96.6%）不超过 12 字。
   短指令的一两个字错误会显著放大 CER，而现有损失更偏向平均样本/平均 gain。
4. 当前候选覆盖是主要瓶颈；用更复杂的 ranker 优化 79 字符空间，无法稳定解决 371 字符
   的拒错与覆盖残差。

## 新训练主线

### 1. 先做候选生成，再做联合选择

- 针对短命令构造语义不变、声学变化的困难样本：近音设备词、方向词、数字温度、
  “开/关”“上/下”“左/右”等最小对立组。
- 候选生成实验必须先报告 group-disjoint candidate oracle；只有 oracle 字符错误的
  group-bootstrap p05 明确改善，才进入 selector 训练。
- 不再增加只对现有候选重新打分的新级联层作为主实验。

### 2. 单一联合效用模型

每行一次性比较 `retain + 所有非空候选 + reject`，预测相对当前输出的字符 gain。
选择规则是“gain 的保守下界大于 0”才替换，否则 retain；presence/reject 单独建模，
RR 作为约束而不是与 CER 混成一个训练标签。

必须包含以下安全特征/规则：

- 空字符串永远没有 override 资格；
- 候选一致度、长度异常、字符集异常、ASR 间成对相似度；
- `retain` 是显式候选，平局固定 retain；
- 训练权重按 group 归一，避免同 reference 的增强样本重复计权；
- 对短命令单独报告 CER，但不使用 R92 validation 选择短命令权重。

### 3. 嵌套 group OOF

外层 5 folds 只用于无偏估计；每个外层训练区再做 4-fold group-disjoint inner OOF，
模型超参、校准器、阈值全部在 inner OOF 选择。外层结果只允许比较一次，并记录所有尝试，
不再根据外层失败反复微调同一方案。

验收顺序固定为：

1. 数据/候选完整性与空文本不变量；
2. 外层每 fold RR `>= 0.94`，且 group-bootstrap RR p05 达标；
3. 外层 CER 相对 frozen R89 OOF 的 group-bootstrap 改善 p05 `> 0`；
4. 最差 fold 不退化，短命令切片不退化；
5. 通过后冻结一次，交给新的盲测集，不回看 R92 validation。

## 推荐执行顺序

1. R93-A：只加入非空候选、retain/tie 安全规则，在开发 OOF 做零参数重放。
2. R93-B：建立统一 candidate-utility 数据表，删除级联 selector 的训练依赖。
3. R93-C：完成嵌套 group OOF 与 bootstrap 验收。
4. R93-D：新增短命令困难候选生成；先过 oracle 门槛，再训练 selector。
5. 准备新的隐藏 holdout 或直接提交盲测，作为唯一泛化结论来源。

复盘数值由 `scripts/r93_validation_postmortem.py` 生成，并落盘到
`output/r93_validation_postmortem/`；该脚本只描述，不搜索阈值、不生成新预测。

## 2026-08-31 执行结果

### R93-A：ADOPT

加入唯一的零参数不变量：`accepted = accepted AND bool(normalize_text(text))`。
它把 3 条 accepted-empty 转成 reject；开发 OOF 字符错误保持 `1737`，false accept
从 `19` 降到 `18`，RR `0.943114 → 0.946108`，Overall
`0.840502 → 0.841999`。规则不依赖标签，结果见
`output/r93a_empty_text_safety_oof/oof_result.json`。

### R93-B/C：utility selector REJECT

已导出统一的 14 动作 candidate-utility 表，并用 5 outer folds、每个 outer train 内
4-fold inner OOF 选择 ExtraTrees 配置和切换阈值。五个 outer fold 的 inner 选择均无法
取得 group-bootstrap p05 `> 0`，因此全部自动 retain；没有为了获得表面增益降低门槛。
结果见 `output/r93_joint_candidate_utility_oof/oof_result.json`。

这里的“nested”只覆盖 selector；输入候选是此前生成的 cross-fitted artifacts，并没有
为每个 outer fold 重新解码全部 ASR/hotword。因此它足以否决不稳定 selector，但不能作为
完整端到端 nested 泛化声明。

### R94：候选容量通过，直接替换禁止

固定 R71 recipe 被扩展到 13 路 fold-safe confusion correction。纠错候选联合 oracle
相对 R89 有 `311` 字符空间，group-bootstrap p05 `257`，覆盖 `159` 行；说明候选本体仍有
可用信息。另一方面，多数单路直接替换为负收益，R95 nested selector 仍全数 retain，
因此这些候选只保留为容量资产，不进入 champion。

### R96：联合 Overall 动作策略 REJECT

已把 reject、retain 和 13 路候选放进同一个字符等价成本：每个 false accept 按
`ref_chars / negative_rows = 19.84` 字符计价，并在 inner OOF 中硬约束 RR `>= 0.94`。
所有 outer fold 都找不到 bootstrap p05 `> 0` 的可行动策略，最终 `0` 次动作变化。
这证明剩余拒错不能靠现有 gate/selector 稳定恢复。

## 当前 champion 与下一步

开发 OOF champion 更新为 R93-A：Overall `0.841999`、CER `0.262110`、
RR `0.946108`。这不是新的 validation 结论；R92 仍保持封存。

下一轮停止扩展树模型和阈值搜索，转向：

1. 为短命令最小对立组补充新的真实/独立声学录音，而不是复制同一 reference 的增强样本；
2. 在 ASR 训练损失中提高方向词、开关词、设备词、数字温度的 token 权重；
3. 重新生成端到端 nested 候选解码，候选 oracle p05 通过后才允许训练 selector；
4. 准备新的盲测集确认泛化，不回看或重跑 R92 validation。
