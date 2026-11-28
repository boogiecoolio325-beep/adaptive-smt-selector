# SMT 求解器自适应选择项目报告

本项目以每题选择一个可解候选为目标，使用公式结构特征学习 Z3、cvc5、Yices2 的适用性。当前默认策略在 3,484 道新增测试题上命中三方解集并集的 **98.37%**，单次实际求解覆盖 **98.46%**。在另一项覆盖全部 25,358 道历史公式的源程序嵌套四折实验中，并集命中率为 **96.16%**。两项主实验均达到本次 96% 的验收线。

## 研究目标与计分

对公式 $i$，令 $S_i$ 表示在共同时间预算内返回正确答案的候选求解器集合，选择器输出一个动作 $\hat{s}_i$。命中率定义为

$$
\operatorname{HitRate}=
\frac{\sum_i \mathbf{1}[\hat{s}_i\in S_i]}
{\sum_i \mathbf{1}[S_i\ne\varnothing]}.
$$

例如 `[1,1,0]` 表示 Z3 与 cvc5 均成功，选中任意一家都计一次正确。只有 Z3 成功时，选择另两家计错。三方均失败的题保留在总测试清单与 PAR-2 统计中。

预测命中以独立参考运行的成功集合计分。端到端统计从原文件重新执行预处理、推理与一次求解，使用同一总预算。两轮实际运行可能出现成功集合波动，因此两项成绩均给出逐题证据。[计分实现](smtselect/coverage/single_score.py) · [实际求解计分](smtselect/coverage/single_live.py)

## 最终选择策略

预处理使用统一解析与特征提取程序，统计公式规模、布尔结构、非线性算术、变量界、消元前后结构与匿名子表达式。公式图保留共享变量、共享子式、父子方向和参数位置，按半径 0 至 4 汇总邻域特征。训练和在线调用相同的原生提取器。

当前默认模型 `structure_primary` 包含基础结构评分 $b_s(x)$ 与图评分 $g_s(x)$，均由 XGBoost 学习。最终动作由

$$
\hat{s}(x)=\arg\max_{s\in\{\mathrm{Z3},\mathrm{cvc5},\mathrm{Yices2}\}}
\left(0.7b_s(x)+0.3g_s(x)\right)
$$

确定，完全同分时优先 Z3。权重和模型类型按开发集源程序留出验证的总集合命中数选择。求解阶段把原始输入交给选定的一家，预处理、推理与求解共用 1,200 秒。参考与实际运行均固定每个求解器一个物理核、4 GiB。cvc5 显式使用 `--no-use-portfolio`，Z3 使用固定的单次 SMT 搜索 tactic。

决策树、随机森林、XGBoost、MLP 等提供比较，当前发布采用开发结果选定的 XGBoost。公式结构模型的比较以每题选中任一可解候选为依据。[共享特征](smtselect/coverage/single_features.py) · [图特征](smtselect/coverage/context_graph.cpp) · [训练](smtselect/coverage/context_train.py) · [决策](smtselect/coverage/context_model.py) · [执行参数](studies/coverage/standalone/commands.json)

## 数据与隔离

部署模型使用 6,144 道同版本历史测量，其中 2,816 道采用 1,200 秒时限，3,328 道采用 300 秒时限。另有 12,579 道 CAV 旧版本公式提供降权监督。300 秒超时的后续结果保持未知。四折开发验证按源程序划分，每折在其训练部分拟合特征选择与模型。

新增测试包含三组。模型、对照及全部逐题选择在新成绩打开前联合冻结并发布。

| 测试组 | 题数 | 源程序或会话数 | 与训练共享源程序数 | 五项身份重合 |
|---|---:|---:|---:|---:|
| 未见源程序 | 1,024 | 635 | 0 | 0 |
| 已知源程序的新公式 | 1,024 | 260 | 260 | 0 |
| 独立增量会话的新查询 | 1,436 | 181 | 0 | 0 |

五项身份包括路径、去元数据的公式内容、规范化公式内容、基础结构及匿名邻域指纹。已知程序的新公式允许程序相同，每题公式与结构身份仍经过隔离。增量查询保留对应位置的活跃声明、定义与断言。同一会话全部留在测试侧。[预登记](studies/coverage/transfer/PROTOCOL.md) · [隔离结果](studies/coverage/transfer/structure_primary/isolation.json) · [联合冻结](studies/coverage/transfer/primary_freeze.json)

## 实验结果

新增 3,484 题的三方并集为 3,245 题。下表所有固定候选均采用相同的输入清单和资源预算。

| 方法 | 命中或实际覆盖 | 并集覆盖率 | 距并集 | 全测试平均 PAR-2（秒） |
|---|---:|---:|---:|---:|
| 策略的冻结预测 | 3,192 | 98.37% | 53 | — |
| 策略的单次实际求解 | 3,195 | 98.46% | 50 | 216.97 |
| 固定 Z3 | 3,107 | 95.75% | 138 | 279.94 |
| 固定 Yices2 | 3,084 | 95.04% | 161 | 296.86 |
| 固定 cvc5 | 2,604 | 80.25% | 641 | 648.01 |

相对最强固定 Z3，预测净增 85 题，实求净增 88 题。按源程序或会话配对重抽样，预测覆盖率优势为 2.62 个百分点，95% 区间为 1.56 至 3.52 个百分点。实际运行共启动 3,484 个候选进程，每题恰好一次，参考并集外新增成功为零。平均 PAR-2 相对固定 Z3 降低约 22.49%。[完整预测统计](studies/coverage/transfer/primary_results.json) · [实求统计](studies/coverage/transfer/structure_primary/live_results.json)

| 测试组 | 并集 | 冻结预测命中 | 命中率 | 最强固定命中 | 实求覆盖 |
|---|---:|---:|---:|---:|---:|
| 未见源程序 | 951 | 928 | 97.58% | Z3，932 | 928 |
| 已知程序的新公式 | 858 | 833 | 97.09% | Yices2，811 | 835 |
| 独立会话的新查询 | 1,436 | 1,431 | 99.65% | Yices2，1,432 | 1,432 |

在实际需要区分候选的题上，只有一到两家能解的 772 道命中 719 道，即 93.13%。其中只有一家能解的 168 道命中 135 道，即 80.36%。固定 Z3 在这两组分别命中 634 与 92 道。这些统计说明总体命中率也受到多个求解器解集重合程度的影响。

历史 CAV 的源程序嵌套四折覆盖全部 25,358 个公式，每题均由未训练过对应源程序的模型产生一个选择。300 秒三方并集为 20,320 题，图策略命中 19,539 题，即 96.16%，固定 Z3 命中 18,861 题，净增 678 题。各实验沿用对应版本和时限。[归档四折结果](studies/coverage/transfer/README.md)

![新增测试的实际求解时间](studies/coverage/transfer/fresh-cactus.png)

## 结果解释与适用范围

学习型单选在新增测试总体及 CAV 源程序四折实验中均超过各固定求解器。当前图策略相对相同数据上重拟合的原学习方法，在新增测试上由 3,191 提高到 3,192，净增 1 题。CAV 中从 19,522 提高到 19,539，净增 17 题。新增图方法的独立增量较小，当前证据支持学习型选择相对固定求解器的整体收益。

每个单独子组的优势不同。新增源程序留出组比固定 Z3 少 4 题。12 个完整家族轮流留出时命中 18,290/20,320，即 90.01%，固定 Z3 命中 18,861 题。完整家族迁移仍是当前模型的限制。[完整家族测试](studies/coverage/family_transfer/README.md)

后续新登记的 5,258 题扩展测试在用户确认 96% 验收线后停止。其采集、训练、评分与自动发布任务均已停止，当前交付沿用已冻结且已实际验证的 `structure_primary`。扩展研究保存预登记与实现，尚无正式测试成绩。[扩展状态](studies/coverage/completion/README.md)

## 使用与复核

```bash
# 输出当前默认策略选择的一家
.venv/bin/python -m smtselect examples/product.smt2

# 安装固定版本后，从原文件执行一次所选求解器
.venv/bin/python -m smtselect.coverage.install_solvers
.venv/bin/python -m smtselect --run .cache/solvers-2026/commands.json examples/product.smt2

# 使用保存的冻结预测与参考测量复算正式结果
.venv/bin/python -m smtselect.coverage.transfer_score score primary
.venv/bin/python -m smtselect.coverage.transfer_score score cav

# 运行自动检查
.venv/bin/python -m unittest discover -s tests
```

首次使用结构提取需要 C++17 编译器。模型加载和可复用模块编译属于一次性初始化，逐题统计包含文件读取、特征提取、推理和实际求解。逐题输入、预测、运行记录、模型摘要与完整开发表均保存在实验目录。[安装](README.md) · [训练复现](studies/coverage/transfer/LEARNING.md) · [发布摘要](studies/coverage/transfer/release.json)
