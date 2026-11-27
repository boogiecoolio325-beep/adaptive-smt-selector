# 三个单引擎的解集覆盖

## 2026 跨年部署策略

在同一服务器上，Z3 4.16.0、cvc5 1.3.5.dev、Yices2 2.7 各自对每个原始输入运行一次，每次限一个物理核、4 GiB 地址空间和 1200 秒。1,329 个实例中，1,108 个至少有一个候选及时给出正确答案，其余 221 个单列。下面按冻结选择是否属于成功集合计分。[三方的 3,987 次实测](../standalone/reference.csv.gz) · [实际运行参数](../standalone/commands.json)

| 1200 秒实验 | 命中 / 并集 | 命中率 | 距并集 | 相对固定 Z3 |
|---|---:|---:|---:|---:|
| 默认 XGBoost 单选 | **1,066 / 1,108** | **96.21%** | 42 | **+44** |
| 排除所有测试源程序的单选 | **1,036 / 1,108** | **93.50%** | 72 | **+14** |
| 固定 Z3 | 1,022 / 1,108 | 92.24% | 86 | 0 |
| 固定 Yices2 | 1,013 / 1,108 | 91.43% | 95 | −9 |
| 固定 cvc5 | 731 / 1,108 | 65.97% | 377 | −291 |

默认模型在 Z3 漏解的题上补回 64 道，同时丢失 20 道 Z3 可解题，填补了固定 Z3 到并集之间 86 道差距的 51.16%。排除同源程序后分别为补回 52 道、丢失 38 道。仅看一到两方可解、选错会改变成败的 439 题，默认模型命中 397 道（90.43%），固定 Z3 命中 353 道，等概率随机单选期望为 253 道。仅 cvc5 能解的 5 题命中 1 题。VeryMax 占三方并集的 940 题，贡献了相对 Z3 的 32 个净增命中。MathProblems 的 23 道有解题中，默认模型命中 14 道，固定 Yices2 命中 22 道。[逐家族、逐成功集合统计](window_temporal/results.json) · [源程序隔离的逐项统计](window_cold/results.json)

为估计题目来自不同源程序时的波动，将同一源程序的所有公式一起有放回抽取，重复 10,000 次。每次按该次抽样的三方并集计分，并重新取三个固定求解器中的最高分。默认模型比最强固定策略高 **3.97 个百分点**，配对自助法的 95% 百分位区间为 **+1.82 至 +5.36**。源程序完全隔离时，观察到的增量为 **1.26 个百分点**，区间为 **−1.57 至 +2.60**。区间反映这 379 个源程序的样本构成变化，各模型和逐题选择在抽样中保持冻结。[配对区间与三项固定对照](paired_intervals.json) · [重采样实现](../../../smtselect/coverage/paired_intervals.py)

同一清单在官方比赛配置下的三方并集是 1,127，和本次单引擎并集相交 1,094。两批记录各有 33 道仅比赛配置能解、14 道仅本次单配置能解。默认模型的 1,066 次命中里，1,053 道也属于比赛并集，13 道来自后者的 14 道。原竞赛模型改在这三个单引擎上计分命中 1,026/1,108。[原竞赛模型的单引擎成绩](../standalone/results.json) · [两个解集与默认模型的交集](window_temporal/results.json)

在读取本次三个独立引擎的测试结果前，已经冻结两个模型和各自全部 1,329 次单选。默认模型对每个输入提取公式 DAG、算术界与匿名子表达式特征，用 XGBoost 分别估计三方成功分数，把原始公式交给最高分的一方。它从 4,096 个同版本历史实例学习 300 秒内的成功集合，辅以较低权重的 16,621 个旧版本 CAV 样本。用其中有完整 1200 秒测量的 768 个历史实例按源程序做四折验证，选型命中 507/559，逐折在训练集选择固定求解器命中 448/559。[完整验证比较](window_temporal/validation.json) · [模型及测试预测的冻结提交](https://github.com/boogiecoolio325-beep/adaptive-smt-selector/commit/49561af)

另一个模型把测试清单中的所有源程序都从训练中剔除。在剩余的 851 个同版本历史实例中，253 个有完整的 1200 秒记录。该条件下，开发验证选择用这 253 题的成功集合直接训练极端随机树，命中 189/195，对应的逐折固定策略命中 180/195。两个模型测试的都是同一批 12 个家族、379 个源程序的 1,329 道新公式。两个方案的训练与测试在路径、公式内容、规范形式、结构指纹和匿名图指纹上均无交叉。默认方案的同版本历史数据与测试共享 277 个源程序，完全隔离方案共享 0 个。[默认方案训练清单核查](window_temporal/isolation.json) · [源程序隔离核查](window_cold/isolation.json) · [分时限训练方法](../matched/WINDOWS.md)

源程序组依据各数据集的文件命名规则辨认。例如，同一 VeryMax 程序产生的多个证明义务归为一组。缺少可辨认源程序编号的家族整体归入一组。组名用于划分与审计，预测只读取公式结构。[源程序分组规则](../../../smtselect/coverage/temporal.py)

同时冻结的研究对照里，成对模型在默认历史条件下覆盖 1,072/1,108，加入变量关联特征的模型在源程序隔离条件下覆盖 1,050/1,108。两者在各自历史开发验证中的命中数均低于已部署模型，正式成绩沿用事先的开发集选择。[候选比较与选择记录](deployment.json) · [成对模型的测试成绩](pair_gate_temporal/results.json) · [变量关联特征的测试成绩](incidence_cold/results.json)

### 默认策略从原始输入实际求解

独立于建立参考并集的三方运行，在同一服务器上让默认模型重新读取每个原始文件，做预处理、选型并执行。每题的特征提取、预测和所选求解器共用 1200 秒，进程启动前已加载模型与可复用的特征模块。1,329 个输入产生 1,329 次求解器启动，每个输入恰好一次，全部选择与冻结记录一致。预处理和预测用时的中位数为 0.177 秒，95% 分位数为 1.142 秒。[逐题选择、启动数量与运行耗时](window_temporal/live.csv.gz) · [运行机器和资源](window_temporal/live_machine.json)

| 实际运行 | 参考并集内解出 | 全部 1,329 题中解出 | 已解题平均耗时（秒） | 全部题平均 PAR-2（秒） |
|---|---:|---:|---:|---:|
| 默认单选 | **1,064 / 1,108** | **1,066** | 15.94 | **487.73** |
| 固定 Z3 | 1,022 / 1,108 | 1,022 | 34.57 | 580.99 |
| 固定 Yices2 | 1,013 / 1,108 | 1,013 | 10.35 | 578.54 |
| 固定 cvc5 | 731 / 1,108 | 731 | 64.82 | 1,115.56 |

实际覆盖参考并集的 **96.03%**。相对固定 Z3，补回 64 题，丢失 22 题，净增 42 题。冻结预测命中的 1,066 题有 2 题在重跑时超时。另外 2 题在三路参考测量中均超时，单选实跑分别由 Z3、cvc5 给出 UNSAT、SAT，均与官方记录一致。表中 PAR-2 对未解题计 2,400 秒，已解题按实际墙钟时间计入。[逐项实求统计](window_temporal/live_results.json) · [三方参考运行](../standalone/reference.csv.gz)

![2026 年实求累计解出数和耗时](window_temporal/cactus.png)

## CAV 2025 的 300 秒实验

在 CAV 2025 作者的公开记录中，Z3 4.13.3 使用显式 SMT tactic，cvc5 1.2.0 使用默认关闭的 portfolio 选项，Yices2 使用作者发布的 yices2-new。三者独立运行，时限均为 300 秒。作者脚本分配 8 GiB 地址空间。共有 25,358 题拥有三份记录。每题预先冻结一个选择。只要选中的求解器属于该题能在 300 秒内返回正确 SAT 或 UNSAT 的候选集合，就算预测正确。另将预处理与推理耗时加到所选程序的实测耗时，计算总时限内的解出数。[原始运行包和 Figure 6 脚本](https://zenodo.org/records/15518230) · [数据与脚本散列](inputs.json) · [预测冻结提交](https://github.com/boogiecoolio325-beep/adaptive-smt-selector/commit/e56882e)

| 300 秒时限 | 测试题数 | 三方并集 | 选中可解求解器 | 预测命中率 | 计开销解出 | 固定 Z3 | 预测相对 Z3 补回 / 丢失 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 留出 412 个源程序，极端随机树 | 4,679 | 3,612 | **3,461** | **95.82%** | 3,460 | 3,316 | **193 / 48** |
| 留出五个完整家族，XGBoost | 22,091 | 17,266 | **15,513** | **89.85%** | 15,512 | 15,914 | **673 / 1,074** |
| 全部公式按源程序轮流留出，只用成功集合训练 | 25,358 | 20,320 | **19,522** | **96.07%** | 19,521 | 18,861 | **899 / 238** |

完整四折覆盖 1,621 个源程序组，每个公式恰有一个折外预测。四个外折的命中数分别超过固定 Z3 的 151、127、212、171 题。此行和两个留出实验使用同一历史库，各自计分。[四折训练与隔离方法](FOLDS.md) · [所有折外集合命中](program_folds.json)

源程序实验训练了 17,408 题，覆盖 1,091 个其他源程序；测试包含 11 个家族。固定 Z3 距并集还差 296 题，单选预测净补回 145 题，剩余 151 题。另有 1 题预测命中，但加上预处理时间后超时。等概率随机选择三个候选的期望解出数为 2,903.33。仅一方能解的题中，模型命中 Z3 的 227/263、cvc5 的 0/21、Yices2 的 130/189。[逐题解集](single_program/outcomes.csv.gz) · [四折训练结果](single_program/validation.json) · [分区与去重](single_program/isolation.json)

五家族实验训练了另外七个家族的 2,866 题。模型在开发四折较固定策略多解 38 题，推广到测试家族后，选中可解候选的题数较固定 Z3 少 401，计入开销的解出数少 402。两种划分中，路径、去元数据内容、规范形式、结构指纹、匿名图邻域指纹在开发和测试间各有零交集。两次模型选择均在读取相应测试答案前完成。两行测试集合部分重叠，各自计分。[五家族逐题解集](single_family/outcomes.csv.gz) · [五家族验证结果](single_family/validation.json) · [五家族隔离核对](single_family/isolation.json)

在源程序测试的 122 道仅 Z3 和 cvc5 能解的题中，模型选中了其中之一 110 次，另有 12 次选了 Yices2。GCD 的 p23171 题上，cvc5 用 0.565 秒、Z3 用 2.206 秒返回 UNSAT，模型选了 Z3，记为命中。Fibonacci 的 p22880 题上，仅 Z3 在 8.919 秒返回 SAT，模型选了 Yices2，记为失误。三者都解不出的 1,067 题保留在清单中，在命中率分母外。[全部八种可解集合与选型](single_program/results.json) · [逐题参考时间](single_program/reference.csv.gz) · [计分口径](../matched/SET_LABELS.md)

![每种可解集合中选对的实例数](successful-sets.png)

三者都能解的实例上，任何单选都得一分。只看选择能改变成败的 1,653 道源程序留出题，模型命中 1,502 道（90.87%），固定 Z3 命中 1,357 道，等概率随机单选的期望为 944.33 道。其中仅一方能解的 473 道，三者分别为 357、263 和 157.67。五家族留出的 7,329 道成败有分歧的题上，模型命中 5,576 道，固定 Z3 命中 5,977 道。这些子集说明提升出现在什么题上；总命中率仍按完整并集计分。[源程序逐类统计](single_program/results.json) · [未见家族逐类统计](single_family/results.json)

## 预处理能区分哪些题

训练和预测均从断言 DAG 提取变量、布尔连接、次数、数值及共享结构，对受限整数乘积和等式做代数预处理，统计改写前后的变化，再计数匿名子表达式和边。模型输入中没有路径、家族、状态或运行结果；原公式字节数是一个规模特征。分组实验在开发集学习 24 个聚类中心，在新公式上用同一个变换和中心分配组别。[共享预处理函数](../../../smtselect/coverage/single_features.py) · [分组与成功率模型](../../../smtselect/coverage/single_model.py)

| 源程序留出中的聚类 | 开发题数 | 测试活跃变量中位数 | 非线性乘积中位数 | 有限界整数变量中位数 | 测试并集 | 各固定候选可解 Z3 / cvc5 / Yices2 | 开发组选出的候选 |
|---|---:|---:|---:|---:|---:|---|---|
| 11 | 1,331 | 49.5 | 51 | 4 | 453 | 447 / 232 / 367 | Z3 |
| 3 | 929 | 333.5 | 447 | 39 | 370 | 296 / 196 / 343 | Yices2 |
| 10 | 835 | 745 | 358 | 20 | 373 | 358 / 271 / 351 | Yices2 |

表内 11、3 两组的历史偏好在留出的程序上得到验证，第 10 组的最佳求解器发生了变化。按训练组成功数直接给各测试组分一个求解器、暂免特征开销，可覆盖 3,432/3,612。即使事后使用测试标签给每组指定最佳候选，也只能覆盖 3,456/3,612。逐题极端随机树命中 3,461 题，计入开销解出 3,460 题。完整的模型特征在该测试上有 4,626 个不同向量，精确重合的向量没有造成必然漏解；余下 151 次预测失误不能归因于完全相同的特征。五家族测试上，按同样 24 个中心每组固定一位候选的事后上限为 16,091/17,266。[各组特征分位数与成败](single_program/structure_audit.json) · [家族留出分组上限](single_family/structure_audit.json)

## 哪些特征对集合命中有贡献

在 2026 年测试上固定已部署的权重，在每个测试家族内部随机打乱一个特征组，其他输入值保留原位。五次重复中，默认模型在打乱匿名子表达式、代数结构、基础 DAG 后平均分别多漏 **26.4、14.0、6.2** 题。下图的点为均值，线段是五次的最小值到最大值。[默认 XGBoost 特征实验](window_temporal/coverage_ablation.json) · [隔离源程序模型的特征实验](window_cold/coverage_ablation.json)

![两个单选模型在同家族内打乱特征后的额外漏解数](feature-contribution.png)

另将相同的历史训练样本、目标和已选超参数固定，删除部分特征后重新拟合。只保留基础 DAG 时，默认训练方法命中 **1,071** 道，原完整模型为 **1,066**。在完全隔离源程序的训练条件下，基础 DAG 命中 **1,034**，加入代数结构后为 **1,050**，完整模型为 **1,036**。置换反映已训练模型依赖哪些输入，重训消融反映其余特征能否补上信息。上述研究对照在正式结果冻结后计算。[共享消融与重训实现](../../../smtselect/coverage/single_ablation.py)

固定开发集选出的模型类型、超参数与训练行，只删除相应特征后重新训练。源程序留出上，原始 DAG 单独命中 3,447 题，加匿名图邻域后为 3,468，全部特征为 3,461。五家族留出上分别为 14,669、15,671、15,513。原始树已经固定后，在同一测试家族内随机打乱图邻域，五次平均分别减少 125.4 和 110.4 个命中。消融用于解释已公开模型；上线版本依据开发折确定。[源程序消融](single_program/coverage_ablation.json) · [五家族消融](single_family/coverage_ablation.json)

## 使用与复算

在独立工作副本中，仅使用仓库提供的历史特征和运行记录重新拟合两个 2026 模型。两个模型的权重文件逐字节一致，历史折验证、训练清单和每个模型的全部 1,329 个选择也一致。再从原始公式运行线上预处理，默认策略选了 666 次 Z3、91 次 cvc5、572 次 Yices2，全部与冻结选择相符。[独立重训记录](deployment_refit.json) · [默认策略原文件复核](window_temporal/online_verification.json) · [隔离源程序策略原文件复核](window_cold/online_verification.json)

```bash
.venv/bin/python -m smtselect examples/product.smt2
.venv/bin/python -m smtselect.coverage.single_score score --source primary unseen_program
.venv/bin/python -m smtselect.coverage.single_live score --source primary
.venv/bin/python -m smtselect.coverage.paired_intervals
.venv/bin/python -m smtselect.coverage.single_ablation --source window_temporal window_cold
.venv/bin/python -m smtselect.coverage.plot
.venv/bin/python -m smtselect --coverage single_program examples/product.smt2
.venv/bin/python -m smtselect --coverage single_program --run examples/commands-cav25.json examples/product.smt2
.venv/bin/python -m smtselect.coverage.single_score score --source single_family single_program
.venv/bin/python -m smtselect.coverage.single_audit --source single_family single_program
```

若要在自己的 Linux 机器重新实跑 2026 测试，可在独立工作副本中执行以下命令。第一条按竞赛清单从带散列校验的原始归档提取公式。实求命令从中核对全部 1,329 个测试输入，`--workers` 控制可同时处理多少道独立题，每道题各用一个核。逐题记录会写入该工作副本，缓存支持续跑。[归档与下载散列](../../../smtselect/data.py) · [单选实跑与计分实现](../../../smtselect/coverage/single_live.py)

```bash
.venv/bin/python -m smtselect.data --year 2026 --cache .cache/nia-source --output .cache/nia-source/table.csv.gz
.venv/bin/python -m smtselect.coverage.install_solvers
.venv/bin/python -m smtselect.coverage.single_live measure --source primary --formulas .cache/nia-source/QF_NIA --bins .cache/solvers-2026/z3 .cache/solvers-2026/cvc5 .cache/solvers-2026/yices2 --cache .cache/actual-runs --workers 4
.venv/bin/python -m smtselect.coverage.single_live score --source primary
```

严格复现 CAV 实求需要将命令表中的程序名指向 Figure 6 对应版本。单选成绩的复算使用随仓提供的逐实例数据。重新提取和训练可先解开 CAV 归档中的三份 logs/nia/*.json.zst 与原始 QF_NIA，按下列命令指定当前及历史公式目录。新的机器实测开销会影响贴近截止时间的题。[CAV 二进制构建说明](https://zenodo.org/records/15518230) · [2024 历史公式](https://zenodo.org/records/11061097)

```bash
.venv/bin/python -m smtselect.coverage.single_features --cache "$CAV_DIR" --later "$QF_NIA_2026" --workers 24
.venv/bin/python -m smtselect.coverage.single_train --cache "$CAV_DIR" --source single_family single_program
.venv/bin/python -m smtselect.coverage.single_score reference --cache "$CAV_DIR" --source single_family single_program
.venv/bin/python -m smtselect.coverage.single_score score --source single_family single_program
```

训练目录取 `$CAV_DIR/formulas/non-incremental/QF_NIA` 和 `$CAV_DIR/logs/nia`。原始日志名称为 `z3-no-seq-portfolio.json.zst`、`cvc5.json.zst`、`yices2-new.json.zst`。项目还将同一数据源训练的模型迁移到 2026 年 1,329 个公开的新实例，并用与正式实求完全一致的三份二进制重新建立该测试的参考解集。[同一清单与配置](../standalone/PROTOCOL.md) · [与同版本本地历史数据的训练对照](../matched/WINDOWS.md)
