# 基于机器学习与深度学习的 SMT 求解器自适应选择方法

*Adaptive SMT Solver Selection Based on Machine Learning and Deep Learning*

输入一个单查询 QF_NIA 的 `.smt2` 文件，可以给 Z3、cvc5 和 Yices2 排名，也可以在同一总时限内执行一份带短探测的调度。最新实验在与开发集完全不同的五个家族、8,542 个新公式上评估。两种预算都选出了先给 cvc5 至多 3 秒、再给 Yices2 至多 12 秒、最后交给主选求解器的策略。[大测试集实验与复现](studies/isolated/README.md) · [按家族、路径、公式及结构进行的隔离审计](studies/isolated/isolation.json)

| 公开档案 | 测试题 | 固定 Z3 解出 | 新模型单选 | 开发集选出的带探测调度 | 调度覆盖三者并集 | 平均 PAR-2，Z3 → 调度 |
|---|---:|---:|---:|---:|---:|---:|
| CAV 2025，300 秒 | 8,542 | 6,280 | 6,280 | **6,440** | 6,440 / 6,604 | 170.81 → **156.46 秒** |
| SMT-COMP 2024，1,200 秒 | 4,250 | 3,291 | 3,285 | **3,364** | 3,364 / 3,449 | 572.97 → **522.10 秒** |

比赛组的 4,250 道题也在 CAV 组中，成绩按各自档案分别比较。固定相同的两个探测，再把末段固定为开发集上的最强单个求解器 Z3，两组分别解出 6,440 和 3,370 题。这项事后归因对照表明，短探测贡献了主要收益。比赛组的净增题数集中在 VeryMax。另行训练的逐题策略树按乘法节点数选择求解顺序，比赛组多解 32 题。[可直接执行的两条筛选规则](studies/isolated/README.md#可直接执行的逐题筛选规则)[同探测对照与逐家族结果](studies/isolated/README.md#家族构成)

```bash
.venv/bin/python -m smtselect --model studies/isolated/comp24/model.joblib --plan examples/product.smt2
.venv/bin/python -m smtselect --fixed-plan studies/isolated/comp24/fixed_plan.json examples/product.smt2
```

下文保留前两轮的 SMT-COMP 2025 家族留出实验与 2026 跨年实验。省略 `--model`、`--fixed-plan` 时，CLI 使用原有 2026 配置和模型；其在 1,329 个跨年去重新实例上单选解出 1,045 例，固定 Z3 解出 1,039 例。[2026 逐实例预测](results/external_2026/test_predictions.csv)

## 使用

项目提供训练好的模型和结果表。在 Linux、Python 3.12 上，从仓库根目录运行以下命令即可得到排名。一次传入多个文件会复用内存中的模型，每个文件输出一行 JSON。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m smtselect examples/product.smt2
```

示例公式要求两个大于 1 的整数之积为 35。发布模型选出 `Z3-alpha2-base`，预测 PAR-2 为 477.13 秒，随后是 cvc5 的 706.21 秒和 Yices2 的 871.13 秒。估计值包含同一叶节点中历史失败实例的惩罚。本机用比赛 Z3 4.16.0 实际执行该例，返回 `sat`。在 VeryMax 的 `From_AProVE_2014__TaylorSeriesRec.jar-obl-13__terminationQ_1_0.smt2` 上，模型选出 Yices2，比赛二进制 Yices 2.7.0 同样返回 `sat`。

要实际求解，将命令配置指向本机已安装的对应版本，再加 `--run`。配置使用参数数组，程序把输入文件追加到数组末尾。示例配置中的可执行文件名通过 PATH 查找，含斜杠的相对路径以配置文件所在目录为起点。[命令配置](examples/commands.json) · [2026 Z3 配置](https://github.com/SMT-COMP/smt-comp.github.io/blob/6e327cced1289e0925bb444de23ebc24f45db6a0/submissions/z3-alpha2-base.json) · [cvc5 配置](https://github.com/SMT-COMP/smt-comp.github.io/blob/6e327cced1289e0925bb444de23ebc24f45db6a0/submissions/cvc5.json) · [Yices2 配置](https://github.com/SMT-COMP/smt-comp.github.io/blob/6e327cced1289e0925bb444de23ebc24f45db6a0/submissions/yices2.json)

```bash
.venv/bin/python -m smtselect examples/product.smt2 --run examples/commands.json
```

## 2026 跨年实验的单次筛选策略

1. 读取逻辑声明、变量、定义和断言，通过 Z3Py 解析公式，遍历共享的表达式 DAG，生成 38 个特征。路径、family、`:source`、`:status` 和求解成绩均排除在特征之外。
2. 沿最大深度为 8 的回归决策树找到当前实例的叶节点。对每个候选求解器，取该叶训练样本平均 PAR-2 的 **75%** 加上该求解器在开发集平均 PAR-2 的 **25%**。开发集先验按 Z3、cvc5、Yices2 排列，分别是 467.29、879.95、603.97 秒。
3. 选择估计成本最小者，给它全部剩余时间。例如非线性乘法占比不超过 0.3081457316875458，且断言至多 4 条时，精简后的规则直接选 Z3。在 1,329 个跨年测试实例上，规则选了 1,204 次 Z3 和 125 次 Yices2，cvc5 获选 0 次。[完整分支规则](artifacts/selector.rules.json) · [含三路成本的模型](artifacts/selector.joblib)

规则 JSON 中，每个分支将特征转成 IEEE-754 binary32 后与阈值比较，小于等于走 `le`，大于走 `gt`，叶子直接给出求解器名称。测试逐条检查了规则和模型在两个届次共 15,133 条公式记录上的选择一致性。

## 实验一、二　预测与求解性能

**跨年测试。** 两次实验都只用 2025 年 10 个开发家族的 10,689 个实例训练。跨年策略在开发集按完整 SMT-COMP family 路径做四折验证，例如 VeryMax 的 ITS、CInteger、SAT14 各自整组分折，以逐实例平均 PAR-2 选模型、家族样本权重和先验混合系数。2026 年的 QF_NIA 有 2,855 例。对照整个 2025 数据集，依次剔除 1,423 个重复路径、0 个改名但公式摘要相同的输入、103 个剩余的相同特征向量，保留 1,329 例。跨年方案在检查逐例测试成绩前写入 Git。[预定协议](https://github.com/boogiecoolio325-beep/adaptive-smt-selector/commit/c41254b0f8892f2d10159a084e847a75cb8d8be4) · [去重计数](results/external_2026/cohort.json) · [开发集验证](results/external_2026/validation.csv) · [官方赛道](https://smt-comp.github.io/2026/results/qf_nonlinearintarith-single-query/)

| 2026 跨年策略 | 解出 / 1,329 | 全部实例实际耗时之和¹（秒） | 平均 PAR-2（秒） | 最快求解器准确率 | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| 固定 Z3 4.16.0 | 1,039 | 309,789 | 538.66 | — | — |
| 固定 cvc5 | 952 | 625,641 | 819.02 | — | — |
| 固定 Yices2 | 1,006 | 392,367 | 589.59 | — | — |
| **决策树（发布策略）** | **1,045** | **307,615** | **525.65** | 35.14% | 0.216 |
| 随机森林 | 1,047 | 300,789 | 522.27 | 33.63% | 0.194 |
| XGBoost | 1,046 | 303,366 | 524.95 | 39.75% | 0.300 |
| 双隐藏层 MLP | 1,063 | 295,601 | 494.83 | 41.88% | 0.320 |
| 逐题事后最快（VBS 参考上界） | 1,127 | 235,127 | 378.13 | — | — |

¹ 每例累计墙钟时间截断于 1,200 秒。竞赛运行时间取自公开记录，自适应方法加上本机逐例提取与预测的实测时间。求解器运行在对应年份的竞赛机器上，因此该列是回放估计。每例成功时 PAR-2 取用时，超时、内存耗尽、unknown 或超出共同预算时计 2,400 秒。分类指标仅对有唯一最快成功答案的 1,127 例计算。PAR-2 包含全部 1,329 例。批量推理每例平均提取用时 45.29 毫秒、预测用时 0.038 毫秒。Python 解释器与模型的一次性冷启动另计。[完整时间指标](results/external_2026/performance.csv) · [分类统计](results/external_2026/classification.csv) · [混淆矩阵](results/external_2026/confusion.png)

相对固定 Z3，决策树补解了 9 例，漏掉了 Z3 能解的 3 例，净增 6 例，平均 PAR-2 降低 2.41%。MLP 的跨年观测成绩更高。发布策略沿用测试前的验证选择。四种模型均预测三路成本，MLP 采用 64、32 个隐藏单元，在训练折内对 log1p 特征标准化。[Cactus 图](results/external_2026/cactus.png) · [冻结模型及参数](results/external_2026/protocol.json)

| 2026 新实例分组 | 例数 | 发布策略解出 / PAR-2 | 组内最强固定基线解出 / PAR-2 |
|---|---:|---:|---:|
| 训练中见过的顶层家族 | 1,142 | 921 / 478.39 秒 | Z3，915 / 493.61 秒 |
| 训练中完全未见的顶层家族 | 187 | 124 / 814.31 秒 | cvc5，146 / 668.66 秒 |

**2025 年严格家族留出。** 原始 12,278 个竞赛实例全部匹配三方成绩，其中 10,405 个来自 VeryMax。按顶层家族数取整选出四个家族，使其总例数尽量接近数据量的 20%，最终得到 AProVE、Dartagnan、MathProblems、mcm 共 1,589 例。它们与开发集的顶层家族和去元数据公式摘要均无交集。其余 10 个家族按顶层家族四折验证，以各验证家族等权的平均 PAR-2 选出决策树。2025 年 Z3 使用官方独立运行的 `Z3-alpha-base` 配置。[2025 官方成绩](https://smt-comp.github.io/2025/results/qf_nia-single-query/) · [Z3 提交说明](https://github.com/SMT-COMP/smt-comp.github.io/blob/3aaaab1ef50b3d9f69874bdc64bf46846de97e38/submissions/z3alpha-base.json) · [划分与参数](results/protocol.json)

| 2025 未见家族策略 | 解出 / 1,589 | 平均 PAR-2（秒） |
|---|---:|---:|
| 固定 Z3 | 957 | 961.92 |
| 固定 cvc5 | 1,098 | 867.90 |
| 固定 Yices2 | 1,046 | 830.92 |
| 验证选出的决策树，单选 | 964 | 953.78 |
| 5 秒 Yices2 探测 + 决策树 | 1,055 | 813.55 |
| 逐题事后最快（VBS） | 1,183 | 636.53 |

单选在这组未见家族上落后于 Yices2。可选的两步策略由开发集折外成绩从无探测以及三种求解器的 1、5、20、60 秒探测中选出。若树本来就选 Yices2，直接给它剩余预算。否则先给 Yices2 至多 5 秒，获答就停止，其余情况把未用时间交给树选出的求解器。两次尝试和选择开销共用 1,200 秒。该回放比最佳固定 PAR-2 低 2.09%，解出数比固定 cvc5 少 43 例。短探测回放假设重启求解器的运行时间与竞赛记录一致。[探测验证](results/probe_validation.csv) · [逐家族成绩](results/by_family.csv) · [模型对比](results/performance.csv) · [Cactus 图](results/cactus.png) · [混淆矩阵](results/confusion.png)

```bash
.venv/bin/python -m smtselect examples/product.smt2 --model artifacts/family_holdout.joblib --plan
```

### 三个求解器的解集并集

这里的并集计入任一求解器在 1,200 秒内返回 sat 或 unsat 的实例。它给出单选能够覆盖的实例数上限。进一步按题事后选最快者，可得到平均 PAR-2 的理想值。

| 测试集 | 三者并集 | 固定求解器最高解出数 | 发布于该协议的单选树 | 单选覆盖并集 | 单选漏掉的可解题 |
|---|---:|---:|---:|---:|---:|
| 2026 跨年去重，1,329 例 | 1,127 | Z3，1,039 | 1,045 | 92.72% | 82 |
| 2025 四个未见家族，1,589 例 | 1,183 | cvc5，1,098 | 964 | 81.49% | 219 |

2026 年有 832 例三者全能解，202 例三者全未解，另外 295 例的求解成功与否取决于选择。固定 Z3 到并集有 88 例空间，决策树补解 9 例并损失 3 例，净填补 6/88（6.82%）。这 12 个与 Z3 成败不同的实例全都来自 VeryMax。若把实例视为独立配对，两侧精确 McNemar 检验得到 p=0.146。逐题最快者的平均 PAR-2 为 378.13 秒，发布树填补了 Z3 到该下界差距的 8.10%。2025 年五秒探测方案覆盖 1,055/1,183（89.18%），距并集还差 128 例。[逐求解器组合与逐家族统计](results/solver_union.json)

| 2026 年谁能在时限内解出 | 实例数 | 决策树漏掉 |
|---|---:|---:|
| 只有 Z3 | 50 | 2 |
| 只有 cvc5 | 18 | 18 |
| 只有 Yices2 | 21 | 17 |
| 只有 Z3、cvc5 | 53 | 1 |
| 只有 Z3、Yices2 | 104 | 0 |
| 只有 cvc5、Yices2 | 49 | 44 |
| 三者都能解 | 832 | 0 |

为了检查训练量的影响，固定发布树的超参数、10 个训练家族、2026 测试集及逐例选择开销，在每个训练家族内按比例嵌套抽样。各非全量档位重复 20 个随机种子。训练规模为 1,070、2,672、5,344、8,017 时平均解出 1,040.05、1,046.35、1,043.35、1,043.20 例，全量 10,689 条训练记录重拟合后复现了发布树的全部选择（解出 1,045 例）。VeryMax 占训练集的 97.34%，测试集中独靠 cvc5 的 18 例全部漏掉。在这批家族内扩充同分布实例，没有呈现稳定的额外覆盖收益。增加新家族能带来多大收益，仍需独立实验。[抽样结果与范围](results/solver_union.json) · [复现代码](smtselect/coverage.py)

## 实验三、四　特征重要性与消融

| 特征组 | 计算内容 |
|---|---|
| 规模 | 声明数、断言数、删除元数据与注释后的公式命令字节数 |
| 布尔 | AND、OR、NOT、蕴含、ITE 节点数 |
| 算术 | 等式、distinct、不等式、加减、乘法、除法和余数 |
| 非线性 | 含至少两个变量相关因子的乘积数及比例、最大乘法元数、幂节点、可识别多项式子项的最大语法次数（上限 1,024） |
| 变量 | 活跃 Int/Bool 变量数、DAG 入边引用次数的均值和最大值、同一算子直接子项中不同变量的配对数 |
| 表达式结构 | 去重 DAG 节点与边数、从断言根出发的最长深度及其均值、最大元数、共享节点比例 |
| 数值 | 常数计数、绝对值的 log1p 均值与最大值、单位常数比例、直接数值系数的个数与大小 |

对已冻结的单选模型逐列打乱测试集，重复五次，用平均 PAR-2 增量衡量模型对该列的依赖。2026 测试上排在前面的是最大常数规模（+12.97 秒）、非线性乘法比例（+11.31 秒）和 NOT 节点数（+9.43 秒）。[特征实现](smtselect/features.py) · [重要性图](results/external_2026/importance.png) · [38 项完整排序](results/external_2026/importance.csv)

消融时每次删除一个特征组，用相同的训练集、模型类型和超参数重训。删掉数值组后平均 PAR-2 从 525.65 升至 534.47 秒，删掉规模组后为 533.04 秒。删掉非线性组后为 521.13 秒。置换衡量原树对某一列的依赖，消融允许新树利用其余相关特征重新分裂。消融保留全量特征提取开销，使比较反映选择差异。[消融图](results/external_2026/ablation.png) · [七组消融](results/external_2026/ablation.csv) · [2025 家族留出消融](results/ablation.csv)

## 重现实验

仓库中包含两份压缩 CSV、训练好的两种策略、逐例预测和绘图结果。CSV 保留实例完整相对路径、family、去元数据公式 SHA-256、特征、提取耗时、各求解器的原始状态与墙钟时间。以下命令使用随仓数据，输出模型和报表。重新测量的耗时会随机器和负载变化。

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m smtselect.experiment
.venv/bin/python -m smtselect.external
.venv/bin/python -m smtselect.coverage
```

从原始数据重建 CSV 时，需安装 `zstd` 命令。脚本下载并校验固定版本的文件，只解包 QF_NIA 对应实例。遇到缺失、重复、答案矛盾或解析失败会报出错误。特征来自原始 SMT-LIB 公式，成绩来自竞赛对打乱版本的运行。2026 规则使用上一年的基准库。[下载地址和 SHA-256](smtselect/data.py) · [SMT-LIB 原始公式](https://zenodo.org/records/15493090) · [2025 原始运行档案](https://zenodo.org/records/16875980) · [2025 比赛输入](https://zenodo.org/records/16887742) · [2026 竞赛规则](https://smt-comp.github.io/2026/rules.pdf)

```bash
.venv/bin/python -m smtselect.data --year 2025 --workers 8
.venv/bin/python -m smtselect.data --year 2026 --workers 8
```

方法参考 Scott 等人在 TACAS 2021 提出的 MachSMT。这里将性能回归限定在 QF_NIA，并单独评估非线性乘积、次数和数值系数特征。[MachSMT 项目与论文](https://machsmt.github.io/)
