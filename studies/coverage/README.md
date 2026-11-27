# 单选求解器的解集覆盖

每个实例在启动进程前选定一个求解器。分母为三个候选在共同截止时间内能解出的实例并集，分子为所选求解器计入逐例开销后解出的并集内实例数。一题有多个候选能解时，选中任何一个及时返回正确答案的候选均得一分。最快者准确率另见分类实验。[预定覆盖指标与划分](PROTOCOL.md) · [最快者与聚类实验](../fastest/README.md)

## 六套第一轮覆盖结果

| 运行来源 | 测试题数 | 三方并集 | 单选解出 | 覆盖率 | 距离并集 | 最强固定解出 | 相对它补解 / 漏解 |
|---|---:|---:|---:|---:|---:|---:|---:|
| CAV 2025，300 秒 | 8,542 | 6,604 | 6,280 | 95.09% | 324 | Z3，6,280 | 0 / 0 |
| SMT-COMP 2024，1200 秒 | 4,250 | 3,449 | 2,848 | 82.57% | 601 | Z3，3,291 | 112 / 555 |
| SMT-COMP 2022，1200 秒 | 4,314 | 3,379 | 2,902 | 85.88% | 477 | Z3，3,125 | 38 / 261 |
| SMT-COMP 2023，1200 秒 | 4,235 | 3,369 | 3,103 | 92.10% | 266 | Z3，3,161 | 3 / 61 |
| Elster 单家族，5 秒 | 146 | 76 | 57 | 75.00% | 19 | Yices2，63 | 9 / 15 |
| 本机五个留出家族，5 秒 | 614 | 328 | 247 | 75.30% | 81 | Yices2，296 | 23 / 72 |

前五行在提出覆盖目标时已有最快者实验结果，属于回顾性比较。614 题的全部单选预测先提交，之后才测本机成绩。各年份含重复公式，表中各行独立解释。模型以开发家族四折的实际解出数为训练选择依据。CAV 的开发验证选择了固定 Z3。在五个留出家族上，模型在 9 个开发家族中的验证成绩为 617/639，最高固定基线为 616/639。到测试家族后它 507 次选了 Z3，107 次选了 Yices2。把开发集里的微小增益推广到新家族产生了 72 个相对固定 Yices2 的漏解。[614 题盲测前封存](https://github.com/boogiecoolio325-beep/adaptive-smt-selector/commit/e1e99bbd88b2dbcd0883d17e2ae4b333b4ae43eb) · [逐题结果](panel/outcomes.csv.gz)

本机使用 Z3 4.16.0、cvc5 1.2.0、Yices 2.7.0。三者分开实测、固定物理核、轮换顺序，每个实例各做三次，失败按无穷大取中位数，至少两次成功才计入解集。线上候选只运行一次。归档实验沿用官方求解版本、时限和原始输入。模型从同一训练划分独立选择语法统计或规范化的结构特征。命令行的特征提取和求解共用总时限，模型加载和可复用的一次性构建单列。[2022 原始成绩](https://smt-comp.github.io/2022/results/qf-nonlinearintarith-single-query) · [2023 原始成绩](https://smt-comp.github.io/2023/results/qf-nonlinearintarith-single-query) · [CAV 原始运行档案](https://zenodo.org/records/15518230)

## 使用和复算

2025 年较大开发集的两份已知留出清单另作比较。为隔离结构碰撞，从原有 10,689 条开发记录中再排除 43 条。在 2026 年 1,329 个跨年新实例上，单选随机森林补解固定 Z3 漏掉的 10 题，漏掉 Z3 可解的 2 题，解出 **1047/1127**，固定 Z3 为 **1039/1127**。训练未见的顶层家族单独计为 124/149。相同开发数据面向 2025 年四个未见家族的策略解出 956/1183，固定 cvc5 为 1098/1183。两套模型均按开发验证选取。[跨年预测与解集](official/cross26/results.json) · [四家族留出结果](official/family25/results.json) · [划分与训练协议](official/PROTOCOL.md)

```bash
.venv/bin/python -m smtselect --coverage comp24 examples/product.smt2
.venv/bin/python -m smtselect --coverage cross26 examples/product.smt2
.venv/bin/python -m smtselect --coverage panel --run examples/commands-fastest-local.json examples/product.smt2
.venv/bin/python -m smtselect.coverage.score
```

每个来源下的 `predictions.csv.gz` 包含求解前的唯一选择、特征及推理耗时。`outcomes.csv.gz` 给出实例 ID、实际解题情况及哪些候选能解，`results.json` 给出各家族、各固定求解器、独解题以及与最强固定基线的逐题补漏。固定求解器的开销按其所需输入准备单独计时。[覆盖训练实现](../../smtselect/coverage/train.py) · [独立计分实现](../../smtselect/coverage/score.py)
