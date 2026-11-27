# 三个单引擎的解集覆盖

在 CAV 2025 作者的公开记录中，Z3 4.13.3 使用显式 SMT tactic，cvc5 1.2.0 使用默认关闭的 portfolio 选项，Yices2 使用作者发布的 yices2-new。三者独立运行，时限均为 300 秒。作者脚本分配 8 GiB 地址空间。共有 25,358 题拥有三份记录。我们在每一题上冻结一个选择，把同一预处理与推理的耗时加到选中求解器的实测用时，只计截止前的 SAT 或 UNSAT。[原始运行包和 Figure 6 脚本](https://zenodo.org/records/15518230) · [数据与脚本散列](inputs.json) · [预测冻结提交](https://github.com/boogiecoolio325-beep/adaptive-smt-selector/commit/e56882e)

| 300 秒时限 | 测试题数 | 三方并集 | 单选解出 | 覆盖率 | 最强固定 Z3 | 相对 Z3 补解 / 漏解 |
|---|---:|---:|---:|---:|---:|---:|
| 留出 412 个源程序，极端随机树 | 4,679 | 3,612 | **3,460** | **95.79%** | 3,316 | **192 / 48** |
| 留出五个完整家族，XGBoost | 22,091 | 17,266 | **15,512** | **89.84%** | 15,914 | **672 / 1,074** |

源程序实验训练了 17,408 题，覆盖 1,091 个其他源程序；测试包含 11 个家族。固定 Z3 距并集还差 296 题，模型净补回 144 题，剩余 152 题。等概率随机选择三个候选的期望解出数为 2,903.33。仅一方能解的题中，模型命中 Z3 的 227/263、cvc5 的 0/21、Yices2 的 129/189。[逐题解集](single_program/outcomes.csv.gz) · [四折训练结果](single_program/validation.json) · [分区与去重](single_program/isolation.json)

五家族实验训练了另外七个家族的 2,866 题。模型在开发四折较固定策略多解 38 题，推广到测试家族后较固定 Z3 少解 402 题。两种划分中，路径、去元数据内容、规范形式、结构指纹、匿名图邻域指纹在开发和测试间各有零交集。两次模型选择均在读取相应测试答案前完成。两行测试集合部分重叠，各自计分。[五家族逐题解集](single_family/outcomes.csv.gz) · [五家族验证结果](single_family/validation.json) · [五家族隔离核对](single_family/isolation.json)

## 预处理能区分哪些题

训练和预测均从断言 DAG 提取变量、布尔连接、次数、数值及共享结构，对受限整数乘积和等式做代数预处理，统计改写前后的变化，再计数匿名子表达式和边。模型输入中没有路径、家族、状态或运行结果；原公式字节数是一个规模特征。分组实验在开发集学习 24 个聚类中心，在新公式上用同一个变换和中心分配组别。[共享预处理函数](../../../smtselect/coverage/single_features.py) · [分组与成功率模型](../../../smtselect/coverage/single_model.py)

| 源程序留出中的聚类 | 开发题数 | 测试活跃变量中位数 | 非线性乘积中位数 | 有限界整数变量中位数 | 测试并集 | 各固定候选可解 Z3 / cvc5 / Yices2 | 开发组选出的候选 |
|---|---:|---:|---:|---:|---:|---|---|
| 11 | 1,331 | 49.5 | 51 | 4 | 453 | 447 / 232 / 367 | Z3 |
| 3 | 929 | 333.5 | 447 | 39 | 370 | 296 / 196 / 343 | Yices2 |
| 10 | 835 | 745 | 358 | 20 | 373 | 358 / 271 / 351 | Yices2 |

表内 11、3 两组的历史偏好在留出的程序上得到验证，第 10 组的最佳求解器发生了变化。按训练组成功数直接给各测试组分一个求解器、暂免特征开销，可覆盖 3,432/3,612。即使事后使用测试标签给每组指定最佳候选，也只能覆盖 3,456/3,612。逐题极端随机树实得 3,460。完整的模型特征在该测试上有 4,626 个不同向量，精确重合的向量没有造成必然漏解；余下 152 题不能归因于完全相同的特征。五家族测试上，按同样 24 个中心每组固定一位候选的事后上限为 16,091/17,266。[各组特征分位数与成败](single_program/structure_audit.json) · [家族留出分组上限](single_family/structure_audit.json)

## 使用与复算

```bash
.venv/bin/python -m smtselect --coverage single_program examples/product.smt2
.venv/bin/python -m smtselect --coverage single_program --run examples/commands-cav25.json examples/product.smt2
.venv/bin/python -m smtselect.coverage.single_score score --source single_family single_program
.venv/bin/python -m smtselect.coverage.single_audit --source single_family single_program
```

严格复现 CAV 实求需要将命令表中的程序名指向 Figure 6 对应版本。单选成绩的复算使用随仓提供的逐实例数据。重新提取和训练可先解开 CAV 归档中的三份 logs/nia/*.json.zst 与原始 QF_NIA，按下列命令指定当前及历史公式目录。新的机器实测开销会影响贴近截止时间的题。[CAV 二进制构建说明](https://zenodo.org/records/15518230) · [2024 历史公式](https://zenodo.org/records/11061097)

```bash
.venv/bin/python -m smtselect.coverage.single_features --cache "$CAV_DIR" --later "$QF_NIA_2026" --workers 24
.venv/bin/python -m smtselect.coverage.single_train --cache "$CAV_DIR" --source single_family single_program
.venv/bin/python -m smtselect.coverage.single_score reference --cache "$CAV_DIR" --source single_family single_program
.venv/bin/python -m smtselect.coverage.single_score score --source single_family single_program
```

训练目录取 `$CAV_DIR/formulas/non-incremental/QF_NIA` 和 `$CAV_DIR/logs/nia`。原始日志名称为 `z3-no-seq-portfolio.json.zst`、`cvc5.json.zst`、`yices2-new.json.zst`。项目还将同一数据源训练的模型迁移到 2026 年 1,329 个公开的新实例，并用与正式实求完全一致的三份二进制重新建立该测试的参考解集。[同一清单与配置](../standalone/PROTOCOL.md) · [与同版本本地历史数据的训练对照](../matched/WINDOWS.md)
