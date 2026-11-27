# 基于机器学习与深度学习的 SMT 求解器自适应选择方法

*Adaptive SMT Solver Selection Based on Machine Learning and Deep Learning*

对一个单查询 QF_NIA 文件，程序在启动任何求解器之前，从 Z3、cvc5、Yices2 中选定一个，给它剩余的全部时间。预测命中率是选中可解候选的题数除以三方解集并集的题数。若 Z3 和 cvc5 都能解，选中任一个均得一分。若只有 Z3 能解，选择另外两个均得零分。含预处理开销的端到端解出数另列。线上求解入口对每题最多启动一次进程。[逐题覆盖率、漏解与固定基线](studies/coverage/README.md)

训练时，每题有三个成功位。例如 `[1,1,0]` 同时奖励选 Z3 和选 cvc5。训练和实求调用同一预处理，统计公式规模、算术次数、变量界、重复乘积和匿名子表达式。决策树、随机森林、XGBoost、MLP 等根据这些特征估计候选的成功情况，按历史源程序留出中的集合命中数选型。聚类实验还检查同一结构组在训练和测试时是否偏好同一个求解器。不同实验分别留出源程序、整个家族或下一届的新公式。[共享特征实现](smtselect/coverage/single_features.py) · [成功集合与训练方法](studies/coverage/matched/SET_LABELS.md) · [聚类与 MachSMT 对照](studies/fastest/README.md)

使用三个单引擎的 CAV 2025 真实记录，按源程序做四折嵌套验证，25,358 题每题都由未见过该源程序的模型选一次。三方并集有 20,320 题。选择器命中 **19,522/20,320（96.07%）**，最强固定 Z3 命中 **18,861（92.82%）**。模型净增 **661** 题，距并集还有 798 题。只看一到两个候选能解、选错会失败的题，命中 7,099/7,897。另留出五个完整家族的 22,091 题，单选命中 **15,513/17,266（89.85%）**，固定 Z3 为 **15,914**。[四折逐组命中与漏解](studies/coverage/single/FOLDS.md) · [严格单选实验与聚类实例](studies/coverage/single/README.md)

竞赛条目回放中，随机森林覆盖 2026 年三方并集的 **1088/1127（96.54%）**，固定 Z3 为 **1039/1127**。核查官方 cvc5 提交发现，其启动脚本显式启用 `--use-portfolio`。这组成绩描述的是选择一个竞赛条目的效果。当前实求命令显式关闭 cvc5 portfolio，并把 Z3 固定为预处理后只调用一个 SMT 搜索引擎。早期 5 秒本机测试使用默认 Z3 tactic；该配置可能依次运行不同搜索算法。[严格执行与归档回放](studies/coverage/README.md) · [官方 cvc5 运行包](https://zenodo.org/records/20571963) · [实求命令](examples/commands.json)

## 使用

从仓库根目录运行。默认使用 `--coverage primary`，对应在查看 2026 单引擎实测成绩前冻结的 `window_temporal`。训练使用相同求解器版本的历史实测，并以较低权重利用 CAV 旧版本的运行记录，按源程序留出验证。部署预算为 1200 秒。若要求历史训练样本与本次测试连源程序也完全不同，使用 `--coverage unseen_program`，对应独立训练的 `window_cold`。一次传入多个文件会复用模型，每题输出一行 JSON，包含实际所选求解器和选择开销。预处理首次使用时通过 C++17 编译器编译结构提取模块，后续调用复用缓存。[部署选择记录](studies/coverage/single/deployment.json)

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m smtselect examples/product.smt2
.venv/bin/python -m smtselect.coverage.install_solvers
.venv/bin/python -m smtselect --run .cache/solvers-2026/commands.json examples/product.smt2
.venv/bin/python -m smtselect --coverage unseen_program examples/product.smt2
```

只预测时无需安装外部求解器。在 x86-64 Linux 上执行安装命令会从作者公开的 SMT-COMP 归档提取经过 SHA-256 核对的三个二进制，并在项目缓存中生成命令表，自带逐进程 4 GiB 地址空间上限。已经下载的相同版本可重复使用。若使用自己的求解器安装，可按示例指定可执行文件和参数，程序把实际输入路径追加到参数数组末尾。[安装与校验实现](smtselect/coverage/install_solvers.py) · [2026 单配置命令表](examples/commands.json)

## 其他实验记录

最早的决策树、随机森林、XGBoost 和 MLP 预测各候选的 PAR-2。该实验提供训练量曲线、Cactus 图、逐列置换以及特征组消融。MachSMT 对照实验另记录经验成本回归、成对比较和纯聚类预测最快者的表现。本文开头的解集命中率由每题完整的成功候选集合计分。[历史成本实验](studies/cost-models.md) · [MachSMT 方法对照](studies/fastest/README.md) · [成功候选集合的定义](studies/coverage/matched/SET_LABELS.md)
