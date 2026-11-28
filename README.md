# 基于机器学习与深度学习的 SMT 求解器自适应选择方法

*Adaptive SMT Solver Selection Based on Machine Learning and Deep Learning*

对一个单查询 QF_NIA 文件，程序在启动任何求解器之前，从 Z3、cvc5、Yices2 中选定一个，给它剩余的全部时间。预测命中率是选中可解候选的题数除以三方解集并集的题数。若 Z3 和 cvc5 都能解，选中任一个均得一分。若只有 Z3 能解，选择另外两个均得零分。含预处理开销的端到端解出数另列。线上求解入口对每题最多启动一次进程。[逐题覆盖率、漏解与固定基线](studies/coverage/README.md)

训练时，每题有三个成功位。例如 `[1,1,0]` 同时奖励选 Z3 和选 cvc5。训练和实求调用同一预处理，统计公式规模、算术次数、变量界、重复乘积和匿名子表达式。决策树、随机森林、XGBoost、MLP 等根据这些特征估计候选的成功情况，按历史源程序留出中的集合命中数选型。聚类实验还检查同一结构组在训练和测试时是否偏好同一个求解器。不同实验分别留出源程序、整个家族或下一届的新公式。[共享特征实现](smtselect/coverage/single_features.py) · [成功集合与训练方法](studies/coverage/matched/SET_LABELS.md) · [聚类与 MachSMT 对照](studies/fastest/README.md)

**2026 年 1,329 道跨年新题，单引擎时限 1200 秒。** 三个候选分别实跑全部公式，合计能解 1,108 道。首轮部署的策略命中 **1,066/1,108（96.21%）**，比固定 Z3 的 1,022 道多 **44** 道。固定 Yices2 解出 1,013 道，cvc5 解出 731 道。模型补回 Z3 未解的 64 道，同时漏掉 Z3 可解的 20 道，距并集还有 42 道。训练时进一步剔除所有同源程序后，单选命中 **1,036/1,108（93.50%）**，仍比最强固定求解器多 14 道。两套模型和逐题选择均在公布这些单引擎成绩前冻结。[默认模型逐题结果](studies/coverage/single/window_temporal/results.json) · [源程序完全隔离](studies/coverage/single/window_cold/results.json) · [三方原始测量](studies/coverage/standalone/reference.csv.gz)

随后从原文件重做预处理并实际求解，1,329 题各启动一个求解器。实际解出参考并集中的 **1,064/1,108（96.03%）**，比固定 Z3 多 **42** 道。另有 2 道参考运行三者均超时的题本次给出正确答案，实际共解出 1,066 道。全部测试题平均 PAR-2 为 **487.73 秒**，三个固定候选中最低为 Yices2 的 **578.54 秒**。[线上逐题记录](studies/coverage/single/window_temporal/live.csv.gz) · [实求统计](studies/coverage/single/window_temporal/live_results.json) · [Cactus 图](studies/coverage/single/window_temporal/cactus.png)

在全部 25,358 道 CAV 公式上按源程序做四折嵌套验证。加入有向公式图特征后，单选命中 **19,539/20,320（96.16%）**，比固定 Z3 的 18,861 道多 **678** 道，比原单选方法的 19,522 道多 **17** 道。在只有一到两个候选能解的 7,897 道题中，策略命中 7,116 道。另将五个完整家族的 22,091 道题一起留出时，单选命中 **15,513/17,266（89.85%）**，固定 Z3 解出 **15,914** 道。[有向图模型、分折成绩与配对区间](studies/coverage/transfer/README.md) · [原方法的四折明细](studies/coverage/single/FOLDS.md) · [聚类实例](studies/coverage/single/README.md)

2026 年官方 cvc5 单查询启动脚本启用了 `--use-portfolio`。本项目实测显式关闭该选项，并指定 Z3 预处理后只调用一次 SMT 搜索。原竞赛条目的解集并集为 1,127 道，和本次单引擎并集共有 1,094 道。[竞赛回放与单引擎实测](studies/coverage/README.md) · [官方 cvc5 运行包](https://zenodo.org/records/20571963) · [实求命令](examples/commands.json)

## 新增测试与固定求解器对照

新增 3,484 题，三方可解并集为 3,245 题。冻结的候选策略单选命中 **3,192 题（98.37%）**，最强固定求解器 z3 命中 3,107 题。在原文件上每题实际运行一方，限时内覆盖并集中的 **3,195 题（98.46%）**。已按登记条件升级为默认策略。[各组预测与实求结果](studies/coverage/transfer/FRESH.md)

## 使用

从仓库根目录运行。默认使用 `--coverage primary`，对应在新增 3,484 题的成绩公布前冻结、并通过发布条件的 `structure_primary`。训练使用相同求解器版本的历史实测，并以较低权重利用 CAV 旧版本的运行记录，按源程序留出验证。部署预算为 1200 秒。若要求原 2026 测试与历史训练连源程序也完全不同，使用 `--coverage unseen_program`，对应独立训练的 `window_cold`。一次传入多个文件会复用模型，每题输出一行 JSON，包含实际所选求解器和选择开销。预处理首次使用时通过 C++17 编译器编译结构提取模块，后续调用复用缓存。[当前发布记录](studies/coverage/transfer/release.json) · [原部署选择记录](studies/coverage/single/deployment.json)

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
