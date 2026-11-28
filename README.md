# 基于机器学习与深度学习的 SMT 求解器自适应选择方法

*Adaptive SMT Solver Selection Based on Machine Learning and Deep Learning*

本项目面向单查询 QF_NIA 公式，从 Z3、cvc5、Yices2 中为每个 `.smt2` 文件选定一个求解器。当前默认策略在新增 3,484 题的独立测试中，预测覆盖三方解集并集的 **98.37%**，从原文件实际求解覆盖 **98.46%**，达到本次 **96%** 的验收要求。[项目报告](REPORT.md) · [逐组实验结果](studies/coverage/transfer/FRESH.md)

## 当前结果

三个候选分别在相同条件下运行，3,484 题中至少一家能解 3,245 题。命中率的分母为这 3,245 题。若 Z3 与 cvc5 都能解，选中任意一家均算正确。每题预算为 1,200 秒、一个物理核和 4 GiB。

| 方法 | 覆盖并集中的题数 | 并集覆盖率 | 距并集 |
|---|---:|---:|---:|
| 学习策略的冻结预测 | **3,192** | **98.37%** | 53 |
| 学习策略的单次实际求解 | **3,195** | **98.46%** | 50 |
| 固定 Z3 | 3,107 | 95.75% | 138 |
| 固定 Yices2 | 3,084 | 95.04% | 161 |
| 固定 cvc5 | 2,604 | 80.25% | 641 |

预测比最强固定求解器多命中 **85 题**，实际求解多解出 **88 题**。全部测试题的平均 PAR-2 从固定 Z3 的 **279.94 秒**降至 **216.97 秒**。预测与另一次实求之间存在运行波动，两种统计均保留逐题记录。[冻结预测](studies/coverage/transfer/structure_primary/predictions.csv.gz) · [独立参考测量与统计](studies/coverage/transfer/primary_results.json) · [逐次实求](studies/coverage/transfer/structure_primary/live.csv.gz)

![新增测试的实际求解时间](studies/coverage/transfer/fresh-cactus.png)

## 求解器选择策略

1. 对原始公式执行统一预处理，提取变量、约束、布尔结构、算术次数、变量界、匿名子表达式与有向图邻域等特征。
2. 基础结构模型与图模型分别输出三方评分。当前部署使用 XGBoost，按开发集源程序留出验证确定权重。
3. 按 `score(s) = 0.7 × 基础模型评分(s) + 0.3 × 图模型评分(s)` 计算，取最高分的一家。完全同分时优先 Z3。
4. 将原始文件交给选定的求解器，使用扣除特征提取与推理开销后的剩余时间。每题最多启动一个候选进程。

训练和实求共用同一套特征提取。决策树、随机森林、XGBoost、MLP 等均保留对照实验，当前发布模型由开发集命中数决定。实测 cvc5 使用 `--no-use-portfolio`，Z3 使用固定的单次 SMT 搜索 tactic。[训练方法](studies/coverage/transfer/LEARNING.md) · [实际决策](smtselect/coverage/context_model.py) · [候选命令与二进制摘要](studies/coverage/standalone/commands.json)

## 训练与测试

当前模型使用 6,144 道同版本历史测量，其中 2,816 道采用 1,200 秒时限，3,328 道采用 300 秒时限。另有 12,579 道 CAV 旧版本记录提供降权监督。短时限失败记录仅提供其实际观察窗口内的标签。开发时按源程序做四折验证，特征选择、缩放和拟合在各折训练部分完成。

新增测试由 1,024 道未见源程序公式、1,024 道已知程序的新公式和来自 181 个独立增量会话的 1,436 道新查询组成。所有训练来源与测试之间的路径、公式内容、规范化内容、基础结构及匿名邻域五项标识重合均为零。源程序留出组和会话组与训练的源程序重合也为零。模型与全部逐题选择已在查看新增实测成绩前提交冻结。[预登记](studies/coverage/transfer/PROTOCOL.md) · [隔离核验](studies/coverage/transfer/structure_primary/isolation.json) · [联合冻结](studies/coverage/transfer/primary_freeze.json)

CAV 归档另覆盖全部 25,358 道公式的源程序嵌套四折验证，单选命中 **19,539/20,320（96.16%）**，比最强固定 Z3 多 **678 题**。完整家族留出的实验约为 **90%**。新增测试的源程序留出子组中，策略命中 928 题，固定 Z3 命中 932 题。结论适用于各自报告的测试协议，整个家族迁移仍有提升空间。[CAV 大规模验证](studies/coverage/transfer/README.md) · [完整家族留出](studies/coverage/family_transfer/README.md)

## 使用

从仓库根目录运行。默认 `--coverage primary` 对应已经冻结并发布的 `structure_primary`，部署预算为 1,200 秒。每个文件输出一行 JSON，包含所选求解器、模型、预处理和推理耗时。[发布记录](studies/coverage/transfer/release.json)

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

# 为单个公式选择一家
.venv/bin/python -m smtselect examples/product.smt2

# 安装经过散列校验的实测版本并实际求解
.venv/bin/python -m smtselect.coverage.install_solvers
.venv/bin/python -m smtselect --run .cache/solvers-2026/commands.json examples/product.smt2
```

命令行也支持一次传入多个文件，每题输出一个选择。结构提取模块首次使用需要 C++17 编译器，后续调用复用缓存。求解器安装器面向 x86-64 Linux，提供逐进程 4 GiB 限制。使用自有安装时，可以按命令表示例指定可执行文件和参数。[安装与校验](smtselect/coverage/install_solvers.py) · [命令表示例](examples/commands.json)

## 实验记录

| 内容 | 入口 |
|---|---|
| 方法、指标、结果与适用范围 | [项目报告](REPORT.md) |
| 当前默认策略的独立测试与实求 | [新增测试](studies/coverage/transfer/FRESH.md) |
| 特征、模型和训练复现 | [训练说明](studies/coverage/transfer/LEARNING.md) |
| 25,358 题的嵌套四折验证 | [大规模归档实验](studies/coverage/transfer/README.md) |
| 决策树、随机森林、XGBoost、MLP、重要性与消融 | [成本预测实验](studies/cost-models.md) |
| MachSMT 方法与聚类对照 | [相关方法实验](studies/fastest/README.md) |
| 首轮跨年实求及其他历史研究 | [实验索引](studies/coverage/README.md) |
| 已停止的后续扩展实验 | [扩展研究状态](studies/coverage/completion/README.md) |
