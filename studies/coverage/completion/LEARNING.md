# 以可解集合为目标的训练

每个输入保留三个独立运行时间及该次测量的实际时限。已完成的原 2026 测试、上一轮新增测试及历史训练测量均在本轮作为历史样本。新增测试的五项身份从每个训练来源移除，完整程序留出组的程序同时从所有训练来源移除。完整测量优先保留，再按相同五项标识删除历史重复结构。所有训练选择由四折源程序留出验证的总命中数决定。

共享输入包含公式规模、算术与界特征、匿名子表达式直方图及有向邻域图。图特征的相关列选择和数值标准化在每一折的训练部分拟合。输入始终来自当前一个原始 SMT 文件。历史文件名、答案和测试成功集合均不作为预测输入。

集合回归仅学习有候选成功差异的行，用三个成功位减去该行均值作为回归目标。集合似然将 softmax 概率分给三个动作，最大化所有成功候选的概率之和。例如 `[1,1,0]` 会同时鼓励前两方。排序模型以三个候选构成一组，只比较成功方与失败方，使用第一名的 NDCG 目标。三个方法分别拟合 300 秒和 1,200 秒观察窗口，开发时比较完整窗口权重 0、0.5、1。[XGBoost 3.0 排序文档](https://xgboost.readthedocs.io/en/release_3.0.0/tutorials/learning_to_rank.html)

离散风险模型使用 1、10、60、300、1,200 秒端点。每个尚未成功的运行，只在已经观测到的时间段上生成“本段是否成功”的标签。300 秒超时记录不生成最后一段的标签。预测时将各段的未完成概率相乘，从一减去该结果，得到截止 1,200 秒的完成概率。模型输入附加候选编号、时间段与训练来源。

截尾时间模型为成功运行提供实际时间上下界，为失败运行提供已观察时限的下界与无限上界。每个候选拟合正态 AFT 模型，分布尺度为 1.5。预测当前引擎在 1,200 秒内完成的概率。两种时间模型均使用当前版本的实际测量及较低权重的旧版本记录，并显式区分旧版本来源。[XGBoost 3.0 AFT 文档](https://xgboost.readthedocs.io/en/release_3.0.0/tutorials/aft_survival_analysis.html)

五个方法各比较树深 4 与 6，均为 280 轮、学习率 0.045、L2 正则 8、最小子节点权重 4、列采样 0.65、64 个直方图分箱与固定随机种子 2028。新学习器对图对照的分数权重比较 0.25、0.5、1。对照完整重做上一轮相同的图方法开发搜索，包括随机森林、XGBoost、Ridge、MLP 和近邻。完全持平时先保留对照。最终只有一次 argmax 决定将要启动的求解器。

开发运行结束后，冻结训练数据、完整实现摘要、开发表、同数据对照、候选模型和所有新增测试题的唯一选择。全部新参考记录在此时仍保持盲态。提交与推送完成后才执行评分。随后在对应的原测量机器上，从原文件重复预处理并仅执行所选引擎，逐题验证选择一致、总时限和一次进程启动。

```bash
.venv/bin/python -m smtselect.coverage.completion_train --workers 3
.venv/bin/python -m smtselect.coverage.completion_score seal
```

联合冻结发布后，三个测量机器完成全部参考记录，再运行评分与原文件校验。

```bash
.venv/bin/python -m smtselect.coverage.completion_score score
.venv/bin/python -m smtselect.coverage.cav_folds --verify-files /data/shared/chr/adaptive-smt-completion-20261128/formulas --directory studies/coverage/completion --source completion_primary
.venv/bin/python -m smtselect.coverage.cav_folds --verify-files /data/shared/chr/adaptive-smt-completion-20261128/formulas --directory studies/coverage/completion --source completion_primary --control
```
