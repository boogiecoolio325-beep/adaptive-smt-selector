# 在全部 CAV 公式上检查单选的可解集合命中率

将有三份直接求解记录的 25,358 个历史公式按源程序分成四组。沿用原有 412 个源程序留出的哈希与盐，原测试组为第 0 组。每组轮流作测试，用其余三组训练。训练时去除与该测试组共享路径、公式内容、规范形式、结构指纹或匿名图邻域指纹的样本，再在训练源程序内部做四折选型。每道公式最终只有来自未见该源程序的模型的一次选择。所有来源均为同一套公开的 300 秒历史记录。这是嵌套分组交叉验证；2026 年的独立跨年实测单列。[CAV 日志](https://zenodo.org/records/15518230) · [源程序分组](../../../smtselect/coverage/single_train.py)

四组都只用三个候选在 300 秒内的成功位训练，三个全成功或全失败的样本对不同选择提供相同收益。内部验证只计选中任一成功候选的题数。比较固定求解器、聚类、决策树、随机森林、极端随机树、XGBoost、MLP 和近邻。相同分数沿用登记顺序。运行时间及选择开销用于独立的求解时间统计。四个模型和全部选择冻结后再计算折外总命中率。曾发表过该数据上的单次源程序及家族实验，这次完整四折作为更大范围的历史验证，不参与跨年部署决策。[合并与逐题隔离检查](../../../smtselect/coverage/cav_folds.py)

```bash
python -m smtselect.coverage.single_train --cache "$CAV_DIR" --source cav_fold0 cav_fold1 cav_fold2 cav_fold3
python -m smtselect.coverage.single_score reference --cache "$CAV_DIR" --source cav_fold0 cav_fold1 cav_fold2 cav_fold3
python -m smtselect.coverage.single_score score --source cav_fold0 cav_fold1 cav_fold2 cav_fold3
python -m smtselect.coverage.cav_folds
```
