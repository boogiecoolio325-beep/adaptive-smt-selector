# 以单选命中数训练公式结构模型

对题目 \(i\) 和求解器 \(s\)，监督标签表示在给定时限内该求解器是否返回有效答案。一题可以有多个正标签。历史数据里 300 秒时限内没有得到答案的记录，只用于估计 300 秒内可解性。1,200 秒模型的最终选型、对照和评级均围绕 1,200 秒内选中任一成功求解器的题数。

## 训练与部署使用同一个输入

解析原始公式，构造保留共享子式的有向图。节点编码算子、类型、常数及断言根标记。边编码父子方向和参数位置，加法、乘法等可交换算子的参数共用同一位置标记。分别汇总半径 0 至 4 的邻域，每层使用 2,048 个哈希桶。重命名变量不改变图，重复使用同一个变量则会改变它的邻域。两份特征表按公式 SHA-256 对齐，训练和在线预测调用相同的原生提取器。[图特征实现](../../../smtselect/coverage/context_graph.cpp)

保留已有的算术、布尔、消元和匿名子式特征。在每个内层训练折中估计图特征频率，依照各桶与三方相对可解性的加权协方差选取最多 256 个桶。各求解器的相对可解标签为其成功指示减去三方成功指示的平均值。三个结果相同的公式不提供选择方向，在学习器拟合中的权重乘以 0.15，统计命中数时所有题一律保留。

## 用源程序留出验证决定唯一策略

在开发集上分四折。每次整组留出源程序，在五个完整家族留出实验中还按家族进行内层验证。开发集内比较 XGBoost、极端随机树、岭回归、多层感知机和两种余弦近邻模型（8 或 48 个近邻）。另外比较两种固定的模型分数平均方式。所有模型都在选择前结束推断，求解只启动分数最高的一方。

跨年的早期模型使用 300 秒内的实际观察及降权的历史版本监督。全时限模型仅使用三个当前版本均测满相应窗口的开发数据。早期和全时限分数的候选全时限权重为 0、0.35、0.7、1，图模型相对原方法的候选权重为 0.3、0.6、1。将原方法本身也纳入比较。同分优先沿用原方法，其余按代码中预先固定的枚举顺序决定。历史 CAV 的时限统一为 300 秒，使用单一时间窗口。训练日志保留每个组合在每折的完整命中数。[训练代码](../../../smtselect/coverage/context_train.py)

跨年对照模型与图模型共享隔离后的训练数据。五个历史 CAV 对照使用原外层划分和原基线的超参数，各折重新选图方法。CAV 的成绩属于公开归档上的回顾性检验。新增跨年测量遵循已登记的测试清单，两个方法的逐题选择固定后方可评分。[实验登记](PROTOCOL.md)

置信区间按源程序或 Elster 会话成组重抽样 10,000 次。同一程序内的题在每次抽样中一起出现。新增三组的合并统计分别在各组内重抽程序，以保留登记的组别。每次抽样均重新确定覆盖最多的固定求解器，同时保留与各固定求解器、重拟合对照模型的配对差值。

评分后另统计特征可分辨性。具有相同输入表示的公式分在同一组，以该组中解出题数最多的一方作为事后上界，再在全测试集求和。如果同组存在成功候选集合互不相容的公式，任何仅依赖这组表示的确定性单选函数都至少会漏掉相应题数。分别对公式内容、匿名邻域、全部旧特征以及增加有向图邻域后的完整特征计算这个上界。预先冻结的选择和三方逐题并集仍决定主成绩。

## 复核与复现

在仓库根目录安装 requirements.txt 后，以下命令使用仓库保存的特征及历史训练测量。原始公式只在重做特征和进行在线验证或实求时需要。CAV 原公式目录为其公共归档中的 non-incremental/QF_NIA。Elster 的源版本、每个查询的位置和所在会话均保存在本目录。[逐查询来源](session_queries.csv.gz)

```bash
python -m smtselect.coverage.context_train --source cav_fold0
python -m smtselect.coverage.context_train --source cav_fold1
python -m smtselect.coverage.context_train --source cav_fold2
python -m smtselect.coverage.context_train --source cav_fold3
python -m smtselect.coverage.context_train --source single_family
python -m smtselect.coverage.transfer_score seal cav
python -m smtselect.coverage.transfer_score score cav
python -m smtselect.coverage.transfer_diagnostics cav
```

跨年模型使用两个开发节点的完整三方测量。打分命令校验两个训练方法的模型哈希、逐题预测哈希和注册的测试输入，按清单逐一核对每个参考运行的主机、题目和求解器。读取已保存的冻结模型直接评分时，从 score 步骤开始即可。

```bash
python -m smtselect.coverage.context_train --source structure_primary
python -m smtselect.coverage.transfer_score seal primary
python -m smtselect.coverage.transfer_score score primary
python -m smtselect.coverage.transfer_diagnostics primary
```

实际求解阶段通过 transfer_live measure 在每个已登记参考测量节点执行分给该节点的输入，传入公式目录、三份二进制所在目录和本机缓存目录。每题从文件读取、预处理、输出唯一选择到求解器退出，共享 1,200 秒时限。程序发现在线选择和冻结记录不同时立即报错。
