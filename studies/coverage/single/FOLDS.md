# 在全部 CAV 公式上检查单选的可解集合命中率

将有三份直接求解记录的 25,358 个历史公式按源程序分成四组。沿用原有 412 个源程序留出的哈希与盐，原测试组为第 0 组。每组轮流作测试，用其余三组训练。训练时去除与该测试组共享路径、公式内容、规范形式、结构指纹或匿名图邻域指纹的样本，再在训练源程序内部做四折选型。每道公式最终只有来自未见该源程序的模型的一次选择。所有来源均为同一套公开的 300 秒历史记录。这是嵌套分组交叉验证；2026 年的独立跨年实测单列。[CAV 日志](https://zenodo.org/records/15518230) · [源程序分组](../../../smtselect/coverage/single_train.py)

四组都只用三个候选在 300 秒内的成功位训练，三个全成功或全失败的样本对不同选择提供相同收益。内部验证只计选中任一成功候选的题数。比较固定求解器、聚类、决策树、随机森林、极端随机树、XGBoost、MLP 和近邻。相同分数沿用登记顺序。运行时间及选择开销用于独立的求解时间统计。四个模型和全部选择冻结后再计算折外总命中率。曾发表过该数据上的单次源程序及家族实验，这次完整四折作为更大范围的历史验证，不参与跨年部署决策。[合并与逐题隔离检查](../../../smtselect/coverage/cav_folds.py)

| 源程序折 | 测试题 | 三方并集 | 单选命中 | 固定 Z3 | 固定 cvc5 | 固定 Yices2 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 4,679 | 3,612 | 3,467 | 3,316 | 2,188 | 3,206 |
| 1 | 4,843 | 3,517 | 3,311 | 3,184 | 2,349 | 3,086 |
| 2 | 9,842 | 8,537 | 8,261 | 8,049 | 6,169 | 7,974 |
| 3 | 5,994 | 4,654 | 4,483 | 4,312 | 2,778 | 4,121 |
| 合计 | **25,358** | **20,320** | **19,522** | **18,861** | **13,484** | **18,387** |

单选在每个外折均超过该折最强固定求解器。按题合计命中率 96.07%，固定 Z3 为 92.82%，等概率随机单选期望为 16,910.67/20,320。模型命中了 899 道 Z3 未解题，丢了 238 道 Z3 可解题，净增 661 道，距并集还有 798 道。加进选择开销后 19,521 道仍在 300 秒内完成。总计 1,621 个源程序组，5,038 道三者均未解。[四模型及逐题选择的冻结提交](https://github.com/boogiecoolio325-beep/adaptive-smt-selector/commit/e432833) · [可复算的总分及分折统计](program_folds.json)

从全部 25,358 份原始文件重新调用部署决策函数，每次选择均与冻结记录一致。首次复核在一处提升树分支发现浮点取整差异，现统一在对数及比例变换前转为训练使用的 float32。另在单次源程序留出的 4,679 个输入和完整家族留出的 22,091 个输入上逐个完成了同样的核对。[四折在线复核](program_folds_online.json) · [源程序复核](single_program/online_verification.json) · [家族复核](single_family/online_verification.json) · [取整修正与回归测试](https://github.com/boogiecoolio325-beep/adaptive-smt-selector/commit/16fd040)

在只有一到两个候选能解的 7,897 道题上，模型命中 7,099 道，Z3 命中 6,438 道，随机期望 4,487.67 道。仅一方能解时，模型分别命中 Z3 的 1,032/1,222、cvc5 的 0/165、Yices2 的 646/944。只有 Z3 和 cvc5 能解时，模型命中 498/546。选择是根据公式计算的，模型未学会识别这一历史版本中 cvc5 的独解题。[逐成功集合统计](program_folds.json)

| 300 秒内实际可解的候选 | 选了 Z3 | 选了 cvc5 | 选了 Yices2 | 命中 / 有解 |
|---|---:|---:|---:|---:|
| 仅 Z3 | 1,032 | 0 | 190 | 1,032 / 1,222 |
| 仅 cvc5 | 27 | 0 | 138 | 0 / 165 |
| 仅 Yices2 | 298 | 0 | 646 | 646 / 944 |
| Z3、cvc5 | 491 | 7 | 48 | 498 / 546 |
| Z3、Yices2 | 3,145 | 0 | 1,525 | 4,670 / 4,670 |
| cvc5、Yices2 | 97 | 0 | 253 | 253 / 350 |
| 三者都能解 | 10,965 | 37 | 1,421 | 12,423 / 12,423 |
| 三者都未解 | 2,567 | 0 | 2,471 | 分母外的 5,038 题 |

```bash
python -m smtselect.coverage.single_train --cache "$CAV_DIR" --source cav_fold0 cav_fold1 cav_fold2 cav_fold3
python -m smtselect.coverage.single_score reference --cache "$CAV_DIR" --source cav_fold0 cav_fold1 cav_fold2 cav_fold3
python -m smtselect.coverage.single_score score --source cav_fold0 cav_fold1 cav_fold2 cav_fold3
python -m smtselect.coverage.cav_folds
python -m smtselect.coverage.cav_folds --verify-files "$CAV_DIR/formulas/non-incremental/QF_NIA"
```
