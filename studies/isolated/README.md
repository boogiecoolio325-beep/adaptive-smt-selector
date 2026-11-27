# QF_NIA 大规模家族留出实验

在 8,542 个过去实验从未使用的 QF_NIA 公式上，300 秒的开发集所选调度比固定 Z3 多解 160 题。4,250 个相同公式另有 SMT-COMP 的 1,200 秒记录，调度在该组多解 73 题。单选模型在两个测试中的净增分别为 0、−6。两组收益主要来自 cvc5 和 Yices2 的短探测。[CAV 完整结果](cav25/results.json) · [SMT-COMP 完整结果](comp24/results.json)

## 数据和隔离

| 运行数据 | 时限 | 目标求解器 | 三方均有记录 | 开发题 / 顶层家族 | 新测试题 / 顶层家族 |
|---|---:|---|---:|---:|---:|
| CAV 2025，SMT-LIB 2024 | 300 秒 | Z3 4.13.3、cvc5 1.2.0、yices2-new | 25,310 | 1,718 / 7 | 8,542 / 5 |
| SMT-COMP 2024 单查询 | 1,200 秒 | Z3-alpha、cvc5、Yices2 的当届配置 | 12,274 | 607 / 9 | 4,250 / 5 |

CAV 的 48 个实例缺少 Z3 记录，按协议移出三方比较。两套实验独立拟合，比赛的 4,250 道测试题全部包含在 CAV 测试集中，两个结果用于比较不同运行环境。基准来自 2024 年非增量原始公式，比赛时间来自相应的打乱实例。CAV 数据取 Hader、Irfan、Graham-Lengrand 的公开 CAV 档案 v2 中三份 QF_NIA 日志的 `rtime` 秒数，论文图上标为 CPU time。比赛取官方 `wallclock_time`。每笔时间限于本组的预算。[CAV 论文](https://www.csl.sri.com/users/sgl/Work/Reports/2025-CAV.pdf) · [CAV 实验档案，CC BY 4.0](https://zenodo.org/records/15518230) · [2024 原始公式](https://zenodo.org/records/11061097) · [SMT-COMP 2024 单查询](https://smt-comp.github.io/2024/results/qf_nonlinearintarith-single-query/)

完整的 VeryMax、MathProblems、leipzig、UltimateLassoRanker、LCTES 五个顶层家族只用于测试。按路径、去元数据公式 SHA-256、37 项结构特征的指纹去除重复，从新测试中排除前两轮开发集或测试集中出现过的路径、摘要或结构。新开发集也隔离了两份旧测试清单。跨新训练与测试的家族、路径、摘要、指纹四项交集均为 0。保守的结构指纹可能合并不同公式，任意的语义等价仍难以识别。两份测试输入表仅含身份、结构特征及特征用时，训练入口仅从开发表取标签。[划分明细](split.json) · [隔离审计](isolation.json) · [预定协议](PROTOCOL.md)

## 在开发集内训练

按顶层家族做四折验证。开发评分以实例所属家族规模的平方根倒数加权，减少大生成器对选型的影响。模型只读取 38 项公式特征以及由计数导出的 24 个比率。算法包括随机森林、极端随机树、XGBoost、双隐藏层 MLP 及直接优化动作成本的浅树。学习目标包括直接预测 PAR-2、分别预测成功概率和成功用时、预测各求解器较逐题最快者的额外成本。收缩先验和 MLP 的标准化均在各训练折拟合。额外考察了直接从回放学习 123 种时间分配动作的策略树。[成本模型](../../smtselect/study/models.py) · [联合调度模型](../../smtselect/study/schedule.py)

300 秒单选使用极端随机树直接回归，叶节点最少 4 个样本，向开发先验收缩 90%。1,200 秒单选用极端随机树估计成功概率和成功用时，叶节点最少 8 个样本，收缩 35%。与同数据重训的原决策树相比，开发折外加权 PAR-2 分别从 113.55 降到 67.22 秒、从 582.74 降到 471.59 秒。测试时两个模型都偏向 Z3。短探测切片、固定顺序、候选融合和是否选用联合调度，均按开发折外成绩确定。模型、划分、逐题选择与实测推理时间均先写入 Git，随后才提取和评分测试标签。[CAV 开发成绩](cav25/validation.json) · [比赛开发成绩](comp24/validation.json) · [计分前冻结的 Git 提交](https://github.com/boogiecoolio325-beep/adaptive-smt-selector/commit/57def3f948c964f79bf911065a6813df08bd2a4e)

## 两份测试的逐题结果

PAR-2 为全测试集平均秒数，越低越好。成功取实际累计用时，超时或未得有效答案计两倍时限。一次只运行一个进程，探测、特征提取和推理共用总时限。回放采用公开运行记录，计入本机热模型逐例实测的选择开销。模型加载和 Python 启动为批量处理的一次性成本。短探测用时依据归档运行能否在切片内首次获答，实际部署还受机器和重启波动影响。

| 方法 | CAV 解出 / 8,542 | CAV 平均 PAR-2 | 比赛解出 / 4,250 | 比赛平均 PAR-2 |
|---|---:|---:|---:|---:|
| 固定 Z3 | 6,280 | 170.81 | 3,291 | 572.97 |
| 固定 cvc5 | 4,115 | 323.36 | 2,779 | 970.72 |
| 固定 Yices2 | 5,853 | 192.89 | 2,838 | 804.99 |
| 同开发集重训原决策树 | 6,243 | 172.77 | 3,294 | 570.15 |
| 新模型每题单选 | 6,280 | 170.84 | 3,285 | 576.40 |
| 联合学习顺序、切片与末段的策略树 | 6,319 | 165.85 | 3,323 | 555.55 |
| 开发集选出的固定顺序 | 6,440 | 156.43 | 3,352 | 535.51 |
| **开发集选出的自适应调度** | **6,440** | **156.46** | **3,364** | **522.10** |
| 同一探测、固定 Z3 末段，事后归因对照 | 6,440 | 156.43 | 3,370 | 518.75 |
| 三者并集 / 逐题事后最快 | 6,604 | 142.07 | 3,449 | 475.74 |

开发集选出的自适应调度先给 cvc5 最多 3 秒，再给 Yices2 最多 12 秒，最后把剩余时间交给模型选中的求解器。若某次探测与末段重复，跳过该次探测。如果提前收到 sat 或 unsat，立即结束。300 秒组单选在 8,542 例上都选了 Z3。比赛组中 Z3-alpha 获选 4,186 次，Yices2 获选 53 次，cvc5 获选 11 次。自适应调度的逐题平均累计用时分别为 82.64 和 269.97 秒，固定 Z3 分别为 91.37 和 300.11 秒。[CAV 逐题回放](cav25/outcomes.csv.gz) · [比赛逐题回放](comp24/outcomes.csv.gz) · [Cactus 图](cactus.png)

比较 Z3 的解集，CAV 调度补解 168 题、漏掉 8 题，净增 160 题，填补 Z3 到并集之间 324 题空间的 49.38%。比赛调度补解 80 题、漏掉 7 题，净增 73 题，填补 158 题空间的 46.20%。仍分别有 164、85 道至少一个候选能解的题被调度漏掉。平均 PAR-2 分别下降 8.40%、8.88%。

固定顺序对照在开发阶段独立选择，300 秒组为 cvc5 3 秒、Yices2 12 秒、Z3 收尾，比赛组为 Yices2 12 秒、Z3-alpha 144 秒、cvc5 收尾。为了判断特征模型本身贡献了多少，打开成绩后另做归因对照：沿用冻结的自适应探测，把末段固定为开发集上最强的单个求解器 Z3。300 秒解集完全相同。比赛中自适应末段额外补解 1 题、漏掉 7 题，净少 6 题。上述对照只用冻结的开发选择构造，另行标出其事后分析身份。两组的共同证据支持优先使用短探测，尚未观察到特征模型用于末段选择带来的稳定增益。[CAV 同探测对照](cav25/matched_control.json) · [比赛同探测对照](comp24/matched_control.json)

## 可直接执行的逐题筛选规则

1,200 秒组的联合策略树最后只保留一个分叉。计数对象是 Z3Py 解析后共享表达式 DAG 中互不相同的乘法节点，包含常数系数乘法。计数 `≤ 91` 时，给 cvc5 最多 3 秒、Yices2 最多 3 秒，剩余时间给 Z3-alpha。计数 `≥ 92` 时，给 Yices2 最多 12 秒、Z3-alpha 最多 48 秒，剩余时间给 cvc5。任一步获得有效答案即结束。这条在打开测试成绩前训练的规则，在比赛组解出 3,323 题，比固定 Z3-alpha 多 32 题，PAR-2 从 572.97 降至 555.55 秒。300 秒组的联合策略树有三层，在其独立设置下多解 39 题。[比赛策略模型](comp24/model.joblib) · [CAV 策略模型](cav25/model.joblib)

## 家族构成

| 顶层家族 | CAV 题数 | 固定 Z3 → 自适应调度 | 比赛题数 | 固定 Z3 → 自适应调度 |
|---|---:|---:|---:|---:|
| VeryMax | 7,954 | 6,149 → 6,295 | 3,961 | 3,115 → 3,188 |
| MathProblems | 486 | 52 → 66 | 245 | 143 → 143 |
| leipzig | 86 | 64 → 64 | 36 | 25 → 25 |
| UltimateLassoRanker | 14 | 14 → 14 | 7 | 7 → 7 |
| LCTES | 2 | 1 → 1 | 1 | 1 → 1 |

五个家族等权时，CAV 的求解率从 62.49% 升至 63.43%，平均 PAR-2 从 230.66 降至 224.69 秒。比赛组求解率从 81.29% 升至 81.66%，平均 PAR-2 从 511.78 降至 503.06 秒。比赛组的 73 道净增全部来自 VeryMax。小家族只有 1 至 14 题的情形使家族等权指标容易波动。[逐家族原始指标](comp24/results.json)

## 使用与复现

从仓库根目录运行。以下命令依次输出开发选定的调度、联合策略树的逐题调度、固定末段策略，并用 CAV 对应版本执行一次单选求解。输出中的 `solver` 是单选排名第一的求解器，`plan_main` 是实际调度的末段，按 `stages` 依次执行。命令表可填本机绝对路径。上述历史比赛数据来自官方包装器。当前示例命令直接执行单引擎版本，因此不能逐字复现包装器的历史时间。[CAV 命令表](../../examples/commands-cav25.json) · [比赛命令表](../../examples/commands-comp24.json) · [比赛配置归档](https://github.com/SMT-COMP/smt-comp.github.io/tree/15f8f5497f350a0e04ec8a4cce54af8bade45fec/submissions)

```bash
.venv/bin/python -m smtselect.study.legacy_plan --model studies/isolated/comp24/model.joblib --plan examples/product.smt2
.venv/bin/python -m smtselect.study.legacy_plan --model studies/isolated/comp24/model.joblib --joint-plan examples/product.smt2
.venv/bin/python -m smtselect.study.legacy_plan --fixed-plan studies/isolated/comp24/fixed_plan.json examples/product.smt2
.venv/bin/python -m smtselect --model studies/isolated/cav25/model.joblib --run examples/commands-cav25.json examples/product.smt2
```

随仓包含开发表、独立测试特征、锁定预测、发布模型、测试标签和逐题回放。以下命令直接复算发布成绩并验证原始边界，无需求解器二进制。单选略去 `--plan`。

```bash
.venv/bin/python -m smtselect.study.audit
.venv/bin/python -m smtselect.study.score
.venv/bin/python -m smtselect.study.control
.venv/bin/python -m smtselect.study.plots
.venv/bin/python -m unittest discover -s tests -v
```

若要重做开发训练，可将两个开发和测试特征文件复制到一个新输出目录。原始日志仅在重建表格时使用。重新测量的特征和推理时间可能打破开发集中近似相同的候选之间的平局。回放随仓冻结的预测可以逐值复现发布指标。

```bash
for s in cav25 comp24; do
  mkdir -p ".cache/retrained/$s"
  cp "studies/isolated/$s/development.csv.gz" "studies/isolated/$s/test_features.csv.gz" ".cache/retrained/$s/"
done
.venv/bin/python -m smtselect.study.train --output .cache/retrained --jobs 8
```

从原始档案重建需要 `zstd`、`unzip`、CAV 档案压缩包（约 2.25 GB）。下列命令仅解出论文公布的三份日志，准备器会下载官方公式和比赛记录、验证 SHA-256，然后生成相互隔离的输入表。该流程使用已归档的成绩，无需重跑三个求解器。[来源与各文件哈希](../../smtselect/study/data.py)

```bash
mkdir -p .cache/isolated
curl -fL https://zenodo.org/records/15518230/files/cav25-artifact.zip -o .cache/isolated/cav25-artifact.zip
unzip -o .cache/isolated/cav25-artifact.zip 'logs/nia/z3.json.zst' 'logs/nia/cvc5.json.zst' 'logs/nia/yices2-new.json.zst' -d .cache/isolated
.venv/bin/python -m smtselect.study.data --cache .cache/isolated --output .cache/rebuilt --workers 8
.venv/bin/python -m smtselect.study.train --output .cache/rebuilt --jobs 8
.venv/bin/python -m smtselect.study.score --output .cache/rebuilt --cache .cache/isolated
```
