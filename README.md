# 基于机器学习与深度学习的 SMT 求解器自适应选择方法

Adaptive SMT Solver Selection Based on Machine Learning and Deep Learning

从单查询 QF_NIA 的 SMT-LIB 公式提取 38 个结构特征，预测 Z3、cvc5 和 Yices2 的 PAR-2 成本。项目包含决策树、随机森林、XGBoost 和双隐藏层 MLP 的逐实例评估。

## 实验协议

2025 年实验固定四个顶层测试家族。其余十个家族用于四折分组验证和训练。按验证家族等权的平均 PAR-2 选择模型，另行验证可选的短探测。测试集有 1,589 例，逐例结果见 [预测表](results/test_predictions.csv)。

独立的 2026 跨年实验沿用同一批 2025 开发实例。根据 2025 开发集的完整 SMT-COMP family 路径构造四折验证，以逐实例平均 PAR-2 选择单选模型。VeryMax 下的 ITS、CInteger、SAT14 各自整组分折。候选模型、训练权重和先验混合系数沿用 2025 实验。锁定模型后，在 2026 全部 QF_NIA 记录中排除与 2025 同路径、同公式摘要或同 38 维结构向量的实例。分别公布全部新实例、已见顶层家族、未见顶层家族的成绩。2026 比较配置预定为 Z3-alpha2-base（官方标准 Z3 4.16.0）、cvc5 和 Yices2，使用 1,200 秒墙钟预算。
