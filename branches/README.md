# 分支训练（Embedding / 决策）

代码：`00_prepare_data.py`（派生数据）→ `train_embedding.py` / `train_decision.py`（训练与评测）。
数据由 `branches/00_prepare_data.py` 从 RP-300M 只读派生，输出到 `branches/data/`（gitignore 忽略大 jsonl；`meta.json` 入库）。

## 1. Embedding 分支（聊天记忆语义检索）
- 任务：给定一段对话前缀（query），从记忆库（世界书条目/人物卡/场景）中检索与该世界相关的记忆（doc）。
- 训练数据：`embed_train.jsonl` 120,000 对（按 world_name 哈希划分，val 世界 10% 不参与训练）。
- 方法：基座 mean-pooling + L2 norm，InfoNCE（in-batch negatives，温度 0.06），`lr=8e-5`，batch 64，seq 128。
- 验证：`embed_val.json`（~400 个未见世界的记忆条目作为语料，1,200 条 query），指标 Recall@1/5/10 与 MRR；同时报告基座 zero-shot。
- 局限：query 与 doc 来自同一条件生成流程，存在词面重叠（偏易）；尚未做多会话记忆 / 硬负例 / MRL 维度消融。

## 2. 决策分支（多任务分类）
- 任务：对话文本 → 多任务标签：`tone`(10)、`hint`(15)、`关系`(25)、`冲突`(12)、`题材`(38)、`时代`(16)、`开场`(28)、`视角`(2)、`调性`(10，世界级 tone)。
- 数据：`decision_train.jsonl` 120,000 / `decision_val.jsonl` 12,000（按 world_name 哈希划 10% 世界为 val，防泄漏）；world 级标签通过唯一 world_name 对齐 seeds_6100（重名世界置 -1 忽略）。
- 方法：基座 mean-pooling + 每任务线性头，多任务 CE（ignore -1），`lr=6e-5`，batch 64，maxlen 256。
- 指标：每任务 accuracy / macro-F1（val）。
- **重要局限**：`tone`/`hint` 是生成前条件而非可观测的情绪/策略真值；world 级标签是静态初态。真实“情绪/关系状态/策略”标注在本地数据中不存在（见 `_audit_tmp/posttrain-assets/REPORT.md`），本分支只验证基座承载多任务分类头的可行性。

## 3. 运行
```powershell
$py = 'D:\DSH-Files-v2\15-模型训练\Nik-60M\env\python\python.exe'
& $py 'branches\00_prepare_data.py'
& $py 'branches\train_embedding.py' --epochs 1 --batch 64 --lr 8e-5
& $py 'branches\train_decision.py' --epochs 1 --batch 64 --lr 6e-5 --maxlen 256
```