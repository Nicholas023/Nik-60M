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

## 3. 对话 SFT 分支（基于 base 的 ChatML 聊天模型）
- 数据：`branches/00_prepare_chat_sft.py` → `branches/data/chat_{train,val}.jsonl` + `chat_meta.json`
  - tavern 2,412 段多轮 user/assistant 消息（清洗过）；sft_pilot 2,500 条「人物小传 + 对话历史 → 角色回复」；sft5k 5,000 条「世界设定/人物/场景 → 正文」。
  - 按 world_name（tavern/sft5k）或 doc（sft_pilot）MD5 哈希 %10==0 留出验证；tavern 按 assistant 轮展开后：**训练 25,402 条 / 验证 2,873 条**（tavern 18,647 / sft_pilot 2,239 / sft5k 4,516）。
- 模板：`<|im_start|>{role}\n{content}<|im_end|>`（用分词器内置 special token id 4-10）；**只对最后一条 assistant 回复（含 `<|im_end|>`）计 CE**，历史与 user 侧为 -100。
- 长度：maxlen 1024；超长先丢最旧的历史消息，再把最后一条上下文保留头 30% / 尾 70%，回复上限 640 token；按长度排序组 batch 减 padding。
- 训练：全参数微调，AdamW，lr=1e-4，warmup 50 + cosine→0.1×，batch=16，1 epoch（约 1,588 步），bf16 + 梯度检查点；产出 `branches/chat/chat_model.pt` + `metrics.json`。
- 评测：`branches/eval_chat.py` → `branches/chat/eval_chat.json`（held-out assistant-token loss/PPL + 每来源 8 条生成样例，报 stop_rate / rep4）。
- 推理：`src/chat.py --ckpt branches/chat/chat_model.pt --interactive`（ChatML 模板，`<|im_end|>` 停止；`--prompt` 单轮）。`src/infer.py` 仍是基座续写入口。
- **局限**：三源都来自 RP-300M、与预训练语料同源（sft5k / sft_pilot 可从 final_train / open_rp 回查），val 只防世界泄漏、不是 OOD 泛化；60M 早期基座仍可能复读 / 跑题；未做 RLHF/DPO/安全对齐。

## 4. 运行
```powershell
$py = 'D:\DSH-Files-v2\15-模型训练\Nik-60M\env\python\python.exe'
& $py 'branches\00_prepare_data.py'
& $py 'branches\00_prepare_chat_sft.py'
& $py 'branches\train_embedding.py' --epochs 1 --batch 64 --lr 8e-5
& $py 'branches\train_decision.py' --epochs 1 --batch 64 --lr 6e-5 --maxlen 256
& $py 'branches\train_chat.py' --epochs 1 --batch 16 --lr 1e-4
& $py 'branches\eval_chat.py' --tag chat
```