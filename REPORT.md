# Nik-60M 训练报告（最终版）

> 2026-12-24 16:45（Asia/Shanghai）。全流程完成：1.2B 主预训练 → 1024→4096 长上下文扩展 → 基座评测 → Embedding / 决策 / 对话 SFT 三条分支。
> 进度日志见 [STATUS.md](STATUS.md)，决策原文见 [pipeline/DECISIONS.md](pipeline/DECISIONS.md)，设计基线见 [DESIGN_PROPOSAL.md](DESIGN_PROPOSAL.md)。

## 0. 一句话

从零训练一个 **59.49M 参数、24K BPE 词表、1.2B token** 的稠密中文聊天基座（RTX 3050 Ti 4GB 笔记本，本机全自动）；
再做 4096 上下文扩展，并在其上完成三条分支：**Embedding 检索**、**决策多任务分类**、**对话 SFT（ChatML）**。

**最终成绩一览**

| 项 | 结果 |
|---|---|
| 基座 1.2B（step 24415）1024 val | **val_loss 3.48803 / ppl 32.721** |
| 长上下文扩展（ctx，4096 val） | **val_loss 2.82422 / ppl 16.848**（扩展前同 val 为 5.02416 / 152.04） |
| 上下文收益（尾部 1024 token） | 满 4096 上下文 2.7090 vs 只给 1024 窗口 2.9813，**benefit +0.2723**（扩展前 −2.9631） |
| Embedding（120K 对） | **R@1 0.9875 / R@5 0.9992 / R@10 0.9992 / MRR 0.9928**（base zero-shot：0.09 / 0.1967 / 0.2708 / 0.1548） |
| 决策 9 任务 | tone acc .3887 / F1 .4012；hint .4505/.4420；视角 .7344/.4907；其余世界级弱标签近随机 |
| 对话 SFT | val_loss **2.96552 / ppl 19.405**；24 条生成 stop_rate 0.375、avg_rep4 0.029 |

## 1. 语料

- 来源只读引用 RP-300M + 本机项目补充；**15 类**清洗后语料合计 **2,141.5M 字符 / 1,067,218 文档**。
- 去重：网页/叙事类 MinHash LSH（5-gram、16 hash、4 band、阈值 0.62）；短文本类精确哈希 + 120 字头指纹；跨类精确哈希。
- NSFW：35 个强指涉词做**段落级**删除，单文档删除 >35% 则弃文；保留亲密/关系描写。
- 实际三阶段配比（1.200B token）见 [pipeline/DECISIONS.md](pipeline/DECISIONS.md) 与 `data/mix/manifest.json`：
  中文 85.5% / 英文 9.2% / 代码配置 5.3%。核心：final_train 22.0%、lit 17.6%、cn_web 14.7%、open_rp 8.5%、wiki 8.0%、en_web 7.0%。
- 三阶段：S1 广谱 900M → S2 高质量+逻辑/代码 180M → S3 退火偏对话 120M。
- 已知偏差：logic_struct 1.6%（计划 3.4%）、en_struct 1.1%、config 1.3%、js_ts 1.4%——源不足，缺口由中文叙事/对话/通用类按富余量吸收（显式记录，未静默改）。
- 长上下文阶段另建 `data/mix/longctx4096.bin`：24,414 块 × 4096 = 99.98M token，只取**单篇长文档内部**的完整块（不跨文档拼），另有 41 块 held-out longval。

## 2. 分词器

- 自训 SentencePiece BPE，24,000 词表；byte_fallback；character_coverage 0.9995；identity normalization；
  10 个 special token：`<|endoftext|>`=1、`<|pad|>`=2、`<|unk|>`=3、`<|system|>`=4、`<|user|>`=5、`<|assistant|>`=6、`<|memory|>`=7、`<|tool|>`=8、`<|im_start|>`=9、`<|im_end|>`=10。
- 样本 150M 字符（中 80% / 英 12% / 代码 8%）；只训练了这一个 24K 分词器。
- 验证：unk=0，roundtrip 全 True；中文约 0.66~0.71 tok/char，英文/代码 0.29~0.41。
- 注：预训练文本只把 `<|endoftext|>` 当文档分隔；id 4~10 的 special embedding 在预训练中基本没被训练，由对话 SFT 阶段训练。

## 3. 模型与主预训练

| 项 | 值 |
|---|---|
| 架构 | d=512 / 15 层 / 8Q·4KV GQA(hd64) / FFN 1536 SwiGLU / RMSNorm / RoPE θ=10000 / tied embedding |
| 词表 / 参数 | 24,000 / **59.49M** |
| 主跑 batch | seq 1024 × mb 12 × accum 4 = 49,152 token/step |
| 步数 | 18,311 + 3,662 + 2,442 = **24,415 步 = 1.200B token** |
| 优化 | AdamW β=(0.9,0.95)、wd=0.1、clip 1.0、bf16 autocast、梯度检查点、SDPA |
| 学习率 | 峰值 6e-4，warmup 200 步，cosine → 6e-5 |
| 显存/吞吐 | 峰值约 2.83GB；~12.5k tok/s（SM 1700~1900MHz，~80W，未锁频） |
| 检查点 | 每 400 步 `ckpt/latest.pt`；每 2000 步 + 里程碑 `step_*.pt`（全部保留，不删除） |

主训练最终日志：`[DONE] train finished at step 24415 tokens=1200046080`。最终 ckpt：`ckpt/step_24415.pt`（step=24414，1,200,046,080 tokens）。

**训练曲线里程碑**（取里程碑附近最近一次验证；`logs/eval_main.jsonl`）

| 里程碑 | step | val_loss | ppl |
|---|---:|---:|---:|
| 0.3B | 6104 | 3.90128（@6000） | 49.47 |
| 0.5B | 10174 | 3.76076（@10000） | 42.98 |
| 0.6B | 12208 | 3.66741（@13000） | 39.15 |
| 1.0B | 20344 | 3.51862（独立 CPU 评测） | 33.74 |
| 1.2B 完成 | 24415 | **3.48803** | **32.72** |

1.0B 里程碑曾做独立 CPU 基座评测（`eval/base_eval_1b_cpu.json`，val_loss 3.51862 / ppl 33.738，分类别 + 5 条样例），与训练内 GPU eval 一致。
训练期间曾两次按用户要求暂停（12-16 18:29、12-17 00:44）并续训，检查点无损。

## 4. 长上下文扩展（1024→4096）

主训练结束后、后训练之前完成（用户 2026-12-15 17:10 要求）：从 `ckpt/step_24415.pt` 出发全参数继续预训练。

- 数据：`data/mix/longctx4096.bin`（24,414 块 × 4096 = 99,975,168 token）；`data/mix/longval4096.bin` 41 块 = 167,936 token。
- 配置：RoPE θ **10,000→100,000**；seq 4096；mb 2 × accum 4 = 32,768 token/step；**3,051 步**（≈100M token）；lr 6e-5→6e-6，warmup 100，cosine；bf16 + 梯度检查点；耗时 175.3 分钟（~9.6k tok/s）。
- 产出：`ckpt_ctx/latest.pt`（step 3050）+ 里程碑 `step_00763/01526/02288/03051.pt`；ckpt 带 `rope_theta=100000`（推理/评测脚本自动读取）。
- 评测 `eval/longctx_ctx.json`（41 块 × 4096 = 167,936 token）：**val_loss 2.82422 / ppl 16.848**。
  - 按位置分桶 loss：0–1023 **2.9685** → 1024–2047 **2.8169** → 2048–3071 **2.7921** → 3072–4095 **2.7193**。
  - 尾部 1024 token：满 4096 上下文 **2.7090** vs 只给 1024 窗口 **2.9813**，**benefit +0.2723**。
- 对照：用**扩展前**的 `ckpt/step_24415.pt` 直接看同 4096 val（`eval/longctx_main4096.json`）：loss **5.02416 / ppl 152.04**；位置分桶 3.0445 → 5.3068 → 5.7427 → 6.0027，尾部 benefit **−2.9631**。→ 扩展前模型无法外推 4096，扩展后长上下文才有正收益。
- 代价：1024 标准 val 从 3.48803（main）→ **3.59029 / ppl 36.245**（`eval/base_eval_ctx_main.json`）。这是换 θ 与喂长文后短上下文的回退，属于预期 trade-off；后训练三分支均从 `ckpt_ctx/latest.pt` 出发。

## 5. 基座评测（1024，`src/eval_base.py`）

- 验证集 512 块 × 1024 = 524,288 token，val_loss **3.48803 / ppl 32.721**（`eval/base_eval_main.json`）。
- 分类别 PPL（从低到高）：en_struct 1.62（仅 2,048 token）、config_shell 2.59、js_ts 5.23、code_py 5.81、final_train 13.67、logic_struct 14.44、en_fiction 16.53、en_web 18.49、cn_industry 40.73、wiki 42.92、webnovel 45.09、lit 60.21、cn_web 61.54、**open_rp 132.25**。`cn_intimate` 的 tokens_val 为空，无类别 PPL。
- 5 条样例（`eval/samples_main.json`，temp 0.8 / top_p 0.9）：叙事续写尚可但已出现跑题；聊天式 prompt 会续写成奇怪内容（如「用户：我今天心情很差…助手：」→ 火星姑娘/死亡之类），`def quicksort` 代码与英文 prompt 仍差。**基座只做续写，不是聊天模型；SFT 前后差异明显但不等于可用。**

## 6. Embedding 分支（记忆语义检索）

- 数据：`branches/00_prepare_data.py` 派生，**120,000 对**（query=对话前 200 字，doc=同世界书设定/人物卡/场景 300 字内）；按 world_name MD5 哈希留出 10% 世界；val 检索库 4,892 条（439 个未见世界）、1,200 query。
- 方法：基座 mean-pooling + L2 norm（512 维），InfoNCE（in-batch negatives，温度 0.06，lr 8e-5，batch 64，seq 128，1 epoch，1,875 步）。
- **结果**：base zero-shot R@1 0.0900 / R@5 0.1967 / R@10 0.2708 / MRR 0.1548 → 微调后 **R@1 0.9875 / R@5 0.9992 / R@10 0.9992 / MRR 0.9928**。
- 产出：`branches/embedding/emb_model.pt`、`branches/embedding/eval.json`。
- **局限**：query 与 doc 同源生成、词面重叠偏易（第 300 步 R@1 已 0.9725），这个数字是可行性验证，不能代表开放域检索；未做 hard negatives / 多会话记忆 / MRL 降维 / 外部检索 benchmark。

## 7. 决策分支（9 任务多任务分类）

- 数据：final_train 派生 **120,000 训练 / 12,000 验证**，按世界哈希留出；输入对话前 700 字（token maxlen 256）；标签缺失置 −1 忽略。
- 9 个任务/头：tone(10)、hint(15)、关系(25)、冲突(12)、题材(38)、时代(16)、开场(28)、视角(2)、调性(10)。
- 方法：基座 mean-pooling + 9 个线性头，多任务 CE；lr 6e-5，batch 64，1 epoch（1,875 步，约 42 分钟）；每 300 步 eval。

| 任务 | acc | macro-F1 | n |
|---|---:|---:|---:|
| tone | 0.3887 | 0.4012 | 12000 |
| hint | 0.4505 | 0.4420 | 12000 |
| 关系 | 0.0339 | 0.0310 | 10070 |
| 冲突 | 0.0747 | 0.0663 | 10070 |
| 题材 | 0.0395 | 0.0385 | 10070 |
| 时代 | 0.4481 | 0.0572 | 10070 |
| 开场 | 0.0326 | 0.0232 | 10070 |
| 视角 | 0.7344 | 0.4907 | 10070 |
| 调性 | 0.1079 | 0.1068 | 10070 |

- 产出：`branches/decision/decision_model.pt`、`branches/decision/metrics.json`。
- **重要局限**：tone/hint 是生成前条件、世界级标签是静态初态，**不是可观测情绪/关系/策略真值**；tone/hint/时代/视角略高于随机，其余近随机（时代 acc 高但 macro-F1 低，类别极不平衡）。只验证多任务头与管线可行，不能当真实可用的决策模型。

## 8. 对话 SFT 分支（ChatML）

- 数据 `branches/00_prepare_chat_sft.py`：tavern 2,412 段多轮消息 + sft_pilot 2,500 + sft5k 5,000；按 world/doc 哈希留出验证；tavern 按 assistant 轮展开后 **训练 25,402 条 / 验证 2,873 条**（训练来源 tavern 18,647 / sft_pilot 2,239 / sft5k 4,516）。
- 模板 `<|im_start|>{role}\n{content}<|im_end|>`；**只对最后一条 assistant 回复（含 `<|im_end|>`）计 CE**，其余 −100。
- 上下文 **4096**（为扩展后 base 的窗口），回复上限 640 token；超长先丢最旧历史消息，再对最后一条上下文保留头 30%/尾 70%。
- 全参数微调：lr 1e-4，warmup 50 + cosine→0.1×，batch 16，**max-batch-tokens 16384**（按 padded token 预算贪心组批，最大 padded 16384），1 epoch = **1,761 步**，wd 0.01，clip 1.0，bf16 + 梯度检查点；从 `ckpt_ctx/latest.pt` 出发；耗时 27.5 分钟。
- 评测 `branches/eval_chat.py --tag chat --maxlen 4096` → `branches/chat/eval_chat.json`：
  - **held-out val_loss 2.96552 / ppl 19.405**（495,273 个 supervised token，2,873 条）；曲线 3.0707@250 → 3.01436@1000 → 2.96552@1761。
  - 生成（24 条，每来源 8 条，max_new 160，temp 0.7，top_p 0.9，rep 1.1）：avg_tokens 130.4，**stop_rate 0.375**，avg_rep4 0.029。
  - 分来源：tavern 8/8 正常遇 `<|im_end|>` 停止（avg 74.6 token，rep4 0.004）；sft_pilot 1/8；sft5k 0/8（多撞到 160 token 上限，模板感/跑题明显）。
  - 样例：tavern 风格能写出具名角色、动作描写与引号的连续对白，但常与当前 user 话题不咬合；sft_pilot / sft5k 仍有复读、模板泄漏、逻辑跳跃。**这是可对话的雏形，不是可用聊天助手。**
- 产物：`branches/chat/chat_model.pt`、`metrics.json`、`eval_chat.json`；推理用 `src/chat.py --ckpt branches/chat/chat_model.pt`。

### 8.1 通用对话 SFT v2（2026-12-24 追加，用户要求补通用聊天/短问答）

**动机**：v1 的 SFT 数据全是 RP/小说（tavern 73%），「你好」会续写成小说场景。用户要求补通用聊天/短问答/指令数据后重训对话分支。

**数据**（`branches/00_prepare_chat_v2.py` → `branches/data/chat_v2_{train,val}.jsonl`）：
- 训练 **80,450 条 / 14.18M 监督 token**：alpaca-zh 47,370、COIG 6,183（wikihow 1,257 / wiki_zgbk 1,628 / zhihu 2,513 / wiki_agri 403 / 10why 189 / digital 154 / ...）、wiki_intro 1,455、手写 smalltalk 79、原 RP 25,402。
- 通用验证集 **1,116 条**（general-only：alpaca_zh 960 + COIG/wiki 156；`chat_general_val.jsonl`），原 RP val 2,873 条照旧。
- 模板/监督口径与 v1 相同（只对最后 assistant 回复计 CE）。

**epoch1**（`branches/chat_v2/`，lr 1e-4，5,202 步，56.8 分钟，从 ckpt_ctx/latest.pt 出发）：
- **general-only val 3.14963 / ppl 23.33**（v1 4.02480 → −0.875）；**RP val 3.11394**（v1 2.96552，+0.148）；混合 val 3.12381 / ppl 22.73。
- 「你好」已正常（「你好！很高兴见到你。有什么我可以为你做的吗？」）；但「你是谁？」「1+1等于几？」仍答错。

**epoch2**（`branches/chat_v2_e2/`，从 v2 epoch1 继续，lr 5e-5，5,316 步，58.8 分钟）：
- 数据：smalltalk ×16（79→1,264）、算术 600、basic_qa 36 条，合计 82,271 条（14.20M 监督 token）。
- val：general-only **3.16780**、RP **3.15151**、混合 3.15601 / ppl 23.48（比 epoch1 略高约 0.02~0.04）。
- 15 条 prompt probe（`eval/chat_v2_e2_prompt_probe.json`）：**你好 / 你是谁 / 1+1 / 谢谢 / 我今天心情不好** 都正常（如「1 + 1 = 2。」「我是 Nik-60M，一个从零训练的中文对话助手。」「抱歉听到你心情不好。想聊的话，我在这里听你说。」），「什么是机器学习」能给出通顺定义；但 **知识问答仍不可靠**（三原色/静宁文庙/太阳系答错、重复），指令跟随很差（礼貌改写失败）。
- **最终选 e2 作为对话 v2**（短对话行为更符合目的）；e1 的 val 更低，权重保留在 `branches/chat_v2/chat_model.pt` 作为低 val 对照。v2 权重：`branches/chat_v2_e2/chat_model.pt` → HF `nik60m-chat-sft-v2.pt`。
- 结论：从「只会 RP 续写的小说模型」迈到「能寒暄、自我介绍、简单算术」；但 60M 容量下知识/指令跟随仍远不如大模型，通用评测是同源模板数据、不是公开 OOD benchmark。

### 8.2 通用对话 SFT v2.1（2026-12-24 20:35；当前推荐对话版）

**动机**：v2 e2 对复合句「你好！简单介绍一下你自己」答成「抱歉，我并不确定您所指的特定情境…」。诊断：该说法在 65,781 条训练样本中只出现 8 条；同义的「请介绍一下你自己」回答正常 → 60M 的泛化不足。

**数据补丁**（`branches/00_prepare_chat_v2_1.py` → `chat_v2_1_train.jsonl`）：
- 按用户指示删掉 2,312 条「拒绝风格」assistant 回复（小模型不要学拒绝，宁可胡言乱语）；
- 新增 2,418 条 identity_aug（13 个前缀 × 31 个自我介绍/能力/身份问法 × 6 份；去掉「能力有限/答不好」的措辞）；
- 保留全部 smalltalk / 算术 / basic_qa / RP + 重采样 6,000 条其它通用数据 → 19,214 行，Builder 展开 35,720 样例 / 5.63M 监督 token。

**训练**：从 `branches/chat_v2_e2/chat_model.pt` 续训，lr 2e-5，2,405 步，33.7 分钟 → `branches/chat_v2_1/chat_model.pt`。

**val**：general-only **3.24210**（e2 3.16780；+0.074）、RP **3.12521**（e2 3.15151；−0.026）、混合 3.15750 / ppl 23.51（e2 3.15601 基本持平）。

**probe**（`eval/chat_v2_1_prompt_probe.json`）：「你好！简单介绍一下你自己」「简单介绍一下你自己」「请介绍一下你自己」3 个 seed 全正常（「我是 Nik-60M，一个 60M 参数的中文对话助手。很高兴认识你！」）。副作用：「帮我写一句生日祝福」3 seeds 里 2 个仍拒绝（“抱歉…我无法…”），「我该不该去看医生」从拒绝变胡言乱语。

**发布**：v2.1 作为当前推荐对话版（`nik60m-chat-sft-v2.1.pt`，sha256 `dd633e7a…`）；e2（`nik60m-chat-sft-v2.pt`）保留为 general-val 更低的对照。

## 9. 最终结果表

| 项 | 结果 |
|---|---|
| 基座 val_loss / ppl（1024） | 3.48803 / 32.721 |
| 长上下文 4096 val_loss / ppl | 2.82422 / 16.848（扩展前同 val 5.02416） |
| 1024 val（扩展后） | 3.59029 / 36.245 |
| Embedding Recall@1/5/10、MRR | 0.9875 / 0.9992 / 0.9992 / 0.9928 |
| 决策 9 任务 | 见 §7（多数弱标签近随机） |
| 对话 SFT val_loss / ppl | 2.96552 / 19.405 |
| 对话 SFT stop_rate / avg_rep4 | 0.375 / 0.029（24 条） |
| 对话 SFT v2（e2）general-only val | 3.16780（v1 4.02480；e1 3.14963） |
| 对话 SFT v2（e2）RP val | 3.15151（e1 3.11394；v1 2.96552） |
| 对话 SFT v2（e2）混合 val / ppl | 3.15601 / 23.48 |
| **对话 SFT v2.1（当前推荐）general-only val** | **3.24210**（e2 3.16780） |
| **对话 SFT v2.1（当前推荐）RP val** | 3.12521（e2 3.15151） |
| **对话 SFT v2.1（当前推荐）混合 val / ppl** | **3.15750 / 23.51** |

## 10. 已知限制

- 单卡 4GB、60M 模型，1.2B token 属于「能跑通 + 早期基座」量级；未做 15–20M 代理消融（深窄 384d/32L 只列了候选没跑），因此 *15 层未必最优*。
- 评测数据多为同源域内；未做公开 benchmark OOD（本机 HTTPS 不通，CPED/ESConv 等无法下载）。
- 决策标签是弱标签/条件标签；Embedding 对偏易；对话 SFT 与预训练同源（tavern/sft5k/sft_pilot 可从 final_train、open_rp 回查），val 不是 OOD。
- 未做 SFT 后的 RLHF/DPO/安全对齐；没有滑窗长上下文生成（训练已 4096，但超 4096 不滑窗）。
- 长短上下文 trade-off：扩展后 1024 val 回退（3.48803→3.59029）；4096 主要改善长文。
- 锁频期间（用户要求）曾跑到 900MHz；后已解除，最终指标不受影响。
- 对话 v2：通用数据（alpaca-zh/COIG）也是同源/自建模板，验证指标不是公开 OOD benchmark；60M 下知识问答仍不可靠。新加的 smalltalk/算术是手写小样本，覆盖有限。
- 对话 v2.1：为修复合自我介绍做了 identity 增强与拒绝样本过滤；general-only val 反而由 3.168 升到 3.242，且「生日祝福」仍会拒绝——60M 下行为不稳定，属已知限制。

## 11. 复现 / 产物

```powershell
$py = 'D:\DSH-Files-v2\15-模型训练\Nik-60M\env\python\python.exe'
& $py -u src\train.py --resume                          # 主预训练（到 step 24415）
& $py -u src\extend_context.py --ckpt ckpt\step_24415.pt --out ckpt_ctx --tag ctx
& $py src\eval_base.py --ckpt ckpt\latest.pt --tag main --dev cuda
& $py src\eval_longctx.py --ckpt ckpt_ctx\latest.pt --tag ctx
& $py src\eval_base.py --ckpt ckpt_ctx\latest.pt --tag ctx_main
& $py branches\train_embedding.py --epochs 1 --batch 64 --lr 8e-5 --ckpt ckpt_ctx\latest.pt
& $py branches\train_decision.py --epochs 1 --batch 64 --lr 6e-5 --maxlen 256 --ckpt ckpt_ctx\latest.pt
& $py branches\train_chat.py --epochs 1 --batch 16 --lr 1e-4 --ckpt ckpt_ctx\latest.pt --maxlen 4096 --max-batch-tokens 16384
& $py branches\eval_chat.py --tag chat --maxlen 4096
```

- 指标：`eval/*.json`、`branches/*/eval*.json`、`branches/*/metrics.json`；训练日志 `logs/`。
- 检查点（全部保留）：`ckpt/`（主训练）、`ckpt_ctx/`（扩展）；各分支权重 `branches/{embedding,decision,chat}/*.pt`。
- 推理：`src/infer.py`（基座续写）、`src/chat.py`（SFT 对话）；用法见 [README.md](README.md)。
