# Nik-60M 训练报告（草稿 · 随训练更新）

> 更新：2026-12-15 14:00（Asia/Shanghai）。主训练进行中，最终评测/分支结果待训练结束后回填。
> 实时进度见 [STATUS.md](STATUS.md)；决策原文见 [pipeline/DECISIONS.md](pipeline/DECISIONS.md)；设计基线 [DESIGN_PROPOSAL.md](DESIGN_PROPOSAL.md)。

## 0. 一句话

从零训练一个 **59.49M 参数、24K BPE 词表、1.2B token** 的稠密中文聊天基座（RTX 3050 Ti 4GB 笔记本，本机全自动）；
在其上做三条后续分支：**Embedding 检索**、**决策多任务分类**、**对话 SFT（ChatML）**。

## 1. 语料

- 来源只读引用 RP-300M + 本机项目补充；**15 类**清洗后语料合计 **2,141.5M 字符 / 1,067,218 文档**。
- 去重：网页/叙事类 MinHash LSH（5-gram、16 hash、4 band、阈值 0.62）；短文本类精确哈希 + 120 字头指纹；跨类精确哈希。
- NSFW：35 个强指涉词做**段落级**删除，单文档删除 >35% 则弃文；保留亲密/关系描写。
- 实际三阶段配比（1.200B token）见 [pipeline/DECISIONS.md](pipeline/DECISIONS.md) `1.1 与 data/mix/manifest.json：
  中文 85.5% / 英文 9.2% / 代码配置 5.3%。核心：final_train 22.0%、lit 17.6%、cn_web 14.7%、open_rp 8.5%、wiki 8.0%、en_web 7.0%。
- 三阶段：S1 广谱 900M → S2 高质量+逻辑/代码 180M → S3 退火偏对话 120M。
- 已知偏差：logic_struct 1.6%（计划 3.4%）、en_struct 1.1%、config 1.3%、js_ts 1.4%——源不足，缺口由中文叙事/对话/通用类按富余量吸收（显式记录，未静默改）。

## 2. 分词器

- 自训 SentencePiece BPE，24,000 词表；byte_fallback；character_coverage 0.9995；identity normalization；
  10 个 special token：`<|endoftext|>`=1、`<|pad|>`=2、`<|unk|>`=3、`<|system|>`=4、`<|user|>`=5、`<|assistant|>`=6、`<|memory|>`=7、`<|tool|>`=8、`<|im_start|>`=9、`<|im_end|>`=10。
- 样本 150M 字符（中 80% / 英 12% / 代码 8%）；2026-12-14 训练了唯一的 24K 分词器。
- 验证：unk=0，roundtrip 全 True；中文约 0.66~0.71 tok/char，英文/代码 0.29~0.41。
- 注：预训练文本只把 `<|endoftext|>` 当文档分隔；id 4~10 的 special embedding 在预训练中基本没被训练，由对话 SFT 阶段训练。

## 3. 模型与预训练

| 项 | 值 |
|---|---|
| 架构 | d=512 / 15 层 / 8Q·4KV GQA(hd64) / FFN 1536 SwiGLU / RMSNorm / RoPE θ=10000 / tied embedding |
| 词表 / 参数 | 24,000 / **59.49M** |
| batch | seq 1024 × mb 12 × accum 4 = 49,152 token/step |
| 步数 | 18,311 + 3,662 + 2,442 = **24,415 步 = 1.200B token** |
| 优化 | AdamW β=(0.9,0.95)、wd=0.1、clip 1.0、bf16 autocast、梯度检查点、SDPA |
| 学习率 | 峰值 6e-4，warmup 200 步，cosine → 6e-5 |
| 显存/吞吐 | 峰值约 2.83GB；稳定 ~12.5k tok/s（SM 1700~1860MHz，~80W，~83°C，未锁频） |
| 断点 | 每 400 步 ckpt/latest.pt；里程碑 step_06104 / 10174 / 12208 / 20344 / 24415（0.3/0.5/0.6/1.0/1.2B） |

已核验里程碑：`step_06104.pt`（714MB，step=6103，tokens=300,023,808）、`step_10174.pt`（step=10173，tokens=500,072,448）。
验证损失（val.bin，每 250 步）：step 9750 val_loss 3.76795（ppl 43.29）；step 10000 val_loss 3.76076（ppl 42.98）。
（随训练继续更新，见 logs/eval_main.jsonl。）

复现：`env\python\python.exe src\train.py --resume`；日志 logs/train_main.out / train_main.jsonl。

## 4. 评测与分支（主训练 [DONE] 后 GPU 串行执行）

### 4.1 基座评测 src/eval_base.py
val loss/PPL + 分类别 PPL + 5 条样例生成 → eval/base_eval_main.json（结果待填）。

**1.0B 里程碑先行评测（`ckpt/step_20345.pt`，2026-12-16 21:12，CPU 侧，`--dev cpu --tag 1b_cpu`，不占 GPU）**

- **val_loss = 3.51862 / ppl = 33.738**（512 块 = 524,288 token）；与训练中 GPU eval 一致（3.52104@20250、3.51640@20500）。
- 分类别 PPL 最低：en_struct 1.62（仅 2,048 token，样本太小）、config_shell 2.57、js_ts 5.22、code_py 5.82、final_train 14.40、logic_struct 15.01、en_web 18.53；中文网页/文学更难：cn_web 62.17、lit 62.38，**open_rp 142.87（loss 4.96）最高**。cn_intimate 的 tokens_val 为空（0 字节），无类别 PPL。
- 5 条样例（eval/samples_1b_cpu.json，temperature 0.8 / top_p 0.9）：叙事续写「她端着茶杯走到窗边，雨还在下。」→ 对白与场景继续得较连贯；聊天式 prompt「用户：我今天心情很差…助手：」仍绕（「早上八点多，我想咨询一下…」）；`def quicksort(arr):` 续写错误（logging 代码、复读）；英文 prompt 退化。**结论：模型已学到基本的叙事/文风，但还不是可用的聊天模型。**

### 4.2 Embedding 分支（记忆语义检索）
- 数据：branches/00_prepare_data.py 派生，**120,000 对**（query=对话前 200 字，doc=同世界书设定/人物卡/场景 300 字内）；按 world_name MD5 哈希留出 10% 世界；
  val 检索库 4,892 条（439 个未见世界）、1,200 query。
- 方法：基座 mean-pooling + L2 norm（512 维），InfoNCE（in-batch negatives，温度 0.06，lr 8e-5，batch 64，seq 128，1 epoch）；先报基座 zero-shot 对照。
- 指标：Recall@1/5/10、MRR。产出 branches/embedding/emb_model.pt、eval.json。
- 局限：query 与 doc 同源生成、词面重叠偏易；未做 hard negatives / 多会话记忆 / MRL 降维。

### 4.3 决策分支（多任务分类）
- 数据：final_train 派生 **120,000 训练 / 12,000 验证**，按世界哈希留出；输入对话前 700 字（token maxlen 256）；标签缺失置 -1 忽略。
- 9 个任务/头：tone(10)、hint(15)、关系(25)、冲突(12)、题材(38)、时代(16)、开场(28)、视角(2)、调性(10)。
- 方法：基座 mean-pooling + 9 个线性头，多任务 CE；lr 6e-5，batch 64，1 epoch；指标 per-task acc / macro-F1。
- 重要局限：tone/hint 是生成前条件、世界级标签是静态初态，**不是可观测情绪/关系/策略真值**；只验证多任务头可行性。

### 4.4 对话 SFT 分支（基于 base 的 ChatML 聊天模型，2026-12-15 新增）
- 数据 branches/00_prepare_chat_sft.py：tavern 2,412 段多轮消息 + sft_pilot 2,500 + sft5k 5,000；
  按 world/doc 哈希留出验证；tavern 按 assistant 轮展开后 **训练 25,402 条 / 验证 2,873 条**（训练来源 tavern 18,647 / sft_pilot 2,239 / sft5k 4,516）。
- 模板 `<|im_start|>{role}\n{content}<|im_end|>`；**只对最后一条 assistant 回复（含 <|im_end|>）计 CE**，其余 -100。
- maxlen 1024；超长先丢最旧历史消息，再对最后一条上下文保留头 30%/尾 70%；回复上限 640 token。
- 全参数微调：lr 1e-4，warmup 50 + cosine→0.1×，batch 16，1 epoch（约 1,588 步），wd 0.01，clip 1.0，bf16 + 梯度检查点。
- 评测 branches/eval_chat.py → branches/chat/eval_chat.json：held-out assistant-token loss/PPL + 每来源 8 条生成样例（stop_rate/rep4）。
- 使用：src/chat.py --ckpt branches/chat/chat_model.pt --interactive。
- 局限：三源派生自 RP-300M 且与预训练语料同源（sft5k/sft_pilot 可从 final_train/open_rp 回查），val 不是 OOD；未做 RLHF/DPO/安全对齐。

## 5. 结果（待主训练 [DONE] 后回填）

| 项 | 结果 |
|---|---|
| 基座 val_loss / ppl | 待填 |
| 分类别 PPL | 待填 |
| 基座样例生成 | 待填 |
| Embedding Recall@1/5/10、MRR | 待填 |
| 决策 9 任务 acc/F1 | 待填 |
| 对话 SFT val_loss、stop_rate、样例 | 待填 |

## 6. 已知限制

- 单卡 4GB、60M 模型，规模远小于主流聊天模型；1.2B token 属于“能跑通 + 早期基座”量级。
- 评测数据多为同源域内；未做公开 benchmark 的 OOD 评测（本机 HTTPS 不通，CPED/ESConv 等无法下载）。
- 决策标签是弱标签/条件标签；Embedding 对偏易；对话 SFT 与预训练同源。
- 未做 SFT 后 RLHF/DPO/安全对齐，也未做长上下文滑窗（训练 1024）。
- 夜间锁频→已解除（2026-12-15 10:05 用户要求）；锁频会降速 31%，后续不再自动锁。
