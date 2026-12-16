# Nik-60M 执行决策记录（自动执行定稿，2026-12-14）

> 用户在 2026-12-14 指示：「不搞这个了，剩下的你全自动执行吧，我不打扰你了」+「用 git 管理工作区」。
> 据此，以下决策由执行代理定稿并记录；与 `DATA_PLAN.md` 初稿的差异均为显式变更，不是静默修改。

## 0. 授权与范围
- 用户授权：全自动执行剩余流程（数据定稿 → 清洗 → 分词器 → 预训练 → 评测 → 分支）。
- 用户此前要求「先不训练分词器」；随后的「剩下的全自动执行」视为放行：24K 分词器按设计训练（仅此一个），不再训练其他词表。
- 工作区用 git 管理；大文件（env/data/ckpt/logs）gitignore，代码/文档/关键结果 JSON 入库。

## 1. 最终预训练配比（三阶段，总 1.200B token）
分阶段 share（%）：

| 类别 | S1 广谱 900M | S2 高质量 180M | S3 退火 120M | 总 token（估算） |
|---|---:|---:|---:|---:|
| cn_web | 15.0 | 14.0 | 8.0 | 171.2M |
| cn_industry | 7.0 | 7.0 | 3.0 | 80.4M |
| wiki | 8.0 | 9.0 | 2.0 | 90.9M |
| lit | 16.0 | 20.0 | 20.0 | 204.0M |
| open_rp | 7.0 | 6.0 | 20.0 | 97.8M |
| final_train | 21.0 | 19.0 | 30.0 | 259.2M |
| webnovel | 3.0 | 3.0 | 4.0 | 37.2M |
| cn_intimate | 4.0 | 2.0 | 1.0 | 40.8M |
| logic_struct | 3.0 | 5.0 | 3.0 | 40.2M |
| en_web | 7.0 | 6.0 | 5.0 | 78.0M |
| en_fiction | 1.0 | 1.0 | 0.5 | 11.4M |
| en_struct | 2.0 | 1.0 | 1.0 | 21.0M |
| code_py | 2.3 | 3.0 | 1.2 | 27.5M |
| js_ts | 1.7 | 2.0 | 0.8 | 20.0M |
| config_shell | 2.0 | 2.0 | 0.5 | 22.0M |

（上表为设计权重；实际块数由 `data/mix/manifest.json` 记录，若某类供给不足会按比例再分配。）

**相对 DATA_PLAN 初稿的显式差异和理由**：
1. 文学/自然叙事 25% → 约 17%（S1 16%）：`lit_clean` 实为翻译轻小说/网文（96% `pretrain_zh`），不是经典文学；高比例不利于对话目标。
2. 对话与 RP 25% → 约 28%（S1 27%：open_rp 7 + final_train 21）：聊天基座与两个分支的核心语料，且 `final_train` 供给充足（~1B 字）。
3. 网文 5% → 约 7%：把原先无归属的 `cn_intimate`（整本言情/成人向长篇）归入网文层，与 `webnovel_0` 合计。
4. 代码及配置 5% → 约 5.8%，内部 **Python 2.3 / JS-TS 1.7 / Shell-JSON-YAML-配置 2.0**：`code_clean` 实际仅 73.0M 字符（≈24.8M token）+ 本地 .py ≈9M 字符；Python 无法按 3% 供给，故下调并提高 JS/TS、配置比例（均有用本地项目素材）。
5. 新增「逻辑/结构化」约 3.3%：因 `logic_clean` 仅 ~2M 字符，补 Markdown 文档 + 结构化文本（来自本机项目文档/配置），占比较初稿「逻辑/格式化 4%」略降。
6. 英文 10% → 约 9.3%：en_web 6.5 / en_fiction 0.95 / en_struct 1.75；S3 退火以中文对话为主导致略低。
7. 中文 Wiki/科普/行业 30% → 约 28.5%（S1 30%：cn_web 15 + cn_industry 7 + wiki 8），其中 cn_web（FineWeb-Edu-Chinese V2.1）作为通用科普/行业主力纳入（RegMix 证据：网页语料与下游最相关）。
8. 无 cn_web 独立槽位的问题：并入「通用/科普/行业」；`cn_intimate` 归网文。

## 2. NSFW 过滤策略（cn_intimate 等）
- 依据 RP-300M `scripts/02_score_intimacy.py` v2 的 35 个无歧义强指涉词（STRONG 词表），对叙事/对话类中文语料（cn_intimate、webnovel、lit、open_rp、final_train）做**段落级**过滤：含 STRONG 词的段落删除；若单文档删除段落占比 >35% 则整篇丢弃。
- 保留亲密/情感/关系描写（INTIMATE 轴不做过滤），符合聊天/RP 场景需要；不保留硬核色情段落。
- 该策略在 `pipeline/common.py::drop_explicit_paras` 中实现，可复现。

## 3. 数据源与排除
- 继续只读引用 RP-300M；**不复制原始数据**，只把清洗后文本落到 `data/clean/`；不复用 48K 分片。
- 排除：`longdocs/s2_stitched_32k.jsonl`（RP 对话拼接，重复）、`longdocs/stitched_books.jsonl`（webnovel 同源重切）、`*.bak`。
- `lit_clean` 全量按 source 使用（96.2% pretrain_zh + 3.8% novel_text），不整文件当经典文学。
- 去重：网页类（cn_web / cn_industry / wiki / lit / webnovel / cn_intimate / en_web / en_fiction）用 **MinHash LSH**（5-gram、16 hash、4 band、校验阈值 0.62）；短文本类（open_rp / final_train 等）用精确哈希 + 120 字头指纹；跨类用精确哈希。
- 质量过滤：长度、语种比、URL/HTML/模板噪声、行重复与 10-gram 重复、cn_web/cn_industry 的 SEO 模板行。
- 验证集：按文档哈希 1/400 留出到 `data/val/`；训练时再混成 `data/mix/val.bin`（1024 块 × 1024 token）。
- 缺口素材来源：
  - en_struct：Ling `题库/_raw/toolace.json`、`包/*.json`、`BFCL_v3_*.json`、`bfcl_stage.jsonl`；
  - js_ts、config_shell、logic_struct、code_py 补充：`D:\DSH-Files-v2` 下本地项目（harness-master、SnowLuma、DSH维护、各应用项目）的 TS/JS/JSON/YAML/Markdown/Python；排除 node_modules（pnpm 嵌套导致 430 万文件，不扫）、.venv、.dsh-ops、dist 等。

## 4. 分词器
- 24,000 词表 SentencePiece BPE；byte_fallback=True；character_coverage=0.9995；normalization_rule_name=identity；特殊 token 10 个（`<|endoftext|>` 等）。
- 样本 150M 字符：中文 80%（cn_web 19 / cn_industry 9 / wiki 12 / lit 14 / open_rp 7 / final_train 11 / webnovel 3 / cn_intimate 2 / logic_struct 3）、英文 12%（en_web 6 / en_fiction 3 / en_struct 3）、代码 8%（Python 3 / JS-TS 2 / config 3）。
- 只训练这一个 24K 分词器（用户已放行），不再训练旧版或对照词表；用 RP-300M 的 20K/48K 模型只做压缩率对照。

## 4.1 分词器实测（24K，2026-12-14）
- 训练完成：vocab=24,000；单字 CJK=4,866；拉丁/英文子词=2,166；`<|endoftext|>`=id 1、`<|pad|>`=2、`<|unk|>`=3；
- 全类验证集：`<unk>`=0、encode→decode roundtrip 全 True；
- 实测 tok/char：cn_web 0.676、cn_industry 0.585、wiki 0.708、lit 0.686、open_rp 0.668、final_train 0.657、webnovel 0.667、en_web 0.315、en_fiction 0.352、en_struct 0.294、logic_struct 0.363、code_py 0.385、js_ts 0.342、config_shell 0.408；
- 与预估对比：中文 0.66~0.71（接近 0.69 预估）；英文/代码 0.29~0.41（多数低于预估）；因此实际 token 供给：中文充裕，英文/代码/结构化偏紧。
- 供给核算（按实测 rate × clean 字符）：总 token 约 **1.24B**（目标 1.20B）；缺口：logic_struct ~-23M、config_shell ~-7M、en_struct ~-5M、js_ts ~-4M、cn_industry ~-6M；富余：final_train +11M、en_web +11M、lit +16M、cn_web +13M、wiki +11M、open_rp +6M 等。
- **处理**：`04_tokenize_pack.py` 的 `alloc_blocks` 按阶段权重分配后，把缺口按富余量比例再分配给有富余的类别；实际各类块数写入 `data/mix/manifest.json`，并由本文件回填最终实际占比。

## 1.1 实际落地配比（`data/mix/manifest.json`，总计 1.200B token）

| 类别 | 实际 token（M） | 实际占比 | 计划占比（S1+S2+S3 加权） | 偏差原因 |
|---|---:|---:|---:|---|
| cn_web | 176.4 | 14.7% | 14.3% | 吸收缺口 |
| cn_industry | 74.1 | 6.2% | 6.7% | 供给不足（74.1M token） |
| wiki | 95.8 | 8.0% | 7.6% | 吸收缺口 |
| lit | 211.7 | 17.6% | 17.0% | 吸收缺口 |
| open_rp | 101.6 | 8.5% | 8.2% | 吸收缺口 |
| final_train | 264.4 | 22.0% | 21.6% | 吸收缺口 |
| webnovel | 38.5 | 3.2% | 3.1% | — |
| cn_intimate | 43.9 | 3.7% | 3.4% | 吸收缺口 |
| logic_struct | 19.4 | **1.6%** | 3.4% | 去重后仅 47.8M 字符（19.4M token） |
| en_web | 83.7 | 7.0% | 6.5% | 吸收缺口 |
| en_fiction | 13.2 | 1.1% | 0.95% | 吸收缺口 |
| en_struct | 13.3 | **1.1%** | 1.7% | Ling 素材用尽（45.2M 字符 → 13.3M token） |
| code_py | 30.8 | 2.6% | 2.3% | 吸收缺口 |
| js_ts | 17.3 | **1.4%** | 1.65% | 本地 TS/JS 去重后 47.9M 字符（16.9M token） |
| config_shell | 15.8 | **1.3%** | 1.8% | 本地配置/脚本去重后 36.0M 字符（15.5M token） |

实际大类：**中文 85.5% / 英文 9.2% / 代码配置 5.3%**；计划为中文 ~85%、英文 ~9.3%、代码配置 ~5.8%。
偏差集中在逻辑/结构化（-1.8pp）、英文结构化（-0.6pp）、配置（-0.5pp）、JS/TS（-0.25pp），由中文叙事/对话/通用类按富余量吸收。
依据：分词器实测 tok/char（见 §4.1）与源供给核算；`alloc_blocks` 自动按富余量再分配。
验证集：`data/mix/val.bin` 1,024 块（1.05M token），各类按 S1 权重抽样；`cn_intimate` 无验证样本（val 为空）。
## 5. 模型与训练（与 DESIGN_PROPOSAL v1.1 一致）
- 架构：d=512 / 15 层 / 8Q4KV GQA(hd64) / FFN 1536 SwiGLU / RMSNorm / RoPE(θ=10000) / tied embeddings / V=24000 → 59.49M。
- 批：seq=1024, mb=12, accum=4 → 49,152 token/step；
- 步数：S1 18,311 步（900.0M）+ S2 3,662 步（180.0M）+ S3 2,442 步（120.0M）= 24,415 步 = 1.200B token。
- 优化：AdamW β=(0.9,0.95)、wd=0.1（norm 不衰减）、grad clip=1.0、bf16 autocast、梯度检查点、SDPA；LR 峰值 6e-4，warmup 200 步，cosine 降到 6e-5；
- 保存：每 400 步 `ckpt/latest.pt`；里程碑 0.3B/0.5B/0.6B/1.0B/1.2B 存 `step_XXXXX.pt`；每 250 步在 val.bin（0.5M token）上算验证 loss。
- 说明：原计划的「单独 0.3B 快速验证跑」并入主跑早期里程碑（0.3B 处评估），以节省 ~7h；主跑前另做 40 步 smoke test 验证代码与 loss 下降。
- 省去 15~20M 代理模型配比消融（时间约束），配比依据文献与源盘点制定，误差留待后续；已在文档中注明。

## 6. 分支（在基座完成后执行）
- Embedding：基座 mean-pooling + 对比学习（InfoNCE），数据按 `_audit_tmp/posttrain-assets/REPORT.md` 建议从 worldbooks↔dialogues 构造（按 wb_idx 留出世界防泄漏）；MRL 维度 64/128/256/512；评测 Recall@k。
- 决策：基座 + 多头分类（tone 10 类、hint 15 类、以及关系/冲突/题材等弱标签）；数据=final_train 元数据 + seeds 关系等；按世界重切防泄漏；报告可见标签的类别指标与局限。
- 公开数据集（CPED/ESConv 等）本机 HTTPS 不通，无法下载，改用本地弱标签 + 诚实说明缺口。

## 7. 已知限制
- 本地 `cn_web` 为 V2.1，MinHash 只覆盖抽样池内近似重复；与全网去重不可比。
- 代码/配置/结构化语料来自本机项目，语域偏 DSH 生态，与通用代码分布有偏。
- 决策分支只有弱标签（tone/hint 是生成前条件，非可观测的情绪/策略）；不要把它当真实情绪标注。
- 单卡 3050 Ti 4GB：训练期间不能并发跑其他 GPU 任务；笔记本长时间满载可能降频，吞吐按实测为准。
## 8. 夜间降噪：GPU 锁频 900 MHz（2026-12-15 00:28，用户要求）
- 命令：`nvidia-smi -lgc 900,900`（在 `danger-full-access` 提权 shell 中执行；低完整性 shell 被拒绝）。
- 效果：SM/Graphics 锁定 900 MHz（显存仍 6001 MHz）；功耗 79W → 27W，温度 82°C → 62°C，吞吐 12.4k → 8.5k tok/s（约 0.69×），ETA 25h → ~36h。
- 900 MHz 是驱动支持时钟（405–2100 步进 7~8 MHz 列表中包含 900）。
- 持久性：`-lgc` 为驱动级全局锁，重启后失效；重启后需重新执行（或巡检时检测到频率不是 900 时重新锁定）。恢复满速：提权 `nvidia-smi -rgc`。
- 其他不可用：`-pl`（笔记本不支持改功耗墙）、`-ac`（已废弃，no-op）、`-lmc`（同权限被拒）。

### 8.1 解除锁频（2026-12-15 10:05，用户要求）
- 提权执行 `nvidia-smi -rgc` → SM 回到 ~1710-1860 MHz（max 2100），功耗 ~60W，温度 ~66°C，吞吐 ~12.4k tok/s。
- 撤销「巡检自动锁频」约定：后续巡检不再自动执行 -lgc；仅当用户再次要求夜间降噪时才锁定。

## 9. 对话 SFT 分支（2026-12-15，用户提出「基于 base 的对话模型也可以有」）
- 定位：在 1.2B 基座上做 ChatML 对话 SFT，产出可多轮对话的 `branches/chat/chat_model.pt`；与 Embedding / 决策分支并列，主训练 `[DONE]` 后 GPU 串行执行。
- 数据（`branches/00_prepare_chat_sft.py`，只读 RP-300M）：tavern 2,412 段多轮消息、sft_pilot 2,500 条、sft5k 5,000 条。按 world_name（tavern/sft5k）或 doc（sft_pilot）MD5 哈希 %10==0 留出验证；tavern 按 assistant 轮展开后，训练 25,402 条 / 验证 2,873 条（训练来源 tavern 18,647 / sft_pilot 2,239 / sft5k 4,516）。
- 模板：`<|im_start|>{role}\n{content}<|im_end|>`（分词器内置 special id 4-10）。只对最后一条 assistant 回复（含 `<|im_end|>`）计 CE，历史与 user 侧 label=-100。
- 长度：maxlen 1024；超长先丢最旧的历史消息，再对最后一条上下文保留头 30% / 尾 70%，回复最多 640 token；样本按长度排序组 batch 减少 padding。
- 超参：全参数微调，AdamW（β=(0.9,0.95)，wd=0.01），lr=1e-4，warmup 50 + cosine→0.1×，batch=16，1 epoch（约 1,588 步），grad clip 1.0，bf16 + 梯度检查点。
- 评测：`branches/eval_chat.py` → `branches/chat/eval_chat.json`（held-out assistant-token loss/PPL + 每来源 8 条生成样例，报 stop_rate / rep4）；`src/chat.py` 是 ChatML 交互 CLI。
- 局限：三源均派生自 RP-300M 且与预训练语料同源（sft5k / sft_pilot 可从 final_train、open_rp 回查），SFT 的 val 不是 OOD 泛化；60M 早期基座仍可能重复/跑题；未做 RLHF/DPO/安全对齐。


## 10. 长上下文扩展阶段（2026-12-15 17:10，用户要求「后训练之前先拓展上下文，1千token聊两句就没了」）
- 位置：**主训练 1.2B 完成之后、基座评测与三条后训练分支之前**，新增阶段 L。目标 1,024 → 4,096（4×）。8K 不在 4GB 卡上训练（设计已排除），推理如需更长可后续另做 RoPE 缩放评测。
- 起点：`ckpt/step_24415.pt`（1.2B 主训练最终 ckpt）；全参数继续预训练；优化器重新初始化（AdamW β=(0.9,0.95), wd=0.1, clip=1.0）。
- RoPE：θ 10,000 → **100,000**（`C.LONGCTX_THETA`）；序列长度 4,096。theta 写入扩展 ckpt 的 `rope_theta` 字段，`eval_base.py` / 各分支 / `infer.py` / `chat.py` / `eval_chat.py` 自动从 ckpt 读取（旧 ckpt 缺省仍是 10,000）。
- 数据：`pipeline/05_build_longctx.py` → `data/mix/longctx4096.bin`、`data/mix/longval4096.bin`（统计 `pipeline/longctx_stats.json`）。只取**完整落在一篇文档内**的 4096-token 块（文档须 ≥4096 token），不跨文档拼；从 data/tokens 的 12 个有长文档类别中按配额随机取 **24,414 块 = 99,999,744 token（≈100M）**：cn_intimate 24.4%、wiki 18%、en_fiction 12%、cn_web 12%、js_ts 7%、config_shell 6%、logic_struct 6%、code_py 5%、cn_industry 5%、webnovel 4%、en_web 0.4%、lit 0.2%（实际配额见 stats；lit 长文档只有 6 块，缺口按配额再分配）。可用长文档块 32,998 块 = 135.2M token；本阶段只用约 100M（不重复）。
- 验证：`data/mix/longval4096.bin` 41 块 × 4096 = 167,936 token，来自 held-out `data/tokens_val` 的单文档长块（wiki 11、code_py 8、js_ts 7、cn_web 6、webnovel 4、cn_industry 4、en_fiction 1）；`src/eval_longctx.py` 报 4096 loss/ppl、按位置分桶（4×1024），以及「最后 1024 token：满 4096 上下文 vs 只给最后 1024」的 loss 对比（`context_benefit`，>0 才算长上下文有用）。
- 训练超参：seq 4096、mb 2 × accum 4 = 8 块/步 = **32,768 token/步**，**3,051 步 ≈ 100.0M token**（1 epoch 子集）；LR **6e-5 → 6e-6**（warmup 100，cosine，min_lr_ratio 0.1）；bf16 + 梯度检查点；每 250 步 `ckpt_ctx/latest.pt`，25/50/75/100% 存 `step_XXXXX.pt`；日志 `logs/train_ctx.out`、`logs/train_ctx.jsonl`、`logs/eval_ctx.jsonl`。mb/accum 留参数（`--bench` 可先实测显存/吞吐再调）。
- 训练完成后：`src/eval_base.py --ckpt ckpt_ctx/latest.pt --tag ctx_main`（1024 标准 val，检查没有退化）；`src/eval_longctx.py --ckpt ckpt_ctx/latest.pt --tag ctx`；然后基座评测与 Embedding / 决策 / 对话 SFT 三分支都改用扩展后的 ckpt（`ckpt_ctx/latest.pt`）。
- 后训练适配：对话 SFT 的数据 builder 保留更多历史（`--maxlen 4096`）；为避免 16×4096 的长 batch 过量，`train_chat.py` 新增 `--max-batch-tokens`（按 B×maxlen 的 padded token 预算贪心分批）：预算 16384 时 1 epoch 批数 1,588→1,761、最大 padded 16,384（与旧 16×1024 相同，显存风险不变）。Embedding（seq128）/决策（maxlen256）不需要改长度。

## 11. 检查点保留（2026-12-16 20:53，用户提出「我正好要做一个和 kv 缓存有关的研究，请保留所有检查点」）
- 用户澄清：**不是**要每步另存快照，而是**按现有节奏保存下来的检查点不要删除**。
- 现行保存节奏（`src/train.py`）：每 400 步覆盖写 `ckpt/latest.pt`；每 2000 步写 `ckpt/step_XXXXX.pt`；里程碑（0.3B/0.5B/0.6B/1.0B/1.2B）另存 `step_XXXXX.pt`；长上下文阶段 `ckpt_ctx/latest.pt` 每 250 步、25/50/75/100% 存 `step_XXXXX.pt`。
- 策略：**任何检查点都不删除**（`ckpt/`、`ckpt_ctx/` 下的 `latest.pt`、`step_*.pt` 全部保留）；不新增额外快照。截至 2026-12-16 20:54，ckpt/ 有 13 个独立 `step_*.pt` + latest 共 14 个文件 ≈ 9.31 GiB（D 盘约 35 GB 空闲，够本阶段用）。
- 曾试过 `src/snapshot_ckpt.py` watcher（每个 400 步把 latest 另存到 `ckpt/all/`），按用户澄清已停止并删除（未产生额外文件、`ckpt/all` 已移除）。
