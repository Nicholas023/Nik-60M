# Nik-60M 最优设计方案（提案 v1.1 · 本机 RTX 3050 Ti 4GB 适配 · 环境已实测）

> 依据：`DATA_PLAN.md`、RP-300M 源盘点与实测（2026-12-14）、SOTA 小模型文献调研。
> 本文件只提出设计建议，**不修改 DATA_PLAN.md**，差异在 §7 单列待评审。
> 本文不包含任何分词器训练动作，分词器部分仅为设计方案。

## 0. 结论摘要（TL;DR）

1. **定位不变**：60M 稠密中文聊天基座，后续分叉为 Embedding（聊天记忆检索）与决策模型（情绪/关系/策略）。
2. **架构**：推荐 **d=512 / 15 层 / 8Q4KV GQA / FFN=1536 / SwiGLU / 权重绑定 / 24K 词表**（约 59.5M，embedding 占 20.7%）。深窄（384d/32L）等作为消融变体，详见 §2。
3. **24K 词表保留**：现有 20K/48K 分词器实测中文为 0.72/0.60 token/字，插值 24K 约 0.69~0.70 token/字；d=512 下 24K 的 embedding 占 20.7%（与 SmolLM2-135M 的 21% 相当），升到 32K/48K 则占 25.8%/34.2%，因此 24K 是 60M 模型的性价比高点。
4. **数据分类重划**：`longdocs` 里混着 RP 对话拼接稿，必须剔除 `s2_stitched_32k.jsonl`；`lit_clean` 实为轻小说/网文（96% 来自 pretrain_zh）；`cn_intimate` 实为**超长篇小说**（中位 30.5 万字），应归入网文而非对话。
5. **缺口补采**（已实测可补）：英文结构化 3% 用 **Ling 的英文工具调用数据**（tool schema/system prompt/短指令，约 104MB JSON + 102MB JSONL）；JS/TS 2% 用**真实 TS 仓库**（deepseek-harness-master 源码 57.5MB、SnowLuma 源码 11.2MB 等；node_modules 的 `.ts` 85% 是 `.d.ts` 不可用）；Shell/JSON/YAML/配置 3% 以 **JSON/YAML/配置**为主（node_modules 规范化后 JSON 约 45MB、YAML 约 9MB），纯 Shell 只有 0.3~0.5MB 需搭配 `.ps1` 与正则片段。注意 RP-300M 的 `prompts/` 96% 是中文，不能当英文提示语料。
6. **预训练预算（按本机 3050 Ti 4GB 实测定）**：**主跑 1.0~1.2B token（约 17~20× 参数，Chinchilla 最优附近）**；先用 15~20M 代理模型做配比/架构消融、60M × 0.3B 快速验证；仅当 1.2B 时损失曲线仍明显陡降才上探 2B。**10B 在本机不可行**（约 9~10 天连续满载）且非必要；2.5~3B 也偏重（约 2.5~3.5 天）。实测 60M 吞吐 **12.3k tok/s（seq1024 mb12，峰值 2.83 GB）**，主跑 1.0~1.2B 约 **1.1~1.3 天**。三阶段：S1 广谱 75% + S2 高质量/代码 15% + S3 退火/对话 10%；里程碑 0.5B / 1.0B / 1.2B。详见 §5.3、§5.5。
7. **配比**：对话/RP 上调到 28%，文学下调到 16%，新增逻辑/结构化 3%，代码配置 6%（详见 §5）。

> **硬件约束（2026-12-14 确认）**：训练在**本机**进行 —— RTX 3050 Ti Laptop（**4 GB 显存**、192 GB/s、2560 CUDA 核心、80 Tensor Cores、FP16 约 5.3 TFLOPS、75 W）、i7-11800H（8C/16T）、16 GB 内存（当前可用约 6 GB）、C 盘 214 GB / D 盘 138 GB 空闲、驱动 621.14 / CUDA 13.0、compute capability 8.6。**训练环境已装好且全部位于工作区内**（`env\python` + torch 2.11.0+cu130；`env\pip.ini`、`env\check_torch.py`、`env\bench_60m.py`，见 §5.5）；WSL 不可用。60M 实测吞吐 **12.3k tok/s（seq1024 mb12，峰值 2.83 GB）**。原 RP-300M 的云上 3080 Ti 不在本方案考虑内。

## 1. 实测数据（本次调查的证据）

### 1.1 语料实测（样本统计，Python 实测）

| 类别 | 文件 | 体积 | 文档数/条数（抽测） | 中位长度(字) | 中文字符占比 | 覆盖 95%/99%/99.9% 所需汉字数 |
|---|---|---:|---:|---:|---:|---|
| cn_web | normalized/cn_web.jsonl | 11.44 GB | 13,431 | 978 | 83.6% | 1468 / 2679 / 4665 |
| wiki | cleaned/wiki_clean.jsonl | 1.88 GB | 15,445 | 782 | 73.4% | 1518 / 2735 / 4752 |
| lit | cleaned/lit_clean.jsonl | 3.81 GB | 8,777 | 2,048 | 83.8% | 1629 / 2858 / 4534 |
| open_rp | cleaned/open_rp_clean.jsonl | 741 MB | 107,431 | 87 | 83.6% | 1430 / 2445 / 3681 |
| logic | cleaned/logic_clean.jsonl | 7.3 MB | 34,891 | 539 | 76.9% | 1022 / 1869 / 2854 |
| code | cleaned/code_clean.jsonl | 74 MB | 16,636 | 2,867 | 0.02% | —（纯 Python） |
| en_web | normalized/en_web.jsonl | 7.35 GB | 11,870 | 2,740 | 0% | — |

补充：
- `cn_industry`（4.41 GB）中位 815 字，样例包含技术说明、企业文档，也混有 SEO 软文和系统更新公告，需质量过滤。
- `cn_intimate`（6.70 GB）**中位长度 305,281 字**，为整本言情/成人向长篇小说，不是短对话。
- `lit_clean` 来源分布（全量扫描，606,017 行）：`pretrain_zh` 96.22%（3.62 GB 级别）、`novel_text` 3.78%；实际内容是翻译轻小说/网文，不是「文学散文」。
- `open_rp` 中位 87 字，偏短对话；`final_train` 为 60.9 万条合成对话（3.38 GB）。

### 1.2 分词压缩率实测（用现有 20K / 48K 分词器测样本，未训练任何分词器）

| 类别 | 20K tokens/字符 | 48K tokens/字符 | 20K 相对 48K 膨胀 |
|---|---:|---:|---:|
| cn_web | 0.720 | 0.598 | +20.4% |
| wiki | 0.733 | 0.633 | +15.8% |
| lit | 0.669 | 0.554 | +20.8% |
| open_rp | 0.729 | 0.604 | +20.7% |
| code | 0.343 | 0.280 | +22.5% |
| en_web | 0.380 | 0.243 | +56.4% |

结论：24K 词表的中文压缩率预计约 **0.68~0.70 token/字**（1 token≈1.45 字）；英文膨胀最明显，但英文仅占 10~12%，整体 token 膨胀约 12~15%，完全可接受。

### 1.2b 重复度与去重实测

| 检查 | 抽样 | 重复率 / 结论 |
|---|---|---|
| lit_clean 内部（前 60 字指纹，去空白） | 4,000 条 × 2 次 | **0.13% ~ 0.35%**（`pretrain_zh` 0.35%、`novel_text` 0.40%） |
| webnovel_0 内部 | 3,000 条 | **0.17%** |
| lit_clean × webnovel_0 交叉 | 各 3,000 条 | **0 条**（novel_text-only 1,000 条也 0） |
| final_train 内部（`dialogue` 字段） | 16,000 条 | **0.013%**（2 条） |

结论：现有语料**内部精确重复很低**，但仍需做 MinHash 近似去重（尤其 cn_web/cn_industry 的网页类）；`stitched_books` 与 `webnovel_0` 的重复是**结构性重切**，只能二选一。

### 1.3 关键发现（会改变方案的）

- **`s2_stitched_32k.jsonl`（2.861 GB）不是长文档，是 RP 对话 32K 拼接稿**：由 `final_train`（3,000 字截断版）按 48,000 字滑窗拼成，首条与 `final_train[0]`（急诊科的静音键）逐字一致，仅覆盖部分对话。**必须排除**，否则重复计入 RP。
- **`stitched_books.jsonl`（1.093 GB）不是真实书籍**，是 `webnovel_0` 的长篇网文按 48,000 字重新切窗（7,659 窗 / 501 书名，共享 499/501 书名，尾部被截断）——与 `webnovel_0` 同源，**不可同时作为两个独立来源**。
- **`webnovel_0.jsonl`（1.129 GB）** 是章节级网文 + 电子书合集（123,516 章 / 585 书名，含阿瑟·克拉克等译作，非纯原创网文），内部重复 0.17%。
- **`lit_clean` 不是文学散文**，是 96% 的 `pretrain_zh`（翻译轻小说类）。方案里「文学及较高质量自然文本 25%」需要下调并单独管理来源。
- **`cn_intimate` 不是对话语料**，是每本 30 万字级的整本长篇小说（成人/言情向），最能顶替的是「网文」类；纳入前需决定 NSFW 过滤策略。
- **`code_clean` 100% 是 Python**（starcoderdata-python-edu 系）。JS/TS 与 Shell/JSON/YAML/正则/配置无来源。
- **`logic_clean` 仅 7.3 MB**，几乎只有行测题库，代表性不足。
- **`en_fiction` 是 Project Gutenberg 古典公版**，语域偏老，现代英文叙事缺位。
- **`.bak` 文件（lit/wiki/open_rp 等）与正本并存**，不得误当两份数据。
- **RP-300M 现有 20K/48K 分词器可用于压缩率对照测量**；按当前要求，本次不训练任何分词器。

## 2. 模型架构（60M）

### 2.1 推荐配置（60M，24K 词表下均衡取舍）

| 项 | 推荐值 |
|---|---|
| 参数总量 | **约 59.5M**（含 embedding） |
| 隐藏维度 d | 512 |
| 层数 L | 15 |
| 注意力头 | 8（head_dim=64），GQA 4 个 KV 头 |
| FFN | SwiGLU，hidden=1536（3.0×d） |
| 词表 V | 24,000（权重绑定，输入=输出） |
| 归一化 | RMSNorm（pre-norm） |
| 位置编码 | RoPE（θ=10,000；长上下文扩展留到 mid-training） |
| 偏置 | 无（线性层 bias=False） |
| 训练上下文 | **1,024（主训练）→ 2,048 / 4,096（长上下文阶段，梯度检查点 + micro-batch 1~2）**；32K 不在本机 4 GB 计划内 |
| 其他 | 权重绑定（embedding/lm_head）、无 dropout 或 0.05、bf16 |

参数核算（实测计算）：
- Embedding：24,000 × 512 = **12.29M（20.7%）**
- 每层：注意力 786K + MLP 2.36M + RMSNorm 1K ≈ 3.15M；15 层 ≈ 47.20M
- 合计 ≈ **59.49M**

> 词表/维度视角：d=512 时 24K 词表 embedding 占 20.7%；32K 占 25.8%；48K 占 34.2%。作为对照，SmolLM2-135M 约 21%、Qwen2.5-0.5B 27.6%、Qwen3-0.6B 26.1%、Gemma3-270M 62.6%（其 270M=170M embedding+100M transformer）。

### 2.2 需实测的消融变体

| 变体 | 参数 | 说明 |
|---|---:|---|
| d=384, L=32, 6Q/2KV, FFN=1024 | 59.57M | MobileLLM 式深而窄（SwiGLU 2.67×） |
| d=512, L=12, 8Q/4KV, FFN=2048 | 59.49M | 更浅、FFN 更宽（4×d） |
| d=576, L=13, 9Q/3KV, FFN=1536 | ~59.9M | 对齐 MobileLLM/SmolLM2 宽度 |

> 文献依据：MobileLLM-125M 用 30L/576d/9Q3KV/FFN1536 证明深窄有效（+2.7/+4.3 点 vs 同量级 SOTA）；但 MobileLLM-R1-140M 改为 15L/576d/FFN2048 也能对标 Qwen3-0.6B，说明深度不是绝对因素；SmolLM2-135M 为 30L/576d/9Q3KV/FFN1536/49K；Qwen3-0.6B 为 28L/1024d/16Q8KV/FFN3072/hd128/152K tied。**本机算力下，消融改用 15~20M 代理模型 × 0.15~0.2B token（每组约 1~3 h）筛结构，再用 60M × 0.25B 复验 1~2 组**（3050 Ti 上 60M × 1B token 单组就要 1.5~4 天，不划算）。GQA 降 KV 缓存，权重绑定省一半 embedding 参数（MobileLLM 实测 tied 仅降约 0.2 点）。

### 2.3 文献依据
- **MobileLLM**（arXiv:2402.14905）：125M=30L/576d/9Q3KV/FFN1536（124.6M），350M=32L/960d/15Q5KV/FFN2560；deep-and-thin + embedding sharing + GQA 比同量级 SOTA 提升 2.7%/4.3%。
- **MobileLLM-R1**（arXiv:2509.24945）：140M=15L/576d/FFN2048，2T 唯一 token 扩到 4.2T token 可对标 Qwen3-0.6B → 深度不是绝对因素。
- **SmolLM2**（arXiv:2502.02737）：135M=30L/576d/9Q3KV/FFN1536/49K，135M 与 360M 均训 11T token（约 81.5k/30.6k token/参数），多阶段配比从 90% web 逐步加到 14% 数学/代码与 4% 合成教材。
- **Qwen3-0.6B**：28L/1024d/16Q8KV/FFN3072/hd128/152K tied，约 36T token（Qwen3 博客）。
- **Gemma3-270M**：270M=170M embedding（262K 词表）+100M transformer，18L/640d/FFN2048/4Q1KV/hd256/qk_norm/32K，约 6T token（约 22.2k token/参数）。
- **小模型综述**（arXiv:2409.15790）：OPT/Pythia/Cerebras 等 10~24 层、768~1088 隐藏维，佐证 60M 参数分配区间。

## 3. Tokenizer 设计（24K，仅提案、不训练）

### 3.1 24K 是否合理
- 实测字符覆盖：约 1,500 个汉字覆盖 95% 出现、约 2,700 覆盖 99%、约 4,700 覆盖 99.9%。24K 词表足够覆盖汉字 + 标点 + 英文子词 + 代码/结构化 token。
- 参数占比：d=512 时，24K×512=12.29M（20.7%）；32K=16.38M（25.8%）；48K=24.58M（34.2%）。**结论：24K 合理，32K 为上限，48K 不建议**。
- 文献支持：Scaling Laws with Vocabulary（arXiv:2407.13623）——最优词表随算力增长但慢于非词表参数；MiniCPM 1.2B 用 73,440 词表（小词表利效率）；TokLens（ACL 2026）——中文多数 tokenizer <1.0 token/字。
- 注意：目前没有 24K/32K/48K 中文端到端对照实测；本地方案应留出对照实验（同一 60M、同 token 预算下比 loss/吞吐），但**当前不训练分词器**。

### 3.2 词表预算建议（24,000）
| 组成 | 数量 | 说明 |
|---|---:|---|
| 字节回退 | 256 | 未见字符不丢字 |
| 特殊 token | ~30 | `<|endoftext|>`、`<|pad|>`、`<|unk|>`、`<|user|>`、`<|assistant|>`、`<|system|>`、`<|memory|>` 等 |
| 单汉字 | ~7,500~8,000 | 覆盖现代汉语常用+次常用+繁体字 |
| 标点/全角符号/数字 | ~1,500 | 含全角标点、单位、emoji 常用符号 |
| 英文子词/代码/结构化合并 | ~14,000+ | 由 80/12/8 样本配比自然形成（含 JSON 键名、markdown 符号等） |

### 3.3 分词器样本配比建议（与 DATA_PLAN 的差异见 §7）

| 大类 | 子类 | 占样本 | 主要来源 |
|---|---|---:|---|
| 中文 80% | 通用/科普/行业 | 28% | cn_web + cn_industry |
| | 百科 | 12% | wiki |
| | 文学/叙事 | 14% | lit（按 source 分层） |
| | 对话/RP | 18% | open_rp + final_train |
| | 网文 | 5% | webnovel_0 + cn_intimate（stitched_books 为同源重切，不与其并用） |
| | 逻辑/结构化 | 3% | logic + 表格/Markdown/JSON 结构 |
| 英文 12% | 网页/说明文 | 6% | en_web |
| | 小说/自然叙事 | 3% | en_fiction |
| | 提示词/字段名/短指令/结构化 | 3% | **Ling 英文工具调用**（toolace/glaive/BFCL；约 104MB JSON + 102MB JSONL）+ 英文 SKILL.md/文档（约 2~3MB） |
| 代码 8% | Python | 3% | code_clean（codeparrot 系） |
| | JavaScript/TypeScript | 2% | 真实 TS 源：`02-DSH开发/deepseek-harness-master`（5,786 文件/57.5MB）、`14-养鱼/SnowLuma源码`（1,201/11.2MB）、app.asar 索引（5,391/48.7MB）；node_modules 的 .js 仅作补充（过滤 .min.js） |
| | Shell/JSON/YAML/正则/配置 | 3% | JSON/YAML 为主（canonical node_modules JSON≈45MB、YAML≈9MB；harness 20.6MB JSON、4.19MB YAML）+ 全量 `.ps1` 7.7MB + 纯 Shell 0.3~0.5MB + 从 TS/JS 抽正则字面量 |

**样本总量**：目标约 **3 亿字符**（约 1 GB UTF-8）即可；RP-300M 之前用过 15 亿字符，非必需。

### 3.4 训练与体检参数建议（将来执行）
- SentencePiece BPE：`vocab_size=24000`、`character_coverage=0.9995`、`byte_fallback=True`、`normalization_rule_name=identity`、`model_type=bpe`、`pad_id=-1/unk_id=0/bos_id=-1/eos_id=-1`（沿用 RP-300M 已验证设置）。
- **中文路径坑**：sentencepiece C++ 不认含中文的绝对路径，需在 ASCII 临时路径训练/加载（沿用 RP-300M 的 `D:/rp_pretrain_tmp` 经验）；或使用相对路径加载。
- 体检：在 cn_web / wiki / lit / open_rp / code / en_web 六类留出样本上测 tokens/char、解码还原一致率、`<unk>` 数；并验证 20K/48K/24K 压缩率排序。
- 数字处理建议：数字逐位切分（避免运算/版本号碎片化），保留日期、URL 的常见模式。

## 4. 数据源与类别重划（文件级）

| Nik-60M 类别 | 可用源文件 | 处理要求 |
|---|---|---|
| 中文百科 | `cleaned/wiki_clean.jsonl` | 去重；按长度/重复度过滤 |
| 中文通用/科普 | `normalized/cn_web.jsonl` | FineWeb-Edu-Chinese **V2.1**（约 1.5T token 预训练语料）。**不能换用 V2.2/V2.3（它们是 SFT 合成 QA）**；V2.1 公开缺陷是去重不充分（HF 讨论 #5），需自行 MinHash 去重 + 语种/合成痕迹过滤；若源数据保留质量分档，优先取 4~5 档。 |
| 中文行业/技术 | `normalized/cn_industry.jsonl` | IndustryCorpus zh/comp（来源 IndustryCorpus2 有 Low/Mid/High 分层）；过滤 SEO/广告/更新公告；优先保留 High 档 |
| 中文文学/叙事 | `cleaned/lit_clean.jsonl`（`pretrain_zh` 96%、`novel_text` 4%） | 实为轻小说/网文译本，归「叙事」类；按 `source` 分层，勿当「文学散文」 |
| 对话/RP（开源） | `cleaned/open_rp_clean.jsonl` | 直接使用 |
| 对话/RP（合成） | `dialogues/final_train.jsonl`（608,619 条，11 字段：`dlg_idx/teacher/channel/world_name/tone/worldbook/characters/scene/hint/dialogue/chars`） | 直接使用；「小说散文体」对话（均 873 字，1.65% 行首有「角色名：」），不是聊天记录格式；`merged_train` 为其完整版（610,000 条、0 空/错），`mm_full` 空/错多需剔除 |
| 网文 | `longdocs/webnovel_0.jsonl`（章节级，123,516 章 / 585 书名）、`normalized/cn_intimate.jsonl`（中位 30 万字/本） | **只用 webnovel_0，不用 stitched_books（同源重切）**；`stitched_books` 仅在需要长窗口（48K 字）训练时可替代 `webnovel` 作长文窗口，但不得两份并用；NSFW 策略需定 |
| 逻辑/结构化 | `cleaned/logic_clean.jsonl` + 结构化文本 | 仅 7.3MB，需从网页/Markdown/JSON 中补充 |
| 英文网页/说明文 | `normalized/en_web.jsonl` | 直接使用（抽样） |
| 英文小说/叙事 | `normalized/en_fiction.jsonl` | 仅 346MB，Gutenberg 古典；限 2% |
| 英文结构化/提示 | **Ling 英文工具调用**：`题库/_raw/toolace.json` 37.15MB/11,300 条、`glaive_part.json` 31.46MB、`BFCL_v3` 8 个 5.35MB、`_raw/bfcl_v4` 10.6MB、`包/` 18.4MB/500 条；英文 JSONL ≈102MB；英文 SKILL.md 329 个/2.05MB + prompt 类 232 个/1.78MB + 英文 docs 约 19MB | 1,000~1,500 条即可配 4.5MB：tool schema/system prompt 50%、多轮工具 30%、英文 skill/文档 20%；去掉中文头「可用工具（JSON Schema）」；**RP-300M 的 `prompts/` 96% 为中文，不能当英文提示**（仅 chat_template 有零星英文） |
| JavaScript/TypeScript | 真实 TS 源：`deepseek-harness-master` 源码 5,786 文件/57.5MB、`SnowLuma源码` 1,201/11.2MB、app.asar 内 5,391/48.7MB（与 harness 有重叠）、插件主仓库 JS 2.5MB；node_modules `.js`/`.mjs` 仅补充 | **不用 node_modules 的 `.ts`（85% 字节是 `.d.ts`）**；过滤 `.d.ts/.map/*.min.js/dist/lib` 重复；约 250~300 文件 ≈ 3MB，从 `src/**` 取 |
| Shell/JSON/YAML/正则/配置 | node_modules JSON（canonical≈45MB）、YAML≈9MB、`.ps1` 4,087 个/7.7MB（sampled 1.03MB）、`.sh` 全量约 0.3~0.5MB（RP-300M 189 个/190KB + harness 10 个/20KB + node_modules 193 个/0.8MB）；harness JSON 20.6MB、YAML 4.19MB | 以 JSON/YAML/配置为主；纯 Shell 不足 3MB，需搭 `.ps1` 与 TS/JS 正则字面量；剔除中文 worldbooks/seeds、`tokenizer.json`(12MB)、超大 schema、lock 文件；JSON 按 hash 去重 |
| Python | `cleaned/code_clean.jsonl` | 仅 74MB，够用 |
| **排除** | `longdocs/s2_stitched_32k.jsonl` | 与 final_train 同源（逐字一致），重复计权 |
| **排除/二选一** | `longdocs/stitched_books.jsonl` | 与 webnovel_0 同源重切；若同时使用会重复 |
| **排除** | `*.bak` | 旧版备份，避免重复 |

### 4.1 必做的清洗步骤
1. **剔除 `s2_stitched_32k.jsonl`**；`stitched_books.jsonl` 与 `webnovel_0.jsonl` 只选其一（建议 `webnovel_0` 作章级来源，需要 48K 长窗口时再切）。
2. **`lit_clean` 分层**：拆 `pretrain_zh` / `novel_text` 两个池，分别统计与采样。
3. **`cn_intimate` 判性**：归入网文；按项目内容策略决定是否过滤成人内容。
4. **自动去重**：文档级精确去重（标准化后哈希）+ MinHash-LSH 近似去重（5-gram shingle，Jaccard≥0.8），跨类别也查重。
5. **质量过滤**：语言比例、长度阈值（按类别）、重复行/n-gram 比例、HTML 残留/广告导航模板、乱码检测。
6. **验证集隔离**：每类抽 1% 作 held-out；对中文聊天评测集做去污染（contamination）；保留 1~2 个聊天/记忆检索评测集不参与训练。

## 5. 预训练数据配比与训练计划

### 5.1 建议配比（按 24K 实际 token）

| 类别 | 提案 | DATA_PLAN 草案 | 主要来源 |
|---|---:|---:|---|
| 中文通用/科普/行业 | 30% | 30%（Wiki/科普/行业） | cn_web 15% + cn_industry 7% + wiki 8% |
| 文学/自然叙事 | 16% | 25% | lit（分层） |
| 对话与 RP | 28% | 25% | open_rp 9% + final_train 19% |
| 网文 | 7% | 5% | webnovel/stitched_books/cn_intimate |
| 逻辑/结构化 | 3% | —（新增） | logic + 结构化 |
| 英文 | 10% | 10% | en_web 6% + en_fiction 2% + structured 2% |
| 代码与配置 | 6% | 5% | Python 3% + JS/TS 1.5% + 配置 1.5% |
| **合计** | **100%** | **100%** | |

调整理由：
- 文学 25% 偏高：`lit` 实为轻小说/网文，质量与「文学」不符，调至 16%；
- 对话/RP 上调至 28%：聊天机器人核心能力，也直接服务后续 embed/决策分支；
- 新增逻辑/结构化 3%：因 `logic_clean` 太小且窄，必须补内容，也为 JSON/记忆格式打基础；
- 网文 7%：`cn_intimate` 等可提供大量长文本，独立成类避免污染文学；
- 代码 6%：本机可补 JS/TS 与配置类。

### 5.2 三阶段训练（参考 SmolLM2 / Qwen3 / MiniCPM WSD）
- **S1 广谱（约 75% token）**：使用 §5.1 配比。
- **S2 高质量 + 逻辑/代码（约 15% token）**：把 wiki/中文通用/逻辑结构化/代码的占比提高，压缩低质网文与噪声网页；建议配比：中文通用/百科/科普 34%、逻辑/结构化 8%、代码/配置 10%、对话/RP 22%、文学 14%、网文 4%、英文 8%。
- **S3 退火（约 10% token，LR 余弦降至 0）**：高质量收尾，偏对话/RP 与高质量叙事；建议配比：对话/RP 40%、文学 15%、中文通用/百科/科普 20%、网文 5%、逻辑/结构化 5%、英文 8%、代码/配置 7%。
- 依据：SmolLM2 四阶段（90% web → 75/20/5 → 74/16/10 → 退火 1T 混入合成教材）；Qwen3 30T 通用 + 5T STEM/代码/推理 + 长上下文；MiniCPM WSD 在 decay 阶段混高质量数据。
- 本机（3050 Ti 4GB）排期：先做「0.30B S1 + 0.06B S2 + 0.04B S3」的 0.4B 快速版本验证趋势（实测吞吐下约 9~10 h），再放大到主跑 1.0~1.2B（S1 0.75~0.9B / S2 0.15~0.18B / S3 0.10~0.12B）。

### 5.3 Token 预算与算力（本机 RTX 3050 Ti 4 GB）
> 2026-12-14 二次修订：上一版按云上 3080 Ti 定的「2.5~3B 主跑、10B 可选」作废。本机 3050 Ti 4GB 下，**主跑 1.0~1.2B；10B 不可行**。

**吞吐与耗时（2026-12-14 已实测）**

| 配置（60M，d=512/15L/FFN1536/24K，bf16，梯度检查点开） | tokens/s | 步时 | 峰值显存 |
|---|---:|---:|---:|
| seq 1024, mb 8 | 11,558 | 0.71 s | 2.35 GB |
| **seq 1024, mb 12（推荐）** | **12,337** | **1.00 s** | **2.83 GB** |
| seq 1024, mb 16 | 11,849 | 1.38 s | 3.35 GB |
| seq 2048, mb 4 | 10,917 | 0.75 s | 2.35 GB |
| seq 1024, mb 8，**关梯度检查点** | 920（触发分页） | 8.91 s | 5.55 GB ❌ |

- 有效算力 ≈ 4.4 TFLOP/s（6·N·D / 时间）；bf16 矩阵乘裸算力实测 10.6 TFLOP/s，fp32 4.2 TFLOP/s；实测脚本 `env/bench_60m.py`。
- **梯度检查点必须开**：关掉后峰值 5.55 GB 超出 4 GB，落到 Windows 共享内存分页，吞吐掉 13 倍。
- 长时间满载可能因 75 W 降频低于上表；规划按 **11~12k tok/s** 留余量。

| 阶段 | 模型 | token 预算 | 预计耗时* | 目的 |
|---|---:|---:|---:|---|
| 环境验收 | 60M | ~10M | ~10 分钟 | **已完成**（§5.5） |
| 代理消融（可选） | 15~20M | 0.1~0.15B / 组 | ~0.5~1 h / 组 | 架构与配比筛选（8~16 组） |
| 60M 快速验证 | 60M | **0.3B** | **~7~8 h** | 配比/学习率/稳定性复核 |
| **主跑（推荐）** | 60M | **1.0~1.2B** | **~1.1~1.3 天** | 正式基座；Chinchilla 20× = 1.2B 为计算最优点 |
| 上探（可选） | 60M | 2.0B | ~1.9~2.1 天 | 仅在 1.2B 时验证损失仍明显陡降 |
| 不可行（已排除） | 60M | 10B | ~9.4~10.4 天 | 不做 |

\* 按实测 11~12k tok/s、600M token/天 折算；不含消融、评测与调试；长时间满载降频时取上界。

**为什么主跑 1.0~1.2B 而不是 10B：**
1. 计算最优：Chinchilla 20× → 60M×20 = **1.2B**，等算力下 loss 最低；超过它是过训练、收益递减（Beyond Chinchilla-Optimal，arXiv:2401.00448）。
2. 本机算力：3050 Ti 4GB 下 10B 需约 9~10 天连续满载（实测 12k tok/s 折算），笔记本散热/稳定性风险高，且会挤占数据清洗/分支/评测的时间。
3. 过训练收益有限：大厂 sub-1B 的 7k~80k×（SmolLM2-135M 11T≈81.5k、Qwen3-0.6B 36T≈60k、Gemma3-270M 6T≈22.2k、Qwen2.5-0.5B 18T≈36.4k）是拿算力换推理成本与榜单；本项目推理量小、目标是能用的聊天/检索/决策基座。
4. 质量 > 数量：小模型上数据质量/重复度影响更大（Sajith & Kathala 2024，arXiv:2411.15821；Muennighoff 2023，arXiv:2305.16264；Chai & Xiong 2026，arXiv:2610.05591：多 epoch 超过临界点后重复 token 价值约减半）。1.2B 可用高质量子集 1 epoch 完成；10B 会迫使采用低质语料与多 epoch 重复。
5. 容量：60M 中 embedding 占 20.7%，非 embedding 仅约 47M；语言基础能力在 1~2B token 量级可建立。
6. 可续训：1.0~1.2B 结束后若分支验证发现明显欠拟合，再决定是否续到 2B；不必一开始就承诺长时间。

**续训判据（按里程碑）：** 在 0.5B / 1.0B / 1.2B 存档，记录分项验证 loss（中文通用/对话/代码）与下游小测（held-out 中文 PPL、检索 recall、tone/hint 线性探针）。若 1.0B→1.2B 相对降幅 <2% 或下游无显著提升，停；若 >3% 且曲线仍陡，续到 2B（剩余高质量数据，避免重复 >2 epoch）。

**数据量约束不变**：24K 口径可用约 12~12.5B token（剔重后）；1.2B 主跑只取约 10%，可以只取高质量子集、1 epoch 完成。

### 5.4 配比验证（RegMix / DoReMi 思路）
- DoReMi（arXiv:2305.10429）用 280M proxy 选权重，在 8B 模型上 +6.5 点、快 2.6×；RegMix（arXiv:2407.01492）用 512 个 1M 模型×1B token 拟合回归选配比，在 60M×1B 与 1B×25B 上验证，优于人工选择。
- 本机（3050 Ti 4GB）排期建议：先以 15~20M 代理模型 × 100~150M token 扫 8~16 组配比（至少包含：草案配比、§5.1 配比、无 cn_web 版本、文学各档、对话/RP 各档；每组约 0.7~1.5 h），再用 60M × 0.2~0.3B 复验前 2~3 名（每天约能跑 1~2 组）；评测用中文困惑度 + 少量下游小测（问答/对话续写/检索 recall）。
- 关键结论：RegMix 发现**网页类语料与下游性能正相关最强**——支持把 cn_web 作为中文最大来源之一（30% 类别的 15%）；混合效应跨规模存在，自动化搜索优于直觉。

### 5.5 本机训练配置与显存预算（RTX 3050 Ti 4 GB）

**显存预算（60M，bf16 混合精度，训练态）**

| 项 | 估算 | 说明 |
|---|---:|---|
| 参数（bf16） | 0.12 GB | 59.5M × 2 B |
| 梯度（bf16） | 0.12 GB | |
| AdamW 状态（fp32 m/v + master） | ~0.72 GB | 4 B × 3 × 59.5M ≈ 0.71 GB |
| 小计（参数/梯度/优化器） | **~0.96 GB** | 若用 fp32 全量权重会多 ~0.24 GB |
| CUDA context + cuBLAS/cuDNN workspace | ~0.3~0.6 GB | Windows 桌面本身还占 ~0.4~0.6 GB |
| 激活（梯度检查点开，seq=1024，micro-batch 8） | ~0.3~0.5 GB | 不检查点可能到 1~1.5 GB |
| logits/CE（分块计算） | ~0.1~0.2 GB | 24K 词表 × 8×1024 × 2 B 原始 0.39 GB，必须分块 |
| **合计峰值** | **~1.8~2.3 GB** | 4 GB 内安全，建议留 ≥1 GB 余量 |

- seq=2048、micro-batch 4 + 检查点：约 2.0~2.6 GB；seq=4096、micro-batch 1~2 + 检查点：约 2.5~3.2 GB（偏紧，需实测）。**8K 训练不建议在本机做**（8K 只在推理/评测用）。
- 建议**默认开启梯度检查点**（15 层很轻，代价小）：`torch.utils.checkpoint(use_reentrant=False)`。

**建议训练配置**

| 项 | 建议 |
|---|---|
| 精度 | bf16 autocast（Ampere，sm_86 支持；若遇数值问题改 fp16 + GradScaler） |
| 优化器 | AdamW（β=0.9/0.95），权重衰减 0.1，梯度裁剪 1.0；embedding/ln 不做 weight decay |
| 学习率 | 峰值 ~5e-4~8e-4，warmup 1~2%，cosine 衰减到 ~1e-5（在 0.3B 快速验证里扫 2~3 档定夺） |
| micro-batch | seq 1024 时 8~16（视显存）；grad accum 凑到每步 0.25~0.5M token |
| 注意力 | PyTorch SDPA（Flash/内存高效内核，sm_80+ 可用）；不要手写全量 attention 矩阵 |
| 数据 | 预 tokenize 成 uint16 `.bin` + memmap，定长 1024 拼接（文档间插 EOS），避免训练时 CPU 分词瓶颈 |
| 序列长度 | S1/S2 用 1,024；S3 退火 + 长上下文阶段用 2,048→4,096（检查点 + 小 batch） |
| 存档 | 每 200~300 步（约 10~20 分钟）存一次；保留最近 2 个 + 里程碑；存优化器状态以便续训 |
| 监控 | tokens/s、loss 突刺、grad norm、显存峰值、GPU 温度/功耗（`nvidia-smi dmon`） |

**笔记本注意事项**：插电 + 高性能电源模式；垫高/散热；关闭占用 GPU 的桌面程序；75 W TGP 长时间满载会降频，实际吞吐可能低于基准值；建议先用 `nvidia-smi dmon` 观察 10 分钟稳定态再报工期。

**训练环境（2026-12-14 已装好，全部位于工作区内）**
- **Python**：`env\python\` —— 从 DSH 自带 Python 3.12.14 整体复制（145.9 MB，含 numpy 2.3.5 / pandas 3.0.1）；入口 `env\python\python.exe`。
- **PyTorch**：**2.11.0+cu130** —— 从本机 `Ling\03-推理引擎\FreeToken-main\.venv-ft` 复制（自包含 CUDA 13 DLL 于 `torch\lib`，2.71 GB，无 nvidia-* 外部依赖）。
- **依赖**：sympy 1.14 / networkx 3.7 / jinja2 3.1.6 / fsspec / filelock / setuptools 81 / pyyaml 6.0.4 / tqdm / tokenizers 0.22.2 / safetensors 0.8，均从该 venv 复制；`typing_extensions` 4.16 原已存在。
- **配置与脚本**：`env\pip.ini`（阿里云 HTTP 源 + `env\pip-cache`）；`env\check_torch.py`（CUDA 冒烟）；`env\bench_60m.py`（60M 吞吐/显存基准）；`env\python\Lib\site-packages` 为安装目录。
- **实测验收结果**：Python 3.12.14 / torch 2.11.0+cu130 / CUDA 13.0 / cuDNN 91900；`torch.cuda.is_available()=True`；device=RTX 3050 Ti Laptop；capability (8,6)；显存 4.0 GB；bf16 autocast+反向+AdamW OK；SDPA OK；bf16 matmul 10.6 TFLOP/s、fp32 4.2 TFLOP/s；60M 基准 12.3k tok/s @ 2.83 GB（§5.3）。
- **安装经验（重要）**：HTTPS 全被拦（aliyun/pypi/pytorch 均连接失败），HTTP 镜像可用；**本机已有多个现成 CUDA torch**（`03-应用项目\审美黑箱\.venv` 2.6.0+cu124、`Ling\...\FreeToken-main\.venv-ft` 2.11.0+cu130、`04-数据库检索\.venv-gpu` 2.14.1+cu130），直接复制远快于下载（阿里云 pytorch-wheels 仅 ~220 KB/s，2.5 GB 需 ~3 h）。`pip install` 可用但不稳定：`_tmp` 的 ACL（`Everyone:(I)(CI)(DENY)(S,DC)`）会让临时目录清理/重命名报 Permission denied，小包偶发成功；稳妥做法是下载 wheel 解压或从现有 venv 复制；`_tmp` 会残留删不掉的 `pip-*` 目录。
- **运行示例**：`& 'D:\DSH-Files-v2\15-模型训练\Nik-60M\env\python\python.exe' env\bench_60m.py --seq 1024 --mb 12`（cwd 设为工作区）。所有训练/缓存/临时文件都指向工作区（`env\`、`_tmp\`），不写系统目录。
- **评测/推理**：4 GB 足够跑 60M 基座批量评测；分支训练（embedding 对比学习、分类头）同样可在本机做（batch 64×512 token 量级）。

## 6. 下游分支（Embedding 与决策模型）

### 6.0 现状：分支数据几乎为零（已实测）

全库**没有**现成的 embedding 正/负样本对、检索评测集、轮级情绪标签、关系状态标签、策略标签或偏好对。可复用的只有「世界书 → 对话」的溯源结构与场景级元数据：
- 世界书 `worldbooks/worldbooks_6100.jsonl`：5,105 有效本 / 41,513 条设定 / 10,226 张人物卡（`personality` 9,880）；每个条目带 `idx`，可回连 `seeds` 的 12 维标签（题材38/时代16/规则12/关系25/冲突12/角色30×2/调性10/开场28/视角2 等）。
- 对话 608,619 条 `final_train` 自带场景级标签：`tone` 10 类、`hint` 15 类、`wb_idx`、`teacher`（Qwen 65.3% / MiniMax 34.7%）。这是**生成前**的全局标签。
- `tavern` 2,412 对话 / 41,573 条 role-tagged 消息（中位 16 轮）、`synthetic` 5,062 脚本 / 70,157 行、`sft_pilot` 2,500 条轮级 history→reply，是轮级标注的最佳底座。
- `intimacy_scores.jsonl`（3,628 行）与 `intimacy_windows.jsonl`（731,716 行）是情色/亲密**描写强度**词表打分，**不是关系状态/情感标签**，不能直接做关系监督，只能用于内容分层。

### 6.1 Embedding 记忆检索分支
- **初始化**：直接使用 Nik-60M 基座；输出取 mean pooling 或 last-token pooling（做消融），L2 归一化。
- **训练**：对比学习（InfoNCE + in-batch negatives + hard negatives）；支持 Matryoshka 降维（384→128/64）。
- **数据派生（需自造）**：
  1. 设定/人物/场景检索：库=41,513 设定 + 10,226 人物 + 5,105 场景；正样本=源世界条目，负样本=异世界条目；同世界异 hint 作 hard positive，同 tone/关系异世界作 hard negative；按 `wb_idx` 留出 10~15% 世界防泄漏。
  2. 跨轮记忆：从 608k 对话中构造「前文事实 → 后文提问」对（needle/回指合成），模拟「记忆写入 → 多轮后取出」。
  3. 长文相邻窗：`intimacy_windows` 可做长文相邻窗分层；`synthetic` 的 wiki→script 可做弱对。
- **评测**：CMTEB 检索子集 + 自建聊天记忆检索集（按世界留出）。
- **参考**：Qwen3-Embedding 系列（0.6B=28L/1024d/32K/MRL 32–1024；8B 为 MTEB multilingual 第一），配方为「合成弱监督对→高质量对 SFT→模型融合」；EmbeddingGemma（308M/768→128）；C-Pack/BGE（100M 对、C-MTEB 35 个中文数据集，24M/102M/326M）。60M 预计为 bge-small 档，**512d + MRL 64–512** 可行。

### 6.2 决策模型分支（情绪/关系状态/聊天策略）
- **形式**：60M 规模建议**基座 + 多任务分类头**（情绪约 13 类、策略 8~19 类、关系 25 类），输入聊天上下文，输出情绪、关系状态、策略；不做生成式标签。
- **可用弱监督**：对话→`tone`(10) / `hint`(15) / 关系 / 冲突 / 题材 / persona（只喂对话、留出世界防泄漏）；`seeds` 12 维可挂回对话。
- **缺口（必须补）**：轮级情绪 0、关系状态（亲密度/信任/张力/权力）0、策略 0、偏好/结果 0、长程轨迹 0。
- **公开数据可用**：中文 **CPED**（>12K 对话/133K 句/392 人/40 剧；13 情绪、19 对话行为、10 场景、Big Five）、中文共情 **SoulChat**（>200 万条）、**CPsyCoun**（3,134 对话/48.9K 句）、中英关系 **DialogRE**（1,788 对话/36 关系）；英文策略 **ESConv**（1,053 对话/31,410 句/8 策略）、**EmoLLMs**（AAID 234K）标注先例。**未检索到中文「用户-机器人关系状态」标注集，中文策略标签也缺（CPED 的 19 个对话行为可作代理）**。
- **补法**：
  1. 教师标注（沿用 RP-300M 的 MiniMax/Qwen 教师路线）：先标 `tavern` 41.6k 轮 + `synthetic` 70k 行，再抽 10k~30k 对话；情绪 8~12 类、关系状态 3~5 维、策略 10~15 类（可由 15 种 hint 派生），200~500 条校准；并用 CPED/ESConv 做公开监督/评测。
  2. 长程关系：`seeds` 关系 + 冲突作初态，合成 8~20 轮带状态转移并逐轮标注。
  3. 策略排序：教师造 chosen/rejected 供 DPO/奖励模型。
- **SFT 复用注意**：`sft5k` 的 heldout 与 train 有 1 条 prompt 重叠、且 20 条 heldout 两份相同，**切分必须按世界重做**，不能直接用现成 heldout。
- **注意**：预训练无需为该分支改动太多；对话/RP 28% 已提供主要语域支撑。

## 7. 与 DATA_PLAN.md 的差异（需确认后更新）

| # | 现 DATA_PLAN | 本提案 | 理由 |
|---|---|---|---|
| 1 | 文学/自然文本预训练 25% | 16%，并新增「逻辑/结构化」3% | lit 实为轻小说/网文，且代表性不足 |
| 2 | 对话/RP 25% | 28% | 聊天机器人核心语域 |
| 3 | 网文 5% | 7% | cn_intimate 等长篇内容可承载；只用 webnovel_0，不用同源的 stitched_books |
| 4 | 代码及配置 5% | 6%（含 JS/TS 与配置补齐） | 缺口补齐后能力更全 |
| 5 | 未列逻辑/结构化 | 3% | logic_clean 过窄需补 |
| 6 | 分词器中文内部 Wiki 25%/行业 20%/文学 20%/对话 25%/网文 5%/逻辑 5% | Wiki 12%、通用行业 28%、文学 14%、对话/RP 18%、网文 5%、逻辑 3%（占总样本） | 与语料真实构成对齐，并包含 cn_web |
| 7 | 未定文件级映射 | §4 给出文件级映射与排除项（s2_stitched_32k、.bak） | 避免串味/重复 |
| 8 | — | 新增三阶段训练（75/15/10）、**主跑 1.0~1.2B token 预算**（Chinchilla 20×；本机 3050 Ti 4GB 上探上限约 2B，10B 已排除）、架构配置（d=512/15L，训练上下文 1024→2048/4096） | 按本机 3050 Ti 4GB 算力与显存重新核定 |

## 8. 实施顺序（建议）
0. ~~搭环境 + 吞吐/显存验收~~ **已完成**（2026-12-14：工作区内 `env\python` + torch 2.11.0+cu130；60M 实测 12.3k tok/s / 2.83 GB；§5.3/§5.5）；
1. 人工确认 §7 差异与 `cn_intimate` NSFW 策略；
2. 按 §4 生成清洗后的各类语料 + 去重 + 验证集（先剔 `s2_stitched_32k` 与 `.bak`，`lit` 分层，`cn_intimate` 归网文）；
3. 补齐 7% 缺口素材（Ling 英文工具调用 JSON/JSONL；deepseek-harness-master/SnowLuma 的 TS 源码；node_modules 与 harness 的 JSON/YAML/配置；见 §3.3/§4）；
4. 按 §3 训练 24K tokenizer（需确认后执行；**当前不训练**）；缺口补采路径见 §4 表；
5. 代理消融（15~20M × 0.15~0.2B，8~16 组配比 + 结构）与 60M × 0.3B 快速验证（§5.4）；
6. 主跑 1.0~1.2B token 三阶段预训练 + 评测（里程碑 0.5B/1.0B/1.2B；未饱和再上探 2B）；
7. 分支：Embedding 对比训练 / 决策模型分类头 SFT。

## 9. 参考来源
- MobileLLM: https://arxiv.org/abs/2402.14905 ; MobileLLM-R1: https://arxiv.org/abs/2509.24945
- SmolLM2: https://arxiv.org/abs/2502.02737 ; RegMix: https://arxiv.org/abs/2407.01492 ; DoReMi: https://arxiv.org/abs/2305.10429
- Qwen3: https://qwenlm.github.io/blog/qwen3/ ; Qwen3-Embedding: https://arxiv.org/abs/2506.05176 ; MRL: https://arxiv.org/abs/2205.13147
- Gemma 3 270M: https://developers.googleblog.com/en/introducing-gemma-3-270m/ ; 官方卡: https://gemma.ai/models/gemma-3/
- Small Language Models Survey: https://ar5iv.labs.arxiv.org/html/2409.15790 ; Scaling Laws with Vocabulary: https://arxiv.org/abs/2407.13623
- TokLens: https://aclanthology.org/2026.acl-srw.18/ ; MiniCPM: https://arxiv.org/abs/2404.06395 ; Muennighoff 2023: https://arxiv.org/abs/2305.16264
- FineWeb-Edu-Chinese V2.1: https://huggingface.co/datasets/opencsg/Fineweb-Edu-Chinese-V2.1 (讨论#5 去重问题) ; V2.3: https://huggingface.co/datasets/opencsg/Fineweb-Edu-Chinese-V2.3
- IndustryCorpus2: https://data.baai.ac.cn/datadetail/IndustryCorpus2_mining ; CCI3.0-HQ: https://arxiv.org/abs/2410.18505
- CPED: https://arxiv.org/abs/2205.14727 ; ESConv: https://aclanthology.org/2021.acl-long.269/ ; DialogRE: https://aclanthology.org/2020.acl-main.444/ ; EmoLLMs: https://arxiv.org/abs/2401.08508 ; SoulChat: https://aclanthology.org/2023.findings-emnlp.83/
- 预算修订依据：Beyond Chinchilla-Optimal: https://arxiv.org/abs/2401.00448 ; Chai & Xiong 2026 (重复 token 的多 epoch 几何): https://arxiv.org/abs/2610.05591 ; Sajith & Kathala 2024 (质量 vs 数量): https://arxiv.org/abs/2411.15821 ; Muennighoff 2023 (数据受限缩放): https://arxiv.org/abs/2305.16264
- 本机硬件实测与规格：`nvidia-smi` / Win32_VideoController（RTX 3050 Ti Laptop, 4096 MiB, sm_86, 驱动 621.14）；规格参考 https://www.fitmyllm.com/gpu/geforce-rtx-3050-ti-mobile
- RP-300M 工作区事实（AGENTS.md）与脚本（05_train_tokenizer.py、01_sample_tokenizer_corpus.py）
- 子代理详细报告：_audit_tmp/posttrain-assets/REPORT.md、_audit_tmp/web-recipe/lit_review.md

## 附录：调查产物路径
- `_audit_tmp/web-recipe/lit_review.md`（文献详细版）
- `_audit_tmp/posttrain-assets/REPORT.md`（分支资产实测）
- `_audit_tmp/audit-longdocs/`（longdocs/重复度各分项输出）
- `_audit_tmp/gap-inventory/nm_meta.json`、`asar_index.json`（node_modules/asar 指数）
- `_tok_bench.py`（20K/48K 压缩率实测脚本）、`_probe_chars.py`（字符统计）、`_arch_calc.py`（参数核算）