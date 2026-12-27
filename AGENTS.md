# Nik-60M 项目工作区事实

> 这份文件记录**环境事实**和**已定的决策**，避免每次重新摸索。
> 新增机器、目录、数据规模或推翻决策时请更新这里。
> 最近更新：2026-12-27（全流程完成后的定稿版；过程见 STATUS.md）。

## 一、项目定位

Nik-60M 是一个 **60M 级稠密中文聊天基座**，服务中文聊天机器人，后续从同一基座分支：

- **Embedding 模型**：聊天记忆的语义检索；
- **决策模型**：根据聊天上下文判断情绪、关系状态和聊天策略（分类式，非长篇生成）；
- **对话 SFT（2026-12-15 用户新增的第三条分支）**：ChatML 对话模型（`src/chat.py`）。

数据设计的原始约定见 `DATA_PLAN.md`（**未被修改**）；本次调研与优化设计见 `DESIGN_PROPOSAL.md`（v1.1，提案）；
源盘点见 `SOURCE_MAP.md`。

**当前状态（2026-12-27）**：全流程已于 2026-12-24 完成，权重已发 Hugging Face 与 GitHub Release；最终数字见 `REPORT.md`，详见 §八。

## 二、本机训练环境（2026-12-14 实测）

**训练就在本机进行（不是云上），硬件是硬约束。**

| 项 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 3050 Ti Laptop GPU，**4096 MiB 显存**（可用约 3.9 GB），compute capability 8.6 |
| GPU 规格 | 2560 CUDA 核心 / 80 Tensor Cores，192 GB/s，标称 FP16 约 5.3 TFLOPS，TDP 75 W |
| 驱动 / CUDA | 驱动 621.14；`nvcc` 13.0 在（训练用 wheel 自带运行时即可，不必依赖它） |
| CPU | i7-11800H（8 核 16 线程） |
| 内存 | 15.6 GB（当前可用约 5~6 GB） |
| 磁盘 | 2026-12-27 实测：D 盘约 207 GB 空闲（C 盘未复测） |
| 系统 | Windows（原生）；**WSL 被拒绝访问（E_ACCESSDENIED）** |
| Python / torch | **系统无 python**；工作区内 `env\python`（3.12.14，从 DSH 运行时复制）为训练用；**torch 2.11.0+cu130 已装**（在 `env\python\Lib\site-packages`） |

**结论：60M + 24K 词表在 4 GB 显存上放得下，且速度已实测。** 2026-12-14 工作区内实测（`env\bench_60m.py`，d=512/15L/FFN1536/24K，bf16，梯度检查点开）：

| 配置 | tokens/s | 峰值显存 |
|---|---:|---:|
| seq 1024, mb 8 | 11,558 | 2.35 GB |
| **seq 1024, mb 12（推荐）** | **12,337** | **2.83 GB** |
| seq 1024, mb 16 | 11,849 | 3.35 GB |
| seq 2048, mb 4 | 10,917 | 2.35 GB |
| seq 1024, mb 8，**关梯度检查点** | 920（分页） | 5.55 GB ❌ |

→ 主跑 1.0~1.2B token 约 **1.1~1.3 天**（按 11~12k tok/s）；**梯度检查点必须开**，否则超 4 GB 掉到 920 tok/s。bf16 matmul 裸算力 10.6 TFLOP/s，训练有效约 4.4 TFLOP/s。

## 三、工作区目录与文件

工作区：`D:\DSH-Files-v2\15-模型训练\Nik-60M`（路径含中文，部分 C++ 库对此敏感，见 §六）

| 文件/目录 | 用途 |
|---|---|
| `DATA_PLAN.md` | 原始数据设计约定（只读参考，不要静默改） |
| `DESIGN_PROPOSAL.md` | **当前设计基线 v1.1**：架构、分词器设计、数据配比、预算、分支方案、与 DATA_PLAN 的差异（§7）；含实测吞吐与显存 |
| `SOURCE_MAP.md` | RP-300M 源盘点与缺口对照（较早版本，部分数字以 DESIGN_PROPOSAL 为准） |
| `AGENTS.md` | 本文件 |
| `_probe_chars.py` | 字符频率/汉字覆盖统计（产出见 DESIGN_PROPOSAL §1.1） |
| `_tok_bench.py` | 用 `tok/` 下 20K/48K 分词器测 tokens/字（产出见 §1.2） |
| `_arch_calc.py` | 60M 架构参数核算 |
| `env/` | **训练环境（全部在工作区内，约 2.94 GB）**：`env\python`（Python 3.12.14 + torch 2.11.0+cu130 + 依赖）、`env\pip.ini`（阿里云 HTTP 源）、`env\check_torch.py`（CUDA 冒烟）、`env\bench_60m.py`（60M 吞吐/显存基准）、`env\pip-cache/` |
| `_pylibs/` | 从阿里云镜像直下的 sentencepiece 0.2.3 wheel 解压结果（6.7 MB；`sys.path` 挂载即可用） |
| `tok/` | 从 RP-300M 拷来的 `rp_20k.model` / `rp_48k.model` / `demo48k.model`（仅用于压缩率对照；**当前禁止训练分词器**） |
| `_audit_tmp/` | 子代理调查产物：`audit-longdocs/`、`gap-inventory/`、`posttrain-assets/REPORT.md`、`web-recipe/lit_review.md` |
| `_tmp/` | 工作区内临时目录（默认 `%TEMP%` 被沙箱拒写，pip 等需把 TMP/TEMP 指到这里） |
| `_probe_audit2.py` / `_probe_audit3.py` / `_lit_sources_fast.py` | 审计脚本（可弃） |
| `config.py` | 全局配置：模型架构、SEQ/MB/ACCUM、阶段步数、三阶段配比（**训练与打包共用**） |
| `src/` | `model.py`（GPT 定义）、`train.py`（训练/续训/评测）、`eval_base.py`、`extend_context.py`（1024→4096）、`eval_longctx.py`、`infer.py`（基座续写）、`chat.py`（ChatML 对话）、`snapshot_ckpt.py`（未用的快照脚本） |
| `pipeline/` | `common.py`、`01_build_corpus.py`、`02_build_tok_sample.py`、`03_train_tokenizer.py`、`04_tokenize_pack.py`、`05_build_longctx.py`、`DECISIONS.md`、`build_stats.json`、`token_stats.json`、`longctx_stats.json` |
| `STATUS.md` | 全流程进度日志（最终更新 2026-12-24；之后只在需要时追加） |
| `data/` | 大文件（gitignore）：`clean/`、`val/`、`tokens/`、`tokens_val/`、`mix/`；配比清单 `data/mix/manifest.json`；长上下文 `data/mix/longctx4096.bin`（99.98M token）与 `longval4096.bin`（41 块） |
| `tokenizer/` | `nik24k.model/.vocab`、`nik24k_meta.json`、`train_sample.txt`（大）、`parts/` |
| `ckpt/` | 主训练检查点 18 个 `.pt`（latest + 17 个 step_*，含里程碑 6104/10174/12208/20344/24415）；**全部保留不删** |
| `ckpt_ctx/` | 长上下文检查点 5 个 `.pt`（latest + step_00763/01526/02288/03051）；**全部保留不删** |
| `eval/` | 最终评测 JSON：`base_eval_main/ctx_main`、`longctx_ctx/main4096`、samples、chat prompts probes 等 |
| `branches/` | 数据构造 + 三分支：`embedding/`、`decision/`、`chat/`（v1）、`chat_v2/`（e1）、`chat_v2_e2/`（e2）、`chat_v2_1/`（v2.1 推荐）；`branches/data/` 含 `meta.json` 标签表 |
| `logs/` | 训练/评测日志（gitignore） |
| `_release/`、`_hf_upload/` | GitHub Release / Hugging Face 上传 staging（gitignore） |
| 已删除的 `STATUS:` | 原为 0 字节、文件名含 PUA 不可见字符的失败写入遗留，已删除。 |

**发布（2026-12-24）**：Hugging Face https://huggingface.co/NicholasKin/Nik-60M （18 个文件：7 个 `.pt` 权重 + tokenizer/config/README/REPORT/源码）；GitHub 仓库 https://github.com/Nicholas023/Nik-60M ，Release v1.0.0（pre-release）10 个资产。HF 用 `huggingface_hub 2.8.0` 上传（token 从本地文件读取，不入库）。

**git 工作流（2026-12-14 起）**：
- 仓库已在工作区根初始化（`git -C .`，分支 `main`）。`.gitignore` 排除 `env/`、`data/`、`ckpt/`、`logs/`、`_audit_tmp/`、`tok/`、`_*` 草稿、`*.bin`、`*.pt` 等大文件；**入库的只有代码、文档、小结果 JSON**（`pipeline/*.json`、`tokenizer/*.meta.json`、`eval/*.json`）。
- 提交规范：`type: 摘要`（feat/fix/data/train/eval/docs/chore）；每个阶段结束/里程碑后提交一次。
- 文档：`STATUS.md`（进度日志）、`pipeline/DECISIONS.md`（执行决策）、`pipeline/build_stats.json`（语料构建统计）。
- 不要对 `data/`、`env/`、`ckpt/` 执行 `git add -f`。

## 四、上游数据源：RP-300M（只读）

根目录：`D:\DSH-Files-v2\15-模型训练\RP-300M\rp_pretrain_pipeline`

**规则**：只读引用清洗后文本；**不直接复制原始数据，不复用 48K tokenizer 的 token 分片**；最终 24K 词表确定后用新分词器重新编码。

### 4.1 关键文件（均已实测）

| 用途 | 路径（相对 `rp_pretrain_pipeline`） | 规模 | 备注 |
|---|---|---|---|
| 中文百科 | `data/cleaned/wiki_clean.jsonl` | 1.88 GB | |
| 中文通用/科普 | `data/normalized/cn_web.jsonl` | 11.44 GB | FineWeb-Edu-Chinese **V2.1**；V2.2/V2.3 是 SFT 合成 QA，**不能当预训练语料** |
| 中文行业/技术 | `data/normalized/cn_industry.jsonl` | 4.41 GB | 含 SEO/公告噪声，需过滤 |
| 文学/叙事 | `data/cleaned/lit_clean.jsonl` | 3.81 GB | 实为翻译轻小说/网文；`pretrain_zh` 96.22% / `novel_text` 3.78% |
| 开源 RP | `data/cleaned/open_rp_clean.jsonl` | 741 MB | 中位 87 字，偏短 |
| 合成对话 | `data/dialogues/final_train.jsonl` | 3.38 GB / 608,619 条 | 11 字段；小说散文体，非聊天记录；`merged_train` 610,000 条为完整版 |
| 网文 | `data/longdocs/webnovel_0.jsonl` | 1.13 GB / 123,516 章 / 585 书名 | 含译文电子书 |
| 超长小说 | `data/normalized/cn_intimate.jsonl` | 6.70 GB | 中位 **30.5 万字/本**，成人/言情向长篇，归网文；NSFW 策略待定 |
| 逻辑 | `data/cleaned/logic_clean.jsonl` | 7.3 MB | 几乎只有行测题库 |
| 英文网页 | `data/normalized/en_web.jsonl` | 7.35 GB | FineWeb-Edu 英文子集 |
| 英文小说 | `data/normalized/en_fiction.jsonl` | 346 MB | Project Gutenberg 古典公版 |
| Python | `data/cleaned/code_clean.jsonl` | 74 MB | 100% Python（codeparrot / starcoder-python-edu） |
| 世界书 | `data/worldbooks/` | 15.7 MB | 5,105 世界 / 41,513 设定 + 10,226 人物 + 5,105 场景 |
| 对话元数据 | `data/dialogues/final_train.jsonl` 字段含 tone(10 类)/hint(15 类)/worldbook/characters | | 后续决策分支的弱标签来源 |
| 分词器（对照用） | `tokenizer/rp_20k.model`、`data/tokenizer_corpus/rp_48k.model` | | 已拷到工作区 `tok/` |
| 训练脚本参考 | `scripts/20_pack.py`、`05_train_tokenizer.py`、`01_sample_tokenizer_corpus.py` | | 类别映射/采样/SentencePiece 参数 |

### 4.2 必须排除（否则重复计权）

- `data/longdocs/s2_stitched_32k.jsonl`（2.86 GB）：**是 RP 对话拼接稿**（`final_train` 3000 字截断版按 48,000 字滑窗拼成），非长文档；
- `data/longdocs/stitched_books.jsonl`（1.09 GB）：**是 `webnovel_0` 的同源重切**（7,659 窗 / 501 书名）；与 webnovel_0 二选一，不可并用；
- `data/cleaned/*.jsonl.bak`：旧版备份，不得当第二份数据。

### 4.3 其他数据位置（补缺口用，本机只读项目）

- **英文结构化/提示**（en_struct）：`D:\DSH-Files-v2\15-模型训练\Ling\06-短思考蒸馏V4Pro\02-数据\题库\_raw\toolace.json`（37.15 MB / 11,300 条）、`...\02-数据\包\*.json`（500 个 / 18.4 MB）、`题库\_raw\BFCL_v3_*.json`、`题库\_raw\bfcl_stage.jsonl`。RP-300M 的 `prompts/` 96% 是中文，不可用。
- **JS/TS、Markdown、JSON/YAML/配置、Python 补充**：扫描本机 `D:\DSH-Files-v2` 下项目（`02-DSH开发`、`03-应用项目`、`11-系统`、`14-养鱼`、`15-模型训练\Ling`、`15-模型训练\RP-300M`）的 `.ts/.tsx/.js/.mjs/.cjs/.md/.json/.yaml/.yml/.toml/.ini/.sh/.ps1/.py`；**排除** `node_modules`（pnpm 嵌套导致 430 万文件，`os.walk` 会卡死）、`.venv`、`.dsh-ops`、`dist`、`build` 等，并跳过 junction/symlink；单个文件 ≤ 300~350 KB。
- 可用量实测（排除 node_modules/venv）：code 724 MB、config 200 MB、md 521 MB、html/sql 218 MB → 缺口类别供给充足。
- 离线说明：2026-12-14 当时本机 HTTPS 被拦，不能直接下载 HF 数据；只用本机已有素材。

## 五、已定决策（不要推翻）

1. **目标不变**：60M 中文聊天基座 + Embedding（记忆检索）+ 决策（情绪/关系/策略）两条分支（`DATA_PLAN.md`）；2026-12-15 用户新增第三条对话 SFT 分支。
2. **词表 24K**（`DATA_PLAN.md`）。实测支持：20K/48K 分词器中文压缩率 0.72/0.60 token/字，插值 24K 约 0.69~0.70；d=512 下 24K embedding 占 20.7%（48K 会到 34.2%）。**24K 保留，32K 为上限，48K 不建议**。
3. **训练在本机**（RTX 3050 Ti 4 GB），不是云上 3080 Ti；方案与预算按 4 GB 显存与实测 12.3k token/s 约束。
4. **只训练 24K 一个分词器**：用户先要求「不要直接训练分词器」，后在 2026-12-14 授权「剩下的你全自动执行」，故按设计训练 `tokenizer/nik24k`；不再训练旧版/对照词表（20K/48K 仅作压缩率对照）。
5. **数据只读引用 RP-300M**：不复制原始数据，不复用 48K token 分片；最终词表确定后重新编码。
6. **配比已定稿**：`DATA_PLAN.md` 末尾附「最终执行配比」，与初稿的差异与理由见 `pipeline/DECISIONS.md`；后续如再调整，必须同步更新 DECISIONS 并提交 git（不静默改）。
7. **两分支无现成标注**：全库无 embedding 正负对/检索评测集，无轮级情绪/关系/策略标签；`intimacy_*` 是情色/亲密描写强度打分，**不是关系状态标签**。后续需按 `_audit_tmp/posttrain-assets/REPORT.md` 的建议构造。

## 六、踩过的坑（重要）

- **Python / torch**：系统无 python；**训练统一用工作区内 `env\python\python.exe`**（3.12.14 + numpy 2.3.5 + pandas 3.0.1 + torch 2.11.0+cu130 + 依赖，全部在工作区内）。DSH 自带运行时仍在原位，只作来源/兜底。
- **torch 来源**：`torch 2.11.0+cu130` 自包含（CUDA 13 DLL 在 `torch/lib`，2.71 GB，无 nvidia-* 外部依赖），从 `Ling\03-推理引擎\FreeToken-main\.venv-ft` 复制；依赖 sympy/networkx/jinja2/fsspec/filelock/setuptools/pyyaml/tqdm/tokenizers/safetensors 亦从该 venv 复制。D 盘另有 `03-应用项目\审美黑箱\.venv`（2.6.0+cu124）、`04-数据库检索\.venv-gpu`（2.14.1+cu130）可作备选；**直接复制比下载快得多**（阿里云 pytorch-wheels ~220 KB/s，2.5 GB 要 3 h）。
- **RP-300M 的 `.venv` / `.venv-train` 已失效**（指向不存在的 Python312），不要用。
- **WSL 不可用**（E_ACCESSDENIED）；训练只能 Windows 原生。
- **网络时通时断**：早期 HTTPS 被拦、HTTP 通；pip 用 `--index-url http://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com`。后期 `huggingface.co`/`github.com` 可以间歇连上（多试几次），详见下方 HF 发布条目。
- **pip 临时目录 ACL 报错**（Permission denied）：`_tmp` 上有 `Everyone:(I)(CI)(DENY)(S,DC)`，pip 清理/重命名临时包会失败（偶发能装成功，如 six；装 torch 依赖时失败）。稳妥做法：**从本机已有 venv 复制**（本次做法）或 HTTP 下 wheel 解压（`_pylibs` 即此法）；`_tmp` 里会残留删不掉的 `pip-*` 目录，可忽略。
- **梯度检查点必须开**：关闭后 60M 峰值 5.55 GB 超出 4 GB，落到 Windows 共享内存分页，吞吐从 12.3k 掉到 920 tok/s（实测）。
- **沙箱只在工作区可写**：`D:\` 根目录建目录被拒；默认 Temp 被拒写；临时文件放工作区 `_tmp/`。
- **工作区路径含中文**：sentencepiece 的 C++ 层不认非 ASCII 绝对路径（曾报 NOT_FOUND）。规避：把 cwd 设为工作区并用**相对路径**加载（已验证可用），或复制到 ASCII 临时路径（如 RP-300M 曾用 `D:/rp_pretrain_tmp`；本工作区沙箱下建不了）。
- **PowerShell 读文件必须 `-Encoding UTF8`**（默认编码会把中文读成乱码）；推荐直接用 read 工具或 Python 读。
- **大文件（3~12 GB）禁止整读/全量 `json.loads`**：顺序分块读 30~200 MB 抽样；按每条记录随机 seek 极慢；对 3.8 GB `lit_clean` 全量 json 解析要几分钟，用字节正则只扫 `"source"` 仅 4 秒。
- **PowerShell 的 `python -c @"..."@` 会吃掉引号**：把脚本写成 `.py` 文件再运行。
- **子代理调查要限定采样规模与时限**：给全量扫描/无约束任务容易超时中断（本次 2 个早期子代理失败）；限定「连续分块、只取 N 条、只看前 2 条头」后成功。
- **数据坑**：`lit_clean` 不是文学、`longdocs` 混着 RP 拼接与网文重切、`cn_web` V2.1 去重不足、`logic_clean` 过小、`en_fiction` 为古典公版、`code` 纯 Python、`cn_intimate` 是整本成人/言情长篇、RP-300M `prompts/` 96% 中文。
- **`sft5k` 现成 heldout 有泄漏**（与 train 有 1 条 prompt 重复，两份 heldout 20 条完全相同）：切分必须按世界重做。
- **笔记本 75 W 降频**：长时间满载实际吞吐可能低于基准；先 `nvidia-smi dmon` 观察稳定态再报工期。
- **GPU 锁频（夜间降噪）**：低完整性 sandbox shell 执行 `nvidia-smi -lgc 900,900` 会报 `current user does not have permission`；需用 `pwsh` 的 `sandbox_permissions: "danger-full-access"` 提权执行一次。实测 900 MHz 后功耗 79→27W、温度 82→62°C、吞吐 12.4k→8.5k tok/s（0.69×）。`-lgc` 为驱动全局设置，**重启后失效**；恢复满速用提权 `nvidia-smi -rgc`（2026-12-15 10:05 用户要求解除锁频，已执行，SM 回到 ~1710-1860 MHz / ~60W / ~12.4k tok/s；**之后巡检不要自动重锁**）。`-pl` 功耗墙在本机不可用；`-ac` 已废弃为 no-op。

- **HF 发布 / 网络**：`huggingface_hub 2.8.0` 已装在 `env\python`。`huggingface.co` 与 `github.com` 的 443 时通时断（重试可成功）；`hf-mirror.com` 对 HF token 返回 Invalid user token。上传用 `HfApi(token=...)`（token 在 `C:\Users\Nicholas023\Desktop\HF-token.txt`，**不要打印/入库**）。
- **`extend_context.py` 的 Py3.12 坑**：`json.dump(..., encoding=...)` 会 TypeError；必须用 `open(..., encoding='utf-8')` 再 `json.dump`（已修）。
- **外部工作台 zip（2026-12-26）**：`C:\Users\Nicholas023\Documents\Downloads\Nik60M-Windows-x64.zip`（630 MB，解压 0.87 GB，3001 文件）自带 CPU 运行时、embedding/decision 权重和 `meta.json` 标签表；`可选-GPU启动.cmd` 的 CUDA Python 路径硬编码了别人的机器（本机不存在），默认 `启动工作台.cmd` 的 CPU 入口能跑（实测 `/api/status` ready、`has_labels=true`，`/api/decision` 返回中文标签）。它不是聊天 UI。
- **60M 对话的脆弱性**：换个说法（如把「请介绍一下你自己」说成「你好！简单介绍一下你自己」）就可能从正常变拒绝/跑题；v2.1 只修了常见说法，不能保证泛化。

## 七、已定稿的执行基线（DESIGN_PROPOSAL v1.1 + DECISIONS，2026-12-14 定稿）

> 以下已按用户授权定稿并执行；与 `DATA_PLAN.md` 初稿的差异见 `DESIGN_PROPOSAL.md` §7 与 `pipeline/DECISIONS.md`。

- **架构**：d=512 / 15 层 / 8Q·4KV GQA / FFN 1536 / SwiGLU / RMSNorm / RoPE / 权重绑定 / 24K → 约 **59.5M**（embedding 12.29M，20.7%）。消融：384d·32L、512d·12L、576d·13L。上下文主训练 1024；**长上下文阶段实际只跑 1024→4096**（100M token，θ 10000→100000），未跑 2048 中间段；384d·32L / 512d·12L / 576d·13L 消融未跑。
- **预训练配比（最终，三阶段见 `config.py`）**：S1 — 中文通用/科普/行业 30%（cn_web 15 + cn_industry 7 + wiki 8）、文学/叙事 16%、对话与 RP 28%（open_rp 7 + final_train 21）、网文 7%、逻辑/结构化 3%、英文 10%、代码与配置 6%；S2 高质量+逻辑/代码；S3 退火偏对话/RP。总体落实约 中文 85% / 英文 9.3% / 代码配置 5.8%。
- **三阶段**：S1 广谱 75% → S2 高质量+逻辑/代码 15% → S3 退火/对话 10%。
- **预算**：主跑 **1.0~1.2B token**（Chinchilla 20× = 1.2B；实测约 1.1~1.3 天），0.3B 快速验证（约 7~8 h），15~20M 代理消融；上探上限 2B（约 2 天）；**10B 已排除**（约 9~10 天连续满载）。
- **显存/训练配置**：bf16 autocast、梯度检查点、SDPA、AdamW、LR 峰值 5e-4~8e-4、micro-batch 8~16 + grad accum、预 tokenize 成 uint16 memmap。
- **分词器样本配比**：中文 80%（通用/科普/行业 28%、百科 12%、文学 14%、对话/RP 18%、网文 5%、逻辑/结构化 3%）、英文 12%（6/3/3）、代码 8%（Python 3、JS/TS 2、配置 3）。
- **NSFW 策略**：强指涉词段落级删除（>35% 段落被删则弃文）；保留亲密/关系描写。
- **已省略**：15~20M 代理消融、单独 0.3B pilot（并入主跑里程碑）；原因与补偿见 DECISIONS。

## 八、最终状态与交付（2026-12-24 完成；2026-12-27 更新）

> 完整数字/样例/局限见 `REPORT.md`；完整过程见 `STATUS.md`。2026-12-24 21:00 后 goal 已 complete、每小时巡检 schedule 已暂停、无 GPU 任务。

- **主训练 1.2B**：`ckpt/step_24415.pt`（step=24414，tokens=1,200,046,080），24,415 步；`eval_base main` **val_loss 3.48803 / ppl 32.721**；里程碑 0.3B/0.5B/0.6B/1.0B 均在（step 6104/10174/12208/20344，`step_06104.pt` … `step_20345.pt`）。1.0B 另有 CPU 评测 val 3.51862。
- **长上下文扩展**：`ckpt_ctx/latest.pt`（step=3050）+ `step_00763/01526/02288/03051.pt`；3,051 步、99,975,168 token、θ=100000、seq 4096。`eval_longctx ctx` **2.82422 / ppl 16.848**；`eval_longctx main4096`（扩展前同权重）5.02416 / 152.04；尾部 1024 token 上下文收益 +0.2723；`eval_base ctx_main` 的 1024 val 3.59029（较 main 回退 +0.102，属于 trade-off）。
- **Embedding**：`branches/embedding/emb_model.pt`；同源 val R@1 .9875 / R@5 .9992 / R@10 .9992 / MRR .9928（base zero-shot .09/.1967/.2708/.1548）。**同源构造、词面重叠，指标虚高**，不能当真实检索指标（外部测评见下）。
- **Decision**：`branches/decision/decision_model.pt`；同源 val：tone acc .3887/f1 .4012、hint .4505/.4420、视角 .7344/.4907、时代 .4481/.0572，其余世界级标签近随机。标签是弱标签/生成前条件；**仅管线验证，不是可用决策模型**。
- **Chat SFT**：v1 `branches/chat/chat_model.pt`（纯 RP；general-only val 4.0248）→ v2 e1 `branches/chat_v2/`（3.14963）→ e2 `branches/chat_v2_e2/`（3.16780，RP 3.15151）→ **v2.1（当前推荐，HF `nik60m-chat-sft-v2.1.pt`，sha256 dd633e7a…）** `branches/chat_v2_1/`：general 3.24210、RP 3.12521、mixed 3.15750。v2.1 数据集删了 2,312 条拒绝风格样本，加了 2,418 条自我介绍/能力/身份问法增强；常见问法已修，但知识问答/指令跟随/换说法泛化仍差。
- **外部工作台测评（2026-12-26，`Nik60M-Windows-x64.zip`；只测 embedding/decision，不测 chat）**：
  - 课本检索 Top1 17.5% vs BM25 70%；AFQMC AUROC 0.5525 vs 字面 Jaccard 0.5958（≈随机，低于字面基线）；四大名著对白找上文 Top1 16.69% vs BM25 36.81%；RP 记忆卡 45/80 vs BM25 72.5%，隐去专名仅 6/40 → **embedding 外域泛化差**，自评 0.9875 是虚高。
  - 60 条新场景决策：tone Top1 33.3%（多数类 10%）、hint 48.3%（6.7%），其余≈多数类基线 → 只有 tone/hint 有信号；softmax 分数不是置信度。
  - 速度（测评机是 Ryzen 9950X / RTX 5080，不是训练本机）：CPU 缓存检索 P50 20 ms；决策 64 token 33.6 ms；GPU ~9 ms。
- **发布**：Hugging Face https://huggingface.co/NicholasKin/Nik-60M （18 个文件，7 个 `.pt` 权重：base、ctx4k、chat v1、chat v2、chat v2.1、embedding、decision）；GitHub https://github.com/Nicholas023/Nik-60M ，Release v1.0.0（pre-release）10 个资产。`ckpt/` 18 个 `.pt`、`ckpt_ctx/` 5 个 `.pt`，**全部保留未删**。
- **使用**：`src/infer.py` 基座续写；`src/chat.py --ckpt branches/chat_v2_1/chat_model.pt --max-context 4096 --interactive` 对话（或 `--prompt`）。完整命令见 `README.md`。

## 九、常用路径速查

```
工作区            D:\DSH-Files-v2\15-模型训练\Nik-60M
上游只读          D:\DSH-Files-v2\15-模型训练\RP-300M\rp_pretrain_pipeline
训练 Python       D:\DSH-Files-v2\15-模型训练\Nik-60M\env\python\python.exe  （含 torch 2.11.0+cu130）
备用 Python       C:\Users\Nicholas023\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe
训练基准脚本      D:\DSH-Files-v2\15-模型训练\Nik-60M\env\bench_60m.py ; env\check_torch.py
sentencepiece     D:\DSH-Files-v2\15-模型训练\Nik-60M\_pylibs\sp  （sys.path.insert 后 import sentencepiece）
对照分词器        D:\DSH-Files-v2\15-模型训练\Nik-60M\tok\{rp_20k,rp_48k,demo48k}.model
调查产物          _audit_tmp\{audit-longdocs,gap-inventory,posttrain-assets,web-recipe}
英文工具调用       D:\DSH-Files-v2\15-模型训练\Ling\06-短思考蒸馏V4Pro\02-数据\{题库,_raw,包}
真实 TS 源        D:\DSH-Files-v2\02-DSH开发\deepseek-harness-master ; D:\DSH-Files-v2\14-养鱼\SnowLuma源码
GitHub 仓库       https://github.com/Nicholas023/Nik-60M
Hugging Face      https://huggingface.co/NicholasKin/Nik-60M
外部测评 zip      C:\Users\Nicholas023\Documents\Downloads\Nik60M-Windows-x64.zip
```

运行工作区脚本示例（cwd 设为工作区，便于相对路径加载模型）：

```powershell
$py = 'D:\DSH-Files-v2\15-模型训练\Nik-60M\env\python\python.exe'
$env:PYTHONIOENCODING = 'utf-8'
& $py '_tok_bench.py'
& $py 'env\bench_60m.py' --seq 1024 --mb 12
```