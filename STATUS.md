# Nik-60M 进度日志（自动执行）

> 最近更新：2026-12-24 19:55（Asia/Shanghai）

## 里程碑
- [x] 源盘点 / 设计提案（DESIGN_PROPOSAL v1.1）
- [x] 本机环境装到 `env/`（Python 3.12.14 + torch 2.11.0+cu130）；基准 12,337 tok/s @ 2.83 GB（seq1024/mb12/梯度检查点）
- [x] git 仓库初始化（`main`）；大文件 gitignore；代码/文档/小结果入库
- [x] 决策定稿：`pipeline/DECISIONS.md`；`DATA_PLAN.md` 附最终执行配比
- [x] 语料构建：15 类 + 验证集，**合计 2,141.5M 字符 / 1,067,218 文档**（`pipeline/build_stats.json`）
- [x] 分词器样本：150.3M 字符 / 192,595 行（`tokenizer/nik24k_sample.txt`）
- [x] 24K 分词器训练：vocab 24,000；4,866 单字 CJK；unk=0；roundtrip 全通过（`tokenizer/nik24k_meta.json`）
- [x] 分支数据派生：`branches/data/`（embed 120K 对 / val 4,892 条记忆、1,200 query；decision 120K/12K）
- [x] tokenize + 三阶段打包：1.200B token；`data/mix/stage{1,2,3}.bin` + `val.bin`；实际配比见 `data/mix/manifest.json`（TOTAL 1200.0 Mtok）
- [x] smoke test：40 步 3.2min，loss 10.16→8.75，val 9.26→8.61，tok/s 9.3~12.2k，峰值 2.83GB，存档正常
- [x] **主跑 1.2B 已启动**：以 harness 托管后台任务运行（`pwsh-cae29ebe823f4b09`，日志 `logs/train_main.out`）；实测 12.5k tok/s，GPU 100%/79W/76°C，显存 3.4GB，ETA ~27h；里程碑 0.3B/0.5B/0.6B/1.0B/1.2B（step 6104/10174/12208/20344/24415）
- **当前状态（2026-12-24 20:01，chat SFT v2.1 补丁训练中）**：用户反映 e2 在「你好！简单介绍一下你自己」上回答跑偏；诊断：该说法训练数据中只有 8 条，60M 泛化不足。已按用户要求调整数据集：删 2,312 条拒绝风格样本；新增 2,418 条多样化自我介绍/能力/身份问答（13 前缀 × 31 说法 ×6），并去掉「能力有限/答不好」的自我设限。**v2.1 训练中**：从 `branches/chat_v2_e2` 出发，19,214 行 → 35,720 样例 / 5.63M 监督 token / 2,405 步，lr 2e-5；job pwsh-52dc514908664d48，PID 24928，日志 `logs/train_chat_v2_1.out`，当前 step 60/2405，预计 ~20:25 完。之后重跑 probe 并更新 HF/GitHub。 e2（`nik60m-chat-sft-v2.pt`）仍是当前发布版。
- **夜间降噪（用户要求，2026-12-15 00:28）**：`nvidia-smi -lgc 900,900`（需 danger-full-access 提权）→ SM/Graphics 900 MHz、显存 6001 MHz；功耗 79W→27W、温度 82°C→62°C。锁频对驱动全局生效、重启前有效；**重启或 `nvidia-smi -rgc` 后需重新执行**（低完整性 shell 会报 permission denied）。恢复满速：提权跑 `nvidia-smi -rgc`。
- **自动巡检**：已创建定时任务 `schedule-647efe80-e504-44ee-885d-f03b5ea87126`（2026-12-15 13:15 起改为每小时整点触发，原为每 30 分钟；target=this_session）；巡检时按训练进度执行里程碑评测/分支/续训，完成后汇总并标记 goal。
- 注：Start-Process 脱离的进程会在工具调用结束时被回收（已实测），必须用 run_in_background 托管任务。
- [x] 推理脚本 `src/infer.py`（KV cache、top-p/top-k、温度、重复惩罚；CPU 45~57 tok/s；0.5B ckpt 已冒烟）
- [x] 对话 SFT 分支已就绪（2026-12-15 14:00）：`branches/00_prepare_chat_sft.py` → `chat_train.jsonl` 8,912 条记录 / `chat_val.jsonl` 1,000 条（tavern 按 assistant 轮展开后 25,402 / 2,873 条样本）；`branches/train_chat.py`、`branches/eval_chat.py`、`src/chat.py` 已写，CPU 7 步冒烟 + 评测/生成路径冒烟通过。待主训练结束后训练。
- [x] 长上下文扩展已准备（2026-12-15 17:15）：`pipeline/05_build_longctx.py` 产出 `data/mix/longctx4096.bin`（24,414 块×4096，100.0M token，全部为单文档内整块；val `longval4096.bin` 41 块×4096=168k token）；`src/extend_context.py`（θ=100000，seq 4096，mb2×accum4=32,768 tok/step，3,051 步，lr 6e-5→6e-6，warmup 100）；`src/eval_longctx.py`；theta 已改为从 ckpt 自动读取，已接入 eval_base/branches/chat/infer。待主训练 [DONE] 后先跑扩展，再基座评测与三分支。
- [x] 主跑完成（1.200B / step 24415）
- [x] **长上下文扩展 1024→4096**（2026-12-15 17:10 用户新增；后训练之前）：`pipeline/05_build_longctx.py` → `src/extend_context.py` → `src/eval_longctx.py`；数据 `data/mix/longctx4096.bin` 已建（24,414 块 × 4096 = 100.0M token，纯文档内整块），θ 10000→100000，LR 6e-5→6e-6，3,051 步；ckpt 在 `ckpt_ctx/`
- [x] 基座评测（`src/eval_base.py`，主跑 1.2B 与扩展后两个 ckpt）
- [x] Embedding / 决策分支训练与评测（从扩展后的 `ckpt_ctx/latest.pt` 出发）
- [x] 对话 SFT 训练与评测（`branches/train_chat.py` → `branches/eval_chat.py`，maxlen 4096 / token-budget batch）

## 语料构建实况（字符，M）
| 类别 | 目标 chars | 实际 chars | 说明 |
|---|---:|---:|---|
| cn_web | 273 | 272.1 | MinHash；dedup 410 |
| cn_industry | 128 | 126.8 | MinHash；dedup 1197 |
| wiki | 144 | 143.3 | MinHash；dedup 981 |
| lit | 325 | 320.6 | MinHash；NSFW 段落过滤；dedup 1628 |
| open_rp | 156 | 155.6 | 哈希去重；NSFW |
| final_train | 413 | 411.9 | 哈希去重；NSFW；补采后达标 |
| webnovel | 59 | 58.4 | MinHash；NSFW |
| cn_intimate | 65 | 64.9 | 整本长篇；NSFW 段落过滤 |
| logic_struct | 120 | **47.8** | 源不足（logic 1.1 + 去重后 md 46.7）；缺口由再分配吸收 |
| en_web | 284 | 283.3 | MinHash；dedup 72 |
| en_fiction | 42 | 42.2 | 放宽 max_len；含 Gutenberg 整书 |
| en_struct | 56 | **45.2** | Ling toolace/包/BFCL 全部用尽 |
| code_py | 88 | 85.5 | code_clean 61.3 + 本地 .py 24.2 |
| js_ts | 64 | **47.9** | HM/SNOW 30.3 + 本地宽扫 17.6 |
| config_shell | 69 | **36.0** | 本地 JSON/YAML/sh/ps1 去重后 36.0 |

缺口合计约 35M token（约 2.9%），`04_tokenize_pack` 的 `alloc_blocks` 会按富余类（cn_web/lit/final_train 等）自动再分配；实际配比写入 `data/mix/manifest.json` 并回填 DECISIONS。

## 关键事实（实测）
- 训练目标：24,415 步 × 49,152 token = 1.200B token；按 12.3k tok/s ≈ 27h；
- 环境/数据/ckpt 都在工作区内；git 只跟踪代码与文档/小结果。

## 发布（2026-12-24）

- GitHub 公开仓库：https://github.com/Nicholas023/Nik-60M （代码、文档、评测 JSON 已推送）
- **GitHub Release v1.0.0**（pre-release）：https://github.com/Nicholas023/Nik-60M/releases/tag/v1.0.0 —— 8 个资产：
nik60m-base-1.2b.pt（714MB）、
nik60m-ctx4k.pt（714MB）、
nik60m-chat-sft.pt、
nik60m-embedding.pt、
nik60m-decision.pt（各 238MB）、
nik24k.model/.vocab、SHA256SUMS.txt。
- 中间 checkpoint（ckpt/ 17 个 + ckpt_ctx/ 4 个）仍在本地，未上传。
- **Hugging Face**：https://huggingface.co/NicholasKin/Nik-60M （public，2026-12-24 17:23 发布；5 个权重 + tokenizer + config + src + README/REPORT + SHA256SUMS；LFS sha256 与本地 SHA256SUMS 一致）。
