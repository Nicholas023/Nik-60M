# Nik-60M

60M 级稠密中文聊天基座（**2026-12-24 全流程完成**）。d=512 / 15L / 8Q·4KV GQA / FFN1536 / SwiGLU / RMSNorm / RoPE / tied embedding / 24K BPE，参数量 59.49M。

- 进度与里程碑：[STATUS.md](STATUS.md)
- 设计与决策：[DESIGN_PROPOSAL.md](DESIGN_PROPOSAL.md)、[pipeline/DECISIONS.md](pipeline/DECISIONS.md)
- 工作区事实/环境：[AGENTS.md](AGENTS.md)

**最终成绩（2026-12-24）**：主预训练 1.2B → 1024→4096 长上下文扩展 → 基座评测 → Embedding / 决策 / 对话 SFT 三分支全部完成。基座（step 24415）1024 val_loss **3.48803 / ppl 32.721**；4096 扩展 val_loss **2.82422 / ppl 16.848**（扩展前同 val 5.02416）；对话 SFT v1 val_loss 2.96552 / ppl 19.405；**通用对话 v2（e2）general-only val 3.16780**（v1 4.02480 → 明显改善；「你好/你是谁/1+1」已正常）；**对话 v2.1（当前推荐）general-only val 3.24210**（修好「你好！简单介绍一下你自己」，RP val 3.12521）。详见 [REPORT.md](REPORT.md)。

## 权重下载（GitHub Release v1.0.0）

**Hugging Face**: <https://huggingface.co/NicholasKin/Nik-60M> （同一套权重 + tokenizer，2026-12-24 发布）

权重体积超过 GitHub 普通仓库单文件 100MB 限制，因此以 **GitHub Release 资产**发布：[v1.0.0](https://github.com/Nicholas023/Nik-60M/releases/tag/v1.0.0)（pre-release，研究预览）

| 资产 | 大小 | 说明 |
|---|---:|---|
| `nik60m-base-1.2b.pt` | 714 MB | 主预训练最终 ckpt（step 24415，1.2B token，1024 ctx） |
| `nik60m-ctx4k.pt` | 714 MB | 长上下文扩展 ckpt（step 3051，4096 ctx，θ=100000） |
| `nik60m-chat-sft.pt` | 238 MB | 对话 SFT v1（RP 数据；ChatML，用 `src/chat.py`） |
| `nik60m-chat-sft-v2.pt` | 238 MB | 通用对话 SFT v2（e2；前版） |
| `nik60m-chat-sft-v2.1.pt` | 238 MB | **通用对话 SFT v2.1（当前推荐）**：修复合自我介绍/能力问法 + 拒绝样本清理（ChatML，用 `src/chat.py`） |
| `nik60m-embedding.pt` | 238 MB | Embedding 记忆检索分支 |
| `nik60m-decision.pt` | 238 MB | 决策多任务分类分支 |
| `nik24k.model` / `nik24k.vocab` | 355 KB / 341 KB | 24K SentencePiece 分词器 |
| `SHA256SUMS.txt` | — | 各资产 SHA256 校验 |

下载后即可按下方「推理」一节使用。全部中间 checkpoint（`ckpt/` 17 个 step_*.pt、`ckpt_ctx/` 4 个）仍保存在本地，未上传。

## 推理（当前 checkpoint 即可试）

基座模型**只做续写**：没有指令微调，也没有聊天模板。prompt 尽量贴近预训练语料（如「用户：…\n助手：」）。
`src/infer.py` 实现了 KV cache 的逐 token 解码；默认 `--device auto`：显存空闲 >1.5GB 用 CUDA，否则用 CPU。

```powershell
$py = 'D:\DSH-Files-v2\15-模型训练\Nik-60M\env\python\python.exe'
$env:PYTHONIOENCODING = 'utf-8'

# 单次续写（基座；4096 扩展模型用 ckpt_ctx\latest.pt）
& $py 'src\infer.py' --ckpt 'ckpt\latest.pt' --device cpu --prompt "用户：今天好累。`n助手：" --max-new 100

# 交互式续写（每行独立一次生成；/q 退出）
& $py 'src\infer.py' --ckpt 'ckpt\latest.pt' --device cpu --interactive

# GPU 空闲时（auto 会自动选 cuda）
& $py 'src\infer.py' --ckpt 'ckpt\latest.pt' --prompt "人工智能技术的发展，正在深刻改变" --max-new 120
```

常用参数：`--max-new`（默认 120）、`--temperature`（0=greedy，默认 0.8）、`--top-p`（0.9）、`--top-k`（0=off）、
`--repetition-penalty`（1.0=off）、`--seed`（42）、`--max-context`（1024，与训练一致）、`--device`（auto/cpu/cuda）、
`--prompt-file`。空 prompt 会从 `<|endoftext|>` 开始生成。

注意：
- 词表 24K，使用 `tokenizer/nik24k.model`（SentencePiece）。`<|endoftext|>`=1；聊天类 special token 在预训练中基本没出现，不要指望 chat template 生效。
- 主训练上下文 1024 token；**已完成 1024→4096 长上下文扩展**（见下节），三分支均从扩展后的 `ckpt_ctx/latest.pt` 出发。生成达到 `max-context` 会截断，未做滑窗长上下文。
- 最终 1.2B 基座 val_loss 3.48803；仍是早期基座（没有 SFT）：续写仍可能重复/跑题，最终对话模型看 `branches/chat/chat_model.pt`。
- 实测（CPU，RTX 训练同时进行）：0.5B milestone ckpt 约 45~57 tok/s；KV cache 与全量前向 logits 最大差 7.6e-6。

## 训练

```powershell
# 续训（必须用 harness run_in_background 托管，不要 Start-Process）
& $py -u 'src\train.py' --resume
```

当前主跑日志：`logs/train_main.out`，指标 `logs/train_main.jsonl`，验证 `logs/eval_main.jsonl`，检查点 `ckpt/latest.pt`（每 400 步）。

## 长上下文扩展（2026-12-15 新增：主训练结束后、后训练之前）

主训练上下文 1024 token 对聊天太短。用户要求在后训练之前先把上下文扩到 **4096**：

- **数据**：`pipeline/05_build_longctx.py` → `data/mix/longctx4096.bin`（24,414 块 × 4096 = 99.99M token，只取**单篇长文档内部**的整块，文档须 ≥4096 token）+ `data/mix/longval4096.bin`（41 块 = 168k token）；统计见 `pipeline/longctx_stats.json`。
- **训练**：`src/extend_context.py`，从 `ckpt/step_24415.pt` 出发全参数继续预训练；RoPE θ 10,000→100,000，seq 4096，mb 2 × accum 4 = 32,768 token/步，3,051 步（约 100M token），lr 6e-5→6e-6（warmup 100，cosine），bf16 + 梯度检查点；产出 `ckpt_ctx/latest.pt` 与 25/50/75/100% 里程碑，日志 `logs/train_ctx.out`。
- **评测**：`src/eval_longctx.py --ckpt ckpt_ctx/latest.pt --tag ctx` → 4096 val loss/ppl、4 段位置分桶、尾部 1024 token 在「满 4096 上下文 vs 只给 1024」下的 loss 差（`context_benefit` 应 >0）。`eval/longctx_<tag>.json`。
- **theta 兼容**：扩展 ckpt 里带 `rope_theta`；`eval_base.py` / 三分支 / `infer.py` / `chat.py` / `eval_chat.py` 自动读取（旧 ckpt 缺省仍为 10,000）。`infer.py` / `chat.py` 的 `--max-context` 可设到 4096。
- **之后**：基座评测与三条分支都改用 `ckpt_ctx/latest.pt`；对话 SFT 用 `--maxlen 4096 --max-batch-tokens 16384`（token-budget 分批：最大 padded 16,384 ≈ 原 16×1024，批数 1,588→1,761）。

## 评测 / 分支（已完成）

```powershell
# 0) 主训练 [DONE] 后先做长上下文扩展，再做评测（GPU 串行）
& $py -u 'src\extend_context.py' --ckpt 'ckpt\step_24415.pt' --out ckpt_ctx --tag ctx
& $py 'src\eval_longctx.py' --ckpt 'ckpt\latest.pt' --tag main4096    # 扩展前对照（theta 自动取 ckpt，缺省 10000）
& $py 'src\eval_longctx.py' --ckpt 'ckpt_ctx\latest.pt' --tag ctx
# 1) 基座评测 + 三分支都用扩展后的 base
& $py 'src\eval_base.py' --ckpt 'ckpt_ctx\latest.pt' --tag ctx_main
& $py 'branches\train_embedding.py' --epochs 1 --batch 64 --lr 8e-5 --ckpt ckpt_ctx/latest.pt
& $py 'branches\train_decision.py' --epochs 1 --batch 64 --lr 6e-5 --maxlen 256 --ckpt ckpt_ctx/latest.pt
& $py 'branches\train_chat.py' --epochs 1 --batch 16 --lr 1e-4 --ckpt ckpt_ctx/latest.pt --maxlen 4096 --max-batch-tokens 16384
& $py 'branches\eval_chat.py' --tag chat
```

三个分支（主训练 `[DONE]` 后 GPU 串行，详见 [branches/README.md](branches/README.md)）：

- **Embedding 检索**：基座 mean-pooling + InfoNCE（120K 对，按世界留出 val）。
- **决策多任务分类**：9 个线性头（tone/hint/关系/冲突/题材/时代/开场/视角/调性）。
- **对话 SFT（ChatML，v1）**：tavern / sft_pilot / sft5k 三源，训练 25,402 条 / 验证 2,873 条；只对 assistant 回复计 loss；产出 `branches/chat/chat_model.pt`
- **对话 SFT v2（通用，2026-12-24）**：+ alpaca-zh 47,370 / COIG 6,183 / wiki_intro 1,455 / smalltalk 79；e2 再 smalltalk×16、算术 600、basic_qa 36，合计 80,450→82,271 条。general-only val 4.0248(v1) → 3.1496(e1) → 3.1678(e2)；「你好/你是谁/1+1」已正常，知识问答仍不可靠。
- **对话 SFT v2.1（2026-12-24 20:35，当前推荐）**：e2 上删 2,312 条拒绝风格样本 + 新增 2,418 条多样化自我介绍/能力/身份问法（35,720 样例 / 5.63M 监督 token，lr 2e-5，2,405 步）。general-only val 3.24210、RP 3.12521、混合 3.15750。**「你好！简单介绍一下你自己」等 3 seeds 稳定答对**；「生日祝福」仍有 2/3 seed 拒绝。推荐权重 `branches/chat_v2_1/chat_model.pt` → HF `nik60m-chat-sft-v2.1.pt`。

对话 SFT 模型的推理入口是 `src/chat.py`（`<|im_start|>role\n…<|im_end|>` 模板，生成在 `<|im_end|>` 停止）：

```powershell
& $py 'src\chat.py' --ckpt 'branches\chat_v2_1\chat_model.pt' --max-context 4096 --prompt "你好"     # 推荐：通用对话 v2
& $py 'src\chat.py' --ckpt 'branches\chat_v2_1\chat_model.pt' --max-context 4096 --interactive   # 多轮；/reset 清空，/q 退出
# v1（RP 风）: --ckpt branches\chat\chat_model.pt --max-context 4096
```

结果已写入 `eval/`、`branches/chat/eval_chat.json`，并汇总到 [REPORT.md](REPORT.md)。
