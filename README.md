# Nik-60M

60M 级稠密中文聊天基座（**训练进行中**）。d=512 / 15L / 8Q·4KV GQA / FFN1536 / SwiGLU / RMSNorm / RoPE / tied embedding / 24K BPE，参数量 59.49M。

- 进度与里程碑：[STATUS.md](STATUS.md)
- 设计与决策：[DESIGN_PROPOSAL.md](DESIGN_PROPOSAL.md)、[pipeline/DECISIONS.md](pipeline/DECISIONS.md)
- 工作区事实/环境：[AGENTS.md](AGENTS.md)

## 推理（当前 checkpoint 即可试）

基座模型**只做续写**：没有指令微调，也没有聊天模板。prompt 尽量贴近预训练语料（如「用户：…\n助手：」）。
`src/infer.py` 实现了 KV cache 的逐 token 解码；默认 `--device auto`：显存空闲 >1.5GB 用 CUDA，否则用 CPU。

```powershell
$py = 'D:\DSH-Files-v2\15-模型训练\Nik-60M\env\python\python.exe'
$env:PYTHONIOENCODING = 'utf-8'

# 单次续写（用最新 checkpoint；训练仍在跑时加 --device cpu）
& $py 'src\infer.py' --ckpt 'ckpt\latest.pt' --device cpu --prompt "用户：今天好累。`n助手：" --max-new 100

# 交互式续写（每行独立一次生成；/q 退出）
& $py 'src\infer.py' --ckpt 'ckpt\latest.pt' --device cpu --interactive

# 训练结束后 GPU 空闲时（auto 会自动选 cuda）
& $py 'src\infer.py' --ckpt 'ckpt\latest.pt' --prompt "人工智能技术的发展，正在深刻改变" --max-new 120
```

常用参数：`--max-new`（默认 120）、`--temperature`（0=greedy，默认 0.8）、`--top-p`（0.9）、`--top-k`（0=off）、
`--repetition-penalty`（1.0=off）、`--seed`（42）、`--max-context`（1024，与训练一致）、`--device`（auto/cpu/cuda）、
`--prompt-file`。空 prompt 会从 `<|endoftext|>` 开始生成。

注意：
- 词表 24K，使用 `tokenizer/nik24k.model`（SentencePiece）。`<|endoftext|>`=1；聊天类 special token 在预训练中基本没出现，不要指望 chat template 生效。
- 训练上下文 1024 token；生成达到 `max-context` 会截断，未做滑窗长上下文。
- 截至 0.5B token（step 10173，val_loss 3.76）仍是早期基座，续写会出现重复、逻辑不通，这是训练阶段的正常现象；最终效果以 1.2B 训练结束后的评测为准。
- 实测（CPU，RTX 训练同时进行）：0.5B milestone ckpt 约 45~57 tok/s；KV cache 与全量前向 logits 最大差 7.6e-6。

## 训练

```powershell
# 续训（必须用 harness run_in_background 托管，不要 Start-Process）
& $py -u 'src\train.py' --resume
```

当前主跑日志：`logs/train_main.out`，指标 `logs/train_main.jsonl`，验证 `logs/eval_main.jsonl`，检查点 `ckpt/latest.pt`（每 400 步）。

## 评测 / 分支（主训练结束后）

```powershell
& $py 'src\eval_base.py' --ckpt 'ckpt\latest.pt' --tag main
& $py 'branches\train_embedding.py' --epochs 1 --batch 64 --lr 8e-5
& $py 'branches\train_decision.py' --epochs 1 --batch 64 --lr 6e-5 --maxlen 256
& $py 'branches\train_chat.py' --epochs 1 --batch 16 --lr 1e-4
& $py 'branches\eval_chat.py' --tag chat
```

三个分支（主训练 `[DONE]` 后 GPU 串行，详见 [branches/README.md](branches/README.md)）：

- **Embedding 检索**：基座 mean-pooling + InfoNCE（120K 对，按世界留出 val）。
- **决策多任务分类**：9 个线性头（tone/hint/关系/冲突/题材/时代/开场/视角/调性）。
- **对话 SFT（ChatML）**：tavern / sft_pilot / sft5k 三源，训练 25,402 条 / 验证 2,873 条；只对 assistant 回复计 loss；产出 `branches/chat/chat_model.pt`。

对话 SFT 模型的推理入口是 `src/chat.py`（`<|im_start|>role\n…<|im_end|>` 模板，生成在 `<|im_end|>` 停止）：

```powershell
& $py 'src\chat.py' --ckpt 'branches\chat\chat_model.pt' --prompt "你好，今天过得怎么样？"
& $py 'src\chat.py' --ckpt 'branches\chat\chat_model.pt' --interactive   # 多轮；/reset 清空，/q 退出
```

结果待训练结束后写入 `eval/`、`branches/chat/eval_chat.json` 并汇总。
