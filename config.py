# -*- coding: utf-8 -*-
"""Nik-60M 全局配置（模型 / 训练 / 数据配比）。"""
WS = r"D:\DSH-Files-v2\15-模型训练\Nik-60M"

# ---- 模型 ----
VOCAB = 24000
D_MODEL = 512
N_LAYERS = 15
N_HEADS = 8
N_KV_HEADS = 4
HEAD_DIM = 64
FFN = 1536
ROPE_THETA = 10000.0
TIE_EMBED = True

# ---- 训练 ----
SEQ = 1024
MB = 12
ACCUM = 4
BLOCKS_PER_STEP = MB * ACCUM          # 48 个 1024-token 块
TOKENS_PER_STEP = SEQ * MB * ACCUM    # 49,152
STAGE_STEPS = [18311, 3662, 2442]     # S1 900M / S2 180M / S3 120M  tokens（合计 1.200B）
TOTAL_STEPS = sum(STAGE_STEPS)        # 24,415
STAGE_START_STEPS = [0, 18311, 21973]
STAGE_FILES = ["data/mix/stage1.bin", "data/mix/stage2.bin", "data/mix/stage3.bin"]
VAL_FILE = "data/mix/val.bin"
VAL_BLOCKS = 512                      # 0.5M tokens

# ---- 训练超参 ----
LR = 6e-4
MIN_LR_RATIO = 0.1
WARMUP_STEPS = 200
WEIGHT_DECAY = 0.1
GRAD_CLIP = 1.0
BETAS = (0.9, 0.95)
SAVE_EVERY = 400
EVAL_EVERY = 250
LOG_EVERY = 10
MILESTONE_FRACS = [0.25, 0.4167, 0.5, 0.8333, 1.0]   # 0.3B, 0.5B, 0.6B, 1.0B, 1.2B

# ---- 类别（固定顺序）----
CATS = ["cn_web", "cn_industry", "wiki", "lit", "open_rp", "final_train", "webnovel",
        "cn_intimate", "logic_struct", "en_web", "en_fiction", "en_struct",
        "code_py", "js_ts", "config_shell"]

# ---- 三阶段数据配比（百分比，每阶段合计 100）----
STAGE_SHARES = [
    {  # S1 广谱（900M tokens）
        "cn_web": 15.0, "cn_industry": 7.0, "wiki": 8.0, "lit": 16.0,
        "open_rp": 7.0, "final_train": 21.0, "webnovel": 3.0, "cn_intimate": 4.0,
        "logic_struct": 3.0, "en_web": 7.0, "en_fiction": 1.0, "en_struct": 2.0,
        "code_py": 2.3, "js_ts": 1.7, "config_shell": 2.0,
    },
    {  # S2 高质量 + 逻辑/代码（180M tokens）
        "cn_web": 14.0, "cn_industry": 7.0, "wiki": 9.0, "lit": 20.0,
        "open_rp": 6.0, "final_train": 19.0, "webnovel": 3.0, "cn_intimate": 2.0,
        "logic_struct": 5.0, "en_web": 6.0, "en_fiction": 1.0, "en_struct": 1.0,
        "code_py": 3.0, "js_ts": 2.0, "config_shell": 2.0,
    },
    {  # S3 退火（120M tokens）
        "cn_web": 9.0, "cn_industry": 4.0, "wiki": 2.0, "lit": 20.0,
        "open_rp": 20.0, "final_train": 30.0, "webnovel": 4.0, "cn_intimate": 1.0,
        "logic_struct": 4.0, "en_web": 3.0, "en_fiction": 0.5, "en_struct": 0.5,
        "code_py": 1.0, "js_ts": 0.7, "config_shell": 0.3,
    },
]
EOS_PIECE = "<|endoftext|>"

# ---- 长上下文扩展（2026-12-15 加：后训练前 1024 -> 4096）----
LONGCTX_SEQ = 4096
LONGCTX_BLOCKS = 24414            # 24,414 × 4096 = 99,999,744 tokens
LONGCTX_THETA = 100000.0          # RoPE theta：10,000 -> 100,000（扩到 4K）
LONGCTX_SHARES = {                # 只用 "长文档内整块" 的类别；按可用块供给做配额
    "cn_intimate": 24.4, "wiki": 18.0, "en_fiction": 12.0, "cn_web": 12.0,
    "webnovel": 4.0, "js_ts": 7.0, "config_shell": 6.0, "logic_struct": 6.0,
    "code_py": 5.0, "cn_industry": 5.0, "en_web": 0.4, "lit": 0.2,
}
LONGCTX_FILE = "data/mix/longctx4096.bin"
LONGCTX_VAL_FILE = "data/mix/longval4096.bin"

