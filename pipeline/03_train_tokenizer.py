# -*- coding: utf-8 -*-
"""03_train_tokenizer.py —— 训练 24K SentencePiece BPE 分词器并体检。"""
import json
import os
import sys
import time

WS = r"D:\DSH-Files-v2\15-模型训练\Nik-60M"
sys.path.insert(0, os.path.join(WS, "_pylibs", "sp"))
sys.path.insert(0, os.path.join(WS, "pipeline"))

VOCAB_SIZE = 24000
SPECIALS = [
    "<|endoftext|>", "<|pad|>", "<|unk|>",
    "<|system|>", "<|user|>", "<|assistant|>",
    "<|memory|>", "<|tool|>", "<|im_start|>", "<|im_end|>",
]
CLEAN_VAL = os.path.join(WS, "data", "val")


def main():
    import sentencepiece as spm
    os.chdir(WS)
    sample = "tokenizer/nik24k_sample.txt"
    prefix = "tokenizer/nik24k"
    t0 = time.time()
    print("[TRAIN] start sample=%s size=%.1fMB" % (sample, os.path.getsize(sample) / 1e6), flush=True)
    spm.SentencePieceTrainer.train(
        input=sample,
        model_prefix=prefix,
        vocab_size=VOCAB_SIZE,
        character_coverage=0.9995,
        model_type="bpe",
        byte_fallback=True,
        user_defined_symbols=SPECIALS,
        normalization_rule_name="identity",
        input_sentence_size=0,
        shuffle_input_sentence=True,
        num_threads=8,
        train_extremely_large_corpus=False,
        max_sentence_length=20000,
        pad_id=-1,
        unk_id=0,
        bos_id=-1,
        eos_id=-1,
    )
    print("[TRAIN] done in %.1fs" % (time.time() - t0), flush=True)

    sp = spm.SentencePieceProcessor(model_file="tokenizer/nik24k.model")
    specials = {s: sp.piece_to_id(s) for s in SPECIALS}
    # 词表构成
    cjk_single = 0
    latin_pieces = 0
    for i in range(sp.get_piece_size()):
        pc = sp.id_to_piece(i)
        if len(pc) == 1 and "\u4e00" <= pc <= "\u9fff":
            cjk_single += 1
        if pc and pc[0].isascii() and pc[0].isalpha():
            latin_pieces += 1
    # 体检：每类验证集 120K 字符
    cats = sorted(f[:-6] for f in os.listdir(CLEAN_VAL) if f.endswith(".jsonl"))
    report = {"vocab_size": sp.get_piece_size(), "specials": specials,
              "cjk_single_pieces": cjk_single, "latin_pieces": latin_pieces, "per_cat": {}}
    for cat in cats:
        p = os.path.join(CLEAN_VAL, cat + ".jsonl")
        txt = []
        got = 0
        with open(p, encoding="utf-8") as f:
            for ln in f:
                if got >= 120000:
                    break
                try:
                    t = json.loads(ln).get("text", "")
                except Exception:
                    continue
                if t:
                    txt.append(t)
                    got += len(t)
        s = "".join(txt)
        ids = sp.encode(s)
        unk = sum(1 for x in ids if x == sp.unk_id())
        back = sp.decode(ids)
        ok = back.replace(" ", "") == s.replace(" ", "")
        report["per_cat"][cat] = {"chars": len(s), "tokens": len(ids),
                                  "tok_per_char": round(len(ids) / max(1, len(s)), 4),
                                  "unk": unk, "roundtrip_ok": ok}
        print("[EVAL] %-14s tok/char=%.4f unk=%d roundtrip=%s" % (cat, len(ids) / max(1, len(s)), unk, ok), flush=True)
    json.dump(report, open("tokenizer/nik24k_meta.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("[DONE] vocab=%d cjk_single=%d" % (report["vocab_size"], cjk_single), flush=True)


if __name__ == "__main__":
    main()
