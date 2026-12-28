"""Nik Studio offline inference. No training data or network required."""
from pathlib import Path
import sys, re
import torch
from src.model import build_model, rope_cache

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "_pylibs/sp"))
import sentencepiece as spm


class Nik:
    def __init__(self, root=ROOT, device="auto", context=False):
        self.root = Path(root)
        self.context = context
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self.sp = spm.SentencePieceProcessor(model_proto=(self.root / "tokenizer/nik24k.model").read_bytes())
        self.models = {}

    def model(self, key):
        if key not in self.models:
            name, local = {
                "chat": ("r2-long", "chat_r2_long/chat_model"),
                "4": ("embedding-v4", "embedding_v4"),
                "5a": ("embedding-v5a", "embedding_v5a"),
            }[key]
            if key == "chat" and self.context:
                name, local = "r21-context", "chat_r21_context/chat_model"
            path = self.root / f"nik60m-{name}.pt"
            if not path.exists():
                path = self.root / f"branches/{local}.pt"
            ck = torch.load(path, map_location="cpu", weights_only=True)
            m = build_model(**ck["config"])
            m.load_state_dict(ck["model"], strict=True)
            theta = ck["rope_theta"] if key == "chat" else 10000
            self.models[key] = m.eval().to(self.device), rope_cache(8192 if key == "chat" else 1024, 64, self.device, theta)
        return self.models[key]

    def tokens(self, text):
        ids = self.sp.encode(text)
        if not ids or 9 in ids or 10 in ids:
            raise ValueError("请输入非空文字，不要包含对话控制标记。")
        return ids

    @torch.inference_mode()
    def chat(self, question, history=(), limit=704, *, details=False):
        if not 1 <= limit <= 1024:
            raise ValueError("生成长度须在 1 至 1024 之间。")
        user, bot = ([9] + self.sp.encode(role + chr(10)) for role in ("user", "assistant"))
        prefix = [9] + self.sp.encode("system" + chr(10)) + self.sp.encode("你是Nik，一个中文助手。结合对话回答，遇到质疑先核实。") + [10] if self.context else []
        ids = user + self.tokens(question) + [10] + bot
        if len(prefix) + len(ids) + limit > 8192:
            raise ValueError("消息过长，请分段发送。")
        for q, a in reversed(history):
            turn = user + self.tokens(q) + [10] + bot + self.tokens(a) + [10]
            if len(turn) + len(prefix) + len(ids) + limit > 8192:
                break
            ids = turn + ids
        ids = prefix + ids
        m, rope = self.model("chat")
        answer = []
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device == "cuda" and torch.cuda.is_bf16_supported()):
            for _ in range(limit):
                h = m(torch.tensor([ids + answer], device=self.device), *rope, use_ckpt=False)
                token = m.head(h[:, -1]).argmax().item()
                if token in (9, 10, self.sp.eos_id()):
                    break
                answer.append(token)
        raw = self.sp.decode(answer).strip()
        parts = re.fullmatch(r"<think>(.+?)</think>(.+)", raw, re.S)
        if token != 10 or not parts or raw.count("<think>") != 1 or raw.count("</think>") != 1:
            raise ValueError("未生成完整思考和回答，请提高生成上限或换个说法。")
        trace, final = (s.strip() for s in parts.groups())
        if not trace or not final or trace in final:
            raise ValueError("回答为空或重复了思考，请换个说法。")
        return (final, trace) if details else final

    @torch.inference_mode()
    def embed(self, texts, version="4"):
        if version not in ("4", "5a") or not texts:
            raise ValueError("请选择 4 或 5a 并提供文本。")
        m, rope = self.model(version)
        vectors = []
        for i in range(0, len(texts), 16):
            seq = [torch.tensor(self.tokens(t)) for t in texts[i:i+16]]
            ids = torch.nn.utils.rnn.pad_sequence(seq, batch_first=True).to(self.device)
            if ids.size(1) > 256:
                raise ValueError("检索文本超过 256 Token，请分段。")
            mask = torch.arange(ids.size(1), device=self.device)[None, :] < torch.tensor(list(map(len, seq)), device=self.device)[:, None]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device == "cuda" and torch.cuda.is_bf16_supported()):
                h = m(ids, *rope, use_ckpt=False)
            vectors.append(torch.nn.functional.normalize((h.float() * mask.unsqueeze(-1)).sum(1) / mask.sum(1, True)))
        return torch.cat(vectors).cpu()

    def search(self, query, notes, version="4", k=3):
        if not notes or k <= 0:
            return []
        scores = self.embed(notes, version) @ self.embed([query], version)[0]
        return [(notes[i], scores[i].item()) for i in scores.argsort(descending=True, stable=True)[:k].tolist()]
