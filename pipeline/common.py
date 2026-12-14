# -*- coding: utf-8 -*-
"""Nik-60M 语料构建公共模块：清洗、过滤、去重。"""
import hashlib
import json
import os
import random
import re

WS = r"D:\DSH-Files-v2\15-模型训练\Nik-60M"
RP = r"D:\DSH-Files-v2\15-模型训练\RP-300M\rp_pretrain_pipeline"
RP_DATA = os.path.join(RP, "data")
LING = r"D:\DSH-Files-v2\15-模型训练\Ling\06-短思考蒸馏V4Pro\02-数据"
HM = r"D:\DSH-Files-v2\02-DSH开发\deepseek-harness-master"
SNOW = r"D:\DSH-Files-v2\14-养鱼\SnowLuma源码"
DSHNM = r"D:\DSH-Files-v2\03-应用项目\AI服务枢纽\05-源码\dsh\node_modules"

CJK_RE = re.compile(r'[\u3400-\u4dbf\u4e00-\u9fff]')
LATIN_RE = re.compile(r'[A-Za-z]')
URL_RE = re.compile(r'https?://\S+')
TAG_RE = re.compile(r'</?(?:div|span|p|a|br|script|style|table|img|tr|td|li|ul|ol|h[1-6]|iframe)\b', re.I)

# 来自 RP-300M scripts/02_score_intimacy.py 的 v2 无歧义词表
STRONG = [
    "做爱", "性交", "交合", "床戏", "性爱", "性事", "房事",
    "一丝不挂", "赤身裸体", "花穴", "蜜穴", "小穴", "媚肉", "肉棒",
    "抽送", "挺动", "淫荡", "淫水", "淫靡", "淫乱", "下体", "私处",
    "阴部", "阴唇", "爱液", "蜜液", "情液", "娇喘", "呻吟",
    "带入云端", "攀上高峰", "甬道", "紧致", "湿热", "酥麻",
]
STRONG_RE = re.compile("|".join(map(re.escape, sorted(STRONG, key=len, reverse=True))))

BOILER_RE = re.compile(
    r'点击查看|关注公众号|扫码|责任编辑|上一篇|下一篇|版权声明|免责声明|本文来源|原标题|'
    r'转载请注明|站长|网站优化|SEO|关键词|更多精彩|长按二维码|阅读原文|分享到'
)

EXCLUDE_DIRS = set(['.git', '__pycache__', '.venv', '.venv-train', 'node_modules', '.pnpm', '.dsh-ops', 'dist', 'build', '.next', 'site-packages', 'coverage', 'htmlcov', '.turbo', 'worktrees'])


def norm_text(t):
    t = t.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ").replace("\u3000", " ")
    t = re.sub(r'[ \t]+', ' ', t)
    t = re.sub(r'\n{3,}', '\n\n', t)
    return t.strip()


def drop_explicit_paras(t):
    """按段删除含强指涉词的段落；返回 (新文本, 删除段数, 原段数)。"""
    paras = t.split("\n")
    kept = []
    dropped = 0
    nonempty = 0
    for p in paras:
        if p.strip():
            nonempty += 1
            if STRONG_RE.search(p):
                dropped += 1
                continue
        kept.append(p)
    return "\n".join(kept), dropped, nonempty


def rep_ok(t):
    """重复过滤器：重复行过多或 10-gram 唯一率过低则丢弃。"""
    if len(t) >= 1200:
        lines = [x.strip() for x in t.split("\n") if x.strip()]
        if len(lines) >= 12:
            uniq = len(set(lines))
            if uniq < 0.55 * len(lines):
                return False
            # 保留首次出现的行
            seen = set()
            out = []
            for ln in t.split("\n"):
                k = ln.strip()
                if k and k in seen:
                    continue
                if k:
                    seen.add(k)
                out.append(ln)
            t2 = "\n".join(out)
            if len(t2) < 0.35 * len(t):
                return False
    if len(t) >= 800:
        step = max(7, (len(t) - 10) // 400)
        uniq = set()
        n = 0
        for i in range(0, len(t) - 10, step):
            uniq.add(t[i:i + 10])
            n += 1
        if n >= 60 and len(uniq) / n < 0.55:
            return False
    return True


def noise_ok(t, boiler=False, tags=True, max_urls=8):
    if tags and len(TAG_RE.findall(t)) > 15:
        return False
    if len(URL_RE.findall(t)) > max_urls:
        return False
    if boiler:
        lines = [x for x in t.split("\n") if x.strip()]
        bad = sum(1 for x in lines if BOILER_RE.search(x))
        if lines and bad > max(2, int(0.25 * len(lines))):
            return False
    return True


def strip_boiler(t):
    lines = t.split("\n")
    out = [x for x in lines if not BOILER_RE.search(x)]
    return "\n".join(out)


def lang_ok(t, lang):
    if lang == "any":
        return True
    chars = [c for c in t if not c.isspace()]
    if not chars:
        return False
    n = len(chars)
    cjk = len(CJK_RE.findall(t))
    lat = len(LATIN_RE.findall(t))
    if lang == "zh":
        return cjk / n >= 0.35
    if lang == "en":
        return lat / n >= 0.45
    return True


def process_doc(text, f):
    """按类别过滤器处理单条文档，返回清洗后的文本或 None。
    f: dict，键：min_len, max_len, lang, nsfw, repo, boiler, tags, max_urls
    """
    if not isinstance(text, str) or len(text) < f.get("min_len", 100):
        return None
    t = norm_text(text)
    if len(t) < f.get("min_len", 100) or len(t) > f.get("max_len", 100000):
        return None
    if f.get("nsfw", False):
        t2, dropped, nonempty = drop_explicit_paras(t)
        if nonempty and dropped / nonempty > 0.35:
            return None
        t = t2.strip()
        if len(t) < f.get("min_len", 100):
            return None
    if not lang_ok(t, f.get("lang", "any")):
        return None
    if not noise_ok(t, boiler=f.get("boiler", False), tags=f.get("tags", True), max_urls=f.get("max_urls", 8)):
        return None
    if f.get("boiler", False):
        t = strip_boiler(t).strip()
        if len(t) < f.get("min_len", 100):
            return None
    if f.get("repo", True):
        if not rep_ok(t):
            return None
    return t


def sha1_hex(t):
    return hashlib.sha1(t.encode("utf-8", "ignore")).hexdigest()


class Deduper:
    """精确哈希 + 首部指纹 +（可选）MinHash LSH 近似去重。"""

    def __init__(self, minhash=False, bands=4, hashes=16, verify=0.62):
        self.exact = set()
        self.headfp = set()
        self.minhash = minhash
        self.bands = bands
        self.hashes = hashes
        self.verify = verify
        self.sigs = []          # list of np arrays
        self.buckets = {}       # band_key -> doc index
        self._rng = None
        if minhash:
            import numpy as np
            self.np = np
            rng = np.random.RandomState(20261214)
            self.perm_a = (rng.randint(1, 2**31 - 1, size=hashes).astype("uint64") | np.uint64(1))
            self.perm_b = rng.randint(0, 2**31 - 1, size=hashes).astype("uint64")

    def _sig(self, t):
        np = self.np
        s = re.sub(r'\s+', '', t[:3000]).lower()
        b = s.encode("utf-8", "ignore")
        k = 5
        if len(b) < k + 1:
            return None
        arr = np.frombuffer(b, dtype=np.uint8).astype("uint64")
        L = len(arr) - k + 1
        if L > 1200:
            idx = np.linspace(0, L - 1, 1200).astype("int64")
        else:
            idx = np.arange(L)
        h = np.zeros(len(idx), dtype="uint64")
        for j in range(k):
            h = h * np.uint64(1315423911) + arr[idx + j]
        out = np.empty(self.hashes, dtype="uint64")
        for p in range(self.hashes):
            out[p] = (h * self.perm_a[p] + self.perm_b[p]).min()
        return out

    def is_dup(self, t):
        h = sha1_hex(t)
        if h in self.exact:
            return True
        hf = hashlib.sha1(re.sub(r'\s+', '', t[:120]).encode("utf-8", "ignore")).hexdigest()
        # 头部指纹只用于极短文本（120 字头即全文）；长文本仅靠精确哈希 + MinHash，避免同模板文件误杀
        if hf in self.headfp and len(t) <= 120:
            return True
        self.exact.add(h)
        self.headfp.add(hf)
        if not self.minhash:
            return False
        sig = self._sig(t)
        if sig is None:
            return False
        cur = len(self.sigs)
        bs = self.hashes // self.bands
        for bi in range(self.bands):
            key = sig[bi * bs:(bi + 1) * bs].tobytes()
            prev = self.buckets.get(key)
            if prev:
                for pi in prev:
                    if pi < cur and float((self.sigs[pi] == sig).mean()) >= self.verify:
                        return True
        self.sigs.append(sig)
        for bi in range(self.bands):
            key = sig[bi * bs:(bi + 1) * bs].tobytes()
            self.buckets.setdefault(key, []).append(cur)
        return False


def is_val(text, mod=400):
    """约 1/400 的文档进验证集。"""
    return int(hashlib.sha1(text[:200].encode("utf-8", "ignore")).hexdigest()[:8], 16) % mod == 0
