"""Build a fresh, allowlisted Studio folder; never copy user data."""
import argparse, hashlib, shutil
from pathlib import Path

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("output", type=Path)
parser.add_argument("--local-models", action="store_true", help="Include model weights and tokenizer for offline use")
args = parser.parse_args()
out = args.output.resolve()
out.mkdir(exist_ok=False)
files = {p:p for p in ("nik_engine.py", "nik_studio.py", "nik_studio.html",
                       "src/model.py", "Start-Nik.cmd", "STUDIO.md", "THIRD_PARTY.md", "LICENSE", "MODEL_LICENSE.md")}
if args.local_models:
    import torch
    files["tokenizer/nik24k.model"] = "tokenizer/nik24k.model"
    files.update({"nik60m-r2-long.pt":"branches/chat_r2_long/chat_model.pt",
                  "nik60m-embedding-v4.pt":"branches/embedding_v4.pt",
                  "nik60m-embedding-v5a.pt":"branches/embedding_v5a.pt"})
lines = []
for name, source in files.items():
    src = root / source
    if name.endswith(".pt"):
        ck = torch.load(src, map_location="cpu", weights_only=True)
        clean = {k:ck[k] for k in ("model","config")}
        if "seq" in ck: clean["seq"] = ck["seq"]
        if "rope_theta" in ck: clean["rope_theta"] = ck["rope_theta"]
    dest = out / name
    dest.parent.mkdir(exist_ok=True)
    if name.endswith(".pt"):
        with dest.open("xb") as f: torch.save(clean,f)
        del clean, ck
    else:
        shutil.copyfile(src, dest)
    with dest.open("rb") as f:
        lines.append(hashlib.file_digest(f,"sha256").hexdigest()+"  "+name)
(out / "STUDIO-SHA256SUMS.txt").write_text(chr(10).join(lines)+chr(10), encoding="ascii", newline=chr(10))
