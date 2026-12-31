"""Stap 4: meet hoeveel antwoorden letterlijk kloppen op vragen die niet in de training zaten."""
import importlib
from collections import defaultdict
import torch
from tokenizers import Tokenizer
from model import Config, MiniLLM
t = importlib.import_module("2_train")

ck = torch.load(t.UIT / "model.pt", map_location="cpu", weights_only=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
model = MiniLLM(Config(**ck["config"])).to(dev); model.load_state_dict(ck["model"])
tok = Tokenizer.from_file(str(t.UIT / "tokenizer.json"))
rijen = t.lees("test")
for soort in ("nieuwe vraagvorm", "nieuw feit"):
    s, fout = t.score(model, tok, [r for r in rijen if r["soort"] == soort])
    print(f"\n== {soort} ==")
    for c, (p, n) in sorted(s.items(), key=lambda z: -z[1][0]):
        print(f"{c:22s} {p:6.1%}  ({n} vragen)")
    print(f"{'totaal':22s} {sum(p * n for p, n in s.values()) / sum(n for _, n in s.values()):6.1%}")
    per = defaultdict(list)
    for f in fout: per[f[0][:12]].append(f)
    print("Voorbeelden van fouten:")
    for v in list(per.values())[:6]:
        print(f"  {v[0][0]}\n    model: {v[0][1]}\n    goed:  {v[0][2]}")
