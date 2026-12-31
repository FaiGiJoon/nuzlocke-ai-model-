"""Stap 2: maak een eigen tokenizer en train het model vanaf nul.

    python 2_train.py                  # normaal, gebruikt vanzelf je GPU
    python 2_train.py --minuten 10     # stop na 10 minuten
    python 2_train.py --verder         # ga verder waar je was gebleven
"""
import argparse, json, math, random, time
from collections import defaultdict
from pathlib import Path
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from model import Config, MiniLLM

HIER = Path(__file__).parent
UIT = HIER / "uit"
SPECIAAL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
# hoeveel aandacht elke soort vraag krijgt tijdens het trainen
GEWICHT = {"type": 5, "zwaktes": 10, "resistenties": 10, "stats": 18, "speed": 4, "ability": 13, "evolutie": 12, "move": 11,
           "type tegen pokemon": 6, "type chart": 2, "dubbel type": 3, "wie is sneller": 4, "buiten bereik": 3,
           "nature": 0.7, "gym": 1.2, "uitleg": 1}


def lees(naam):
    return [json.loads(l) for l in open(HIER / "data" / f"{naam}.jsonl", encoding="utf-8")]


def maak_tokenizer(rijen, vocab):
    t = Tokenizer(models.BPE())
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    tekst = [x for r in rijen for x in r["v"] + [r["a"]]]
    t.train_from_iterator(tekst + [x.lower() for x in tekst], trainers.BpeTrainer(
        vocab_size=vocab, special_tokens=SPECIAAL, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    return t


def prompt(vraag):
    return f"<|im_start|>user\n{vraag}<|im_end|>\n<|im_start|>assistant\n"


def rommelig(v):
    """Mensen typen niet netjes: soms kleine letters, soms geen vraagteken."""
    if random.random() < 0.35: v = v.lower()
    if random.random() < 0.35: v = v.rstrip("?.")
    return v


def batches(rijen, tok, grootte, dev):
    per = defaultdict(list)
    for r in rijen:
        per[r["cat"]].append(r)
    cats = list(per)
    gew = [GEWICHT.get(c, 3) for c in cats]
    voorraad = {c: [] for c in cats}
    while True:
        groep = []
        for c in random.choices(cats, gew, k=grootte * 16):
            if not voorraad[c]:                       # elk feit komt even vaak langs
                voorraad[c] = random.sample(per[c], len(per[c]))
            r = voorraad[c].pop()
            groep.append((prompt(rommelig(random.choice(r["v"]))), r["a"] + "<|im_end|>"))
        p = tok.encode_batch([a for a, _ in groep])
        q = tok.encode_batch([b for _, b in groep])
        ids = sorted(((a.ids, b.ids) for a, b in zip(p, q)), key=lambda z: len(z[0]) + len(z[1]))
        delen = [ids[i:i + grootte] for i in range(0, len(ids), grootte)]
        random.shuffle(delen)
        for deel in delen:
            n = max(len(a) + len(b) for a, b in deel) - 1
            x, y = torch.zeros(len(deel), n, dtype=torch.long), torch.full((len(deel), n), -100)
            for i, (a, b) in enumerate(deel):
                s = torch.tensor(a + b)
                x[i, :len(s) - 1] = s[:-1]
                y[i, len(a) - 1:len(s) - 1] = torch.tensor(b)
            yield x.to(dev), y.to(dev)


def score(model, tok, rijen, per_cat=None):
    """Percentage antwoorden dat letterlijk klopt."""
    if per_cat:
        g = defaultdict(list)
        for r in rijen: g[r["cat"]].append(r)
        rng = random.Random(0)
        rijen = [r for v in g.values() for r in rng.sample(v, min(per_cat, len(v)))]
    model.eval()
    rijen = sorted(rijen, key=lambda r: len(r["a"]))
    goed, fout = defaultdict(list), []
    for i in range(0, len(rijen), 64):
        deel = rijen[i:i + 64]
        uit = model.antwoord([tok.encode(prompt(r["v"])).ids for r in deel], tok.token_to_id("<|im_end|>"), 200)
        for r, u in zip(deel, uit):
            t = tok.decode(u)
            goed[r["cat"]].append(t == r["a"])
            if t != r["a"]: fout.append((r["v"], t, r["a"]))
    model.train()
    return {c: (sum(v) / len(v), len(v)) for c, v in goed.items()}, fout


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stappen", type=int, default=16000)
    p.add_argument("--minuten", type=float, default=0, help="tijdslimiet; het schema past zich aan")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--lagen", type=int, default=4)
    p.add_argument("--verder", action="store_true")
    a = p.parse_args()
    random.seed(1); torch.manual_seed(1)
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    UIT.mkdir(exist_ok=True)
    train, test = lees("train"), lees("test")

    if a.verder:
        ck = torch.load(UIT / "model.pt", map_location="cpu", weights_only=True)
        c, tok = Config(**ck["config"]), Tokenizer.from_file(str(UIT / "tokenizer.json"))
    else:
        tok = maak_tokenizer(train, 4096)
        tok.save(str(UIT / "tokenizer.json"))
        c = Config(vocab=tok.get_vocab_size(), dim=a.dim, lagen=a.lagen, heads=a.dim // 64, ffn=int(a.dim * 2.75))
    model = MiniLLM(c).to(dev)
    if a.verder: model.load_state_dict(ck["model"])
    print(f"{sum(q.numel() for q in model.parameters()) / 1e6:.2f} miljoen parameters, apparaat: {dev}", flush=True)

    opt = torch.optim.AdamW([{"params": [q for q in model.parameters() if q.dim() == 2], "weight_decay": 0.02},
                             {"params": [q for q in model.parameters() if q.dim() < 2], "weight_decay": 0}],
                            lr=a.lr, betas=(0.9, 0.98), fused=dev != "mps")
    t0, som, tel, stap = time.time(), 0.0, 0, 0
    for x, y in batches(train, tok, a.batch, dev):
        deel = (time.time() - t0) / 60 / a.minuten if a.minuten else stap / a.stappen
        if deel >= 1: break
        lr = a.lr * min(1, (stap + 1) / 300) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * deel)))
        for g in opt.param_groups: g["lr"] = lr
        with torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
            verlies = model(x, y)
        opt.zero_grad(); verlies.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        stap += 1; tel += 1; som += verlies.item()
        if stap % 200 == 0:
            print(f"stap {stap:6d}  {deel:4.0%}  loss {som / tel:.4f}  {(time.time() - t0) / 60:.1f} min", flush=True)
            som = tel = 0
        if stap % 2000 == 0:
            torch.save({"config": c.dict(), "model": model.state_dict()}, UIT / "model.pt")
            s, _ = score(model, tok, test, 20)
            print("  test:", ", ".join(f"{k} {v[0]:.0%}" for k, v in s.items()), flush=True)
    torch.save({"config": c.dict(), "model": model.state_dict()}, UIT / "model.pt")
    print("Klaar. Model staat in uit/model.pt")
