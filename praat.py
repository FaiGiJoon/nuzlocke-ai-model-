"""Praat met je model in de terminal:  python praat.py"""
from pathlib import Path
import torch
from tokenizers import Tokenizer
from model import Config, MiniLLM

UIT = Path(__file__).parent / "uit"
ck = torch.load(UIT / "model.pt", map_location="cpu", weights_only=True)
model = MiniLLM(Config(**ck["config"])); model.load_state_dict(ck["model"]); model.eval()
tok = Tokenizer.from_file(str(UIT / "tokenizer.json"))
print("Stel een vraag (Enter om te stoppen)")
while v := input("\n> ").strip():
    ids = tok.encode(f"<|im_start|>user\n{v}<|im_end|>\n<|im_start|>assistant\n").ids[-160:]
    print(tok.decode(model.antwoord([ids], tok.token_to_id("<|im_end|>"), 200)[0]))
