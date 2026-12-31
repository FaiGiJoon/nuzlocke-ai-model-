"""Stap 3: zet het model om naar GGUF, het formaat van LM Studio, Ollama en llama.cpp."""
import json
from pathlib import Path
import torch
import gguf
from model import Config

HIER = Path(__file__).parent
UIT = HIER / "uit"
NAAM = "nuzlocke-mini"
# Alleen de laatste vraag gaat naar het model: het is getraind op losse vragen, niet op gesprekken.
SJABLOON = ("{% for m in messages %}{% if loop.last and m['role'] == 'user' %}"
            "<|im_start|>user\n{{ m['content'] }}<|im_end|>\n<|im_start|>assistant\n{% endif %}{% endfor %}")

ck = torch.load(UIT / "model.pt", map_location="cpu", weights_only=True)
c, sd = Config(**ck["config"]), ck["model"]
tok = json.loads((UIT / "tokenizer.json").read_text(encoding="utf-8"))["model"]

w = gguf.GGUFWriter(UIT / f"{NAAM}.gguf", "llama")
w.add_name(NAAM)
w.add_context_length(c.ctx)
w.add_embedding_length(c.dim)
w.add_block_count(c.lagen)
w.add_feed_forward_length(c.ffn)
w.add_head_count(c.heads)
w.add_head_count_kv(c.heads)
w.add_layer_norm_rms_eps(c.eps)
w.add_rope_dimension_count(c.dim // c.heads)
w.add_rope_freq_base(c.rope)
w.add_vocab_size(c.vocab)
w.add_file_type(gguf.LlamaFileType.ALL_F32)

w.add_tokenizer_model("gpt2")
w.add_tokenizer_pre("gpt-2")
tokens = [t for t, _ in sorted(tok["vocab"].items(), key=lambda p: p[1])]
w.add_token_list(tokens)
w.add_token_types([gguf.TokenType.CONTROL if t.startswith("<|") else gguf.TokenType.NORMAL for t in tokens])
w.add_token_merges([m if isinstance(m, str) else " ".join(m) for m in tok["merges"]])
w.add_bos_token_id(tokens.index("<|endoftext|>"))
w.add_eos_token_id(tokens.index("<|im_end|>"))
w.add_add_bos_token(False)
w.add_chat_template(SJABLOON)

zet = lambda n, t: w.add_tensor(n, t.float().numpy())
zet("token_embd.weight", sd["emb.weight"])
zet("output_norm.weight", sd["norm.weight"])
VERTAAL = {"attn_norm": "attn_norm", "q": "attn_q", "k": "attn_k", "v": "attn_v", "o": "attn_output",
           "ffn_norm": "ffn_norm", "gate": "ffn_gate", "up": "ffn_up", "down": "ffn_down"}
for i in range(c.lagen):
    for a, b in VERTAAL.items():
        zet(f"blk.{i}.{b}.weight", sd[f"blokken.{i}.{a}.weight"])
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

# num_gpu 0: alleen de processor. Het model is zo klein dat een GPU het niet sneller maakt.
(UIT / "Modelfile").write_text(f'''FROM ./{NAAM}.gguf
TEMPLATE """{{{{- range $i, $m := .Messages }}}}{{{{- if and (eq (len (slice $.Messages $i)) 1) (eq $m.Role "user") }}}}<|im_start|>user
{{{{ $m.Content }}}}<|im_end|>
<|im_start|>assistant
{{{{ end }}}}{{{{- end }}}}"""
PARAMETER stop <|im_end|>
PARAMETER temperature 0
PARAMETER repeat_penalty 1
PARAMETER num_ctx {c.ctx}
PARAMETER num_gpu 0
''', encoding="utf-8")
print("Klaar:", UIT / f"{NAAM}.gguf", f"({(UIT / f'{NAAM}.gguf').stat().st_size / 1e6:.0f} MB)")
