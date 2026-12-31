"""Fine-tune een groot open model met QLoRA op je eigen NVIDIA-GPU (16 GB is genoeg voor 4B).

    python finetune.py                                  # Qwen3-4B, Pokémon-data + eigen_data.jsonl
    python finetune.py --alleen-eigen                   # alleen jouw eigen voorbeelden
    python finetune.py --model Qwen/Qwen3-1.7B          # kleiner en sneller
"""
import argparse, json, random
from pathlib import Path
import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

HIER = Path(__file__).parent
SYSTEEM = "Je bent een behulpzame Pokémon- en Nuzlocke-expert. Antwoord kort en in het Nederlands."


def laad_data(a, tok):
    rijen = []
    bronnen = [HIER / "eigen_data.jsonl"] if a.alleen_eigen else [HIER / "eigen_data.jsonl", HIER.parent / "data" / "train.jsonl"]
    for pad in bronnen:
        r = [json.loads(l) for l in open(pad, encoding="utf-8") if l.strip()]
        if pad.name == "train.jsonl":
            # "buiten bereik" overslaan: een groot model hoeft niet te leren dat het verder niets weet
            r = [x for x in r if x["cat"] != "buiten bereik" and "klein taalmodel" not in x["a"]]
            r = random.sample(r, min(a.max_voorbeelden, len(r)))
        rijen += r
    random.shuffle(rijen)
    uit = []
    for r in rijen:
        for v in random.sample(r["v"], min(2, len(r["v"]))):
            berichten = [{"role": "system", "content": SYSTEEM}, {"role": "user", "content": v}]
            uit.append({"prompt": tok.apply_chat_template(berichten, tokenize=False, add_generation_prompt=True, enable_thinking=False),
                        "completion": r["a"] + tok.eos_token})
    return Dataset.from_list(uit)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--uit", default=str(HIER / "resultaat"))
    p.add_argument("--rondes", type=float, default=2)
    p.add_argument("--batch", type=int, default=4, help="verlaag naar 1 of 2 bij 'out of memory'")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--max-voorbeelden", type=int, default=6000)
    p.add_argument("--max-stappen", type=int, default=-1)
    p.add_argument("--alleen-eigen", action="store_true")
    a = p.parse_args()
    random.seed(1)
    gpu = torch.cuda.is_available()
    if not gpu:
        print("LET OP: geen NVIDIA-GPU gevonden, dit wordt erg traag. Is PyTorch met CUDA geïnstalleerd?")
    dtype = torch.bfloat16 if gpu else torch.float32

    tok = AutoTokenizer.from_pretrained(a.model)
    data = laad_data(a, tok)
    print(len(data), "voorbeelden. Eerste:\n", data[0]["prompt"] + data[0]["completion"])

    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=dtype) if gpu else None
    model = AutoModelForCausalLM.from_pretrained(a.model, quantization_config=quant, dtype=dtype,
                                                 device_map={"": 0} if gpu else None)
    trainer = SFTTrainer(
        model=model, train_dataset=data, processing_class=tok,
        peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM"),
        args=SFTConfig(output_dir=a.uit + "/checkpoints", num_train_epochs=a.rondes, max_steps=a.max_stappen,
                       per_device_train_batch_size=a.batch, gradient_accumulation_steps=max(1, 8 // a.batch),
                       learning_rate=a.lr, warmup_steps=20, lr_scheduler_type="cosine", logging_steps=10, save_steps=200,
                       save_total_limit=2, bf16=gpu, use_cpu=not gpu, gradient_checkpointing=True, max_length=512, report_to="none"))
    trainer.train()
    trainer.save_model(a.uit + "/adapter")
    del trainer, model
    if gpu: torch.cuda.empty_cache()

    print("Adapter samenvoegen met het basismodel...")
    basis = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype, device_map="cpu")
    vol = PeftModel.from_pretrained(basis, a.uit + "/adapter").merge_and_unload()
    vol.save_pretrained(a.uit + "/model")
    # zet 'nadenken' standaard uit, want zo is het model ook getraind
    if tok.chat_template and "enable_thinking" in tok.chat_template:
        tok.chat_template = "{%- set enable_thinking = false %}" + tok.chat_template
    tok.save_pretrained(a.uit + "/model")
    print("Klaar:", a.uit + "/model\nVolgende stap: zie 'Fine-tune a larger model' in README.md")
