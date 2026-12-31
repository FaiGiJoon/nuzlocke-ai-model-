# nuzlocke-mini

A small language model with 4.3 million parameters, trained from scratch. The tokenizer, transformer, data and training code are all in this repo.

It answers questions **in Dutch** about Pokémon from generations 1 to 4: types, weaknesses, stats, abilities, evolutions, moves, natures and gym leaders.

```
> Is Ice effectief tegen Salamence?
Salamence is Dragon/Flying. Ice doet 2x tegen Dragon en 2x tegen Flying, samen 4x: super effectief.
```

![Test results: 97.4% of 6,422 test questions answered exactly right](docs/pictures/nuzlocke-mini-results.png)

Read the full story in the [blog post](https://faigijoon.github.io/ai/machine-learning/2026/12/30/nuzlocke-mini-building-a-language-model-from-scratch.html).

## Use it

**Ollama**

```bash
cd uit
ollama create nuzlocke-mini -f Modelfile
ollama run nuzlocke-mini "Waar is Garchomp zwak tegen?"
```

**LM Studio**: run `lms import uit/nuzlocke-mini.gguf`. Set Temperature to 0 and Repeat Penalty to 1.0 (off) for the best answers.

**Python only**: install the packages below, then run `python praat.py`.

Tested on Windows with Ollama 0.17.1 and LM Studio: both answer 6,252 of the 6,422 test questions correctly (97.4%), the same as the original PyTorch model.

**Using the API?** Send `"temperature": 0` with OpenAI-style requests (`/v1/chat/completions`), also in Ollama. Without it, answers are a little less accurate. Ollama's own `/api/chat` uses the right settings from the `Modelfile`.

It runs on the processor only, so you don't need a graphics card. The [Ollama and LM Studio guide](docs/ollama-and-lm-studio.md) has code examples, all test results and troubleshooting.

## Train it yourself

Install [PyTorch](https://pytorch.org/get-started/locally/) first, then:

```bash
pip install -r requirements.txt
```

| Step | Command | What it does |
| --- | --- | --- |
| 1 | `python 1_maak_data.py` | Creates the questions and answers |
| 2 | `python 2_train.py` | Builds the tokenizer and trains the model |
| 3 | `python 3_exporteer.py` | Creates the GGUF file |
| 4 | `python 4_test.py` | Measures the score |
| 5 | `python 5_test_api.py http://127.0.0.1:11434 nuzlocke-mini` | Measures the score in Ollama or LM Studio (optional) |

Step 2 overwrites `uit/model.pt`, so keep a copy if you want to save the current model. It uses your GPU if you have one.

The included model was trained in 80 minutes on 2 CPU cores with `python 2_train.py --minuten 80 --batch 40`.

- **Bigger model:** `python 2_train.py --dim 512 --lagen 8`
- **More Pokémon:** raise `MAX_ID` and `MAX_GEN` in `1_maak_data.py`, and update the "Gen 1 t/m 4" texts there
- **Your own topic:** add your own `feit(...)` lines in `1_maak_data.py`

File names, options and code comments are in Dutch.

## Results

An answer only counts when it matches the correct one exactly. None of these questions were in the training data.

| Test | Questions | Score |
| --- | ---: | ---: |
| Known facts, asked in a new way | 4,311 | 99.7% |
| Out of scope ("I don't know") | 57 | 100% |
| Attack type vs dual type, new combinations | 604 | 98.2% |
| Attack type vs Pokémon, new combinations | 846 | 92.8% |
| Who is faster, new pairs | 604 | 85.9% |
| **Total** | **6,422** | **97.4%** |

## Limitations

- The test questions look like the training questions. With very different wording or unknown names, it can make things up.
- It has no memory: every question stands on its own.
- Types, stats and moves follow the newest games, so Fairy is included. Evolution methods follow generations 1 to 4.
- Type matchups ignore abilities such as Levitate.

## Fine-tune a larger model

`finetune/` adapts Qwen3-4B with QLoRA, for a model that can hold a real conversation. Put your own examples in `finetune/eigen_data.jsonl` and run this on a PC with an NVIDIA GPU:

```bash
pip install -r finetune/requirements.txt
python finetune/finetune.py
```

Out of memory? Use `--batch 1` or `--model Qwen/Qwen3-1.7B`. The script is only tested with a tiny test model on a CPU, not yet with Qwen3-4B or on a GPU.

To convert the result to GGUF, preferably in a separate virtual environment:

```bash
git clone https://github.com/ggml-org/llama.cpp
pip install -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt
python llama.cpp/convert_hf_to_gguf.py finetune/resultaat/model --outtype q8_0 --outfile my-qwen.gguf
```

## What is in this repo

| Folder | Contents |
| --- | --- |
| `uit/` | The trained model, tokenizer and Ollama `Modelfile` |
| `data/` | Training and test questions, and the PokeAPI tables |
| `finetune/` | Fine-tuning script and example data |
| `docs/` | Technical report (Dutch), Ollama and LM Studio guide, training log, test scores, blog post and pictures |

## Credits

Built by Casper ([FaiGiJoon](https://github.com/FaiGiJoon)) together with Claude.

Data from [PokeAPI](https://github.com/PokeAPI/pokeapi), see `data/LICENSE-PokeAPI.txt`. Pokémon and its names are trademarks of Nintendo. This is an unofficial fan project.
