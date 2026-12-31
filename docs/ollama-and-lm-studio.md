# Running nuzlocke-mini in Ollama and LM Studio

nuzlocke-mini runs in both Ollama and LM Studio, and scores 97.4% on 6,422 test questions in each. That matches the original PyTorch model. It is a 17 MB language model that answers Dutch questions about Pokémon from generations 1 to 4.

This guide covers installing it, calling it from code and repeating the test. How the model was built is in the [technical report](nuzlocke-mini%20technisch%20rapport.pdf) (Dutch) and the [blog post](https://faigijoon.github.io/ai/machine-learning/2026/12/30/nuzlocke-mini-building-a-language-model-from-scratch.html) (English).

## Quick start with Ollama

You need [Git](https://git-scm.com) and [Ollama](https://ollama.com). The trained model is in the repo, so there is nothing to train.

```bash
git clone https://github.com/FaiGiJoon/nuzlocke-ai-model-
cd nuzlocke-ai-model-/uit
ollama create nuzlocke-mini -f Modelfile
ollama run nuzlocke-mini "Waar is Garchomp zwak tegen?"
```

The answer should be:

```
Garchomp is Dragon/Ground. Zwak tegen Ice (4x), Dragon, Fairy. Immuun voor Electric.
```

The `Modelfile` already holds the right settings: temperature 0, repeat penalty 1 and a context of 256 tokens. `num_gpu 0` keeps the model on the processor, because it is too small to need a graphics card.

### Questions it understands

Stay close to these forms. The model was trained on them.

| Topic | Example question |
| --- | --- |
| Weaknesses | Waar is Garchomp zwak tegen? |
| Stats | Wat zijn de stats van Lucario? |
| Evolution | Wanneer evolueert Magikarp? |
| Abilities | Welke abilities heeft Gyarados? |
| Moves | Wat doet de move Earthquake? |
| Natures | Wat doet de nature Adamant? |
| Type matchups | Is Ice effectief tegen Salamence? |
| Speed | Wie is sneller, Jolteon of Gengar? |
| Gym leaders | Hoe versla ik Volkner? |

## Set up LM Studio

Import the model with LM Studio's `lms` command, from the main folder of the repo:

```bash
lms import -y --copy --user-repo casper/nuzlocke-mini uit/nuzlocke-mini.gguf
lms load nuzlocke-mini -y -c 256 --gpu off
```

`--copy` keeps the original file where it is. `-c 256` sets the context to the length the model was trained with. `--gpu off` runs the model on the processor, though LM Studio may still use a little graphics memory.

Set these two options yourself, because LM Studio does not read the Ollama `Modelfile`:

| Setting | Value |
| --- | --- |
| Temperature | 0 |
| Repeat Penalty | 1.0 (off) |

The model was tested through LM Studio's local server, not in its chat window.

## Use it from your own code

Always send `temperature: 0` when you use an OpenAI-style endpoint. Ollama ignores the temperature in the `Modelfile` there and answers with randomness on.

| Program | Address | Settings to send |
| --- | --- | --- |
| Ollama, own API | `http://127.0.0.1:11434/api/chat` | none, uses the `Modelfile` |
| Ollama, OpenAI-style | `http://127.0.0.1:11434/v1/chat/completions` | `temperature: 0` |
| LM Studio, OpenAI-style | `http://127.0.0.1:1234/v1/chat/completions` | `temperature: 0`, `repeat_penalty: 1.0` |

For LM Studio, turn the server on first with `lms server start`.

This Python example needs no extra packages:

```python
import json, urllib.request

body = {"model": "nuzlocke-mini", "temperature": 0, "repeat_penalty": 1.0,
        "messages": [{"role": "user", "content": "Hoe snel is Gengar?"}]}
request = urllib.request.Request("http://127.0.0.1:11434/v1/chat/completions",
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
print(json.load(urllib.request.urlopen(request))["choices"][0]["message"]["content"])
# Gengar heeft base Speed 110.
```

### Why temperature matters

The same question was sent to Ollama 20 times per setting: "Togetic of Dusclops, wie is sneller?"

| Endpoint | Temperature | Different answers in 20 tries |
| --- | --- | --- |
| `/v1/chat/completions` | not sent | 10 |
| `/v1/chat/completions` | 0 | 1 |
| `/api/chat` | from the `Modelfile` (0) | 1 |

Temperature 0 makes answers repeatable, not always right. At 0, the model gets this one wrong every time: it says the two are equally fast, while Togetic has 40 Speed and Dusclops 25.

## Test results

With temperature 0, Ollama and LM Studio answer as many of the 6,422 test questions correctly as the original model, give or take one. An answer only counts when it matches the correct one exactly.

| Program | Correct, run 1 | Correct, run 2 | Score | Median answer time |
| --- | --- | --- | --- | --- |
| PyTorch (original) | 6,252 | not repeated | 97.4% | not measured |
| Ollama 0.17.1 | 6,252 | 6,252 | 97.4% | 59 ms |
| LM Studio 0.4.16 | 6,252 | 6,253 | 97.4% | 57 ms |

Answer times are with 4 questions at once, including the API call. In the first run, the scores per topic were the same in all three:

| Topic | Questions | Correct |
| --- | --- | --- |
| Weaknesses, resistances, stats, speed, abilities, evolutions | 2,958 | 100% |
| Moves, type chart, natures | 816 | 100% |
| Out of scope ("I don't know") | 57 | 100% |
| Typing | 493 | 98.4% |
| Attack type vs dual type | 604 | 98.2% |
| Gym leaders | 32 | 96.9% |
| Attack type vs Pokémon | 846 | 92.8% |
| Who is faster | 604 | 85.9% |
| Rules and small talk | 12 | 66.7% |

### With default settings

Leaving out the settings costs 1 to 2 percentage points on average. This was measured on 500 random questions from the same set, with five runs for the default settings.

| Program | Recommended settings | Default settings, average | Default settings, lowest to highest |
| --- | --- | --- | --- |
| Ollama, OpenAI-style | 98.4% | 96.8% | 96.2% to 97.6% |
| LM Studio | 98.4% | 97.2% | 96.8% to 97.8% |

Test machine: Windows 11 Pro, Intel Core i9-13900HK and GeForce RTX 4060 Laptop GPU (8 GB). Both programs used the graphics card for these tests. With Ollama on the processor only, 97 of 100 random test questions were right, with a median answer time of 61 ms, one question at a time.

## Run the test yourself

The full test takes about a minute and a half and only needs Python. Run `5_test_api.py` from the main folder of the repo, against either program:

```bash
python 5_test_api.py http://127.0.0.1:11434 nuzlocke-mini   # Ollama
python 5_test_api.py http://127.0.0.1:1234 nuzlocke-mini    # LM Studio
```

The last line should be close to `TOTAL 6252/6422`; one question more or less between runs is normal. The topic names in the output are in Dutch. To test the original PyTorch model, run `python 4_test.py`.

## Troubleshooting

| What you see | Cause | What to do |
| --- | --- | --- |
| Answers change each time, or miss a space ("dusTogetic") | The API call has no temperature | Send `temperature: 0` |
| Every request takes 2 seconds longer on Windows | `localhost` is slow to resolve (2,019 ms against 1 ms) | Use `127.0.0.1` |
| `ollama run` hangs inside a script | It waits for keyboard input | Use the API, or add `< nul` in Command Prompt |
| "Dat weet ik niet. Ik ken alleen Pokémon uit Gen 1 t/m 4." | The question is outside what it knows | Nothing, this is the intended answer |
| It invents a name or a gym leader | The name or wording was not in the training data | Use one of the question forms above |
| Short or incomplete answer to an English question | It was trained on Dutch only | Ask in Dutch |
| It forgets what you said before | Only the last question reaches the model | Put everything in one question |

**If your PC crashes when it runs models:** keep `num_gpu 0` in the `Modelfile`, so nuzlocke-mini stays off the graphics card. Check that no other model is loaded with `ollama ps`, and unload one with `ollama stop <name>`.

## Update or remove it

**Update after retraining:** run `python 3_exporteer.py`, then `ollama create nuzlocke-mini -f Modelfile` in the `uit` folder. For LM Studio, delete the old model first and import the new file.

**Remove:** run `ollama rm nuzlocke-mini`. For LM Studio, delete the folder `.lmstudio/models/casper/nuzlocke-mini` in your home folder.
