# nuzlocke-mini: je eigen taalmodel

Een taalmodel van 4,3 miljoen parameters, vanaf nul getraind. Tokenizer, transformer, data en training staan allemaal in deze map.
Het kent Pokémon uit Gen 1 t/m 4: types, zwaktes, stats, abilities, evoluties, moves, natures en gym leaders.

## Meteen gebruiken

**Ollama** (in de map `uit`):

    ollama create nuzlocke-mini -f Modelfile
    ollama run nuzlocke-mini "Waar is Garchomp zwak tegen?"

**LM Studio**: `lms import nuzlocke-mini.gguf`, of zet het bestand in `<modellenmap>/casper/nuzlocke-mini/`.
Zet Temperature op 0 en Repeat Penalty uit (1.0), anders gaat het fouten maken.

**Zonder andere programma's**: `python praat.py`

## Zelf trainen

Installeer eerst PyTorch met CUDA via https://pytorch.org/get-started/locally/ en daarna `pip install -r requirements.txt`.

| Stap | Commando | Wat het doet |
|---|---|---|
| 1 | `python 1_maak_data.py` | maakt vragen en antwoorden |
| 2 | `python 2_train.py` | maakt de tokenizer en traint (`--minuten 10` voor een tijdslimiet) |
| 3 | `python 3_exporteer.py` | maakt het GGUF-bestand |
| 4 | `python 4_test.py` | meet de score |

Let op: stap 2 overschrijft `uit/model.pt`. Bewaar een kopie als je het huidige model wilt houden.

Groter model: `python 2_train.py --dim 512 --lagen 8`. Meer Pokémon: verhoog `MAX_ID` en `MAX_GEN` in `1_maak_data.py`
(pas dan ook de teksten "Gen 1 t/m 4" aan).
Eigen onderwerp: voeg in `1_maak_data.py` eigen `feit(...)`-regels toe.

## Score

Percentage antwoorden dat letterlijk klopt, op 6422 testvragen die niet in de training zaten:

| Test | Score |
|---|---|
| Bekend feit, nieuwe vraagvorm | 99,7% |
| Nieuwe type-tegen-dubbeltype-combinaties | 98,2% |
| Nieuwe type-tegen-Pokémon-combinaties | 92,8% |
| Nieuwe "wie is sneller"-paren | 85,9% |

Beperkingen:

- De testvragen lijken op de trainingsvragen. Bij een heel andere formulering of een onbekende naam (zoals Cynthia) kan het onzin verzinnen.
- Het onthoudt geen gesprek: elke vraag staat los.
- Types, stats en moves volgen de nieuwste games (dus met Fairy). Evolutiemethodes volgen Gen 1 t/m 4.
- Type-berekeningen houden geen rekening met abilities zoals Levitate.

## Een groot model fine-tunen (map `finetune`)

Voor een model dat ook echt gesprekken voert. Zet je eigen voorbeelden in `finetune/eigen_data.jsonl` en draai:

    pip install -r finetune/requirements.txt
    python finetune/finetune.py

Dit past Qwen3-4B aan met QLoRA. Geheugen tekort? Gebruik `--batch 1` of `--model Qwen/Qwen3-1.7B`.
De werking is getest met een piepklein testmodel op CPU. De 4-bit-stand en Qwen3-4B zelf zijn nog niet getest.

### Naar GGUF

    git clone https://github.com/ggml-org/llama.cpp
    pip install -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt
    python llama.cpp/convert_hf_to_gguf.py finetune/resultaat/model --outtype q8_0 --outfile mijn-qwen.gguf

Doe dit bij voorkeur in een aparte venv, omdat llama.cpp andere pakketversies kan vragen.

## Bron

Data: PokeAPI (https://github.com/PokeAPI/pokeapi), BSD-licentie, zie `data/LICENSE-PokeAPI.txt`.
Pokémon en de namen zijn merken van Nintendo. Dit is een onofficieel fanproject.

## Documentatie (map `docs`)

- `nuzlocke-mini technisch rapport.pdf`: het volledige rapport
- `training-log.txt` en `test-scores.txt`: de ruwe meetgegevens
- `blog-post.md`: de Engelse blogpost
- `pictures`: afbeeldingen voor LinkedIn
- `website`: screenshots van de blogpost en de feestdagen op de website
