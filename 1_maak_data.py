"""Stap 1: maak vraag/antwoord-data uit de open tabellen van PokeAPI.

Alleen feiten (types, stats, evoluties, moves), geen teksten uit de games.
Resultaat: data/train.jsonl en data/test.jsonl
"""
import csv, json, random, urllib.request, zlib
from collections import defaultdict
from pathlib import Path

HIER = Path(__file__).parent
CSV = HIER / "data" / "csv"
BRON = "https://raw.githubusercontent.com/PokeAPI/pokeapi/master/data/v2/csv/"
MAX_ID = 493   # t/m Gen 4 (Platinum). Zet hoger voor meer Pokémon, maar train dan langer.
MAX_GEN = 4
random.seed(42)


def tabel(naam):
    pad = CSV / f"{naam}.csv"
    if not pad.exists():
        CSV.mkdir(parents=True, exist_ok=True)
        print("download", naam)
        urllib.request.urlretrieve(BRON + pad.name, pad)
    return list(csv.DictReader(open(pad, encoding="utf-8")))


def namen(t, sleutel):
    return {int(r[sleutel]): r["name"] for r in tabel(t) if r["local_language_id"] == "9"}


NAAM, ITEM = namen("pokemon_species_names", "pokemon_species_id"), namen("item_names", "item_id")
MOVE, ABIL = namen("move_names", "move_id"), namen("ability_names", "ability_id")
SOORT = {int(r["id"]): r for r in tabel("pokemon_species")}
IDS = [i for i in SOORT if i <= MAX_ID]
TYPE = {int(r["id"]): r["identifier"].capitalize() for r in tabel("types") if int(r["id"]) <= 18}
types, stats, abils = defaultdict(list), defaultdict(dict), defaultdict(list)
for r in sorted(tabel("pokemon_types"), key=lambda r: int(r["slot"])):
    types[int(r["pokemon_id"])].append(int(r["type_id"]))
for r in tabel("pokemon_stats"):
    stats[int(r["pokemon_id"])][int(r["stat_id"])] = int(r["base_stat"])
for r in sorted(tabel("pokemon_abilities"), key=lambda r: int(r["slot"])):
    abils[int(r["pokemon_id"])].append((ABIL[int(r["ability_id"])], r["is_hidden"] == "1"))
EFF = {(int(r["damage_type_id"]), int(r["target_type_id"])): int(r["damage_factor"]) / 100
       for r in tabel("type_efficacy")}


def getal(x):
    return {0: "0x", .25: "0,25x", .5: "0,5x", 1: "1x", 2: "2x", 4: "4x"}[x]


def tnaam(ts):
    return "/".join(TYPE[t] for t in ts)


def keer(a, ts):
    x = 1
    for t in ts:
        x *= EFF[a, t]
    return x


def som(a, ts):
    """Laat het model de rekenstap uitschrijven, dan leert het de regel in plaats van losse antwoorden."""
    x = keer(a, ts)
    oordeel = "geen effect" if x == 0 else "super effectief" if x > 1 else "niet erg effectief" if x < 1 else "normale schade"
    if len(ts) == 1:
        return f"{TYPE[a]} doet {getal(x)} tegen {TYPE[ts[0]]}: {oordeel}."
    return (f"{TYPE[a]} doet {getal(EFF[a, ts[0]])} tegen {TYPE[ts[0]]} en {getal(EFF[a, ts[1]])} "
            f"tegen {TYPE[ts[1]]}, samen {getal(x)}: {oordeel}.")


def lijst(ts):
    zwak = sorted(((keer(a, ts), a) for a in TYPE if keer(a, ts) > 1), key=lambda p: (-p[0], p[1]))
    imm = [TYPE[a] for a in TYPE if keer(a, ts) == 0]
    s = "Zwak tegen " + ", ".join(TYPE[a] + (" (4x)" if x == 4 else "") for x, a in zwak) + "."
    return s + (f" Immuun voor {', '.join(imm)}." if imm else "")


def resist(ts):
    r = [TYPE[a] for a in TYPE if 0 < keer(a, ts) < 1]
    return "Resistent tegen " + ", ".join(r) + "." if r else "Geen resistenties."


# --- evoluties: neem de methode uit de oudste game t/m Gen 4 ---
VG = {int(r["id"]): r for r in tabel("version_groups")}
evo = {}
for r in tabel("pokemon_evolution"):
    s = int(r["evolved_species_id"])
    if s > MAX_ID or r["region_id"]:
        continue
    vg = VG[int(r["version_group_id"])] if r["version_group_id"] else {"generation_id": 1, "order": 0}
    if int(vg["generation_id"]) > MAX_GEN:
        continue
    sl = (int(vg["order"]), int(r["id"]))
    if s not in evo or sl < evo[s][0]:
        evo[s] = (sl, r)
PLEK = {462: "in een speciaal magnetisch veld, zoals Mt. Coronet", 476: "in een speciaal magnetisch veld, zoals Mt. Coronet",
        470: "bij een Moss Rock, zoals in Eterna Forest", 471: "bij een Ice Rock, zoals op Route 217"}
STAT_VGL = {"1": "met Attack hoger dan Defense", "-1": "met Defense hoger dan Attack", "0": "met Attack gelijk aan Defense"}


def methode(s):
    r = evo[s][1]
    tr = r["evolution_trigger_id"]
    if tr == "2":
        return "door te ruilen" + (f" met een {ITEM[int(r['held_item_id'])]}" if r["held_item_id"] else "")
    if tr == "3":
        d = f"met een {ITEM[int(r['trigger_item_id'])]}"
    elif tr == "4":
        return "op level 20, met een vrij plekje in je team en een Poké Ball"
    elif r["minimum_level"]:
        d = f"op level {r['minimum_level']}"
    else:
        d = "door een level omhoog te gaan"
    if s in PLEK: d += " " + PLEK[s]
    if r["minimum_happiness"]: d += " met hoge vriendschap"
    if r["minimum_beauty"]: d += " met een hoge Beauty"
    if r["held_item_id"]: d += f" met een {ITEM[int(r['held_item_id'])]} vast"
    if r["known_move_id"]: d += f" terwijl het {MOVE[int(r['known_move_id'])]} kent"
    if r["party_species_id"]: d += f" met een {NAAM[int(r['party_species_id'])]} in je team"
    if r["relative_physical_stats"]: d += " " + STAT_VGL[r["relative_physical_stats"]]
    if r["time_of_day"]: d += {"day": " overdag", "night": " 's nachts"}[r["time_of_day"]]
    if r["gender_id"]: d += {"1": ", alleen vrouwtjes", "2": ", alleen mannetjes"}[r["gender_id"]]
    if s in (266, 268): d += ", willekeurig bepaald"
    return d


kinderen = defaultdict(list)
for i in IDS:
    if SOORT[i]["evolves_from_species_id"]:
        kinderen[int(SOORT[i]["evolves_from_species_id"])].append(i)

# --- vragen en antwoorden ---
train, test = [], []


def feit(cat, vragen, antwoord, sleutel, houd_uit=False):
    """Eén feit, meerdere formuleringen. Eén formulering gaat naar de test.
    Met houd_uit=True gaat het hele feit naar de test: het model ziet het dan nooit."""
    h = zlib.crc32(f"{cat}{sleutel}".encode())
    if houd_uit:
        if h % 10 == 0:
            test.append(dict(cat=cat, soort="nieuw feit", v=vragen[h % len(vragen)], a=antwoord))
        else:
            train.append(dict(cat=cat, v=vragen, a=antwoord))
        return
    k = h % len(vragen)
    train.append(dict(cat=cat, v=vragen[:k] + vragen[k + 1:], a=antwoord))
    test.append(dict(cat=cat, soort="nieuwe vraagvorm", v=vragen[k], a=antwoord))


for i in IDS:
    n, ts, s = NAAM[i], types[i], stats[i]
    feit("type", [f"Welk type is {n}?", f"Wat voor type is {n}?", f"{n} type?", f"Wat is de typing van {n}?",
                  f"Van welk type is {n}?"], f"{n} is {tnaam(ts)}.", i)
    feit("zwaktes", [f"Waar is {n} zwak tegen?", f"Wat zijn de zwaktes van {n}?", f"Zwaktes {n}?",
                     f"Hoe versla ik {n}?", f"Welke types zijn goed tegen {n}?", f"Wat is effectief tegen {n}?"],
         f"{n} is {tnaam(ts)}. {lijst(ts)}", i)
    feit("resistenties", [f"Waar is {n} resistent tegen?", f"Welke resistenties heeft {n}?", f"Resistenties {n}?",
                          f"Wat resist {n}?"], f"{n} is {tnaam(ts)}. {resist(ts)}", i)
    feit("stats", [f"Wat zijn de base stats van {n}?", f"Stats {n}?", f"Geef de stats van {n}.",
                   f"Welke stats heeft {n}?", f"Hoe sterk is {n}?"],
         f"{n}: HP {s[1]}, Attack {s[2]}, Defense {s[3]}, Sp. Atk {s[4]}, Sp. Def {s[5]}, Speed {s[6]}. "
         f"Totaal {sum(s[j] for j in range(1, 7))}.", i)
    feit("speed", [f"Hoe snel is {n}?", f"Wat is de speed van {n}?", f"Speed {n}?", f"Hoeveel speed heeft {n}?"],
         f"{n} heeft base Speed {s[6]}.", i)
    gewoon = list(dict.fromkeys(a for a, h in abils[i] if not h))
    verb = [a for a, h in abils[i] if h and a not in gewoon]
    feit("ability", [f"Welke abilities heeft {n}?", f"Wat is de ability van {n}?", f"Abilities {n}?",
                     f"Welke ability kan {n} hebben?"],
         f"{n} kan {' of '.join(gewoon)} hebben." + (f" Hidden ability: {verb[0]}." if verb else ""), i)
    if kinderen[i]:
        a = " ".join(f"{n} evolueert naar {NAAM[k]} {methode(k)}." for k in kinderen[i])
    else:
        a = f"{n} evolueert niet verder in Gen 1 t/m 4."
    feit("evolutie", [f"Wanneer evolueert {n}?", f"Hoe evolueert {n}?", f"Evolutie {n}?", f"Waarin evolueert {n}?",
                      f"Op welk level evolueert {n}?"], a, i)

for i in IDS:                                      # combineren: typing opzoeken en daarna rekenen
    for a in TYPE:
        t, n = TYPE[a], NAAM[i]
        feit("type tegen pokemon", [f"Is {t} effectief tegen {n}?", f"Hoe goed is {t} tegen {n}?",
                                    f"Wat doet een {t}-move tegen {n}?", f"{t} tegen {n}?"],
             f"{n} is {tnaam(types[i])}. {som(a, types[i])}", (i, a), houd_uit=True)
for a in TYPE:                                     # de type chart
    for x in TYPE:
        feit("type chart", [f"Is {TYPE[a]} effectief tegen {TYPE[x]}?", f"{TYPE[a]} tegen {TYPE[x]}?",
                            f"Hoe goed is {TYPE[a]} tegen {TYPE[x]}?", f"Wat doet {TYPE[a]} tegen {TYPE[x]}?"], som(a, [x]), (a, x))
        for y in TYPE:
            if x != y:
                c = f"{TYPE[x]}/{TYPE[y]}"
                feit("dubbel type", [f"Is {TYPE[a]} effectief tegen {c}?", f"{TYPE[a]} tegen {c}?",
                                     f"Hoe goed is {TYPE[a]} tegen {c}?"], som(a, [x, y]), (a, min(x, y), max(x, y)), houd_uit=True)
for _ in range(6000):
    i, j = random.sample(IDS, 2)
    a, b, p, q = NAAM[i], NAAM[j], stats[i][6], stats[j][6]
    slot = "ze zijn even snel" if p == q else f"{a if p > q else b} is sneller"
    feit("wie is sneller", [f"Wie is sneller, {a} of {b}?", f"Is {a} sneller dan {b}?", f"{a} of {b}, wie is sneller?"],
         f"{a} heeft Speed {p} en {b} heeft Speed {q}, dus {slot}.", (min(i, j), max(i, j)), houd_uit=True)

KLASSE = {"1": "Status", "2": "Physical", "3": "Special"}
for r in tabel("moves"):
    m = int(r["id"])
    if int(r["generation_id"]) > MAX_GEN or m >= 10000:
        continue
    n = MOVE[m]
    a = f"{n} is een {TYPE[int(r['type_id'])]}-move ({KLASSE[r['damage_class_id']]})"
    if r["power"]: a += f", power {r['power']}"
    a += f", accuracy {r['accuracy']}%" if r["accuracy"] else ", zonder accuracy-check"
    a += f", {r['pp']} PP." if r["pp"] else "."
    feit("move", [f"Wat doet de move {n}?", f"Hoe sterk is de move {n}?", f"Wat voor move is {n}?",
                  f"Welk type is de move {n}?", f"Move {n}?"], a, m)

NAT = {"1": "HP", "2": "Attack", "3": "Defense", "4": "Sp. Atk", "5": "Sp. Def", "6": "Speed"}
for r in tabel("natures"):
    n, o, l = r["identifier"].capitalize(), r["increased_stat_id"], r["decreased_stat_id"]
    a = f"{n} is neutraal en verandert geen stats." if o == l else f"{n} geeft +10% {NAT[o]} en -10% {NAT[l]}."
    feit("nature", [f"Wat doet de nature {n}?", f"Wat doet {n} nature?", f"Nature {n}?", f"Welke stats verandert {n}?",
                    f"Is {n} een goede nature?"], a, n)

GYMS = [("Platinum", "Coal Badge", "Roark", "Oreburgh City", "Rock"), ("Platinum", "Forest Badge", "Gardenia", "Eterna City", "Grass"),
        ("Platinum", "Relic Badge", "Fantina", "Hearthome City", "Ghost"), ("Platinum", "Cobble Badge", "Maylene", "Veilstone City", "Fighting"),
        ("Platinum", "Fen Badge", "Crasher Wake", "Pastoria City", "Water"), ("Platinum", "Mine Badge", "Byron", "Canalave City", "Steel"),
        ("Platinum", "Icicle Badge", "Candice", "Snowpoint City", "Ice"), ("Platinum", "Beacon Badge", "Volkner", "Sunyshore City", "Electric"),
        ("Emerald", "Stone Badge", "Roxanne", "Rustboro City", "Rock"), ("Emerald", "Knuckle Badge", "Brawly", "Dewford Town", "Fighting"),
        ("Emerald", "Dynamo Badge", "Wattson", "Mauville City", "Electric"), ("Emerald", "Heat Badge", "Flannery", "Lavaridge Town", "Fire"),
        ("Emerald", "Balance Badge", "Norman", "Petalburg City", "Normal"), ("Emerald", "Feather Badge", "Winona", "Fortree City", "Flying"),
        ("Emerald", "Mind Badge", "Tate & Liza", "Mossdeep City", "Psychic"), ("Emerald", "Rain Badge", "Juan", "Sootopolis City", "Water"),
        ("HeartGold/SoulSilver", "Zephyr Badge", "Falkner", "Violet City", "Flying"), ("HeartGold/SoulSilver", "Hive Badge", "Bugsy", "Azalea Town", "Bug"),
        ("HeartGold/SoulSilver", "Plain Badge", "Whitney", "Goldenrod City", "Normal"), ("HeartGold/SoulSilver", "Fog Badge", "Morty", "Ecruteak City", "Ghost"),
        ("HeartGold/SoulSilver", "Storm Badge", "Chuck", "Cianwood City", "Fighting"), ("HeartGold/SoulSilver", "Mineral Badge", "Jasmine", "Olivine City", "Steel"),
        ("HeartGold/SoulSilver", "Glacier Badge", "Pryce", "Mahogany Town", "Ice"), ("HeartGold/SoulSilver", "Rising Badge", "Clair", "Blackthorn City", "Dragon"),
        ("FireRed/LeafGreen", "Boulder Badge", "Brock", "Pewter City", "Rock"), ("FireRed/LeafGreen", "Cascade Badge", "Misty", "Cerulean City", "Water"),
        ("FireRed/LeafGreen", "Thunder Badge", "Lt. Surge", "Vermilion City", "Electric"), ("FireRed/LeafGreen", "Rainbow Badge", "Erika", "Celadon City", "Grass"),
        ("FireRed/LeafGreen", "Soul Badge", "Koga", "Fuchsia City", "Poison"), ("FireRed/LeafGreen", "Marsh Badge", "Sabrina", "Saffron City", "Psychic"),
        ("FireRed/LeafGreen", "Volcano Badge", "Blaine", "Cinnabar Island", "Fire"), ("FireRed/LeafGreen", "Earth Badge", "Giovanni", "Viridian City", "Ground")]
TID = {v: k for k, v in TYPE.items()}
for game, badge, wie, stad, t in GYMS:
    goed = [TYPE[a] for a in TYPE if EFF[a, TID[t]] == 2 and TYPE[a] != "Fairy"]   # Fairy bestaat pas sinds Gen 6
    goed = " en ".join([", ".join(goed[:-1]), goed[-1]] if len(goed) > 1 else goed)
    feit("gym", [f"Wie is {wie}?", f"Hoe versla ik {wie}?", f"Welk type gebruikt {wie}?", f"Wat is goed tegen {wie}?",
                 f"Tips voor de gym van {wie}?", f"Wie is de gym leader van {stad}?", f"Welke gym is in {stad}?"],
         f"{wie} is de {t}-gym leader van {stad} in {game} en geeft de {badge}. Neem {goed} mee.", wie)

VAST = [
    (["Wat is een Nuzlocke?", "Leg een Nuzlocke uit.", "Hoe werkt een Nuzlocke?", "Wat zijn de regels van een Nuzlocke?", "Nuzlocke regels?"],
     "Een Nuzlocke is een moeilijkere manier van spelen. Een Pokémon die flauwvalt is dood, en je mag per gebied alleen de eerste Pokémon vangen die je tegenkomt. Veel spelers geven elke Pokémon ook een bijnaam."),
    (["Wat is een hardcore Nuzlocke?", "Hoe werkt een hardcore Nuzlocke?", "Hardcore Nuzlocke regels?", "Leg hardcore Nuzlocke uit."],
     "Een hardcore Nuzlocke heeft extra regels: geen items in gevechten, set mode aan, en niet hoger levelen dan de sterkste Pokémon van de volgende gym leader."),
    (["Wat is de dupes clause?", "Dupes clause?", "Hoe werkt de dupes clause?", "Leg de dupes clause uit."],
     "Met de dupes clause mag je een Pokémon die je al hebt overslaan, en telt de volgende nieuwe soort als je vangst."),
    (["Wat is de shiny clause?", "Shiny clause?", "Mag ik een shiny vangen in een Nuzlocke?", "Hoe werkt de shiny clause?"],
     "Met de shiny clause mag je een shiny altijd vangen, ook als het niet je eerste ontmoeting is."),
    (["Wat is een level cap?", "Level cap?", "Hoe werkt een level cap?", "Waarom een level cap?"],
     "Een level cap betekent dat je niet hoger mag levelen dan de sterkste Pokémon van de volgende gym leader."),
    (["Wat is set mode?", "Set mode?", "Hoe werkt set mode?", "Waarom set mode aan?"],
     "In set mode mag je niet gratis wisselen nadat je een Pokémon van de tegenstander hebt verslagen."),
    (["Wat is STAB?", "STAB?", "Wat betekent STAB?", "Leg STAB uit."],
     "STAB is de bonus van 1,5x schade als een Pokémon een move van zijn eigen type gebruikt."),
    (["Wat zijn EVs?", "EVs?", "Hoe werken EVs?", "Leg EVs uit."],
     "EVs zijn punten die een Pokémon krijgt door te vechten. Maximaal 510 in totaal, en 4 EVs geven op level 100 1 extra punt in een stat."),
    (["Wat zijn IVs?", "IVs?", "Hoe werken IVs?", "Leg IVs uit."],
     "IVs zijn aangeboren waardes van 0 t/m 31 per stat. Hoger is beter."),
    (["Hallo", "Hoi", "Hey", "Hi", "Goedemorgen", "Hallo daar", "Yo"],
     "Hoi! Vraag me iets over Pokémon uit Gen 1 t/m 4: types, zwaktes, stats, evoluties, moves of gyms."),
    (["Wie ben jij?", "Wat ben jij?", "Wat kan je?", "Wat kun je allemaal?", "Wie heeft jou gemaakt?", "Help"],
     "Ik ben een klein taalmodel dat vanaf nul is getraind op Pokémon uit Gen 1 t/m 4. Ik ken types, zwaktes, stats, evoluties, moves, natures en gym leaders."),
    (["Bedankt", "Dankjewel", "Thanks", "Dank je", "Top, bedankt"], "Graag gedaan, succes met je run!"),
]
for v, a in VAST:
    feit("uitleg", v, a, a)

BUITEN = "Dat weet ik niet. Ik ken alleen Pokémon uit Gen 1 t/m 4."
for v in ["Wat is de hoofdstad van Frankrijk?", "Hoe laat is het?", "Wat voor weer wordt het?", "Schrijf een gedicht.", "Hoeveel is 12 keer 14?",
          "Wie is de president van Amerika?", "Schrijf een Python script.", "Hoe bak ik een taart?", "Wat is de zin van het leven?",
          "Vertel een mop.", "Wat is een firewall?", "Hoe werkt DNS?", "Welke auto moet ik kopen?", "Wie won het WK?", "Vertaal dit naar Engels.",
          "Wat is bitcoin?", "Hoe installeer ik Linux?", "Wat is de beste film?", "Hoe word ik rijk?", "Wat eten we vanavond?",
          "Hoe oud is de aarde?", "Wie schreef Hamlet?", "Wat is een VPN?", "Hoe ver is de maan?", "Wat is Ollama?"]:
    feit("buiten bereik", [v], BUITEN, v, houd_uit=True)
for i, r in SOORT.items():
    if i > MAX_ID:
        n = NAAM[i]
        feit("buiten bereik", [f"Welk type is {n}?", f"Waar is {n} zwak tegen?", f"Wat zijn de base stats van {n}?", f"Hoe snel is {n}?",
                               f"Wanneer evolueert {n}?", f"Welke abilities heeft {n}?", f"Hoe versla ik {n}?"], BUITEN, n, houd_uit=True)

for naam, rijen in (("train", train), ("test", test)):
    with open(HIER / "data" / f"{naam}.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rijen)
print(f"train: {len(train)} feiten, {sum(len(r['v']) for r in train)} vragen | test: {len(test)} vragen")
