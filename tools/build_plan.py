"""Assign every SRD monster a build kit and a wave; write data/build_plan.json and the per-wave lists."""
import json, collections, re, sys
import os
MF = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
recs = json.load(open(f"{MF}/data/registry/srd-5.2.1.json"))
if isinstance(recs, dict):
    recs = recs.get("monsters", list(recs.values()))
BUDGET = {"tiny": 5000, "small": 8000, "medium": 12000, "large": 15000, "huge": 20000, "gargantuan": 25000}
PILOTS = ["goblin-warrior", "wolf", "owlbear", "giant-spider", "harpy", "young-red-dragon"]
COLOURS = "black blue brass bronze copper gold green red silver white".split()
TRUE_DRAGON = re.compile(r"^(?:(?:young|adult|ancient)-)?(%s)-dragon(?:-wyrmling)?$" % "|".join(COLOURS))

FIXED = {
    # kit, note
    "pseudodragon": ("dragon", "tiny dragon, same kit"),
    "wyvern": ("dragon", "two legs, wing-arms, stinger"),
    "dragon-turtle": ("dragon", "wingless, shell module"),
    "hydra": ("dragon", "wingless, five necks"),
    "half-dragon": ("humanoid", "dragon head/scale module"),
    "treant": ("plant", ""), "shambling-mound": ("plant", ""),
    "earth-elemental": ("spectral_elemental", ""), "shadow": ("spectral_elemental", ""),
    "tarrasque": ("theropod", "kaiju: theropod kit + carapace"), "xorn": ("bespoke", "radial tripod"),
    "cloaker": ("tentacle", "manta cloak"),
    "basilisk": ("quadruped", "eight-legged lizard"),
    "allosaurus": ("theropod", ""), "tyrannosaurus-rex": ("theropod", ""), "axe-beak": ("avian", ""),
    "centaur-trooper": ("quadruped", "+ humanoid torso"), "lamia": ("quadruped", "+ humanoid torso"),
    "drider": ("arthropod", "+ humanoid torso"),
    "merfolk-skirmisher": ("serpent", "humanoid + fish tail"), "merrow": ("serpent", "humanoid + fish tail"),
    "marilith": ("serpent", "humanoid + snake tail, six arms"), "salamander": ("serpent", "humanoid + snake tail"),
    "ape": ("humanoid", "ape proportions"), "giant-ape": ("humanoid", "ape proportions"),
}
PLAN_KIT = {
    "biped": "humanoid", "winged_biped": "humanoid", "quadruped": "quadruped", "winged_quadruped": "quadruped",
    "avian": "avian", "insectoid": "arthropod", "serpentine": "serpent", "floating": "spectral_elemental",
    "aquatic": "aquatic", "tentacled": "tentacle", "plant_object": "plant", "amorphous": "ooze",
    "swarm": "swarm", "merfolk_naga": "serpent", "centauroid": "quadruped", "radial": "bespoke",
}
plan = {}
try:   # keep progress across regenerations
    OLD = json.load(open(f"{MF}/data/build_plan.json"))["monsters"]
except (OSError, KeyError, ValueError):
    OLD = {}
# the built rig's plan where the kit differs from the SRD record's (rig and anim stages read it from the srd-built registry)
BUILT_PLAN = {"tarrasque": ("avian", "custom.theropod")}   # built on the theropod kit (birds.make_dino), like the T. rex
for r in recs:
    i, bp = r["id"], r["body_plan"]
    bp = BUILT_PLAN.get(i, (bp,))[0]
    kit, note = FIXED.get(i, (None, ""))
    if TRUE_DRAGON.match(i):
        kit = "dragon"
    kit = kit or PLAN_KIT[bp]
    mods = []
    if bp in ("winged_biped", "winged_quadruped") and kit != "dragon":
        mods.append("wings")
    ty = r["type"].split()[0] if isinstance(r["type"], str) else ""
    if i in PILOTS:
        wave = 1
    elif kit == "dragon":
        wave = 2
    elif kit == "humanoid" and ty in ("humanoid", "giant") and bp == "biped":
        wave = 3
    elif kit == "quadruped":
        wave = 4
    elif kit == "humanoid":
        wave = 5
    elif kit in ("avian", "theropod", "arthropod", "serpent", "aquatic"):
        wave = 6
    else:
        wave = 7
    plan[i] = {"name": r["name"], "kit": kit, "modules": mods, "note": note, "wave": wave,
               "body_plan": bp, "type": ty, "size": r["size"], "tri_budget": BUDGET[r["size"]],
               "status": OLD.get(i, {}).get("status", "todo")}

for i, v in plan.items():                 # a game.glb on disk is at least "exported"
    if v["status"] == "todo" and os.path.exists(f"{MF}/out/srd-built/{i}/game.glb"):
        v["status"] = "exported"
json.dump({"_": "Blender-built (no AI) model per SRD monster: kit, wave, status (todo, exported, look_ok, approved). "
           "docs/blender-build-plan.md.", "monsters": plan}, open(f"{MF}/data/build_plan.json", "w"), indent=1)
# the srd-built source: the SRD records of every built monster (the viewer and forge.py read it like any registry)
built = [dict(r, source="srd-built", **({"body_plan": BUILT_PLAN[r["id"]][0], "rig_template": BUILT_PLAN[r["id"]][1]} if r["id"] in BUILT_PLAN else {}))
         for r in recs if plan[r["id"]]["status"] != "todo"]
json.dump({"source": "srd-built", "license": "CC-BY-4.0 (System Reference Document 5.2.1, Wizards of the Coast); models "
           "built in Blender by tools/build/", "count": len(built), "body_plans": sorted({r["body_plan"] for r in built}),
           "monsters": built}, open(f"{MF}/data/registry/srd-built.json", "w"), indent=1)

WAVES = {1: "Pilots (one per new kit, same six as the AI pilots, for side-by-side)",
         2: "Dragons (one parametric kit)", 3: "People and giants (humanoid kit exists)",
         4: "Quadrupeds (beasts, monstrous quadrupeds, winged quadrupeds, centauroids)",
         5: "Monstrous bipeds (undead, fiends, fey, constructs, lycanthropes, winged bipeds)",
         6: "Birds, theropods, arthropods, serpents and tails, sea creatures",
         7: "Tentacles, oozes, spirits and elementals, plants and objects, swarms, one-offs"}
out = []
for w in sorted(WAVES):
    ids = [k for k, v in plan.items() if v["wave"] == w]
    out.append(f"### Wave {w}: {WAVES[w]} ({len(ids)})\n")
    bykit = collections.defaultdict(list)
    for k in ids:
        v = plan[k]
        tag = k + (" (+" + ",".join(v["modules"]) + ")" if v["modules"] else "") + (f" [{v['note']}]" if v["note"] else "")
        bykit[v["kit"]].append(tag)
    for kit, lst in sorted(bykit.items(), key=lambda x: -len(x[1])):
        out.append(f"- **{kit}** ({len(lst)}): " + ", ".join(lst))
    out.append("")
print("\n".join(out))
c = collections.Counter(v["wave"] for v in plan.values()); print(sorted(c.items()), sum(c.values()))
print(collections.Counter(v["kit"] for v in plan.values()).most_common())
