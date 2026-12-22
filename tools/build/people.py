"""The SRD's people (the human NPCs: commoner to archmage) as settings of tools/build/humanoid.py + outfit.py.

A recipe is two lines:   from people import make;  build, LOOK = make("knight")
Each entry: `look` (the description), `body` (humanoid.Body settings), `skin`, `eye`, `hair` (style, colour) or None,
`beard` (length, colour) or None, `mats` (name -> material spec) and `wear`: garments in order, innermost first,
each (outfit function, material name, settings). Weapons and shields are runtime props (data/registry/props.json).
"""
import numpy as np
import kit as K
from humanoid import Body
import outfit as O

SKINS = {"fair": (0.42, 0.26, 0.19), "tan": (0.33, 0.19, 0.12), "olive": (0.3, 0.2, 0.12), "brown": (0.17, 0.09, 0.055),
         "dark": (0.08, 0.045, 0.03), "pale": (0.48, 0.33, 0.27), "ruddy": (0.4, 0.21, 0.15)}
HAIR = {"black": (0.012, 0.01, 0.009), "brown": (0.05, 0.028, 0.014), "auburn": (0.11, 0.035, 0.012), "blond": (0.3, 0.2, 0.08),
        "grey": (0.25, 0.24, 0.23), "white": (0.6, 0.58, 0.55), "red": (0.18, 0.04, 0.01)}

# shared outfit pieces
PEASANT = [("shirt", "linen", dict(sleeves="long", hem=None)), ("trousers", "wool", {}), ("boots", "leather", dict(top=None)),
           ("belt", "leather", dict(buckle="iron"))]


def _leather_armour(extra=()):
    return [("shirt", "linen", dict(sleeves="long")), ("trousers", "wool", {}), ("boots", "leather", {}),
            ("shirt", "hide", dict(sleeves="none", off=0.024, hem=None, folds=0.0)), ("bracers", "hide", dict(straps="dark")),
            ("belt", "dark", dict(buckle="iron", pouch="dark"))] + list(extra)


PEOPLE = {
    "commoner": dict(look="a farmer in a rough undyed linen shirt with rolled sleeves, brown wool trousers, a leather belt "
                          "and worn boots; weathered, plain, unarmed (a club at most)",
                     body=dict(height=1.74, bulk=1.0), skin="tan", eye=(0.2, 0.12, 0.05), hair=("short", "brown"), beard=(0.4, "brown"),
                     mats={"linen": ("cloth", (0.42, 0.36, 0.26)), "wool": ("cloth", (0.12, 0.08, 0.05)), "leather": ("leather", (0.09, 0.05, 0.025)),
                           "iron": ("metal", (0.25, 0.25, 0.26))},
                     wear=PEASANT),
    "bandit": dict(look="a lean outlaw in a stained shirt, a studded leather jerkin, a dark hood, wrapped bracers, a red "
                        "scarf at the neck, patched trousers and high boots; scimitar and light crossbow are props",
                   body=dict(height=1.76, bulk=0.92, waist=0.92, jaw=1.05, cheek=0.9), skin="olive", eye=(0.15, 0.09, 0.04), hair=("short", "black"), beard=(0.3, "black"),
                   mats={"linen": ("cloth", (0.3, 0.27, 0.2)), "wool": ("cloth", (0.08, 0.07, 0.06)), "leather": ("leather", (0.06, 0.035, 0.02)),
                         "hide": ("leather", (0.1, 0.055, 0.028)), "dark": ("leather", (0.03, 0.02, 0.014)), "iron": ("metal", (0.22, 0.22, 0.23)),
                         "hood": ("cloth", (0.06, 0.06, 0.055)), "red": ("cloth", (0.3, 0.03, 0.02))},
                   wear=_leather_armour([("hood", "hood", {})])),
    "bandit-captain": dict(look="a swaggering outlaw chief: a fine but battered red coat over a studded brigandine, a wide "
                                "belt with a brass buckle, a baldric, tall cuffed boots, gloves, long dark hair and a short beard",
                           body=dict(height=1.8, bulk=1.05, shoulders=1.06, jaw=1.1), skin="tan", eye=(0.12, 0.07, 0.03), hair=("long", "black"), beard=(0.6, "black"),
                           mats={"linen": ("cloth", (0.5, 0.46, 0.38)), "wool": ("cloth", (0.05, 0.045, 0.04)), "leather": ("leather", (0.05, 0.03, 0.018)),
                                 "hide": ("leather", (0.12, 0.06, 0.03)), "dark": ("leather", (0.03, 0.02, 0.014)), "iron": ("metal", (0.25, 0.24, 0.22)),
                                 "coat": ("cloth", (0.28, 0.03, 0.025)), "brass": ("metal", (0.55, 0.38, 0.14))},
                           wear=[("shirt", "linen", dict(sleeves="long")), ("trousers", "wool", {}), ("boots", "leather", dict(sole="dark")),
                                 ("shirt", "hide", dict(sleeves="none", off=0.022, folds=0.0)),
                                 ("shirt", "coat", dict(sleeves="long", off=0.03, hem=None, neck=-0.02)),
                                 ("skirt", "coat", dict(z1="knee", arc=(20, 160), loose=0.85, flare=0.07)),
                                 ("belt", "dark", dict(buckle="brass", pouch="dark")), ("baldric", "dark", {}), ("gloves", "dark", {})]),
    "guard": dict(look="a town guard in a padded blue gambeson under a mail shirt, a blue tabard with a pale trim, an iron "
                       "skullcap with a nasal bar, leather belt, gloves and boots; spear is a prop",
                  body=dict(height=1.78, bulk=1.08, shoulders=1.05), skin="fair", eye=(0.15, 0.25, 0.35), hair=("short", "brown"), beard=None,
                  mats={"gambeson": ("cloth", (0.16, 0.14, 0.11)), "wool": ("cloth", (0.07, 0.06, 0.05)), "leather": ("leather", (0.07, 0.04, 0.02)),
                        "mail": ("mail", (0.3, 0.3, 0.31)), "iron": ("metal", (0.28, 0.28, 0.3)), "tabard": ("cloth", (0.03, 0.06, 0.2)),
                        "trim": ("cloth", (0.6, 0.55, 0.4))},
                  wear=[("shirt", "gambeson", dict(sleeves="long", hem=None, off=0.016)), ("trousers", "wool", {}), ("boots", "leather", {}),
                        ("shirt", "mail", dict(sleeves="short", off=0.026, hem=None, folds=0.0)),
                        ("tabard", "tabard", dict(trim="trim")), ("belt", "leather", dict(buckle="iron")), ("gloves", "leather", {}),
                        ("helmet", "iron", dict(style="cap"))]),
    "guard-captain": dict(look="a veteran watch captain: a steel breastplate and pauldrons over mail and a blue gambeson, "
                                "greaves, a short blue cloak, an open-faced helm, grey hair and a trimmed beard",
                          body=dict(height=1.8, bulk=1.12, shoulders=1.08, jaw=1.08), skin="ruddy", eye=(0.2, 0.25, 0.3), hair=("short", "grey"), beard=(0.5, "grey"),
                          mats={"gambeson": ("cloth", (0.03, 0.06, 0.18)), "wool": ("cloth", (0.06, 0.05, 0.045)), "leather": ("leather", (0.06, 0.035, 0.02)),
                                "mail": ("mail", (0.3, 0.3, 0.31)), "steel": ("metal", (0.55, 0.56, 0.58)), "cloak": ("cloth", (0.03, 0.05, 0.17)),
                                "brass": ("metal", (0.55, 0.38, 0.14))},
                          wear=[("shirt", "gambeson", dict(sleeves="long")), ("trousers", "wool", {}), ("boots", "leather", {}),
                                ("shirt", "mail", dict(sleeves="elbow", off=0.024, hem=None, folds=0.0)), ("skirt", "mail", dict(z1="midthigh", loose=0.8)),
                                ("breastplate", "steel", {}), ("pauldrons", "steel", dict(trim="brass")), ("greaves", "steel", {}),
                                ("belt", "leather", dict(buckle="brass")), ("cloak", "cloak", dict(z1="knee")), ("gloves", "leather", {}),
                                ("helmet", "steel", dict(style="full", trim="brass"))]),
    "knight": dict(look="a knight in full plate: polished steel breastplate, layered pauldrons, plate bracers and greaves "
                        "over mail and a padded arming coat, a white surcoat with a red cross trim, a long red cloak, an "
                        "open helm; sword and shield are props",
                   body=dict(height=1.85, bulk=1.15, shoulders=1.12, jaw=1.1, chin=1.1), skin="fair", eye=(0.12, 0.2, 0.3), hair=("short", "blond"), beard=None,
                   mats={"gambeson": ("cloth", (0.2, 0.17, 0.13)), "wool": ("cloth", (0.05, 0.045, 0.04)), "leather": ("leather", (0.05, 0.03, 0.018)),
                         "mail": ("mail", (0.32, 0.32, 0.33)), "steel": ("metal", (0.62, 0.63, 0.66)), "surcoat": ("cloth", (0.62, 0.6, 0.55)),
                         "red": ("cloth", (0.32, 0.02, 0.02)), "brass": ("metal", (0.6, 0.42, 0.15))},
                   wear=[("shirt", "gambeson", dict(sleeves="long")), ("trousers", "mail", {}), ("boots", "leather", {}),
                         ("shirt", "mail", dict(sleeves="long", off=0.024, hem=None, folds=0.0)),
                         ("breastplate", "steel", {}), ("pauldrons", "steel", dict(trim="brass", lames=3, size=1.1)),
                         ("bracers", "steel", dict(off=0.018)), ("greaves", "steel", {}), ("gloves", "steel", dict(off=0.008)),
                         ("tabard", "surcoat", dict(trim="red")), ("belt", "leather", dict(buckle="brass")),
                         ("cloak", "red", {}), ("helmet", "steel", dict(style="full", trim="brass"))]),
    "mage": dict(look="a scholar-wizard in a deep blue hooded robe with silver trim, a rope belt with pouches, soft boots, "
                      "long brown hair and a neat beard; staff is a prop",
                 body=dict(height=1.76, bulk=0.88, shoulders=0.94), skin="fair", eye=(0.2, 0.3, 0.25), hair=("long", "brown"), beard=(0.8, "brown"),
                 mats={"robe": ("cloth", (0.03, 0.04, 0.16)), "trim": ("cloth", (0.5, 0.5, 0.52)), "leather": ("leather", (0.06, 0.04, 0.025)),
                       "rope": ("cloth", (0.35, 0.28, 0.16))},
                 wear=[("boots", "leather", dict(top="shin")), ("shirt", "robe", dict(sleeves="long", off=0.02, hem=None)),
                       ("skirt", "robe", dict(z1="ankle", loose=0.82, flare=0.09, folds=18, trim="trim")), ("belt", "rope", dict(width=0.025, pouch="leather")),
                       ("hood", "robe", {})]),
    "archmage": dict(look="an aged archmage in layered robes: a crimson outer robe with gold trim over a black under-robe, a "
                          "high collar, a long white beard and long white hair, a gold-buckled sash; staff is a prop",
                     body=dict(height=1.78, bulk=0.85, shoulders=0.92, cheek=0.85, brow=1.1), skin="pale", eye=(0.3, 0.3, 0.32), hair=("long", "white"), beard=(1.6, "white"),
                     mats={"robe": ("cloth", (0.2, 0.015, 0.02)), "under": ("cloth", (0.015, 0.014, 0.016)), "gold": ("metal", (0.75, 0.55, 0.18)),
                           "leather": ("leather", (0.04, 0.025, 0.015)), "sash": ("cloth", (0.5, 0.36, 0.08))},
                     wear=[("boots", "leather", dict(top="shin")), ("shirt", "under", dict(sleeves="long", hem=None)),
                           ("skirt", "under", dict(z1="ankle", loose=0.78, flare=0.06, off=0.02)),
                           ("shirt", "robe", dict(sleeves="long", off=0.03, hem=None, neck=0.03)),
                           ("skirt", "robe", dict(z1="ankle", loose=0.9, flare=0.12, arc=(-60, 240), off=0.04, folds=14, trim="gold")),
                           ("belt", "sash", dict(buckle="gold", width=0.07))]),
    "priest-acolyte": dict(look="a young acolyte in a plain grey-white cassock with a rope belt and sandal-like soft shoes, "
                                "short hair, a holy symbol on a cord",
                           body=dict(height=1.7, bulk=0.9), skin="tan", eye=(0.15, 0.1, 0.05), hair=("short", "brown"), beard=None,
                           mats={"robe": ("cloth", (0.45, 0.43, 0.38)), "rope": ("cloth", (0.3, 0.24, 0.14)), "leather": ("leather", (0.08, 0.05, 0.03))},
                           wear=[("boots", "leather", dict(top="ankle")), ("shirt", "robe", dict(sleeves="long", hem=None, off=0.018)),
                                 ("skirt", "robe", dict(z1="ankle", loose=0.8, flare=0.07)), ("belt", "rope", dict(width=0.022))]),
    "priest": dict(look="a temple priest in white vestments with a gold-trimmed stole/tabard, a mail shirt beneath, a broad "
                        "belt, a shaved head and a grey beard; mace and holy symbol are props",
                   body=dict(height=1.78, bulk=1.05), skin="brown", eye=(0.1, 0.06, 0.03), hair=None, beard=(0.6, "grey"),
                   mats={"robe": ("cloth", (0.62, 0.6, 0.55)), "stole": ("cloth", (0.5, 0.34, 0.06)), "mail": ("mail", (0.3, 0.3, 0.31)),
                         "leather": ("leather", (0.06, 0.035, 0.02)), "gold": ("metal", (0.75, 0.55, 0.18))},
                   wear=[("boots", "leather", {}), ("shirt", "mail", dict(sleeves="elbow", hem=None, off=0.016, folds=0.0)),
                         ("shirt", "robe", dict(sleeves="long", off=0.03, hem=None)), ("skirt", "robe", dict(z1="ankle", loose=0.84, flare=0.08, trim="gold")),
                         ("tabard", "stole", dict(width=34, z1="shin", trim="gold")), ("belt", "leather", dict(buckle="gold"))]),
    "scout": dict(look="a ranger in a hooded forest-green cloak, a brown leather jerkin, bracers, a quiver strap across the "
                       "chest, wool trousers and soft high boots; longbow and shortsword are props",
                  body=dict(height=1.76, bulk=0.92), skin="tan", eye=(0.15, 0.2, 0.1), hair=("ponytail", "auburn"), beard=None,
                  mats={"linen": ("cloth", (0.28, 0.26, 0.2)), "wool": ("cloth", (0.09, 0.08, 0.05)), "leather": ("leather", (0.06, 0.04, 0.02)),
                        "hide": ("leather", (0.11, 0.065, 0.03)), "dark": ("leather", (0.035, 0.022, 0.014)), "iron": ("metal", (0.25, 0.25, 0.26)),
                        "cloak": ("cloth", (0.04, 0.08, 0.03))},
                  wear=_leather_armour([("baldric", "dark", dict(left=False)), ("cloak", "cloak", {}), ("hood", "cloak", {})])),
    "spy": dict(look="a nondescript agent in a dark grey doublet with high collar, a short charcoal cloak, black gloves, "
                     "slim trousers and soft boots, neat dark hair",
                body=dict(height=1.74, bulk=0.9, cheek=0.9), skin="olive", eye=(0.1, 0.07, 0.04), hair=("short", "black"), beard=None,
                mats={"doublet": ("cloth", (0.06, 0.06, 0.065)), "wool": ("cloth", (0.025, 0.025, 0.03)), "leather": ("leather", (0.02, 0.016, 0.014)),
                      "cloak": ("cloth", (0.035, 0.035, 0.04)), "iron": ("metal", (0.3, 0.3, 0.32))},
                wear=[("shirt", "doublet", dict(sleeves="long", hem=None, neck=0.03)), ("trousers", "wool", {}), ("boots", "leather", dict(top="knee")),
                      ("belt", "leather", dict(buckle="iron", pouch="leather")), ("gloves", "leather", {}), ("cloak", "cloak", dict(z1="hip"))]),
    "assassin": dict(look="a killer in close-fitting black leather: a hooded jerkin, a face wrap, wrapped bracers, crossed "
                          "belts with small pouches, soft boots, black gloves",
                     body=dict(height=1.76, bulk=0.9), skin="pale", eye=(0.25, 0.28, 0.3), hair=("short", "black"), beard=None,
                     mats={"linen": ("cloth", (0.02, 0.02, 0.022)), "wool": ("cloth", (0.02, 0.02, 0.022)), "leather": ("leather", (0.015, 0.014, 0.014)),
                           "hide": ("leather", (0.025, 0.022, 0.02)), "dark": ("leather", (0.012, 0.01, 0.01)), "iron": ("metal", (0.2, 0.2, 0.21))},
                     wear=_leather_armour([("baldric", "dark", {}), ("baldric", "dark", dict(left=False)), ("gloves", "leather", {}), ("hood", "linen", {})])),
    "noble": dict(look="a wealthy aristocrat in a rich purple brocade doublet with gold buttons and trim, a short fur-trimmed "
                       "cape, fine hose, polished tall boots and gloves, styled hair",
                  body=dict(height=1.78, bulk=0.95, belly=0.3), skin="fair", eye=(0.15, 0.2, 0.3), hair=("short", "auburn"), beard=(0.3, "auburn"),
                  mats={"doublet": ("cloth", (0.16, 0.03, 0.18)), "hose": ("cloth", (0.06, 0.05, 0.05)), "leather": ("leather", (0.03, 0.02, 0.016)),
                        "gold": ("metal", (0.75, 0.55, 0.18)), "cape": ("cloth", (0.1, 0.015, 0.12))},
                  wear=[("trousers", "hose", dict(off=0.008)), ("boots", "leather", dict(top="knee", sole="gold")),
                        ("shirt", "doublet", dict(sleeves="long", hem=None, off=0.018)), ("skirt", "doublet", dict(z1="midthigh", loose=0.8, flare=0.04)),
                        ("belt", "leather", dict(buckle="gold")), ("gloves", "leather", {}), ("cloak", "cape", dict(z1="hip"))]),
    "tough": dict(look="a hulking street thug in a sleeveless leather vest over bare arms, a stained shirt, heavy belt, "
                       "rough trousers and boots, a shaved head and stubble",
                  body=dict(height=1.84, bulk=1.3, shoulders=1.15, neck=1.15, jaw=1.15, brow=1.2, belly=0.3), skin="ruddy", eye=(0.12, 0.08, 0.04), hair=None, beard=(0.15, "brown"),
                  mats={"wool": ("cloth", (0.07, 0.06, 0.045)), "leather": ("leather", (0.05, 0.03, 0.018)), "hide": ("leather", (0.09, 0.05, 0.025)),
                        "iron": ("metal", (0.25, 0.25, 0.26))},
                  wear=[("trousers", "wool", {}), ("boots", "leather", {}), ("shirt", "hide", dict(sleeves="none", off=0.016, hem=None)),
                        ("belt", "leather", dict(buckle="iron", width=0.065)), ("bracers", "leather", {})]),
    "tough-boss": dict(look="a gang boss: a heavy studded leather coat over a mail vest, spiked iron pauldron straps, a wide "
                            "belt, scarred bare head and a thick beard",
                       body=dict(height=1.86, bulk=1.35, shoulders=1.18, neck=1.2, jaw=1.18, brow=1.25, belly=0.35), skin="brown", eye=(0.1, 0.06, 0.03), hair=None, beard=(0.7, "black"),
                       mats={"wool": ("cloth", (0.05, 0.045, 0.04)), "leather": ("leather", (0.04, 0.025, 0.016)), "hide": ("leather", (0.08, 0.045, 0.022)),
                             "iron": ("metal", (0.25, 0.25, 0.26)), "mail": ("mail", (0.28, 0.28, 0.29))},
                       wear=[("trousers", "wool", {}), ("boots", "leather", dict(sole="iron")), ("shirt", "mail", dict(sleeves="none", hem=None, folds=0.0)),
                             ("shirt", "hide", dict(sleeves="elbow", off=0.026, hem=None)), ("skirt", "hide", dict(z1="knee", arc=(20, 160), loose=0.85)),
                             ("pauldrons", "iron", dict(lames=1)), ("belt", "leather", dict(buckle="iron", width=0.07)), ("bracers", "iron", dict(straps="leather"))]),
    "pirate": dict(look="a sailor-pirate in a loose striped shirt, a red sash, a leather vest, wide canvas trousers tucked "
                        "into boots, a headscarf and a short beard",
                   body=dict(height=1.76, bulk=1.0), skin="tan", eye=(0.12, 0.08, 0.04), hair=("short", "black"), beard=(0.4, "black"),
                   mats={"linen": ("cloth", (0.5, 0.47, 0.4)), "canvas": ("cloth", (0.2, 0.18, 0.13)), "leather": ("leather", (0.06, 0.035, 0.02)),
                         "sash": ("cloth", (0.32, 0.03, 0.02)), "scarf": ("cloth", (0.05, 0.08, 0.2)), "iron": ("metal", (0.25, 0.25, 0.26))},
                   wear=[("shirt", "linen", dict(sleeves="long", off=0.016)), ("trousers", "canvas", dict(off=0.022)), ("boots", "leather", {}),
                         ("shirt", "leather", dict(sleeves="none", off=0.024, hem=None, folds=0.0)), ("belt", "sash", dict(width=0.08)),
                         ("helmet", "scarf", dict(style="cap", off=0.012))]),
    "pirate-captain": dict(look="a pirate captain in a long crimson frock coat with gold trim and cuffs over a white shirt "
                                "and dark waistcoat, a broad baldric, tall cuffed boots, long black hair and beard",
                           body=dict(height=1.82, bulk=1.05, shoulders=1.06), skin="olive", eye=(0.1, 0.06, 0.03), hair=("long", "black"), beard=(0.7, "black"),
                           mats={"linen": ("cloth", (0.6, 0.58, 0.52)), "wool": ("cloth", (0.03, 0.03, 0.035)), "leather": ("leather", (0.035, 0.022, 0.015)),
                                 "coat": ("cloth", (0.3, 0.02, 0.025)), "gold": ("metal", (0.75, 0.55, 0.18)), "vest": ("cloth", (0.04, 0.035, 0.04))},
                           wear=[("shirt", "linen", dict(sleeves="long")), ("trousers", "wool", {}), ("boots", "leather", dict(top="knee", sole="leather")),
                                 ("shirt", "vest", dict(sleeves="none", off=0.02, hem=None)),
                                 ("shirt", "coat", dict(sleeves="long", off=0.032, hem=None)),
                                 ("skirt", "coat", dict(z1="knee", arc=(15, 165), loose=0.88, flare=0.08, off=0.04)),
                                 ("belt", "leather", dict(buckle="gold")), ("baldric", "leather", {}), ("gloves", "leather", {})]),
    "berserker": dict(look="a wild northern warrior: bare-chested and tattooed under a heavy wolf-pelt cloak, fur-wrapped "
                           "legs, leather kilt and belt, iron arm rings, braided red hair and a wild beard; greataxe is a prop",
                      body=dict(height=1.9, bulk=1.3, shoulders=1.18, neck=1.15, jaw=1.12, brow=1.2), skin="ruddy", eye=(0.2, 0.3, 0.35), hair=("wild", "red"), beard=(1.0, "red"),
                      mats={"wool": ("cloth", (0.08, 0.06, 0.04)), "leather": ("leather", (0.07, 0.04, 0.02)), "fur": ("cloth", (0.12, 0.1, 0.08)),
                            "iron": ("metal", (0.28, 0.27, 0.26))},
                      wear=[("trousers", "wool", {}), ("boots", "fur", dict(top="knee", off=0.024)), ("skirt", "leather", dict(z1="midthigh", loose=0.82, hem_ragged=0.05)),
                            ("belt", "leather", dict(buckle="iron", width=0.07)), ("bracers", "iron", {}), ("cloak", "fur", dict(z1="knee", off=0.07))]),
    "gladiator": dict(look="an arena champion: bare muscular torso, a single segmented steel manica on the sword arm, a "
                           "leather shoulder guard, a broad belt over a red loin skirt with studded leather strips, greaves "
                           "and sandal boots, a crested helm",
                      body=dict(height=1.84, bulk=1.25, shoulders=1.15, waist=0.95, jaw=1.12), skin="brown", eye=(0.1, 0.06, 0.03), hair=("short", "black"), beard=(0.2, "black"),
                      mats={"red": ("cloth", (0.3, 0.025, 0.02)), "leather": ("leather", (0.08, 0.045, 0.022)), "steel": ("metal", (0.55, 0.55, 0.57)),
                            "brass": ("metal", (0.6, 0.42, 0.15))},
                      wear=[("skirt", "red", dict(z1="midthigh", loose=0.78)), ("skirt", "leather", dict(z1="midthigh", loose=0.86, off=0.034, ripple=0.0, folds=24, hem_ragged=0.0)),
                            ("belt", "leather", dict(buckle="brass", width=0.09)), ("greaves", "steel", {}), ("boots", "leather", dict(top="ankle")),
                            ("bracers", "steel", dict(off=0.02)), ("pauldrons", "leather", dict(lames=2)), ("helmet", "steel", dict(style="full", trim="brass"))]),
    "warrior-infantry": dict(look="a common soldier in a quilted ochre gambeson, a mail shirt, an iron kettle-style cap, a "
                                  "leather belt and boots; spear and shield are props",
                             body=dict(height=1.76, bulk=1.05), skin="fair", eye=(0.15, 0.12, 0.08), hair=("short", "brown"), beard=(0.2, "brown"),
                             mats={"gambeson": ("cloth", (0.3, 0.22, 0.1)), "wool": ("cloth", (0.07, 0.065, 0.05)), "leather": ("leather", (0.07, 0.04, 0.02)),
                                   "mail": ("mail", (0.3, 0.3, 0.31)), "iron": ("metal", (0.3, 0.3, 0.31))},
                             wear=[("shirt", "gambeson", dict(sleeves="long", hem=None, off=0.018)), ("skirt", "gambeson", dict(z1="midthigh", loose=0.8)),
                                   ("trousers", "wool", {}), ("boots", "leather", {}), ("shirt", "mail", dict(sleeves="short", off=0.03, hem=None, folds=0.0)),
                                   ("belt", "leather", dict(buckle="iron")), ("helmet", "iron", dict(style="cap"))]),
    "warrior-veteran": dict(look="a scarred veteran in half-plate: a steel breastplate, pauldrons and greaves over mail and a "
                                 "dark red gambeson, worn leather gloves, a grey beard and cropped grey hair",
                            body=dict(height=1.8, bulk=1.15, shoulders=1.1, jaw=1.1, brow=1.15), skin="tan", eye=(0.15, 0.15, 0.12), hair=("short", "grey"), beard=(0.4, "grey"),
                            mats={"gambeson": ("cloth", (0.15, 0.03, 0.025)), "wool": ("cloth", (0.05, 0.045, 0.04)), "leather": ("leather", (0.05, 0.03, 0.018)),
                                  "mail": ("mail", (0.3, 0.3, 0.31)), "steel": ("metal", (0.45, 0.45, 0.47)), "brass": ("metal", (0.5, 0.36, 0.14))},
                            wear=[("shirt", "gambeson", dict(sleeves="long")), ("trousers", "wool", {}), ("boots", "leather", {}),
                                  ("shirt", "mail", dict(sleeves="elbow", off=0.024, hem=None, folds=0.0)), ("skirt", "mail", dict(z1="midthigh", loose=0.8)),
                                  ("breastplate", "steel", {}), ("pauldrons", "steel", dict(trim="brass")), ("greaves", "steel", {}),
                                  ("belt", "leather", dict(buckle="brass")), ("gloves", "leather", {})]),
    "druid": dict(look="a druid in layered green and brown robes, a hide mantle, a belt of braided cord with pouches and a "
                       "sickle loop, bare feet wrapped in leather, long braided grey-brown hair and beard; staff is a prop",
                  body=dict(height=1.74, bulk=0.92), skin="tan", eye=(0.15, 0.25, 0.1), hair=("long", "grey"), beard=(1.1, "grey"),
                  mats={"robe": ("cloth", (0.05, 0.09, 0.035)), "under": ("cloth", (0.12, 0.08, 0.045)), "hide": ("leather", (0.12, 0.08, 0.045)),
                        "cord": ("cloth", (0.3, 0.24, 0.13)), "leather": ("leather", (0.07, 0.045, 0.025))},
                  wear=[("boots", "leather", dict(top="ankle")), ("shirt", "under", dict(sleeves="long", hem=None)),
                        ("skirt", "robe", dict(z1="ankle", loose=0.84, flare=0.09, hem_ragged=0.06)),
                        ("shirt", "robe", dict(sleeves="elbow", off=0.026, hem=None)), ("hood", "hide", dict(off=0.04)),
                        ("belt", "cord", dict(width=0.025, pouch="leather"))]),
    "cultist": dict(look="a cult initiate in a ragged dark red hooded robe with a black rope belt, bare hands, soft shoes; "
                         "a dagger is a prop",
                    body=dict(height=1.74, bulk=0.9, cheek=0.85), skin="pale", eye=(0.15, 0.12, 0.1), hair=("short", "black"), beard=None,
                    mats={"robe": ("cloth", (0.16, 0.015, 0.015)), "rope": ("cloth", (0.02, 0.02, 0.02)), "leather": ("leather", (0.04, 0.025, 0.015))},
                    wear=[("boots", "leather", dict(top="ankle")), ("shirt", "robe", dict(sleeves="long", hem=None, off=0.02)),
                          ("skirt", "robe", dict(z1="ankle", loose=0.82, flare=0.08, hem_ragged=0.05)), ("belt", "rope", dict(width=0.022)),
                          ("hood", "robe", dict(peak=0.07))]),
    "cultist-fanatic": dict(look="a cult leader in black robes over a crimson tabard with a gold sigil trim, a hood with a "
                                 "tall peak, a leather belt with a gold buckle, bracers",
                            body=dict(height=1.78, bulk=0.95), skin="pale", eye=(0.3, 0.05, 0.03), hair=("short", "black"), beard=(0.3, "black"),
                            mats={"robe": ("cloth", (0.015, 0.014, 0.016)), "tabard": ("cloth", (0.2, 0.015, 0.015)), "gold": ("metal", (0.75, 0.55, 0.18)),
                                  "leather": ("leather", (0.03, 0.02, 0.014))},
                            wear=[("boots", "leather", dict(top="ankle")), ("shirt", "robe", dict(sleeves="long", hem=None, off=0.02)),
                                  ("skirt", "robe", dict(z1="ankle", loose=0.84, flare=0.1, hem_ragged=0.03)),
                                  ("tabard", "tabard", dict(width=40, z1="shin", trim="gold")), ("belt", "leather", dict(buckle="gold")),
                                  ("bracers", "leather", {}), ("hood", "robe", dict(peak=0.1))]),
}


def _mat(name, spec):
    kind, col = spec[0], spec[1]
    if kind == "cloth":
        return K.cloth(name, col)
    if kind == "leather":
        return K.leather(name, col)
    if kind == "metal":
        return K.metal(name, col, 0.32, scratches=0.3)
    if kind == "mail":
        return K.scales(name, col, tuple(c * 0.25 for c in col), size=140.0, metal=0.9, rough=0.42)
    raise ValueError(kind)


def _z(B, v):
    if not isinstance(v, str):
        return v
    return {"ankle": B.ANK[2] + 0.08, "shin": B.ANK[2] + 0.2, "knee": B.KNEE[2] - 0.02, "midthigh": (B.KNEE[2] + B.T) / 2,
            "hip": B.T - 0.02}[v]


def make(mid):
    E = PEOPLE[mid]
    look = f"{mid.replace('-', ' ').capitalize()} (SRD 5.2.1), built in Blender: {E['look']}."

    def build(fast):
        pre = "".join(w[0].upper() for w in mid.split("-"))[:3] + "_"
        B = Body(pre[:-1], fast=fast, **E["body"])
        M = {k: _mat(pre + k, v) for k, v in E["mats"].items()}
        skin = K.skin(pre + "Skin", SKINS[E["skin"]], scale=K.SCALE)
        eye = K.eye(pre + "Eye", E["eye"])
        arm = K.armature(pre + "Rig", B.bones())
        B.build(arm, skin, eye)
        if E.get("hair"):
            style = E["hair"][0]
            if any(w[0] == "hood" for w in E["wear"]) and style in ("long", "wild", "ponytail"):
                style = "short"                                    # under a hood
            O.hair(B, arm, K.hair(pre + "Hair", HAIR[E["hair"][1]]), pre + "Hair", style=style)
        if E.get("beard"):
            O.beard(B, arm, K.hair(pre + "Beard", HAIR[E["beard"][1]]), pre + "Beard", length=E["beard"][0])
        for i, (fn, mat, kw) in enumerate(E["wear"]):
            kw = dict(kw)
            for k in ("z1", "top", "hem", "bottom"):
                if k in kw:
                    kw[k] = _z(B, kw[k])
            for k in ("trim", "buckle", "pouch", "straps", "sole", "lining"):
                if k in kw and isinstance(kw[k], str):
                    kw[k] = M[kw[k]]
            getattr(O, fn)(B, arm, M[mat], f"{pre}{i:02d}_{fn}", **kw)
        return arm
    return build, look
