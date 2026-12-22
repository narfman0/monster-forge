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

SKINS = {"fair": (0.33, 0.19, 0.13), "tan": (0.27, 0.15, 0.09), "olive": (0.24, 0.15, 0.09), "brown": (0.15, 0.08, 0.048),
         "dark": (0.07, 0.04, 0.028), "pale": (0.34, 0.22, 0.17), "ruddy": (0.32, 0.16, 0.11)}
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
                                ("shirt", "mail", dict(sleeves="elbow", off=0.024, hem=None, folds=0.0)), ("skirt", "mail", dict(z1="midthigh", loose=0.74, flare=0.02, ripple=0.004)),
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
                                  ("shirt", "mail", dict(sleeves="elbow", off=0.024, hem=None, folds=0.0)), ("skirt", "mail", dict(z1="midthigh", loose=0.74, flare=0.02, ripple=0.004)),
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

# ---------------------------------------------------------------------------- monstrous people on the same body
def _giant(look, height, skin, hair, beard, mats, wear, **body):
    b = dict(height=height, bulk=1.35, shoulders=1.12, neck=1.15, jaw=1.15, brow=1.2, nose=1.15, hands=1.1, feet=1.1)
    b.update(body)
    return dict(look=look, body=b, skin=skin, eye=(0.12, 0.1, 0.06), hair=hair, beard=beard, mats=mats, wear=wear)


FOLK = {
    "hill-giant": _giant("a 5 m brutish giant: pot-bellied, slouched, dirty ruddy skin, a crude hide tunic and fur loincloth "
                         "tied with rope, bare feet, a shock of greasy brown hair and patchy beard; a club is a prop",
                         4.9, (0.3, 0.16, 0.1), ("wild", "brown"), (0.4, "brown"),
                         {"hide": ("leather", (0.12, 0.08, 0.05)), "fur": ("cloth", (0.1, 0.075, 0.05)), "rope": ("cloth", (0.25, 0.2, 0.12))},
                         [("shirt", "hide", dict(sleeves="none", hem=None, off=0.02, folds=0.006)),
                          ("skirt", "fur", dict(z1="midthigh", loose=0.82, hem_ragged=0.06)), ("belt", "rope", dict(width=0.03))],
                         belly=1.0, bulk=1.5, legs=0.9, brow=1.35, nose=1.3),
    "stone-giant": _giant("a lean, stony-grey giant 5.5 m tall: hairless, skin like smooth granite with dark veining, deep-set "
                          "black eyes, a simple leather kilt and wide belt, wrapped forearms",
                          5.5, (0.2, 0.2, 0.19), None, None,
                          {"leather": ("leather", (0.09, 0.07, 0.05)), "wrap": ("cloth", (0.18, 0.16, 0.13)), "iron": ("metal", (0.25, 0.25, 0.26))},
                          [("skirt", "leather", dict(z1="knee", loose=0.8, folds=10)), ("belt", "leather", dict(buckle="iron", width=0.08)),
                           ("bracers", "wrap", {})],
                          bulk=1.25, brow=1.4, cheek=0.85, jaw=1.25),
    "frost-giant": _giant("a 6.4 m giant with pale blue-white skin, braided icy-white hair and beard, a mail shirt over furs, "
                          "a fur cloak, iron bracers and boots of hide; a greataxe is a prop",
                          6.4, (0.36, 0.42, 0.5), ("long", (0.7, 0.75, 0.8)), (1.2, (0.7, 0.75, 0.8)),
                          {"fur": ("cloth", (0.35, 0.32, 0.28)), "mail": ("mail", (0.3, 0.32, 0.35)), "hide": ("leather", (0.12, 0.09, 0.06)),
                           "iron": ("metal", (0.3, 0.32, 0.35)), "leather": ("leather", (0.06, 0.04, 0.025))},
                          [("trousers", "fur", dict(off=0.02)), ("boots", "hide", dict(top="knee", off=0.022)),
                           ("shirt", "mail", dict(sleeves="short", hem=None, folds=0.0)), ("skirt", "mail", dict(z1="midthigh", loose=0.74, flare=0.02, ripple=0.004)),
                           ("belt", "leather", dict(buckle="iron", width=0.08)), ("bracers", "iron", {}), ("cloak", "fur", dict(z1="knee", off=0.07))]),
    "fire-giant": _giant("a 5.5 m giant with coal-black skin, a flame-orange beard and hair like fire, wearing heavy blackened "
                         "steel plate with brass trim; a greatsword is a prop",
                         5.5, (0.03, 0.025, 0.025), ("short", (0.9, 0.25, 0.02)), (1.0, (0.9, 0.25, 0.02)),
                         {"steel": ("metal", (0.12, 0.11, 0.11)), "brass": ("metal", (0.6, 0.4, 0.12)), "leather": ("leather", (0.05, 0.03, 0.02)),
                          "mail": ("mail", (0.12, 0.11, 0.11)), "red": ("cloth", (0.25, 0.03, 0.015))},
                         [("trousers", "mail", {}), ("boots", "steel", dict(off=0.02)), ("shirt", "red", dict(sleeves="long")),
                          ("breastplate", "steel", dict(off=0.04)), ("pauldrons", "steel", dict(trim="brass", lames=3, size=1.15)),
                          ("greaves", "steel", {}), ("bracers", "steel", dict(off=0.02)), ("skirt", "mail", dict(z1="midthigh", loose=0.85)),
                          ("belt", "leather", dict(buckle="brass", width=0.09))],
                         bulk=1.55, shoulders=1.2, legs=0.95),
    "cloud-giant": _giant("a 7.3 m giant of noble bearing with pale lavender-grey skin, long silver hair, in flowing sky-blue "
                          "robes with silver trim, a jewelled belt",
                          7.3, (0.34, 0.31, 0.36), ("long", (0.72, 0.72, 0.76)), (0.5, (0.72, 0.72, 0.76)),
                          {"robe": ("cloth", (0.2, 0.3, 0.5)), "trim": ("metal", (0.7, 0.7, 0.72)), "leather": ("leather", (0.06, 0.05, 0.06))},
                          [("boots", "leather", dict(top="shin")), ("shirt", "robe", dict(sleeves="long", hem=None, off=0.02)),
                           ("skirt", "robe", dict(z1="ankle", loose=0.84, flare=0.1, trim="trim")), ("belt", "trim", dict(width=0.05))],
                          bulk=1.15, shoulders=1.05),
    "storm-giant": _giant("an 8 m giant with violet-grey skin, long dark-purple hair and beard, in a bronze breastplate over a "
                          "sea-green tunic, a short cloak; a trident is a prop",
                          8.0, (0.25, 0.22, 0.3), ("long", (0.12, 0.06, 0.16)), (1.0, (0.12, 0.06, 0.16)),
                          {"tunic": ("cloth", (0.05, 0.2, 0.17)), "bronze": ("metal", (0.45, 0.3, 0.12)), "leather": ("leather", (0.05, 0.035, 0.025)),
                           "cloak": ("cloth", (0.04, 0.1, 0.18))},
                          [("shirt", "tunic", dict(sleeves="short", hem=None)), ("skirt", "tunic", dict(z1="knee", loose=0.8)),
                           ("boots", "leather", {}), ("breastplate", "bronze", {}), ("bracers", "bronze", {}), ("greaves", "bronze", {}),
                           ("belt", "leather", dict(buckle="bronze")), ("cloak", "cloak", dict(z1="knee"))],
                          bulk=1.3, shoulders=1.15),
    "ogre": dict(look="a 3 m ogre: hulking, pot-bellied, with dull yellowish-tan warty skin, a low brow, small eyes, jutting "
                      "underbite, lank black hair; a filthy hide loincloth, a rope belt with bones, bare feet",
                 body=dict(height=3.0, bulk=1.6, shoulders=1.2, neck=1.3, belly=1.2, jaw=1.35, chin=1.2, brow=1.5, nose=1.25, eyes=0.8,
                           legs=0.85, arms=1.12, hands=1.25, feet=1.2, mouth=1.3),
                 skin=(0.28, 0.22, 0.12), eye=(0.25, 0.2, 0.05), hair=("short", "black"), beard=None, wrinkles=0.9, blotch=0.8,
                 mats={"hide": ("leather", (0.11, 0.08, 0.05)), "rope": ("cloth", (0.2, 0.15, 0.08)), "bone": ("horn", (0.6, 0.55, 0.45), (0.8, 0.76, 0.66))},
                 wear=[("skirt", "hide", dict(z1="midthigh", loose=0.86, hem_ragged=0.07)), ("belt", "rope", dict(width=0.035))]),
    "hobgoblin-warrior": dict(look="a disciplined hobgoblin soldier: dark orange-red skin, a flat face with a blue-grey nose, "
                                   "pointed ears, black hair in a topknot; lacquered red scale armour over a dark gambeson, iron "
                                   "pauldrons and helm, leather boots; longsword and longbow are props",
                              body=dict(height=1.85, bulk=1.1, shoulders=1.08, ears="point", ear=1.3, jaw=1.1, brow=1.25, nose=0.95),
                              skin=(0.3, 0.09, 0.03), eye=(0.65, 0.45, 0.05), hair=("topknot", "black"), beard=None,
                              mats={"gambeson": ("cloth", (0.05, 0.04, 0.04)), "scale": ("mail", (0.25, 0.03, 0.02)), "iron": ("metal", (0.2, 0.2, 0.21)),
                                    "leather": ("leather", (0.05, 0.03, 0.02)), "brass": ("metal", (0.55, 0.38, 0.14))},
                              wear=[("shirt", "gambeson", dict(sleeves="long")), ("trousers", "gambeson", {}), ("boots", "leather", {}),
                                    ("shirt", "scale", dict(sleeves="short", off=0.026, hem=None, folds=0.0)), ("skirt", "scale", dict(z1="midthigh", loose=0.74, flare=0.02, ripple=0.004)),
                                    ("pauldrons", "iron", dict(trim="brass")), ("bracers", "iron", {}), ("belt", "leather", dict(buckle="brass")),
                                    ("helmet", "iron", dict(style="full", trim="brass"))]),
    "hobgoblin-captain": dict(look="a hobgoblin officer: dark orange-red skin, pointed ears, a scarred flat face; black lacquered "
                                   "half-plate with gold trim over red scale, a crimson cloak, a crested helm",
                              body=dict(height=1.9, bulk=1.15, shoulders=1.1, ears="point", ear=1.3, jaw=1.12, brow=1.3, nose=0.95),
                              skin=(0.28, 0.08, 0.03), eye=(0.7, 0.45, 0.05), hair=("topknot", "black"), beard=None,
                              mats={"gambeson": ("cloth", (0.05, 0.04, 0.04)), "scale": ("mail", (0.25, 0.03, 0.02)), "steel": ("metal", (0.04, 0.04, 0.045)),
                                    "gold": ("metal", (0.75, 0.55, 0.18)), "leather": ("leather", (0.04, 0.025, 0.018)), "cloak": ("cloth", (0.3, 0.02, 0.02))},
                              wear=[("shirt", "gambeson", dict(sleeves="long")), ("trousers", "gambeson", {}), ("boots", "leather", dict(sole="gold")),
                                    ("shirt", "scale", dict(sleeves="elbow", off=0.026, hem=None, folds=0.0)), ("skirt", "scale", dict(z1="midthigh", loose=0.74, flare=0.02, ripple=0.004)),
                                    ("breastplate", "steel", {}), ("pauldrons", "steel", dict(trim="gold", lames=3)), ("greaves", "steel", {}),
                                    ("belt", "leather", dict(buckle="gold")), ("cloak", "cloak", {}), ("helmet", "steel", dict(style="full", trim="gold"))]),
    "bugbear-warrior": dict(look="a 2.1 m bugbear: hunched and long-armed, coarse yellow-brown hide with shaggy brown hair on "
                                 "the head and shoulders, big round ears, a bear-like nose, small fangs; patched hide armour and a "
                                 "fur mantle, wrapped feet; morningstar and javelins are props",
                            body=dict(height=2.1, bulk=1.25, shoulders=1.12, arms=1.2, hands=1.25, feet=1.2, ears="round", ear=1.9, jaw=1.2,
                                      brow=1.4, nose=1.45, snub=0.6, eyes=0.85, neck=1.15),
                            skin=(0.25, 0.16, 0.07), eye=(0.6, 0.4, 0.05), hair=("wild", (0.08, 0.05, 0.025)), beard=(0.5, (0.08, 0.05, 0.025)),
                            mats={"hide": ("leather", (0.1, 0.065, 0.035)), "fur": ("cloth", (0.09, 0.065, 0.04)), "dark": ("leather", (0.035, 0.022, 0.014)),
                                  "iron": ("metal", (0.24, 0.24, 0.25)), "wrap": ("cloth", (0.12, 0.09, 0.06))},
                            wear=[("trousers", "wrap", {}), ("boots", "wrap", dict(top="shin")), ("shirt", "hide", dict(sleeves="none", hem=None, off=0.02)),
                                  ("skirt", "hide", dict(z1="midthigh", loose=0.82, hem_ragged=0.05)), ("belt", "dark", dict(buckle="iron", pouch="dark")),
                                  ("bracers", "hide", dict(straps="dark")), ("cloak", "fur", dict(z1="hip", off=0.06))]),
    "bugbear-stalker": dict(look="a lean, hunched bugbear ambusher: yellow-brown hide, shaggy dark hair, big round ears, a dark "
                                 "hooded leather mantle and tight leathers, wrapped feet",
                            body=dict(height=2.15, bulk=1.1, shoulders=1.08, arms=1.22, hands=1.25, feet=1.2, ears="round", ear=1.9, jaw=1.2,
                                      brow=1.4, nose=1.45, snub=0.6, eyes=0.85),
                            skin=(0.24, 0.15, 0.065), eye=(0.65, 0.42, 0.05), hair=("wild", (0.06, 0.04, 0.02)), beard=None,
                            mats={"hide": ("leather", (0.04, 0.03, 0.022)), "dark": ("leather", (0.02, 0.016, 0.014)), "iron": ("metal", (0.22, 0.22, 0.23)),
                                  "wrap": ("cloth", (0.07, 0.06, 0.05))},
                            wear=[("trousers", "wrap", {}), ("boots", "wrap", dict(top="shin")), ("shirt", "hide", dict(sleeves="long", hem=None, off=0.016)),
                                  ("belt", "dark", dict(buckle="iron", pouch="dark")), ("baldric", "dark", {}), ("bracers", "dark", {}),
                                  ("cloak", "hide", dict(z1="hip"))]),
    "vampire": dict(look="an elegant vampire lord: ashen grey-white skin, red eyes, swept-back black hair, a high-collared black "
                         "coat with crimson lining and silver clasps over a dark red waistcoat, gloves, polished boots",
                    body=dict(height=1.85, bulk=0.95, cheek=0.8, jaw=1.05, chin=1.1, brow=1.1, nose=1.05, ears="point", ear=0.8),
                    skin=(0.3, 0.28, 0.28), eye=(0.8, 0.04, 0.02), hair=("short", "black"), beard=None,
                    mats={"coat": ("cloth", (0.015, 0.014, 0.016)), "vest": ("cloth", (0.18, 0.015, 0.02)), "silver": ("metal", (0.7, 0.7, 0.72)),
                          "leather": ("leather", (0.012, 0.01, 0.01)), "hose": ("cloth", (0.02, 0.02, 0.022))},
                    wear=[("trousers", "hose", dict(off=0.01)), ("boots", "leather", dict(top="knee", sole="silver")),
                          ("shirt", "vest", dict(sleeves="long", hem=None)), ("shirt", "coat", dict(sleeves="long", off=0.03, hem=None, neck=0.07)),
                          ("skirt", "coat", dict(z1="knee", arc=(20, 160), loose=0.86, flare=0.08, off=0.04)),
                          ("belt", "leather", dict(buckle="silver")), ("gloves", "leather", {}), ("cloak", "coat", dict(z1="ankle"))]),
    "vampire-spawn": dict(look="a feral vampire spawn: gaunt, grey-white skin, red eyes, wild black hair, the torn remains of a "
                               "shirt and trousers, bare clawed feet",
                          body=dict(height=1.78, bulk=0.8, waist=0.72, cheek=0.7, brow=1.2, ears="point", ear=0.8, mouth=1.2),
                          skin=(0.28, 0.27, 0.27), eye=(0.8, 0.04, 0.02), hair=("wild", "black"), beard=None, wrinkles=0.9,
                          mats={"linen": ("cloth", (0.3, 0.28, 0.24)), "wool": ("cloth", (0.05, 0.045, 0.045))},
                          wear=[("trousers", "wool", dict(bottom="shin")), ("shirt", "linen", dict(sleeves="elbow", hem=None, folds=0.006))]),
    "ghoul": dict(look="a ghoul: emaciated, hunched, grey-green mottled skin stretched over bones, a long tongue, pointed ears, "
                       "yellow eyes, filthy rags at the hips, long black nails",
                  body=dict(height=1.7, bulk=0.65, waist=0.65, shoulders=0.95, cheek=0.6, jaw=1.1, brow=1.3, nose=0.7, snub=0.7,
                            ears="point", ear=1.2, mouth=1.35, arms=1.1, hands=1.2),
                  skin=(0.14, 0.16, 0.11), eye=(0.8, 0.7, 0.1), hair=None, beard=None, wrinkles=1.0, blotch=1.0,
                  mats={"rag": ("cloth", (0.1, 0.09, 0.07))},
                  wear=[("skirt", "rag", dict(z1="midthigh", loose=0.75, hem_ragged=0.08, arc=(200, 340)))]),
    "ghast": dict(look="a ghast: a larger, more bloated ghoul with dark grey-violet mottled skin, a stench-ridden body, sharp teeth, "
                       "pointed ears, burning yellow eyes, tattered rags",
                  body=dict(height=1.8, bulk=0.8, waist=0.75, cheek=0.65, jaw=1.15, brow=1.35, nose=0.7, snub=0.7, ears="point", ear=1.2,
                            mouth=1.4, arms=1.1, hands=1.25),
                  skin=(0.12, 0.1, 0.12), eye=(0.9, 0.65, 0.05), hair=None, beard=None, wrinkles=1.0, blotch=1.0,
                  mats={"rag": ("cloth", (0.08, 0.07, 0.06))},
                  wear=[("skirt", "rag", dict(z1="midthigh", loose=0.78, hem_ragged=0.09))]),
    "zombie": dict(look="a shambling zombie: grey-green rotting skin, sunken milky eyes, patchy hair, the torn shirt and trousers "
                        "it was buried in, bare feet",
                   body=dict(height=1.76, bulk=0.9, cheek=0.75, brow=1.15),
                   skin=(0.16, 0.17, 0.12), eye=(0.55, 0.55, 0.5), hair=("short", (0.05, 0.045, 0.04)), beard=None, wrinkles=1.0, blotch=1.0,
                   mats={"linen": ("cloth", (0.22, 0.2, 0.16)), "wool": ("cloth", (0.06, 0.05, 0.04))},
                   wear=[("trousers", "wool", dict(bottom="shin", folds=0.006)), ("shirt", "linen", dict(sleeves="elbow", hem=None, folds=0.007))]),
    "ogre-zombie": dict(look="a 3 m rotting ogre corpse: grey-green bloated skin, slack jaw, milky eyes, a torn hide loincloth",
                        body=dict(height=3.0, bulk=1.55, shoulders=1.2, neck=1.3, belly=1.2, jaw=1.35, chin=1.2, brow=1.5, nose=1.2, eyes=0.8,
                                  legs=0.85, arms=1.12, hands=1.25, feet=1.2),
                        skin=(0.15, 0.16, 0.11), eye=(0.55, 0.55, 0.5), hair=None, beard=None, wrinkles=1.0, blotch=1.0,
                        mats={"hide": ("leather", (0.08, 0.065, 0.045))},
                        wear=[("skirt", "hide", dict(z1="midthigh", loose=0.86, hem_ragged=0.09))]),
    "mummy": dict(look="a mummy: a gaunt corpse wound from head to foot in yellowed, stained linen bandages, dark leathery skin "
                       "showing through gaps, glowing pinpoint eyes",
                  body=dict(height=1.75, bulk=0.75, waist=0.7, cheek=0.6, brow=1.2, nose=0.8),
                  skin=(0.08, 0.06, 0.04), eye=(0.1, 0.6, 0.4), hair=None, beard=None, wrinkles=1.0,
                  mats={"linen": ("cloth", (0.42, 0.36, 0.24)), "dirty": ("cloth", (0.2, 0.16, 0.1))},
                  wear=[("bandages", "linen", {}), ("skirt", "dirty", dict(z1="midthigh", loose=0.75, hem_ragged=0.06, arc=(210, 330)))]),
    "mummy-lord": dict(look="a mummy lord: bandaged in fine linen, a gold-and-lapis collar, gold arm bands and a striped royal "
                            "headcloth, a pleated linen kilt with a gold belt, eyes burning blue",
                       body=dict(height=1.85, bulk=0.8, waist=0.72, cheek=0.6, brow=1.2),
                       skin=(0.08, 0.06, 0.04), eye=(0.2, 0.5, 1.0), hair=None, beard=None, wrinkles=1.0,
                       mats={"linen": ("cloth", (0.45, 0.4, 0.28)), "gold": ("metal", (0.75, 0.55, 0.18)), "kilt": ("cloth", (0.55, 0.5, 0.38)),
                             "blue": ("cloth", (0.04, 0.08, 0.3))},
                       wear=[("bandages", "linen", {}), ("skirt", "kilt", dict(z1="knee", loose=0.8, folds=30, ripple=0.01, trim="gold")),
                             ("belt", "gold", dict(width=0.06)), ("bracers", "gold", dict(off=0.016)), ("hood", "blue", dict(off=0.02, peak=0.0))]),
    "wight": dict(look="a wight: a withered warrior corpse with taut grey skin, burning cold blue eyes, lank white hair, in a "
                       "rusted mail shirt and a tattered dark cloak, rotten leather boots",
                  body=dict(height=1.8, bulk=0.85, cheek=0.65, brow=1.25, jaw=1.1),
                  skin=(0.18, 0.18, 0.18), eye=(0.3, 0.65, 1.0), hair=("long", "white"), beard=None, wrinkles=1.0,
                  mats={"mail": ("mail", (0.2, 0.13, 0.08)), "cloak": ("cloth", (0.03, 0.03, 0.035)), "leather": ("leather", (0.04, 0.03, 0.02)),
                        "wool": ("cloth", (0.04, 0.035, 0.03))},
                  wear=[("trousers", "wool", {}), ("boots", "leather", {}), ("shirt", "mail", dict(sleeves="elbow", hem=None, folds=0.0)),
                        ("skirt", "mail", dict(z1="midthigh", loose=0.74, flare=0.02, ripple=0.004)), ("belt", "leather", {}), ("cloak", "cloak", dict(z1="shin"))]),
    "flesh-golem": dict(look="a 2.4 m flesh golem: a hulking patchwork of mismatched grey, pink and brown skin stitched with "
                             "black thread, bolts at the neck, a flat scarred skull, torn trousers held by a rope",
                        body=dict(height=2.4, bulk=1.5, shoulders=1.2, neck=1.35, jaw=1.3, brow=1.5, nose=1.1, arms=1.1, hands=1.3, feet=1.2),
                        skin=(0.24, 0.17, 0.14), eye=(0.5, 0.5, 0.45), hair=None, beard=None, wrinkles=0.8, blotch=1.0,
                        mats={"wool": ("cloth", (0.06, 0.05, 0.04)), "rope": ("cloth", (0.2, 0.15, 0.08))},
                        wear=[("trousers", "wool", dict(bottom="shin", folds=0.008)), ("belt", "rope", dict(width=0.03))]),
    "oni": dict(look="a 3 m oni: blue-skinned ogre mage with two ivory horns, a wild black mane, tusks, yellow eyes; a dark "
                     "lacquered breastplate over a crimson robe, a wide sash",
                body=dict(height=3.0, bulk=1.35, shoulders=1.15, neck=1.2, jaw=1.3, brow=1.45, nose=1.2, mouth=1.3, ears="point", ear=1.2),
                skin=(0.06, 0.12, 0.3), eye=(0.9, 0.7, 0.05), hair=("wild", "black"), beard=(0.5, "black"),
                mats={"robe": ("cloth", (0.25, 0.02, 0.025)), "lacquer": ("metal", (0.03, 0.03, 0.035)), "sash": ("cloth", (0.5, 0.36, 0.08)),
                      "horn": ("horn", (0.5, 0.45, 0.35), (0.85, 0.82, 0.72)), "leather": ("leather", (0.04, 0.03, 0.02))},
                wear=[("trousers", "robe", dict(off=0.022)), ("boots", "leather", dict(top="shin")), ("shirt", "robe", dict(sleeves="long", hem=None)),
                      ("breastplate", "lacquer", {}), ("pauldrons", "lacquer", dict(lames=2)), ("belt", "sash", dict(width=0.08)),
                      ("horns", "horn", dict(kind="straight", size=0.8))]),
    "green-hag": dict(look="a green hag: a stooped crone with mottled olive-green warty skin, a long hooked nose, wild matted dark "
                           "green-black hair, long black nails, in a ragged moss-stained shawl and patched skirts",
                      body=dict(height=1.75, bulk=0.85, waist=0.85, shoulders=0.9, cheek=0.7, chin=1.3, nose=1.8, brow=1.2, ears="point",
                                ear=0.9, hands=1.2, arms=1.1),
                      skin=(0.1, 0.16, 0.06), eye=(0.75, 0.6, 0.05), hair=("wild", (0.02, 0.04, 0.02)), beard=None, wrinkles=1.0, blotch=1.0,
                      mats={"skirt": ("cloth", (0.06, 0.07, 0.04)), "shawl": ("cloth", (0.08, 0.06, 0.04)), "rope": ("cloth", (0.15, 0.12, 0.07))},
                      wear=[("shirt", "skirt", dict(sleeves="elbow", hem=None, folds=0.006)), ("skirt", "skirt", dict(z1="ankle", loose=0.85, hem_ragged=0.07)),
                            ("belt", "rope", dict(width=0.025)), ("cloak", "shawl", dict(z1="hip"))]),
    "sea-hag": dict(look="a sea hag: a hideous crone with clammy pale blue-grey scaly skin, lank seaweed-like hair, fish-white eyes, "
                         "barnacled skin, a tattered net-like shawl and rotting skirts",
                    body=dict(height=1.7, bulk=0.85, cheek=0.6, chin=1.2, nose=1.4, brow=1.25, mouth=1.3, ears="point", ear=0.8, hands=1.2),
                    skin=(0.16, 0.2, 0.2), eye=(0.7, 0.72, 0.65), hair=("long", (0.04, 0.07, 0.04)), beard=None, wrinkles=1.0, blotch=1.0,
                    mats={"skirt": ("cloth", (0.06, 0.08, 0.07)), "net": ("cloth", (0.15, 0.14, 0.1))},
                    wear=[("skirt", "skirt", dict(z1="ankle", loose=0.85, hem_ragged=0.1)), ("cloak", "net", dict(z1="hip"))]),
    "night-hag": dict(look="a night hag: a tall gaunt crone with blue-black skin, two short curled horns, wild white hair, burning "
                           "red eyes, in a black hooded robe with tattered edges",
                      body=dict(height=1.85, bulk=0.8, cheek=0.65, chin=1.25, nose=1.5, brow=1.25, ears="point", ear=1.0, hands=1.2),
                      skin=(0.03, 0.035, 0.06), eye=(0.9, 0.05, 0.02), hair=("wild", "white"), beard=None, wrinkles=1.0,
                      mats={"robe": ("cloth", (0.02, 0.018, 0.022)), "horn": ("horn", (0.05, 0.04, 0.04), (0.3, 0.28, 0.25))},
                      wear=[("shirt", "robe", dict(sleeves="long", hem=None)), ("skirt", "robe", dict(z1="ankle", loose=0.84, hem_ragged=0.08)),
                            ("horns", "horn", dict(kind="ram", size=0.6))]),
}

FOLK.update({
    "lich": dict(look="a lich: a desiccated undead archmage, skin like grey parchment over the skull, burning blue pinpoint eyes, "
                      "a tarnished gold circlet, layered black and deep purple robes with gold trim, a high collar",
                 body=dict(height=1.8, bulk=0.7, waist=0.7, cheek=0.5, brow=1.3, nose=0.6, snub=0.8, jaw=1.1, lips=0.4),
                 skin=(0.16, 0.14, 0.11), eye=(0.3, 0.6, 1.0), eye_glow=6.0, hair=None, beard=None, wrinkles=1.0, blotch=1.0,
                 mats={"robe": ("cloth", (0.015, 0.012, 0.018)), "over": ("cloth", (0.025, 0.006, 0.035)), "gold": ("metal", (0.55, 0.42, 0.15)),
                       "leather": ("leather", (0.03, 0.02, 0.015))},
                 wear=[("boots", "leather", dict(top="shin")), ("shirt", "robe", dict(sleeves="long", hem=None)),
                       ("skirt", "robe", dict(z1="ankle", loose=0.82, hem_ragged=0.05)), ("shirt", "over", dict(sleeves="long", off=0.028, hem=None, neck=0.08)),
                       ("skirt", "over", dict(z1="ankle", loose=0.9, flare=0.12, arc=(-60, 240), off=0.04, hem_ragged=0.06, trim="gold")),
                       ("belt", "gold", dict(width=0.04))]),
    "troll": dict(look="a 2.7 m troll: gangly and hunched, rubbery mottled moss-green skin, a long drooping nose, tiny black eyes, "
                       "a wild mane of dark green-black hair, long clawed arms reaching to the knees, a torn hide loincloth",
                  body=dict(height=2.7, bulk=1.05, waist=0.82, shoulders=1.15, arms=1.5, hands=1.6, feet=1.4, legs=1.12, neck=1.1, jaw=1.35, belly=0.15,
                            brow=1.6, nose=1.8, eyes=0.65, ears="point", ear=1.5, mouth=1.2, cheek=0.6),
                  skin=(0.07, 0.12, 0.05), eye=(0.02, 0.02, 0.02), hair=("wild", (0.02, 0.035, 0.02)), beard=None, wrinkles=1.0, blotch=1.0,
                  mats={"hide": ("leather", (0.06, 0.05, 0.035))},
                  wear=[("skirt", "hide", dict(z1="midthigh", loose=0.82, hem_ragged=0.08))]),
    "doppelganger": dict(look="a doppelganger in its true form: a lean grey humanoid with smooth hairless skin, an elongated "
                              "featureless face with huge pale silver eyes, long fingers, a plain grey wrap",
                         body=dict(height=1.75, bulk=0.82, waist=0.78, nose=0.4, snub=1.0, lips=0.4, brow=0.7, eyes=1.35, ears="round", ear=0.3,
                                   hands=1.2, chin=1.2, cheek=0.6),
                         skin=(0.2, 0.2, 0.21), eye=(0.7, 0.72, 0.75), hair=None, beard=None, wrinkles=0.2,
                         mats={"wrap": ("cloth", (0.12, 0.12, 0.13))},
                         wear=[("skirt", "wrap", dict(z1="knee", loose=0.78)), ("belt", "wrap", dict(width=0.04))]),
    "dryad": dict(look="a dryad: a slender fey woman with smooth pale-green skin faintly grained like bark, long hair of trailing "
                       "leaves and vines, amber eyes, a dress of overlapping leaves",
                  body=dict(height=1.7, bulk=0.82, waist=0.72, bust=0.6, jaw=0.9, chin=0.95, nose=0.9, ears="point", ear=1.1, eyes=1.1),
                  skin=(0.16, 0.22, 0.1), eye=(0.7, 0.45, 0.05), hair=("long", (0.06, 0.14, 0.03)), beard=None, wrinkles=0.3, blotch=0.8,
                  mats={"leaves": ("cloth", (0.05, 0.14, 0.03)), "vine": ("cloth", (0.08, 0.1, 0.03))},
                  wear=[("shirt", "leaves", dict(sleeves="none", hem=None, folds=0.008)), ("skirt", "leaves", dict(z1="shin", loose=0.82, hem_ragged=0.09, folds=26)),
                        ("belt", "vine", dict(width=0.025))]),
    "animated-armor": dict(look="an empty suit of dark steel plate armour walking on its own: a closed great helm with a black "
                                "eye slit, fluted breastplate, layered pauldrons, gauntlets, greaves, a mail skirt; darkness inside",
                           body=dict(height=1.85, bulk=1.1, shoulders=1.1),
                           skin=(0.01, 0.01, 0.01), skin_mat=("metal", (0.12, 0.12, 0.13)), eye=(0.01, 0.01, 0.01), hair=None, beard=None,
                           mats={"steel": ("metal", (0.35, 0.35, 0.37)), "mail": ("mail", (0.25, 0.25, 0.27)), "dark": ("leather", (0.02, 0.018, 0.016))},
                           wear=[("trousers", "mail", {}), ("boots", "steel", dict(off=0.02)), ("shirt", "mail", dict(sleeves="long", off=0.02, hem=None, folds=0.0)),
                                 ("skirt", "mail", dict(z1="midthigh", loose=0.72, flare=0.015, ripple=0.004)), ("breastplate", "steel", {}), ("pauldrons", "steel", dict(lames=3, size=1.1)),
                                 ("bracers", "steel", dict(off=0.02)), ("greaves", "steel", {}), ("gloves", "steel", dict(off=0.008)),
                                 ("belt", "dark", {}), ("helmet", "steel", dict(style="great"))]),
    "iron-golem": dict(look="a 3.6 m iron golem: a massive armoured figure of riveted dark iron plates, a closed helm-like head with "
                            "a glowing green eye slit, huge plated fists",
                       body=dict(height=3.6, bulk=1.6, shoulders=1.25, neck=1.3, arms=1.05, hands=1.3, feet=1.25, jaw=1.3),
                       skin=(0.05, 0.05, 0.05), skin_mat=("metal", (0.08, 0.08, 0.085)), eye=(0.3, 1.0, 0.3), eye_glow=8.0, hair=None, beard=None,
                       mats={"iron": ("metal", (0.13, 0.12, 0.12)), "rust": ("metal", (0.25, 0.12, 0.06))},
                       wear=[("breastplate", "iron", dict(off=0.04)), ("pauldrons", "iron", dict(lames=3, size=1.2, trim="rust")), ("bracers", "iron", dict(off=0.025)),
                             ("greaves", "iron", dict(off=0.03)), ("trousers", "iron", dict(off=0.03, folds=0.0, bottom="knee")),
                             ("helmet", "iron", dict(style="great"))]),
    "stone-golem": dict(look="a 3 m stone golem: a blocky figure of carved grey granite with deep cracks and chiselled runes, a "
                             "heavy brow over dim orange eye glints",
                        body=dict(height=3.0, bulk=1.6, shoulders=1.2, neck=1.4, jaw=1.4, brow=1.6, nose=0.8, eyes=0.7, hands=1.3, feet=1.3),
                        skin=(0.2, 0.2, 0.19), skin_mat=("stone", (0.13, 0.125, 0.12), 7.0), eye=(1.0, 0.45, 0.05), eye_glow=4.0, hair=None, beard=None,
                        mats={"stone": ("stone", (0.18, 0.17, 0.16), 10.0)},
                        wear=[("breastplate", "stone", dict(off=0.03, ridge=False)), ("pauldrons", "stone", dict(lames=1, size=1.25))]),
    "clay-golem": dict(look="a 2.4 m clay golem: a crude hulking figure of smoothed reddish-brown clay with finger marks, a blank "
                            "face with deep eye hollows, runes pressed into the chest",
                       body=dict(height=2.4, bulk=1.5, shoulders=1.15, neck=1.3, nose=0.5, snub=1.0, lips=0.3, eyes=0.8, brow=1.4, hands=1.3),
                       skin=(0.3, 0.15, 0.08), eye=(0.02, 0.015, 0.01), hair=None, beard=None, wrinkles=0.8, blotch=1.0, mats={}, wear=[]),
    "shield-guardian": dict(look="a 2.7 m construct of iron and wood: a barrel chest of banded oak and iron, iron limbs, a horned "
                                 "iron helm-head with glowing amber eye slits, a rune-graven amulet socket on the chest",
                            body=dict(height=2.7, bulk=1.45, shoulders=1.2, neck=1.3, hands=1.3, feet=1.25),
                            skin=(0.1, 0.1, 0.1), skin_mat=("metal", (0.14, 0.13, 0.12)), eye=(1.0, 0.6, 0.1), eye_glow=6.0, hair=None, beard=None,
                            mats={"wood": ("leather", (0.14, 0.08, 0.04)), "iron": ("metal", (0.16, 0.15, 0.14)), "horn": ("horn", (0.2, 0.18, 0.16), (0.4, 0.38, 0.33))},
                            wear=[("shirt", "wood", dict(sleeves="none", off=0.05, hem=None, folds=0.0)), ("belt", "iron", dict(width=0.07)),
                                  ("belt", "iron", dict(width=0.06, z=1.35)), ("pauldrons", "iron", dict(lames=2, size=1.15)), ("bracers", "iron", {}),
                                  ("greaves", "iron", {}), ("helmet", "iron", dict(style="great")), ("horns", "horn", dict(kind="bull", size=0.8))]),
})

def _fiend(look, height, skin, wings=None, horns=("ram", 1.0), tail=1.0, wear=(), mats=None, hair=None, beard=None, eye=(0.9, 0.5, 0.05),
           glow=4.0, **body):
    b = dict(height=height, brow=1.35, jaw=1.15, ears="point", ear=1.25, cheek=0.85)
    b.update(body)
    M = {"horn": ("horn", (0.08, 0.06, 0.05), (0.45, 0.4, 0.32)), "skin2": ("skin", skin)}
    M.update(mats or {})
    W = list(wear)
    if horns:
        W.append(("horns", "horn", dict(kind=horns[0], size=horns[1])))
    if tail:
        W.append(("tail", "skin2", dict(length=tail, tip="spade")))
    if wings:
        M.setdefault("wingbone", ("skin", tuple(c * 0.7 for c in skin)))
        W.append(("wings", "wingbone", dict(kind=wings[0], span=wings[1], membrane="membrane")))
    return dict(look=look, body=b, skin=skin, eye=eye, eye_glow=glow, hair=hair, beard=beard, wrinkles=0.7, blotch=0.6, mats=M, wear=W)


def _angel(look, height, skin, wing_col, armour_col, robe_col, hair, eye, **body):
    b = dict(height=height, bulk=1.05, shoulders=1.08, jaw=1.05, chin=1.05, nose=1.0, brow=1.05)
    b.update(body)
    return dict(look=look, body=b, skin=skin, eye=eye, eye_glow=3.0, hair=("long", hair), beard=None, wrinkles=0.2,
                mats={"robe": ("cloth", robe_col), "plate": ("metal", armour_col), "feather": ("feather", wing_col, (0.9, 0.9, 0.88)),
                      "leather": ("leather", (0.08, 0.06, 0.04)), "wingbone": ("skin", skin)},
                wear=[("boots", "leather", dict(top="shin")), ("shirt", "robe", dict(sleeves="long", hem=None)),
                      ("skirt", "robe", dict(z1="ankle", loose=0.82, flare=0.08, trim="plate")), ("breastplate", "plate", {}),
                      ("pauldrons", "plate", dict(lames=2)), ("bracers", "plate", {}), ("belt", "plate", dict(width=0.05)),
                      ("wings", "wingbone", dict(kind="feather", span=1.5, membrane="feather"))])


FOLK.update({
    "imp": _fiend("an imp: a tiny 60 cm red devil with bat wings, small curled horns, a barbed tail, yellow eyes, clawed hands and feet",
                  0.6, (0.12, 0.012, 0.008), wings=("bat", 0.55), horns=("small", 1.0), tail=0.8, mats={"membrane": ("cloth", (0.07, 0.008, 0.006))},
                  head=1.35, hands=1.2, feet=1.2, legs=0.9, bulk=0.85),
    "quasit": _fiend("a quasit: a tiny 60 cm green demon with warty skin, long clawed fingers, small horns, a long tail and burning "
                     "red eyes", 0.6, (0.12, 0.2, 0.06), wings=None, horns=("small", 1.2), tail=0.9, eye=(0.9, 0.1, 0.03),
                     head=1.4, hands=1.35, feet=1.2, legs=0.85, bulk=0.75, nose=1.3),
    "homunculus": _fiend("a homunculus: a 45 cm grey-green wizard's construct, leathery bat wings, a stubby tail, a wide grinning mouth",
                         0.45, (0.18, 0.2, 0.15), wings=("bat", 0.5), horns=None, tail=0.5, mats={"membrane": ("cloth", (0.12, 0.13, 0.1))},
                         eye=(0.7, 0.6, 0.1), head=1.4, mouth=1.4, bulk=0.85),
    "incubus": _fiend("an incubus: a tall, sculpted fiend with ash-grey skin, black bat wings, swept-back horns, a slender spaded tail, "
                      "black hair and glowing amber eyes, a dark silk shirt open at the chest and fitted trousers",
                      1.9, (0.2, 0.18, 0.18), wings=("bat", 1.25), horns=("swept", 1.0), tail=1.0, hair=("short", "black"),
                      mats={"membrane": ("cloth", (0.03, 0.02, 0.025)), "silk": ("cloth", (0.08, 0.01, 0.02)), "hose": ("cloth", (0.02, 0.02, 0.022)),
                            "leather": ("leather", (0.02, 0.016, 0.014))},
                      wear=[("trousers", "hose", dict(off=0.01)), ("boots", "leather", dict(top="knee")), ("shirt", "silk", dict(sleeves="long", hem=None))],
                      bulk=1.05, shoulders=1.08, jaw=1.1),
    "succubus": _fiend("a succubus: a tall, striking fiend with pale lilac skin, black bat wings, curving horns, a slender spaded "
                       "tail, long dark hair and glowing violet eyes, a dark gown",
                       1.8, (0.32, 0.25, 0.3), wings=("bat", 1.2), horns=("swept", 0.9), tail=1.0, hair=("long", "black"), eye=(0.7, 0.3, 1.0),
                       mats={"membrane": ("cloth", (0.04, 0.02, 0.04)), "gown": ("cloth", (0.06, 0.01, 0.05)), "leather": ("leather", (0.02, 0.016, 0.014))},
                       wear=[("boots", "leather", dict(top="shin")), ("shirt", "gown", dict(sleeves="none", hem=None)),
                             ("skirt", "gown", dict(z1="ankle", loose=0.8, flare=0.06))],
                       bulk=0.85, waist=0.72, bust=0.6, jaw=0.95, brow=1.0, chin=1.0),
    "horned-devil": _fiend("a horned devil: a 2.7 m winged fiend with scaled red-black hide, massive bat wings, two long horns curving "
                           "forward, a barbed spaded tail, a fanged maw and burning eyes",
                           2.7, (0.06, 0.008, 0.005), wings=("bat", 1.8), horns=("bull", 1.4), tail=1.4, mats={"membrane": ("cloth", (0.04, 0.005, 0.004))},
                           bulk=1.35, shoulders=1.2, neck=1.2, mouth=1.3, hands=1.25),
    "barbed-devil": _fiend("a barbed devil: a 2 m lean red fiend covered in hooked barbs and spines, a long tail, clawed hands, small "
                           "horns, burning eyes", 2.0, (0.1, 0.012, 0.008), wings=None, horns=("small", 1.3), tail=1.2,
                           bulk=0.95, hands=1.25, mouth=1.2),
    "bearded-devil": _fiend("a bearded devil: a 1.8 m green-skinned fiend with a writhing beard of tendrils, small pointed horns, a "
                            "long tail, clawed hands, a glaive (prop)", 1.8, (0.12, 0.2, 0.08), wings=None, horns=("small", 1.0), tail=1.1,
                            beard=(1.2, (0.15, 0.06, 0.04)), bulk=1.05),
    "chain-devil": _fiend("a chain devil: a 2 m fiend with grey-red skin wrapped in iron chains, hooks and spiked links, a cruel "
                          "face and burning eyes", 2.0, (0.2, 0.1, 0.08), wings=None, horns=None, tail=0,
                          mats={"chain": ("metal", (0.18, 0.17, 0.16))}, wear=[("bandages", "chain", dict(rows=0.6))], bulk=1.1),
    "pit-fiend": _fiend("a pit fiend: a 3.6 m lord of devils with crimson scaled hide, vast bat wings, great ram horns, a heavy spiked "
                        "tail, a fanged maw and burning eyes", 3.6, (0.08, 0.006, 0.004), wings=("bat", 2.0), horns=("ram", 1.6), tail=1.6,
                        mats={"membrane": ("cloth", (0.05, 0.005, 0.004))}, bulk=1.5, shoulders=1.25, neck=1.3, mouth=1.3, hands=1.3),
    "balor": _fiend("a balor: a 3.6 m demon lord of black-red hide, huge bat wings, swept horns, a body wreathed in fire; a flame "
                    "whip and sword are props", 3.6, (0.06, 0.02, 0.015), wings=("bat", 2.1), horns=("swept", 1.8), tail=0,
                    mats={"membrane": ("cloth", (0.05, 0.015, 0.01))}, bulk=1.55, shoulders=1.3, neck=1.3, jaw=1.3, eye=(1.0, 0.4, 0.05), glow=8.0),
    "gargoyle": _fiend("a gargoyle: a hunched 1.8 m creature of grey stone, bat wings of rock, short ram horns, a stone tail, "
                       "clawed hands and feet", 1.8, (0.17, 0.17, 0.16), wings=("bat", 1.0), horns=("ram", 0.8), tail=0.9,
                       mats={"membrane": ("stone", (0.15, 0.15, 0.14), 20.0), "horn": ("stone", (0.12, 0.12, 0.11), 30.0), "skin2": ("stone", (0.17, 0.17, 0.16), 20.0),
                             "wingbone": ("stone", (0.15, 0.15, 0.14), 20.0)},
                       glow=0.0, eye=(0.1, 0.1, 0.1), bulk=1.2, shoulders=1.15, brow=1.6, mouth=1.3),
    "dretch": _fiend("a dretch: a small 1.2 m potbellied demon with sagging grey-pink skin, spindly limbs, a bald head and a "
                     "sullen fanged face", 1.2, (0.3, 0.2, 0.2), wings=None, horns=None, tail=0, eye=(0.7, 0.6, 0.1), glow=0.0,
                     belly=1.4, bulk=0.85, arms=1.1, mouth=1.3, head=1.15),
    "half-dragon": _fiend("a half-dragon warrior: a human-shaped body covered in red scales, a crest of small horns, a long scaly "
                          "tail, slit-pupil eyes; plate armour on the chest and shoulders", 1.95, (0.09, 0.01, 0.005), wings=None,
                          horns=("swept", 1.1), tail=1.3, eye=(1.0, 0.6, 0.05),
                          mats={"steel": ("metal", (0.3, 0.3, 0.32)), "leather": ("leather", (0.05, 0.03, 0.02)), "skin2": ("scale", (0.09, 0.01, 0.005), 90.0)},
                          wear=[("trousers", "leather", {}), ("boots", "leather", {}), ("breastplate", "steel", {}), ("pauldrons", "steel", dict(lames=2)),
                                ("bracers", "steel", {}), ("belt", "leather", {})], bulk=1.2, shoulders=1.12),
    "efreeti": _fiend("an efreeti: a 3.6 m genie of fire with basalt-black skin cracked with glowing embers, a flame beard and hair, "
                      "gold arm bands, a wide red sash over billowing pantaloons", 3.6, (0.04, 0.03, 0.03), wings=None, horns=("small", 1.2),
                      tail=0, beard=(1.0, (0.9, 0.3, 0.02)), hair=("topknot", (0.9, 0.3, 0.02)), eye=(1.0, 0.5, 0.05),
                      mats={"pants": ("cloth", (0.35, 0.04, 0.02)), "gold": ("metal", (0.75, 0.55, 0.18)), "sash": ("cloth", (0.5, 0.08, 0.02))},
                      wear=[("trousers", "pants", dict(off=0.05, folds=0.012)), ("belt", "sash", dict(width=0.1)), ("bracers", "gold", {})],
                      bulk=1.4, shoulders=1.2),
    "azer-sentinel": dict(look="an azer sentinel: a 1.2 m dwarf-like being of living bronze skin, hair and beard of flickering flame, a smith's "
                      "leather apron and kilt, bronze bracers",
                 body=dict(height=1.25, bulk=1.4, shoulders=1.15, legs=0.85, head=1.15, brow=1.3, nose=1.2, hands=1.2),
                 skin=(0.4, 0.22, 0.08), skin_mat=("metal", (0.45, 0.26, 0.1)), eye=(1.0, 0.6, 0.1), eye_glow=6.0, hair=("wild", (1.0, 0.45, 0.05)),
                 beard=(1.0, (1.0, 0.45, 0.05)), mats={"apron": ("leather", (0.08, 0.05, 0.03)), "bronze": ("metal", (0.45, 0.28, 0.1))},
                 wear=[("skirt", "apron", dict(z1="knee", loose=0.8)), ("belt", "apron", {}), ("bracers", "bronze", {})]),
    "magmin": dict(look="a magmin: a squat 1 m elemental of cooling black lava crust split by glowing orange cracks, a lumpy head "
                        "with bright eye holes",
                   body=dict(height=1.0, bulk=1.4, legs=0.8, head=1.3, nose=0.6, snub=1.0, lips=0.3, brow=1.4, hands=1.2),
                   skin=(0.03, 0.02, 0.02), skin_mat=("stone", (0.04, 0.025, 0.02), 25.0), eye=(1.0, 0.5, 0.05), eye_glow=8.0, hair=None, beard=None,
                   mats={}, wear=[]),
    "sprite": dict(look="a sprite: a 30 cm fey with pale green skin, pointed ears, dragonfly wings, a leaf tunic, a tiny bow (prop)",
                   body=dict(height=0.3, bulk=0.8, head=1.25, ears="point", ear=1.4, eyes=1.25),
                   skin=(0.25, 0.32, 0.18), eye=(0.2, 0.5, 0.15), hair=("short", (0.15, 0.3, 0.08)), beard=None,
                   mats={"leaf": ("cloth", (0.06, 0.18, 0.04)), "wingbone": ("skin", (0.3, 0.35, 0.25)), "wingfilm": ("feather", (0.4, 0.55, 0.5), (0.85, 0.9, 0.9))},
                   wear=[("shirt", "leaf", dict(sleeves="none", hem=None)), ("skirt", "leaf", dict(z1="midthigh", hem_ragged=0.04)),
                         ("wings", "wingbone", dict(kind="feather", span=0.9, membrane="wingfilm"))]),
    "deva": _angel("a deva: an angel 1.8 m tall with silvery-blue skin, long white hair, glowing eyes, great white feathered wings, "
                   "silver armour over white robes", 1.8, (0.22, 0.26, 0.32), (0.6, 0.6, 0.6), (0.6, 0.62, 0.66), (0.6, 0.6, 0.58), "white", (0.6, 0.8, 1.0)),
    "planetar": _angel("a planetar: an angel 2.7 m tall with emerald skin, a bald head, glowing eyes, white feathered wings, gold "
                       "and white armour over green robes", 2.7, (0.08, 0.22, 0.1), (0.62, 0.6, 0.55), (0.7, 0.52, 0.18), (0.08, 0.2, 0.1), "black", (0.7, 1.0, 0.6),
                       bulk=1.25, shoulders=1.15),
    "solar": _angel("a solar: a towering 3 m angel with golden-bronze skin, silver hair, blazing topaz eyes, six-foot gold-white wings, "
                    "radiant gold armour over white robes", 3.0, (0.4, 0.26, 0.1), (0.75, 0.65, 0.4), (0.75, 0.58, 0.2), (0.7, 0.68, 0.62), "white", (1.0, 0.8, 0.3),
                    bulk=1.25, shoulders=1.15),
    "erinyes": dict(look="an erinyes: a fallen-angel warrior woman with ashen skin, black feathered wings, black plate armour with a "
                         "crested helm, red eyes; longsword and rope are props",
                    body=dict(height=1.8, bulk=0.95, waist=0.78, bust=0.5, shoulders=1.02, jaw=1.0),
                    skin=(0.22, 0.2, 0.2), eye=(0.9, 0.05, 0.02), eye_glow=4.0, hair=("long", "black"), beard=None,
                    mats={"plate": ("metal", (0.04, 0.04, 0.045)), "mail": ("mail", (0.08, 0.08, 0.085)), "leather": ("leather", (0.02, 0.016, 0.014)),
                          "feather": ("feather", (0.015, 0.015, 0.018), (0.08, 0.08, 0.1)), "wingbone": ("skin", (0.1, 0.1, 0.1))},
                    wear=[("trousers", "mail", {}), ("boots", "plate", dict(off=0.018)), ("shirt", "mail", dict(sleeves="long", hem=None, folds=0.0)),
                          ("skirt", "mail", dict(z1="midthigh", loose=0.74, flare=0.02, ripple=0.004)), ("breastplate", "plate", {}),
                          ("pauldrons", "plate", dict(lames=2)), ("bracers", "plate", {}), ("greaves", "plate", {}), ("belt", "leather", {}),
                          ("wings", "wingbone", dict(kind="feather", span=1.3, membrane="feather", droop=1.0))]),
})

def _were(look, height, fur, snout, snout_len=1.0, hair=("wild", None), ears=("point", 1.3), wear=None, mats=None, tail=None, skin=None,
          eye=(0.75, 0.5, 0.05), glow=0.0, beard=None, pelt=None, **body):
    """A beast-headed humanoid in a fur pelt: fur = (base, dark, pale)."""
    base, dark, pale = (tuple(c * 0.6 for c in fur[0]), fur[1], tuple(c * 0.7 for c in fur[2]))
    b = dict(height=height, snout=snout, snout_len=snout_len, ears=ears[0], ear=ears[1], brow=1.3, nose=0.8, lips=0.6, mouth=1.2)
    b.update(body)
    M = {"pelt": ("fur", base, dark, pale), "skin2": ("skin", (0.3, 0.17, 0.15))}
    M.update(mats or {})
    W = [("pelt", "pelt", dict({"head": True}, **(pelt or {})))] + list(wear or [])
    if tail:
        W.append(("tail", "pelt", dict(length=tail[0], r=tail[1], bushy=True, attrs={"tone": 0.55, "groove": 0.5, "bare": 0.0, "accent": 0.0})))
    return dict(look=look, body=b, skin=skin or tuple(c * 1.15 for c in dark), eye=eye, eye_glow=glow,
                hair=(hair[0], hair[1] or dark) if hair else None, beard=beard, wrinkles=0.8, blotch=0.5, mats=M, wear=W)


_RAGS = {"rags": ("cloth", (0.12, 0.09, 0.06)), "belt": ("leather", (0.05, 0.035, 0.02))}
_TORN = [("trousers", "rags", dict(bottom="knee", off=0.04, folds=0.008)), ("belt", "belt", {})]

FOLK.update({
    "werewolf": _were("a werewolf in hybrid form: a 2 m wolf-headed man with shaggy grey-brown fur, a long snarling muzzle, tall ears, "
                      "clawed hands, torn trousers", 1.95, ((0.1, 0.08, 0.055), (0.03, 0.025, 0.018), (0.3, 0.27, 0.22)), "canine", 1.15,
                      hair=None, ears=("point", 1.8), mats=_RAGS, wear=_TORN + [("ears_long", "pelt", dict(length=0.9, upright=True))], tail=(0.6, 0.06), bulk=1.2, shoulders=1.12, hands=1.2, pelt=dict(depth=0.035, cell=0.05)),
    "werebear": _were("a werebear in hybrid form: a 2.3 m hulking bear-headed man with thick brown fur, a broad bear muzzle, small "
                      "round ears, huge clawed hands, torn trousers", 2.3, ((0.12, 0.07, 0.035), (0.04, 0.025, 0.015), (0.25, 0.17, 0.1)),
                      "canine", 0.6, ears=("round", 1.0), mats=_RAGS, wear=_TORN, bulk=1.6, shoulders=1.25, hands=1.35, neck=1.3, belly=0.6,
                      pelt=dict(depth=0.04)),
    "wereboar": _were("a wereboar in hybrid form: a stocky 1.9 m boar-headed man with coarse black bristles, a flat snout, small eyes, "
                      "torn trousers", 1.9, ((0.05, 0.04, 0.035), (0.015, 0.012, 0.01), (0.15, 0.12, 0.1)), "boar", 1.0, hair=("short", None),
                      ears=("point", 1.0), mats=_RAGS, wear=_TORN, bulk=1.45, shoulders=1.15, neck=1.35, belly=0.8, eyes=0.75),
    "wererat": _were("a wererat in hybrid form: a lean 1.6 m rat-headed man with greasy grey-brown fur, a long twitching snout, big "
                     "round ears, a bare pink tail, ragged clothes", 1.6, ((0.13, 0.11, 0.09), (0.04, 0.035, 0.03), (0.3, 0.27, 0.23)),
                     "canine", 1.0, hair=None, ears=("round", 1.7), mats=_RAGS, wear=[("shirt", "rags", dict(sleeves="short", off=0.035))] + _TORN + [("tail", "skin2", dict(length=0.9, r=0.018))],
                     tail=None, bulk=0.85, snub=0.0, eyes=0.9),
    "weretiger": _were("a weretiger in hybrid form: a powerful 2 m tiger-headed man with orange fur, a short feline muzzle, round ears, "
                       "amber eyes, torn trousers", 1.95, ((0.4, 0.17, 0.03), (0.03, 0.02, 0.015), (0.75, 0.68, 0.55)), "cat", 1.0,
                       hair=None, ears=("round", 1.2), mats=_RAGS, wear=_TORN, tail=(0.9, 0.035), bulk=1.25, shoulders=1.12, eye=(0.85, 0.55, 0.05)),
    "gnoll-warrior": _were("a gnoll: a 2.1 m hunched hyena-headed humanoid with spotted yellow-tan fur, a dark bristly mane, a long "
                           "muzzle, studded hide armour", 2.1, ((0.38, 0.28, 0.14), (0.08, 0.06, 0.035), (0.55, 0.45, 0.3)), "canine", 1.0,
                           hair=("wild", (0.05, 0.035, 0.02)), ears=("round", 1.4), bulk=0.95, shoulders=1.05, arms=1.1,
                           mats={"hide": ("leather", (0.14, 0.09, 0.05)), "dark": ("leather", (0.04, 0.03, 0.02)), "iron": ("metal", (0.2, 0.19, 0.18))},
                           wear=[("trousers", "hide", dict(bottom="knee", off=0.04)), ("shirt", "hide", dict(sleeves="none", off=0.045, hem=None, folds=0.0)),
                                 ("bracers", "dark", {}), ("belt", "dark", dict(buckle="iron")), ("ears_long", "pelt", dict(length=0.8, upright=True))]),
    "ape": _were("an ape: a 1.5 m gorilla-like ape with coarse black fur, a heavy brow, a protruding grey muzzle, long arms, bare "
                 "dark grey hands and face", 1.5, ((0.03, 0.028, 0.026), (0.01, 0.01, 0.01), (0.1, 0.095, 0.09)), "ape", 1.0, hair=("short", None),
                 ears=("round", 0.7), skin=(0.07, 0.065, 0.06), bulk=1.5, shoulders=1.3, arms=1.35, legs=0.72, hands=1.3, neck=1.4, belly=0.7,
                 eye=(0.15, 0.08, 0.03)),
    "giant-ape": _were("a giant ape: a 5 m gorilla-like ape with coarse black fur greying on the back, a heavy brow, a protruding grey "
                       "muzzle, enormous long arms", 5.0, ((0.035, 0.032, 0.03), (0.01, 0.01, 0.01), (0.14, 0.13, 0.12)), "ape", 1.0,
                       hair=("short", None), ears=("round", 0.7), skin=(0.07, 0.065, 0.06), bulk=1.6, shoulders=1.35, arms=1.35, legs=0.72,
                       hands=1.3, neck=1.45, belly=0.7, eye=(0.15, 0.08, 0.03)),
    "minotaur-of-baphomet": _were("a minotaur: a 2.7 m bull-headed giant with shaggy dark brown fur, long curving horns, a ring through "
                                  "its nose, a leather kilt and harness", 2.7, ((0.1, 0.06, 0.035), (0.03, 0.02, 0.012), (0.22, 0.15, 0.09)),
                                  "bull", 1.0, hair=("wild", None), ears=("point", 1.2), bulk=1.55, shoulders=1.25, neck=1.4, hands=1.25,
                                  mats={"horn": ("horn", (0.1, 0.08, 0.06), (0.6, 0.55, 0.45)), "kilt": ("leather", (0.08, 0.05, 0.03)),
                                        "iron": ("metal", (0.25, 0.24, 0.22))},
                                  wear=[("horns", "horn", dict(kind="bull", size=1.5)), ("skirt", "kilt", dict(z1="knee", loose=0.8)),
                                        ("belt", "kilt", dict(buckle="iron")), ("baldric", "kilt", {}), ("bracers", "iron", {})]),
    "rakshasa": _were("a rakshasa: a tiger-headed fiend with orange and black-striped fur, backward-bending fingers, amber eyes, "
                      "rich layered silk robes of crimson and gold", 1.9, ((0.42, 0.18, 0.03), (0.03, 0.02, 0.015), (0.8, 0.72, 0.6)), "cat", 1.0,
                      hair=None, ears=("round", 1.2), eye=(0.9, 0.6, 0.05), glow=2.0,
                      mats={"silk": ("cloth", (0.3, 0.02, 0.03)), "over": ("cloth", (0.5, 0.35, 0.08)), "gold": ("metal", (0.75, 0.55, 0.18)),
                            "slip": ("leather", (0.25, 0.04, 0.03))},
                      wear=[("boots", "slip", dict(top="shin")), ("shirt", "silk", dict(sleeves="long", hem=None)),
                            ("skirt", "silk", dict(z1="ankle", loose=0.82, flare=0.07, trim="gold")),
                            ("shirt", "over", dict(sleeves="none", off=0.03, hem=None, neck=0.06)), ("belt", "gold", dict(width=0.06))],
                      bulk=1.05),
    "vrock": _were("a vrock: a 2.4 m vulture demon with scabby grey-green feathers, a long hooked beak on a bare red neck, huge "
                   "ragged feathered wings, clawed hands and feet", 2.4, ((0.14, 0.15, 0.1), (0.04, 0.045, 0.03), (0.3, 0.3, 0.22)), "beak", 1.3,
                   hair=None, ears=("round", 0.3), skin=(0.25, 0.06, 0.04), eye=(0.9, 0.2, 0.05), glow=3.0, bulk=1.1, neck=1.3, legs=0.85,
                   mats={"feather": ("feather", (0.08, 0.09, 0.06), (0.25, 0.26, 0.2)), "wingbone": ("skin", (0.1, 0.1, 0.07))},
                   wear=[("wings", "wingbone", dict(kind="feather", span=1.8, membrane="feather", droop=1.0))]),
    "hezrou": _fiend("a hezrou: a 2.4 m hulking toad-like demon with warty olive-green hide, a wide gaping mouth, a pale belly, "
                     "spines down the back, clawed hands", 2.4, (0.1, 0.13, 0.05), wings=None, horns=None, tail=0, eye=(0.8, 0.7, 0.1),
                     snout="toad", bulk=1.7, belly=1.3, shoulders=1.2, neck=1.5, legs=0.8, hands=1.3, mouth=1.6),
    "nalfeshnee": _fiend("a nalfeshnee: a 3.6 m bloated demon with a boar's head, a huge pot belly of matted brown fur and hide, "
                         "ridiculously tiny feathered wings, ape-like arms", 3.6, (0.15, 0.1, 0.07), wings=("feather", 0.45),
                         horns=("small", 1.0), tail=0, eye=(1.0, 0.3, 0.05), snout="boar", snout_len=1.2,
                         mats={"membrane": ("feather", (0.12, 0.08, 0.05), (0.3, 0.22, 0.14))},
                         bulk=1.9, belly=1.8, shoulders=1.3, neck=1.5, arms=1.2, legs=0.75),
    "bone-devil": _fiend("a bone devil: a 2.7 m gaunt fiend whose dried grey-white skin is stretched tight over its skeleton, a skull "
                         "face, bony bat wings, a long scorpion tail with a stinger", 2.7, (0.45, 0.42, 0.36), wings=("bat", 1.6), horns=None,
                         tail=1.6, eye=(1.0, 0.3, 0.05), mats={"membrane": ("cloth", (0.3, 0.28, 0.24))},
                         bulk=0.6, waist=0.55, cheek=0.4, nose=0.4, snub=1.0, lips=0.3, brow=1.5, arms=1.15, hands=1.25),
    "ice-devil": _fiend("an ice devil: a 3.6 m insectoid fiend of pale blue-white chitin, a bug-like head with mandibles, frost "
                        "crusting its joints, a long spiked tail, glowing blue eyes", 3.6, (0.45, 0.55, 0.65), wings=None, horns=None, tail=1.5,
                        eye=(0.4, 0.7, 1.0), glow=6.0, snout="beak", snout_len=0.8,
                        bulk=1.2, shoulders=1.15, arms=1.15, hands=1.3, neck=1.2, eyes=1.4),
    "dust-mephit": _fiend("a dust mephit: a 1 m spindly grey-brown imp of dust and grit, ragged moth-like wings, a hollow face",
                          1.0, (0.3, 0.26, 0.2), wings=("bat", 0.7), horns=("small", 0.8), tail=0, eye=(0.8, 0.7, 0.5), glow=1.5,
                          mats={"membrane": ("cloth", (0.25, 0.22, 0.17))}, bulk=0.65, head=1.3),
    "ice-mephit": _fiend("an ice mephit: a 1 m imp of jagged pale-blue ice, icicle horns and frosty translucent wings",
                         1.0, (0.45, 0.6, 0.75), wings=("bat", 0.7), horns=("straight", 0.9), tail=0, eye=(0.2, 0.4, 1.0), glow=3.0,
                         mats={"membrane": ("cloth", (0.5, 0.65, 0.8))}, bulk=0.7, head=1.3),
    "magma-mephit": _fiend("a magma mephit: a 1 m imp of black crust and dripping glowing lava, stubby horns, bat wings",
                           1.0, (0.05, 0.03, 0.02), wings=("bat", 0.7), horns=("small", 1.1), tail=0, eye=(1.0, 0.5, 0.05), glow=6.0,
                           mats={"membrane": ("cloth", (0.5, 0.12, 0.02))}, bulk=0.8, head=1.3),
    "steam-mephit": _fiend("a steam mephit: a 1 m imp of mottled pale grey-white skin wreathed in steam, gauzy wings, a pointed face",
                           1.0, (0.55, 0.55, 0.56), wings=("bat", 0.7), horns=None, tail=0, eye=(0.6, 0.7, 0.9), glow=2.0,
                           mats={"membrane": ("cloth", (0.7, 0.7, 0.72))}, bulk=0.65, head=1.3),
    "kobold-warrior": dict(look="a kobold: a 0.9 m scaly red-brown reptilian humanoid with a long snout, small backswept horns, a "
                                "tail, a leather jerkin, a spear (prop)",
                           body=dict(height=0.9, snout="reptile", snout_len=1.2, head=1.3, bulk=0.85, legs=0.85, ears="point", ear=0.6, eyes=1.25,
                                     hands=1.15, feet=1.25),
                           skin=(0.08, 0.03, 0.015), skin_mat=("scale", (0.08, 0.03, 0.015), 110.0), eye=(0.8, 0.5, 0.05), hair=None, beard=None,
                           mats={"hide": ("leather", (0.12, 0.08, 0.05)), "horn": ("horn", (0.15, 0.1, 0.07), (0.5, 0.42, 0.32)), "skin2": ("scale", (0.08, 0.03, 0.015), 110.0)},
                           wear=[("skirt", "hide", dict(z1="midthigh", loose=0.8)), ("shirt", "hide", dict(sleeves="none", off=0.02, hem=None)),
                                 ("belt", "hide", {}), ("horns", "horn", dict(kind="swept", size=0.7)), ("tail", "skin2", dict(length=0.9, r=0.03))]),
    "sahuagin-warrior": dict(look="a sahuagin: a 1.8 m fish-man with green scales paling to yellow on the belly, a wide fanged fish "
                                  "mouth, black eyes, finned ears and a fin down the back, webbed claws, a shark-tooth harness",
                             body=dict(height=1.8, snout="reptile", snout_len=0.7, bulk=1.05, ears="point", ear=1.4, eyes=1.3, nose=0.3, hands=1.2, feet=1.3),
                             skin=(0.025, 0.06, 0.03), skin_mat=("scale", (0.025, 0.06, 0.03), 100.0), eye=(0.01, 0.01, 0.01), hair=None, beard=None,
                             mats={"hide": ("leather", (0.1, 0.12, 0.08)), "skin2": ("scale", (0.025, 0.06, 0.03), 100.0)},
                             wear=[("skirt", "hide", dict(z1="midthigh", loose=0.8, hem_ragged=0.05)), ("belt", "hide", {}), ("baldric", "hide", {}),
                                   ("tail", "skin2", dict(length=0.5, r=0.035))]),
    "grimlock": dict(look="a grimlock: a 1.7 m blind cave-dwelling humanoid with stony grey skin, no eyes (smooth skin over the "
                          "sockets), a lank dark scalp, a ragged loincloth",
                     body=dict(height=1.7, bulk=0.95, eyes=0.5, brow=1.5, jaw=1.15, mouth=1.2, ears="point", ear=1.0, hands=1.15, lid=-40.0, lid_low=-40.0),
                     skin=(0.17, 0.17, 0.16), eye=(0.17, 0.17, 0.16), hair=("wild", (0.03, 0.03, 0.03)), beard=None, wrinkles=0.8, blotch=0.6,
                     mats={"rags": ("cloth", (0.1, 0.09, 0.07))}, wear=[("skirt", "rags", dict(z1="midthigh", loose=0.8, hem_ragged=0.08))]),
    "ettercap": _were("an ettercap: a 1.8 m spindly spider-like humanoid with purplish-black hairy hide, a bulbous head with "
                      "mandibles and a cluster of small eyes, long clawed arms", 1.8, ((0.08, 0.05, 0.08), (0.02, 0.012, 0.02), (0.18, 0.12, 0.16)),
                      "beak", 0.5, hair=None, ears=("round", 0.3), eye=(0.6, 0.05, 0.05), glow=2.0, bulk=0.8, arms=1.3, hands=1.35,
                      legs=0.9, belly=0.9, head=1.2, pelt=dict(depth=0.02)),
    "medusa": dict(look="a medusa: a woman with fine green-grey scales, a hair of writhing green snakes, glowing green eyes, a "
                        "flowing dark green dress with a gold belt",
                   body=dict(height=1.8, bulk=0.9, waist=0.74, bust=0.55, jaw=0.95, chin=1.0, nose=0.95, eyes=1.1),
                   skin=(0.12, 0.15, 0.09), eye=(0.3, 1.0, 0.3), eye_glow=4.0, hair=None, beard=None, wrinkles=0.3, blotch=0.8,
                   mats={"snake": ("mail", (0.08, 0.14, 0.05)), "dress": ("cloth", (0.03, 0.07, 0.04)), "gold": ("metal", (0.7, 0.52, 0.18)),
                         "leather": ("leather", (0.05, 0.04, 0.02))},
                   wear=[("boots", "leather", dict(top="shin")), ("shirt", "dress", dict(sleeves="none", hem=None)),
                         ("skirt", "dress", dict(z1="ankle", loose=0.82, flare=0.07)), ("belt", "gold", dict(width=0.04)),
                         ("snake_hair", "snake", {})]),
    "satyr": dict(look="a satyr: a lean man from the waist up with small ram horns, pointed ears and a short beard, from the waist "
                       "down shaggy brown goat-furred legs, a sash and a set of pipes (prop)",
                  body=dict(height=1.7, bulk=0.95, ears="point", ear=1.3, nose=1.1, brow=1.15),
                  skin="tan", eye=(0.5, 0.35, 0.1), hair=("wild", (0.12, 0.07, 0.03)), beard=(0.5, (0.12, 0.07, 0.03)),
                  mats={"pelt": ("fur", (0.17, 0.11, 0.06), (0.05, 0.03, 0.015), (0.3, 0.22, 0.14)), "horn": ("horn", (0.12, 0.09, 0.06), (0.5, 0.42, 0.3)),
                        "sash": ("cloth", (0.25, 0.08, 0.04))},
                  wear=[("pelt", "pelt", dict(top="waist", belly=0.0, depth=0.035)), ("horns", "horn", dict(kind="ram", size=0.6)),
                        ("belt", "sash", dict(width=0.06))]),
    "skeleton": dict(look="an animated human skeleton: bare yellowed bones, empty eye sockets with faint pinpoints of light, "
                          "rotted scraps of cloth and a rusty mail shirt",
                     body=dict(height=1.8, skeleton=1, cheek=0.5, nose=0.3, snub=1.0, lips=0.2, jaw=1.05, brow=1.4, eyes=0.45, ears="round", ear=0.05),
                     skin=(0.5, 0.45, 0.35), skin_mat=("stone", (0.5, 0.45, 0.34), 80.0), eye=(0.9, 0.5, 0.2), eye_glow=1.5, hair=None, beard=None,
                     mats={"rags": ("cloth", (0.08, 0.07, 0.05)), "mail": ("mail", (0.2, 0.12, 0.07))},
                     wear=[("skirt", "rags", dict(z1="midthigh", loose=0.75, hem_ragged=0.12, flare=0.02))]),
    "minotaur-skeleton": dict(look="the skeleton of a minotaur: 2.7 m of yellowed heavy bones, a bull skull with long horns, faint red "
                                   "lights in the sockets",
                              body=dict(height=2.7, skeleton=1, shoulders=1.2, snout="bull", cheek=0.5, nose=0.3, lips=0.2, brow=1.5, eyes=0.45,
                                        ears="round", ear=0.05, hands=1.2),
                              skin=(0.5, 0.45, 0.35), skin_mat=("stone", (0.48, 0.43, 0.32), 80.0), eye=(1.0, 0.2, 0.05), eye_glow=2.0, hair=None, beard=None,
                              mats={"horn": ("horn", (0.12, 0.1, 0.07), (0.55, 0.5, 0.4)), "rags": ("cloth", (0.08, 0.06, 0.04))},
                              wear=[("horns", "horn", dict(kind="bull", size=1.5))]),
    "vampire-familiar": dict(look="a vampire's mortal servant: a pale, hollow-eyed man in a dark high-collared coat, waistcoat and "
                                  "breeches, polished boots, a bite scar on the neck",
                             body=dict(height=1.76, bulk=0.9, cheek=0.75),
                             skin=(0.3, 0.22, 0.2), eye=(0.15, 0.08, 0.05), hair=("short", "black"), beard=None, wrinkles=0.6,
                             mats={"coat": ("cloth", (0.03, 0.025, 0.03)), "vest": ("cloth", (0.12, 0.02, 0.03)), "breeches": ("cloth", (0.05, 0.045, 0.04)),
                                   "boots": ("leather", (0.015, 0.012, 0.01)), "brass": ("metal", (0.55, 0.42, 0.18))},
                             wear=[("trousers", "breeches", {}), ("boots", "boots", dict(top="knee")), ("shirt", "vest", dict(sleeves="long", hem=None)),
                                   ("skirt", "coat", dict(z1="knee", loose=0.8, arc=(-40, 220), off=0.035)), ("shirt", "coat", dict(sleeves="long", off=0.028, hem=None, neck=0.07)),
                                   ("belt", "boots", dict(buckle="brass"))]),
})

def _spirit(look, height, col, glow, robe, eye, eye_glow=5.0, hood=False, hair=None, wear_extra=(), skin_kind="spirit", **body):
    b = dict(height=height, bulk=0.85, cheek=0.7, legless=1)
    b.update(body)
    W = [] if robe is None else [("shirt", "robe", dict(sleeves="long", off=0.02, hem=None)),
                                  ("skirt", "robe", dict(z1="ankle", loose=0.85, flare=0.1, hem_ragged=0.14, ripple=0.02))]
    if hood:
        W.append(("hood", "robe", {}))
    W += list(wear_extra)
    return dict(look=look, body=b, skin=col, skin_mat=(skin_kind, col, glow), eye=eye, eye_glow=eye_glow, hair=hair, beard=None,
                mats={} if robe is None else {"robe": (skin_kind, robe, glow * 0.8)}, wear=W)


FOLK.update({
    "ghost": _spirit("a ghost: the translucent pale blue-white spirit of a gaunt woman in a tattered gown that trails into wisps, "
                     "long drifting hair, hollow glowing eyes", 1.75, (0.45, 0.6, 0.75), 0.7, (0.35, 0.5, 0.65), (0.7, 0.9, 1.0),
                     hair=("long", (0.4, 0.55, 0.7)), waist=0.75, bust=0.4, jaw=0.95),
    "specter": _spirit("a specter: a gaunt dark-grey ghostly figure in rags that dissolve into smoke below the waist, a skull-like "
                       "face, pale cold eyes", 1.8, (0.12, 0.14, 0.17), 0.4, (0.06, 0.07, 0.09), (0.7, 0.85, 1.0),
                       bulk=0.7, cheek=0.4, nose=0.4, snub=1.0),
    "wraith": _spirit("a wraith: a tall figure of shadow in a hooded black shroud, no face but two burning red eyes, long clawed "
                      "hands, the shroud trailing into tatters", 2.0, (0.02, 0.02, 0.025), 0.05, (0.015, 0.015, 0.018), (1.0, 0.1, 0.05),
                      eye_glow=8.0, hood=True, bulk=0.75, hands=1.3, arms=1.1),
    "shadow": _spirit("a shadow: a featureless, inky black humanoid silhouette with faint pale eye glints, edges smoking",
                      1.75, (0.005, 0.005, 0.006), 0.0, (0.005, 0.005, 0.006), (0.6, 0.65, 0.7), eye_glow=2.0, bulk=0.75,
                      nose=0.4, lips=0.2, ear=0.4, wear_extra=()),
    "invisible-stalker": _spirit("an invisible stalker made visible: a 2.4 m vague humanoid shape of swirling grey-white wind, no face, "
                                 "the lower body a tapering whirl", 2.4, (0.55, 0.6, 0.65), 0.3, None, (0.8, 0.85, 0.9),
                                 eye_glow=1.0, bulk=0.9, nose=0.3, lips=0.2, eyes=0.5),
    "air-elemental": _spirit("an air elemental: a 4.5 m roaring column of grey-white cloud and wind, a vague head and arms at the top, "
                             "flaring into a whirlwind below", 4.5, (0.6, 0.65, 0.7), 0.25, None, (0.85, 0.9, 1.0), eye_glow=3.0,
                             bulk=1.1, shoulders=1.2, nose=0.3, lips=0.2, arms=1.15),
    "fire-elemental": _spirit("a fire elemental: a 3.6 m roaring humanoid flame, white-hot core and orange-red flickering edges, "
                              "blazing eyes, a body that tapers into a fiery column", 3.6, (1.0, 0.35, 0.04), 6.0, None, (1.0, 0.95, 0.6),
                              eye_glow=12.0, hair=None, bulk=0.9, skin_kind="fire"),
    "water-elemental": _spirit("a water elemental: a 3.6 m surging wave of clear blue-green water in a vaguely humanoid shape, "
                               "foam at the crest and arms", 3.6, (0.3, 0.6, 0.65), 0.0, None, (0.8, 0.95, 1.0), eye_glow=2.0,
                               skin_kind="water", bulk=1.2, shoulders=1.15, nose=0.3, lips=0.2),
    "earth-elemental": dict(look="an earth elemental: a 3 m hulking mass of rough brown rock and packed earth, boulder fists, a "
                                 "craggy head with deep eye hollows glowing faintly",
                            body=dict(height=3.0, bulk=1.8, shoulders=1.3, neck=1.5, jaw=1.4, brow=1.7, nose=0.7, eyes=0.7, hands=1.5, feet=1.4, legs=0.85),
                            skin=(0.15, 0.11, 0.07), skin_mat=("stone", (0.17, 0.12, 0.08), 9.0), eye=(0.9, 0.6, 0.2), eye_glow=2.0, hair=None, beard=None,
                            mats={"rock": ("stone", (0.14, 0.11, 0.08), 6.0)},
                            wear=[("breastplate", "rock", dict(off=0.04, ridge=False)), ("pauldrons", "rock", dict(lames=1, size=1.35)),
                                  ("bracers", "rock", dict(off=0.03)), ("greaves", "rock", dict(off=0.03))]),
    "djinni": dict(look="a djinni: a 3.6 m genie with sky-blue skin, a black topknot and beard, gold earrings and arm bands, bare "
                        "chest, a silk sash, the lower body a swirling whirlwind of cloud",
                   body=dict(height=3.6, bulk=1.25, shoulders=1.15, jaw=1.1, brow=1.15, ears="point", ear=1.0, legless=1),
                   skin=(0.15, 0.3, 0.55), eye=(0.9, 0.85, 0.5), eye_glow=2.0, hair=("topknot", "black"), beard=(0.7, "black"),
                   mats={"cloud": ("spirit", (0.6, 0.7, 0.8), 0.4), "sash": ("cloth", (0.5, 0.3, 0.05)), "gold": ("metal", (0.75, 0.55, 0.18))},
                   wear=[("skirt", "cloud", dict(z0=None, z1="ankle", loose=0.9, flare=0.35, ripple=0.04, hem_ragged=0.15)), ("belt", "sash", dict(width=0.1)),
                         ("bracers", "gold", {})]),
})

FOLK["half-dragon"]["skin_mat"] = ("scale", (0.09, 0.01, 0.005), 90.0)
FOLK["gargoyle"]["skin_mat"] = ("stone", (0.17, 0.17, 0.16), 20.0)
FOLK["ice-devil"]["skin_mat"] = ("scale", (0.35, 0.45, 0.55), 35.0)
FOLK["hezrou"]["skin_mat"] = ("stone", (0.06, 0.08, 0.03), 45.0)

FOLK.update({
    "merfolk-skirmisher": dict(look="a merfolk warrior: a lean human torso with blue-green skin, long dark hair, and from the waist down "
                                    "a long fish tail of teal scales ending in fanned fins; a shell-and-leather harness, a spear (prop)",
                               body=dict(height=1.8, legless=2, tail_len=1.7, tail_r=0.12, flukes=1.0, ears="point", ear=0.9),
                               skin=(0.12, 0.2, 0.2), eye=(0.15, 0.4, 0.4), hair=("long", (0.02, 0.05, 0.05)), beard=None,
                               mats={"scales": ("scale", (0.03, 0.15, 0.14), 160.0), "harness": ("leather", (0.08, 0.06, 0.03))},
                               wear=[("tail_scales", "scales", {}), ("baldric", "harness", {}), ("belt", "harness", {})]),
    "merrow": dict(look="a merrow: a hulking 3 m merfolk gone savage, mottled green-grey scaly skin, a fanged underbite, ragged fins "
                        "on its head, a heavy fish tail, a harpoon (prop)",
                   body=dict(height=2.8, legless=2, tail_len=1.9, tail_r=0.15, flukes=1.2, bulk=1.4, shoulders=1.2, neck=1.3, jaw=1.4, brow=1.5,
                             ears="point", ear=1.5, mouth=1.4, hands=1.3),
                   skin=(0.07, 0.1, 0.06), eye=(0.7, 0.6, 0.1), hair=("wild", (0.03, 0.05, 0.03)), beard=None, wrinkles=1.0, blotch=1.0,
                   mats={"scales": ("scale", (0.04, 0.07, 0.04), 110.0), "harness": ("leather", (0.06, 0.05, 0.03))},
                   wear=[("tail_scales", "scales", dict(top=None)), ("belt", "harness", {})]),
    "salamander": dict(look="a salamander: a 4.5 m fire creature with a man-like torso of red-orange scales, a spiny crest, glowing eyes, "
                            "and a long snake tail; heat shimmers off it; a spear (prop)",
                       body=dict(height=2.4, legless=2, tail_len=2.8, tail_r=0.14, bulk=1.1, brow=1.4, nose=0.6, snout="reptile", snout_len=0.6,
                                 ears="point", ear=0.6),
                       skin=(0.3, 0.06, 0.02), skin_mat=("scale", (0.3, 0.06, 0.02), 120.0), eye=(1.0, 0.6, 0.1), eye_glow=6.0, hair=None, beard=None,
                       mats={"horn": ("horn", (0.1, 0.03, 0.01), (0.9, 0.5, 0.1))},
                       wear=[("horns", "horn", dict(kind="swept", size=0.8))]),
    "marilith": dict(look="a marilith: a 6 m demon with the torso of a fierce woman with six arms, dark green skin, and from the waist "
                          "down the long coiling body of a snake with green-gold scales",
                     body=dict(height=2.6, legless=2, tail_len=3.2, tail_r=0.16, bulk=1.05, waist=0.75, bust=0.5, jaw=1.0, ears="point", ear=1.0),
                     skin=(0.06, 0.13, 0.07), eye=(0.9, 0.5, 0.05), eye_glow=3.0, hair=("long", "black"), beard=None,
                     extra_arms=((-0.12, 0.01), (-0.23, 0.02)),
                     mats={"scales": ("scale", (0.12, 0.13, 0.03), 110.0), "gold": ("metal", (0.7, 0.52, 0.18))},
                     wear=[("tail_scales", "scales", {}), ("belt", "gold", dict(width=0.05))]),
})

FOLK.update({
    "ettin": _giant("an ettin: a 4 m two-headed giant, filthy and brutish, each head with its own matted hair and snarling tusked "
                    "face, hide armour and furs", 4.0, (0.2, 0.12, 0.08), None, None,
                    {"hide": ("leather", (0.12, 0.08, 0.05)), "fur": ("cloth", (0.15, 0.1, 0.06)), "rope": ("leather", (0.06, 0.05, 0.03))},
                    [("skirt", "hide", dict(z1="knee", loose=0.8, hem_ragged=0.08)), ("shirt", "fur", dict(sleeves="none", off=0.03, hem=None)),
                     ("belt", "rope", {})],
                    heads=(-0.11, 0.11), bulk=1.5, shoulders=1.35, jaw=1.3, brow=1.5, nose=1.3),
    "glabrezu": _fiend("a glabrezu: a 4.5 m demon with a dog-like snarling head, curling ram horns, rust-red hide, two massive "
                       "pincer arms and a smaller pair of clawed arms below them", 4.5, (0.1, 0.03, 0.02), wings=None, horns=("ram", 1.2), tail=0,
                       snout="canine", snout_len=0.9, bulk=1.5, shoulders=1.3, hands=1.6, neck=1.2, eye=(0.9, 0.5, 0.05)),
    "treant": dict(look="a treant: a 9 m living oak, a gnarled trunk of deep-furrowed bark for a body, root-like legs, branch arms, a "
                        "craggy bark face with knot-hole eyes, a crown of leafy boughs",
                   body=dict(height=9.0, bulk=1.6, waist=1.2, shoulders=1.15, arms=1.15, hands=1.5, legs=0.85, feet=1.6, neck=1.6, brow=1.7,
                             nose=1.6, jaw=1.3, eyes=0.7, ears="round", ear=0.3),
                   skin=(0.12, 0.08, 0.05), skin_mat=("stone", (0.13, 0.09, 0.05), 6.0), eye=(0.6, 0.5, 0.1), eye_glow=1.5, hair=None, beard=None,
                   mats={"bark": ("stone", (0.11, 0.075, 0.045), 4.0), "leaves": ("cloth", (0.06, 0.14, 0.03))},
                   wear=[("branches", "bark", dict(leaves="leaves", n=12, size=1.3))]),
    "shambling-mound": dict(look="a shambling mound: a 2.4 m heap of rotting vines, moss and muck shaped roughly like a hunched man, "
                                 "dripping weeds and leaves, no face",
                            body=dict(height=2.4, bulk=1.7, waist=1.3, belly=0.8, shoulders=1.2, neck=1.5, arms=1.15, hands=1.3, nose=0.3, eyes=0.4,
                                      brow=1.6, ears="round", ear=0.2, lid=-40.0, lid_low=-40.0),
                            skin=(0.06, 0.08, 0.03), skin_mat=("stone", (0.06, 0.08, 0.03), 18.0), eye=(0.06, 0.08, 0.03), hair=("wild", (0.05, 0.08, 0.02)),
                            beard=None, mats={"vines": ("cloth", (0.05, 0.09, 0.025)), "moss": ("cloth", (0.08, 0.11, 0.03))},
                            wear=[("bandages", "vines", dict(rows=2.0, loose=1.0)), ("skirt", "moss", dict(z1="knee", loose=0.85, hem_ragged=0.15))]),
    "tarrasque": dict(look="the tarrasque: a 15 m reptilian titan standing upright, a reflective armoured carapace on its back, two "
                             "great forward horns, a mouth of sword-length teeth, massive clawed limbs, a long spiked tail",
                      body=dict(height=15.0, bulk=2.7, waist=1.5, belly=0.6, shoulders=1.5, neck=1.9, legs=0.8, arms=1.1, hands=1.6, feet=1.7,
                                snout="reptile", snout_len=1.4,
                                brow=1.7, jaw=1.4, eyes=0.6, ears="round", ear=0.2),
                      skin=(0.08, 0.07, 0.04), skin_mat=("scale", (0.09, 0.08, 0.04), 40.0), eye=(0.9, 0.6, 0.05), eye_glow=3.0, hair=None, beard=None,
                      mats={"shell": ("metal", (0.15, 0.14, 0.1)), "horn": ("horn", (0.1, 0.08, 0.05), (0.6, 0.55, 0.45)), "tail": ("scale", (0.09, 0.08, 0.04), 40.0)},
                      wear=[("breastplate", "shell", dict(off=0.05, ridge=False)), ("pauldrons", "shell", dict(lames=2, size=1.3)),
                            ("horns", "horn", dict(kind="bull", size=1.6)), ("tail", "tail", dict(length=2.0, r=0.08))]),
})
FOLK["glabrezu"]["extra_arms"] = ((-0.16, -0.02),)
FOLK["glabrezu"]["mats"]["chitin"] = ("horn", (0.08, 0.025, 0.015), (0.35, 0.2, 0.12))
FOLK["glabrezu"]["wear"].append(("pincers", "chitin", dict(size=1.5)))
PEOPLE.update(FOLK)


def _mat(name, spec):
    kind, col = spec[0], spec[1]
    if kind == "skin":
        return K.skin(name, col, scale=K.SCALE)
    if kind == "horn":
        from dragon import horn_mat
        return horn_mat(name, col, spec[2] if len(spec) > 2 else (0.6, 0.55, 0.45))
    if kind == "fur":                                              # ("fur", base, dark, pale)
        return K.fur_mat(name, base=col, dark=spec[2], pale=spec[3], rough=0.7)
    if kind == "feather":
        from bird import feather_mat
        return feather_mat(name, col, spec[2] if len(spec) > 2 else tuple(min(1.0, c * 1.6) for c in col))
    if kind == "stone":
        return K.scales(name, col, tuple(c * 0.35 for c in col), size=spec[2] if len(spec) > 2 else 30.0, metal=0.0, rough=0.85)
    if kind == "glow":
        return K.glow(name, col, spec[2] if len(spec) > 2 else 4.0)
    if kind == "scale":                                            # reptile scales, not metal
        return K.scales(name, col, tuple(c * 0.4 for c in col), size=spec[2] if len(spec) > 2 else 90.0, metal=0.0, rough=0.45)
    if kind == "spirit":                                           # pale, faintly self-lit ectoplasm, matte
        m = K.glow(name, col, spec[2] if len(spec) > 2 else 0.6, base=tuple(c * 0.6 for c in col))
        m.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.65
        return m
    if kind == "fire":                                             # dark ember crust with saturated flame flowing through it
        m, nt, b = K._new(name); N = K.Nodes(nt)
        P = N.rest()
        mp = N.node("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (1.0, 1.0, 0.35); N.link(P, mp.inputs[0])
        n = N.noise(mp.outputs[0], spec[2] if len(spec) > 2 else 6.0, 5.0, 0.65)
        heat = N.ramp(n, [(0.35, (0, 0, 0)), (0.75, (1, 1, 1))])
        flame = N.ramp(n, [(0.35, (0.25, 0.015, 0.0)), (0.55, (0.9, 0.18, 0.0)), (0.75, (1.0, 0.55, 0.05)), (0.9, (1.0, 0.9, 0.5))])
        N.link(N.mix(heat, (0.02, 0.008, 0.005), (0.3, 0.06, 0.0)), b.inputs["Base Color"])
        N.link(flame, b.inputs["Emission Color"])
        N.link(N.math("MULTIPLY", heat, 2.2), b.inputs["Emission Strength"])
        K._set(b, rough=0.7)
        return m
    if kind == "water":
        return K.glass(name, col, rough=0.05, ior=1.33)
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
            "hip": B.T - 0.02, "waist": B.T + 0.12}[v]


def make(mid):
    E = PEOPLE[mid]
    look = f"{mid.replace('-', ' ').capitalize()} (SRD 5.2.1), built in Blender: {E['look']}."

    def build(fast):
        pre = "".join(w[0].upper() for w in mid.split("-"))[:3] + "_"
        B = Body(pre[:-1], fast=fast, **E["body"])
        M = {k: _mat(pre + k, v) for k, v in E["mats"].items()}
        if E.get("skin_mat"):                                     # constructs: the body is stone, metal or clay
            skin = _mat(pre + "Skin", E["skin_mat"])
        else:
            skin = K.skin(pre + "Skin", SKINS[E["skin"]] if isinstance(E["skin"], str) else E["skin"], scale=K.SCALE,
                          wrinkles=E.get("wrinkles", 0.5), blotch=E.get("blotch", 0.3))
        M["skin"] = skin
        eye = K.glow(pre + "Eye", E["eye"], E["eye_glow"], base=tuple(c * 0.3 for c in E["eye"])) if E.get("eye_glow") else K.eye(pre + "Eye", E["eye"])
        for dz, dy in E.get("extra_arms", ()):                      # more pairs of arms below the first, rigid to the chest
            arm_b = lambda bn: bn and (bn.split(".")[0] in ("upper_arm", "forearm", "hand") or bn.split(".")[0] in B.FINGERS)
            d = np.array([0, dy, dz])
            B.S.ops = B.S.ops + [(o[0], (lambda P, f=o[1], d=d: f(P - d.astype(P.dtype))), o[2], "chest", o[4]) for o in B.S.ops if o[0] == "u" and arm_b(o[3])]
        arm = K.armature(pre + "Rig", B.bones())
        B.build(arm, skin, eye)
        if E.get("hair"):
            style = E["hair"][0]
            if any(w[0] == "hood" for w in E["wear"]) and style in ("long", "wild", "ponytail"):
                style = "short"                                    # under a hood
            hc = HAIR[E["hair"][1]] if isinstance(E["hair"][1], str) else E["hair"][1]
            helm = any(w[0] in ("helmet", "hood") or (w[0] == "cloak" and w[2].get("hood_up")) for w in E.get("wear", ()))
            O.hair(B, arm, K.hair(pre + "Hair", hc), pre + "Hair", style=style, tufts=not helm)
        if E.get("beard"):
            bc = HAIR[E["beard"][1]] if isinstance(E["beard"][1], str) else E["beard"][1]
            O.beard(B, arm, K.hair(pre + "Beard", bc), pre + "Beard", length=E["beard"][0])
        for i, (fn, mat, kw) in enumerate(E["wear"]):
            kw = dict(kw)
            for k in ("z1", "top", "hem", "bottom"):
                if k in kw:
                    kw[k] = _z(B, kw[k])
            for k in ("trim", "buckle", "pouch", "straps", "sole", "lining", "membrane", "leaves"):
                if k in kw and isinstance(kw[k], str):
                    kw[k] = M[kw[k]]
            getattr(O, fn)(B, arm, M[mat], f"{pre}{i:02d}_{fn}", **kw)
        import weapons                                             # held weapons and shields (weapons.WEAPONS[mid])
        weapons.equip(B, arm, mid)
        return arm
    return build, look
