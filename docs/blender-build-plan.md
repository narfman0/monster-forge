# Blender-built SRD monsters: plan (draft, 2026-12-21)

Goal: a hand-modelled-quality model for each of the 330 SRD 5.2.1 monsters, built in
Blender by script (no image or mesh generation), rigged, animated, and exported in the same
layout the AI route writes, so Godot, the viewer and the shots read either one.

Status (2026-12-22): all six pilot kits exist and five pilots run end to end (goblin-warrior, wolf, giant-spider, owlbear,
harpy, young-red-dragon: built, baked, rigged, animated, in the viewer as `srd-built`). Three tables turn kits into many
recipes: `dragons.py` (40 true dragons), `people.py` (25 human NPCs on `outfit.py`) and `beasts.py` (37 furred beasts,
draft). `data/build_plan.json` holds the per-monster kit, wave and status; `python3 tools/build_plan.py` regenerates it
(and prints the wave lists). Batch with `tools/build/batch.py` (see "Batches").

### Kit and table status

| kit / table | covers | state | known problems (next pass) |
|---|---|---|---|
| `humanoid.py` + `outfit.py` + `people.py` | 25 NPCs (115 humanoid-kit monsters) | knight, mage, guard look right | tabard panels flat; hood cowl gaps at the shoulders (done 12-22: tufted hair, loose shirts/trousers, goatee/short/full beards) |
| `quadruped.py` | wolf, owlbear | good (wolf), plush (owlbear) | owlbear: facial disc rim, barring, claws |
| `beasts.py` | 37 beasts | **draft, not up to the bar** | fur matte since 12-22 (dark coats read grey before); bears rebuilt stocky; cat head small, hind thigh lumpy; horse head long |
| `arthropod.py` | giant-spider (15 arthropods) | good | insects, scorpions, crabs, centipedes not yet |
| `dragon.py` + `dragons.py` | 40 true dragons | young red good; wing chain now `wing_x_01..05` like the fly mocap | wing backs bake pale (two-sided thin membrane); wings spread too high; metallic scales glitter when small; forearms fused to the chest fixed 12-22 (Quad forearm_clear): attack 8.4x -> 7.2x, the rest is shoulder-joint stretch in the swipe |
| harpy recipe | winged bipeds | reads as a harpy | feathers sparse; plumage reads like a tube top |
| `people.py` FOLK | 25 monstrous people (giants, ogre, hobgoblins, bugbears, vampires, ghouls, zombies, mummies, wight, flesh golem, oni, hags) | hill giant, mummy, oni, bugbear checked | hair still helmet-like; clothes skin-tight |
| `spiders.py` | spider, giant-wolf-spider, phase-spider | build | slightly greyish still (matte spec 0.22 since 12-22); death clip skin stretch ~7x where the hind legs touch the abdomen (splay them clear) |
| `serpent.py` + `snakes.py` | 5 snakes + purple worm | viper and worm read | done 12-22: worm rears with hooked tooth rings and a dark throat, anaconda spots bold, hides matte |
| `bugs.py` (Bug on arthropod) | scorpions, crabs, fire beetle, wasp, ankheg | all read | done 12-22: insects low and stocky, elytra in body colour; centipede kind added |
| `oozes.py`, `swimmer.py` + `sea.py`, birds, REPTILE/AMPHIB beasts | oozes, mimic, sharks, whales, fish, raptors, bats, crocodiles, frogs | read | drafts |
| Body `legless=2` / `extra_arms` / `heads` | merfolk, merrow, salamander, marilith, ettin, glabrezu, treant, shambling mound, tarrasque | merfolk promoted (swim clip OK) | glabrezu pincers and theropod tarrasque done 12-22; hydra necks strike in unison (one chain) |
| `tentacles.py` (tent hub rig) | octopus, giant octopus, kraken, aboleth, roper, otyugh, darkmantle, xorn, cloaker | read | cloaker membrane thin |
| `swarms.py` (root rig) | rats, bats, insects, ravens, venomous snakes, piranhas, crawling claws | units read | static cluster; game spreads units |
| `plants.py` (plant/object rig) | awakened tree/shrub, shrieker, violet fungus, troll limb, flying sword, rug | read | leaf clumps hug branch tips since 12-22 |
| `torso.py` graft; dragon `shell`/`heads`; `ribs` extra | centaur, lamia, drider, dragon turtle, hydra, warhorse skeleton | read | drider spider greyish |
| export / promote | every built creature | `orient_islands` flips inside-out pieces of the game mesh (black game mesh); `Part.object` keeps recalc only if signed volume holds; `audit.py` checks export, budget, textures, rig, clips | |

All 330 SRD 5.2.1 monsters have a recipe (2026-12-22). Promotion runs in `mf-batch-all` then `mf-batch-next`.

### Lessons (kept here so the next pass does not relearn them)

- Surface-nets meshes have non-manifold pinch edges; Collapse decimation never touches them and stalls (101k for a 30k
  budget). `export_game.py` splits them first.
- Furred bodies bake onto a smooth `*_GameProxy` envelope (kit.Fur envelope=True, kit.game_proxy) instead of the
  decimated fur itself; smart-UV on decimated fur gave one island per triangle and black specks.
- The bake reaches `BAKE_REACH` x height out and 2.5x that back (default 0.022).
- Built quadrupeds must not be re-stood upright by ext_prep/ext_rig (`ext.upright: false`); quadcanon re-runs on
  already-canonical names so `canon.json` exists and the mocap (fox, dragon) drives them.
- Scale density follows body size (`dragon.scale_mat`: ~38 scales per metre / u): fixed density looked like glitter.
- Long batches die with the Hermes terminal (SIGTERM ~10 min): run them as `systemd-run --user --unit=mf-batch-<name>`.

## Where we start

- **AI route (done):** 330/330 rigged, 330 with clips, 331 painted, ~59 GB in `out/srd-5.2.1/`.
  Look is decent from the front; backs, hands and faces are soft, topology is a decimated
  remesh. These stay as the fallback and as concept art for the built ones.
- **Scripted route (proven on four characters, outside this repo):** `kit.py` (signed-distance
  shapes meshed with surface nets, each shape tagged with its bone so skin weights come from
  the same shapes; lathes, tubes, ribbons, scales, fur, procedural materials on a `rest`
  attribute) and `humanoid.py` (one body field, five-fingered hands, face, `wear()` clothing
  that moves with the skin). Four characters of different builds were made this
  way; once `humanoid.py` existed each took about two hours.
- **Hand-built reference:** the user's own swashbuckler `.blend` is the bar: 185 parts,
  ~970k triangles, 95 bones, 20 procedural materials, no image textures, subsurf/solidify
  modifiers. Film quality, not game budget.
- **MPFB** (MakeHuman for Blender 2.0.18) plus the CC0 MakeHuman asset pack were installed
  into Blender 5.3 on `ai` on 2026-12-21. Not yet tried headless. It gives a clean quad human
  base mesh with UVs, skins and game-engine rigs: a better start than the SDF body for
  anything that must hit a game budget.

## Blender MCP

None is installed. Blender's own Lab MCP server (add-on for 5.1+, plus a stdio server) needs a
running Blender with the add-on enabled; third-party headless servers run Python in
background Blender. For 330 models the source of truth must be build scripts: reproducible,
diffable, re-runnable after a kit fix, and runnable headless on `ai` or the 9900x. An MCP adds
one thing the scripts lack: a live Blender window the user can watch and nudge. Worth it
only for co-modelling sessions on the 9900x desktop; it does not change the batch.

## Pipeline (working, 2026-12-21)

```sh
tools/build/run.sh <id> fast                     # quick build + look sheet (about 30 s + 10 s)
tools/build/run.sh <id>                          # make (hero.blend), look, export (game.glb), look at the game mesh
env -i HOME=$HOME PATH=/usr/bin:/bin PIL_PYTHON=~/.cache/mf-venv/bin/python \
  ~/.cache/mf-venv/bin/python tools/build/promote.py <id>     # import, QA, LODs, rig, clips (source srd-built)
tools/build/bl.sh tools/build/look_clip.py -- <id>             # clip sheet of the rigged model
python3 -I tools/sync_assets.py push --sources srd-built       # the private viewer, ?source=srd-built
systemd-run --user --unit=mf-batch-x --working-directory=$PWD --setenv=HOME=$HOME --setenv=PATH=/usr/bin:/bin \
  /usr/bin/python3 tools/build/batch.py <ids...> --jobs 4    # build+export+promote many; one line each in out/srd-built/_batch.log
```

- `tools/build/recipes/<id>.py` defines `build(fast)` with `kit.py` / `humanoid.py` (moved from the private
  shots project; same conventions: metres, Z up, facing -Y, A-pose). `make.py` writes
  `out/srd-built/<id>/hero.blend` + `hero.json`; `look.py` the look sheets in `look/`.
- `export_game.py`: hero parts joined into "hi"; each part decimated (Collapse, X symmetry) to its area
  share of the budget (faces x3, hands x1.6) and joined into "low", weights limited to 4; smart UV with
  the head's islands scaled 1.8x; Cycles bakes base colour, roughness, metallic (and emission) through an
  Emission swap of each Principled input, plus tangent normals (with the materials' bump) and AO; ORM packed;
  one glTF material (occlusion through a `glTF Material Output` group); turned to face +Y; `game.glb`.
  Budget: the AI route's `TRI_BUDGET_BY_SIZE` x 2.5 (tiny 12.5k .. gargantuan 62.5k), texture 2048 for
  tiny/small, 4096 otherwise. The goblin: 1.38M hero triangles -> 20k, bake ~60 s on CPU.
- `promote.py`: `srd-built` is a local source (`tools/sources.py`); `tools/build_plan.py` writes
  `data/registry/srd-built.json` from every monster with a `game.glb`. The glb goes through
  `ext_import` (provider "built", no decimation, override `yaw: 0` because it already faces +Y), QA, LODs;
  bipeds keep their own skeleton via `ext_rig` (UAL clips; `forge.py promote` puts the UAL idle, walk,
  attack, hit and death over the procedural ones), other plans use `forge.py rig/anim`.
- Kit materials now carry grime (Cycles AO in creases, broken by noise), worn edges (pointiness), scuffs,
  cloth stains and skin wrinkles/blotches, all baked into the game textures.

## Architecture

1. **Kits** (`tools/build/`, public; moved from the private shots project after a `git grep`
   for non-SRD names). One per anatomy, each a parametric body with its skeleton:
   `humanoid` (exists; add ape, goblinoid, giant, skeletal, armour and outfit library),
   `dragon` (four legs, wings, neck and tail chains; age and colour parameters; wingless,
   multi-neck and two-legged variants), `quadruped` (plantigrade, digitigrade and hoofed legs;
   canine, feline, equine, bovine, ursine, rodent and reptile heads; fur and scale skins),
   `wings` module (feathered, bat, insect), `avian`, `theropod`, `arthropod` (segments, leg
   count, chelae, stinger), `serpent` (body chain plus humanoid-torso or fish-tail joins),
   `aquatic`, `tentacle`, `ooze`, `spectral_elemental` (shader-led forms, robes, wisps),
   `plant`, `swarm` (one unit from another kit, instanced), and two bespoke scripts.
2. **Recipe per monster** (`data/build/srd-5.2.1/<id>.py`): kit parameters plus the parts
   that kit lacks. Look sources, in order: the user's words, the SRD stat block, the
   registry's `reference_prompt` and `visual_profiles.json`, and the monster's own AI
   `ref.png` as concept art.
3. **Two outputs per monster:**
   - `hero.blend`: the full-detail build for renders and campaign shots (asset server
     `raw/`, sha256 pinned like the hand-built heroes).
   - Game GLB: remesh/decimate to `TRI_BUDGET_BY_SIZE` with the existing importance
     decimator, UV unwrap, bake the procedural materials to base colour, normal (from the
     hero mesh) and ORM at 1-2k, transfer skin weights from the hero mesh, LODs with
     `blender_lods.py`. Written to `out/srd-5.2.1/<id>/built/` with the same file names and a
     manifest `route: "built"`; the viewer shows AI and built side by side; a monster switches
     to built only when the user approves it.
4. **Skeletons match the animation sources** so clips carry over without new tools: humanoid
   bones as `ext_rig.map_bones` expects (UAL clips), quadruped, dragon and horse bones named
   like the `data/quadmocap/` templates, everything else on the procedural `anim.py` sets.

## Per-monster loop (gates)

1. Recipe from the look sources; note which choices are invented.
2. `fast` build, then full build; look sheet: front, three-quarter, back, head close-up.
3. **Gate 1, look:** one contact sheet per batch of 6-10, built next to the AI model.
4. Posed check in walk and attack (rest poses hide rig faults), then the game export.
5. **Gate 2, game:** tri count, texture bake coverage, clip stretch, the viewer render.
6. `build_plan.json` status: `todo` -> `look_ok` -> `exported` -> `approved`.

## Waves

Each wave starts by building or extending its kit on one hard case, shown to the user
before the rest of the wave. Counts: kit totals humanoid 115, quadruped 70, dragon 44,
avian 16, arthropod 15, serpent 15, spectral/elemental 11, plant 9, aquatic 9, tentacle 8,
ooze 7, swarm 7, theropod 2, bespoke 2.

0. **Infrastructure:** move the kits into `tools/build/`, the export path (bake, decimate,
   weight transfer, LODs, GLB), MPFB versus SDF body test on one human, viewer toggle,
   `build_plan.json` status reporting.

### Wave 1: Pilots (one per new kit, same six as the AI pilots, for side-by-side) (6)

- **humanoid** (2): goblin-warrior, harpy (+wings)
- **quadruped** (2): owlbear, wolf
- **dragon** (1): young-red-dragon
- **arthropod** (1): giant-spider

### Wave 2: Dragons (one parametric kit) (43)

- **dragon** (43): black-dragon-wyrmling, young-black-dragon, adult-black-dragon, ancient-black-dragon, blue-dragon-wyrmling, young-blue-dragon, adult-blue-dragon, ancient-blue-dragon, brass-dragon-wyrmling, young-brass-dragon, adult-brass-dragon, ancient-brass-dragon, bronze-dragon-wyrmling, young-bronze-dragon, adult-bronze-dragon, ancient-bronze-dragon, copper-dragon-wyrmling, young-copper-dragon, adult-copper-dragon, ancient-copper-dragon, dragon-turtle [wingless, shell module], gold-dragon-wyrmling, young-gold-dragon, adult-gold-dragon, ancient-gold-dragon, green-dragon-wyrmling, young-green-dragon, adult-green-dragon, ancient-green-dragon, hydra [wingless, five necks], pseudodragon [tiny dragon, same kit], red-dragon-wyrmling, adult-red-dragon, ancient-red-dragon, silver-dragon-wyrmling, young-silver-dragon, adult-silver-dragon, ancient-silver-dragon, white-dragon-wyrmling, young-white-dragon, adult-white-dragon, ancient-white-dragon, wyvern [two legs, wing-arms, stinger]

Ten colour designs (horns, frills, crest, snout, scale pattern) times four ages (scale,
proportion, horn growth) covers 40 of these.

### Wave 3: People and giants (humanoid kit exists) (35)

- **humanoid** (35): assassin, bandit, bandit-captain, berserker, cloud-giant, commoner, cultist, cultist-fanatic, druid, ettin, fire-giant, frost-giant, gladiator, guard, guard-captain, hill-giant, knight, mage, archmage, noble, ogre, pirate, pirate-captain, priest-acolyte, priest, scout, spy, stone-giant, storm-giant, tough, tough-boss, troll, vampire-familiar, warrior-infantry, warrior-veteran

Most of the cost is a shared outfit and armour library; the NPC stat blocks then become
mostly body settings plus a costume.

### Wave 4: Quadrupeds (68)

- **quadruped** (68): basilisk [eight-legged lizard], blink-dog, bulette, centaur-trooper [+ humanoid torso], chimera (+wings), death-dog, gorgon, griffon (+wings), hell-hound, hippogriff (+wings), lamia [+ humanoid torso], manticore (+wings), nightmare, pegasus (+wings), rust-monster, warhorse-skeleton, sphinx-of-wonder (+wings), sphinx-of-lore (+wings), sphinx-of-valor (+wings), unicorn, winter-wolf, worg, ankylosaurus, baboon, badger, black-bear, boar, brown-bear, camel, cat, crocodile, deer, dire-wolf, draft-horse, elephant, elk, frog, giant-badger, giant-boar, giant-crocodile, giant-elk, giant-frog, giant-goat, giant-hyena, giant-lizard, giant-rat, giant-toad, giant-weasel, goat, hippopotamus, hyena, jackal, lion, lizard, mammoth, mastiff, mule, panther, polar-bear, pony, rat, rhinoceros, riding-horse, saber-toothed-tiger, tiger, triceratops, warhorse, weasel

"Giant X" shares X's recipe with new proportions; horse, dog, cat, bear and reptile
families each start from one base.

### Wave 5: Monstrous bipeds (78)

- **humanoid** (78): animated-armor, azer-sentinel, balor (+wings), barbed-devil, bearded-devil, bone-devil (+wings), bugbear-stalker, bugbear-warrior, chain-devil, clay-golem, deva (+wings), doppelganger, dretch, dryad, efreeti, erinyes (+wings), ettercap, flesh-golem, gargoyle (+wings), ghast, ghoul, glabrezu, gnoll-warrior, goblin-minion, goblin-boss, green-hag, grimlock, half-dragon [dragon head/scale module], hezrou, hobgoblin-warrior, hobgoblin-captain, homunculus (+wings), horned-devil (+wings), ice-devil, imp (+wings), incubus (+wings), iron-golem, kobold-warrior, lich, magmin, medusa, dust-mephit (+wings), ice-mephit (+wings), magma-mephit (+wings), steam-mephit (+wings), minotaur-of-baphomet, mummy, mummy-lord, nalfeshnee (+wings), night-hag, oni, pit-fiend (+wings), planetar (+wings), quasit, rakshasa, sahuagin-warrior, satyr, sea-hag, shield-guardian, skeleton, minotaur-skeleton, solar (+wings), sprite (+wings), stone-golem, succubus (+wings), vampire-spawn, vampire, vrock (+wings), werebear, wereboar, wererat, weretiger, werewolf, wight, zombie, ogre-zombie, ape [ape proportions], giant-ape [ape proportions]

Needs a head library (horns, tusks, snouts, beaks, animal heads reused from wave 4) and a
skeletal/decayed skin module.

### Wave 6: Birds, theropods, arthropods, serpents and tails, sea creatures (56)

- **avian** (16): axe-beak, cockatrice, roc, stirge, bat, blood-hawk, eagle, giant-bat, giant-eagle, giant-owl, giant-vulture, hawk, owl, pteranodon, raven, vulture
- **serpent** (15): behir, couatl, grick, guardian-naga, marilith [humanoid + snake tail, six arms], merfolk-skirmisher [humanoid + fish tail], merrow [humanoid + fish tail], purple-worm, salamander [humanoid + snake tail], spirit-naga, constrictor-snake, flying-snake, giant-constrictor-snake, giant-venomous-snake, venomous-snake
- **arthropod** (14): ankheg, chuul, drider [+ humanoid torso], phase-spider, remorhaz, crab, giant-centipede, giant-crab, giant-fire-beetle, giant-scorpion, giant-wasp, giant-wolf-spider, scorpion, spider
- **aquatic** (9): archelon, giant-seahorse, giant-shark, hunter-shark, killer-whale, piranha, plesiosaurus, reef-shark, seahorse
- **theropod** (2): allosaurus, tyrannosaurus-rex

### Wave 7: Tentacles, oozes, spirits and elementals, plants and objects, swarms, one-offs (44)

- **spectral_elemental** (11): air-elemental, djinni, earth-elemental, fire-elemental, ghost, invisible-stalker, shadow, specter, water-elemental, will-o-wisp, wraith
- **plant** (9): animated-flying-sword, animated-rug-of-smothering, awakened-shrub, awakened-tree, shrieker-fungus, violet-fungus, shambling-mound, treant, troll-limb
- **tentacle** (8): aboleth, cloaker [manta cloak], darkmantle, kraken, otyugh, roper, giant-octopus, octopus
- **ooze** (7): black-pudding, gelatinous-cube, gibbering-mouther, grayooze, lemure, mimic, ochre-jelly
- **swarm** (7): swarm-of-crawling-claws, swarm-of-bats, swarm-of-insects, swarm-of-piranhas, swarm-of-rats, swarm-of-ravens, swarm-of-venomous-snakes
- **bespoke** (2): tarrasque [kaiju], xorn [radial tripod]

Elementals, spirits and oozes are mostly shader and volume work; their game versions need
a stylised mesh, since glTF carries no volumes.

## Effort (rough)

From the four characters built so far: a new kit is about a day, a recipe on an existing kit
20 minutes (a dragon colour at a new age) to two hours (an armoured NPC with gear). Roughly:
wave 0 1-2 days, wave 1 4-5 days (four new kits plus the export path), then 2, 5, 6, 10, 8
and 8 days for waves 2-7: on the order of 45 working days, gated by review. Builds run on
CPU (a full humanoid is ~100 s on `ai`); renders and bakes can go to the 9900x.

## Risks

- **Budget gap:** hero builds are ~1M triangles; the game budget is 5-25k. The bake and
  weight transfer in wave 0 decide whether the built models are better than the AI ones in
  Godot, not only in renders. Test that on the first pilot before building more.
- **Organic anatomy is the kits' weak spot:** fur, feathers, wing membranes and animal
  faces have not been built yet; the first quadruped and dragon will show how far SDF
  shapes go before something like sculpted base meshes is needed.
- **Sameness:** parametric kits make related monsters look alike. Each recipe needs one
  feature the AI ref or stat block calls out (the gorgon's plates, the rust monster's
  antennae).
- **Public repo:** kits, recipes and SRD names only. Campaign characters stay in the private
  shots project.
