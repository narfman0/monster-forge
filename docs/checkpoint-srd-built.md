# Checkpoint 2026-12-22 14:05: Blender-built SRD creatures (source `srd-built`)

Goal: every SRD 5.2.1 creature modelled in headless Blender by script (no AI meshes), with a textured
game mesh within budget, its own rig and animation clips, published to the viewer and the asset server.
Runs only on `ai` (CPU Blender, local venv and mocap; no GPU box). 9900x is not used.
Plan and kits: `docs/blender-build-plan.md`. Equipment rule: `docs/equipment.md` (hands stay empty).

## State

- 2026-12-23 02:10: all 330 creatures promoted; audit 307/330 pass. The rest are old-model dragons (attack ~7-8x;
  rebuilt ones pass: ancient-brass attack 3.81) and a few queued humanoids, all in `mf-batch-rebuild` (~106 stale left,
  ~12/h).
- All 330 creatures have recipes (`tools/build/recipes/`). 190 have a promoted game model
  (`out/srd-built/<id>/model_rigged.glb` + `anims/`).
- Running as systemd **user** units. They survive a Hermes restart, so leave them alone:
  - `mf-batch8`: `batch.py $(cat out/srd-built/_queue_8.txt) --jobs 8`. About 204 left at 14:00, about
    17/h; furred beasts take 45-90 min each under load.
  - `mf-batch-rebuild`: waits for mf-batch8, then
    `batch.py --retry-failed --stale-before f19ffef --jobs 8`, which rebuilds about 150 creatures promoted
    before today's kit fixes plus anything that failed.
  - `mf-publish.timer` (:15/:45): `sync_assets.py push --sources srd-built` publishes to the viewer
    (`http://srv:5070/viewer/?source=srd-built`) and hard-links into the asset server
    (`http://srv.blastedstudios.com:49200/assets/monster-forge-srd-built/<id>/`).
- Progress: `out/srd-built/_batch.log`, one OK/FAILED line per creature.

## Landed today (all pushed)

- Humanoid UAL retarget: trim/skirt weights fixed (guard, priest now use UAL clips); `Part.add` rejects
  per-vertex arrays of the wrong length; `audit.py` flags humanoids left on procedural clips.
- `tools/build/stretch.py`: skin stretch per clip for every creature. The audit gates it at 7x (10x death).
- Dragons: `Quad(forearm_clear)`; a signature head per colour and horn growth with age; thicker wings;
  hydra necks fanned out.
- Export: small pieces (eyes, teeth) keep real UV islands, so no more black eyes or teeth (`a06f7e0`).
- Horses (`equine=1`), spider leg clearance, centaur head, monster-biped species features, shrub, harpy
  (vulture legs, within budget), quadruped leg/trunk junction softening (`cdfcf1f`).
- `blender_clips.py`: a stub tail no longer crashes the clip report (elk, bears, goats).
- Reverted: baked held weapons. `tools/build/weapons.py` stays for runtime-prop export only.

## Next, in order

1. When `mf-batch-rebuild` finishes: `~/.cache/mf-venv/bin/python tools/build/audit.py`, then
   `tools/build/bl.sh tools/build/stretch.py -- <ids>` for anything without a fresh `anims/stretch.json`.
   Fix what fails.
2. Verify `cdfcf1f` (quadruped junctions) with real promotes of young-red-dragon, owlbear and wolf. The
   agent measured only a surrogate (re-weighting the already-promoted meshes): dragon attack 7.0 -> 4.4,
   hydra attack 7.45 -> 4.25, wolf run 5.84 -> 5.19. It was stopped before its full promote, and the
   owlbear is unmeasured.
3. Small quadrupeds (16:00 onward): the meshing box now grows to fit the body (the rat and weasel had been clipped
   into open rings), blend radii are capped at 0.2u, the clips handle a root bone below the pelvis, and
   `_leg_gap` is opt-in. `mf-batch-rebuild` was restarted with rat, weasel, badger and the six heavy beasts (rump fix 84a6fad) added.
   Heavy-beast rump fixed (84a6fad, thigh=/croup_drop=); doppelganger, lich, centaur head, bugbear face polished (acc6c29).
4. Known weak spots: bugbear face (dark mask), camel (crude), gaskin heavy and hooves small on
   horses, bronze/copper horn rings subtle, hair at fast quality on grafted torsos.
5. Evening (19:00-23:20): leg_gap slot between the legs (6e2431f) fixed UAL rejections on bulky humanoids;
   export floors inside the triangle budget (0776ff0); tarrasque rigs as a theropod (a6ccad2) and is promoted.
   `mf-batch8` stopped at 23:22 (its remaining dragons are re-queues covered by the rebuild). `mf-batch-rebuild` now runs `--jobs 6 --min-free 9`, the 8 never-promoted creatures first, (OOM kills on ancient dragons, kraken, chimera, ettin)
   with `_queue_fix.txt` (34 redesigned or leg-gap creatures) + `--retry-failed` + `--stale-before f19ffef`.
   Weak spots: the tarrasque reads as a chubby dino (carapace small, legs thin); scout run (cloak hem), glabrezu,
   skeleton neck and lich run still over the stretch gate.
6. Dec 23 morning: second visual review (221 creatures, ~/.hermes/cache/scratch/qa2/) -> 58 creatures redesigned
   (901ff60 beast heads/elementals, 111c6f7 quad heads, 2d2f3c7..41631b6 basilisk/stirge/bats/sharks/crabs,
   44a190d..bdb664e dragon-turtle/tentacles/oozes, b7ff5da head camera). `mf-batch-looks` rebuilds them after
   `mf-batch-rebuild` (list in out/srd-built/_queue_looks.txt, skipping any rebuilt after the commit in `_queue_looks.rev`).
   Still weak: bugbears/minotaur/hezrou/nalfeshnee old hood heads, water elemental humanoid torso, lion face.
7. Dec 23 afternoon: stretch fixes (e9728b3/c7e5e31/6e2af11 humanoid leg slot + head seam, c98f97f quad bears/pillars/horses,
   b6be8e3 ankheg/beetle/drider); stretch.py now skips sub-1e-3*H edges like the forge gate (b71045c).
   `mf-chain` (out/srd-built/_chain.sh) waits for mf-batch-looks, rebuilds _queue_headseam + _queue_quadfix (+ optional
   _queue_extra.txt) models older than c98f97f, retries kills at 2 jobs, runs stretch --all, writes _audit_final.txt.
   Then `mf-chain2` (_chain2.sh): waits for mf-chain + mf-quad2-chain3 (weasel/rat ears), rebuilds _queue_quad2 (cbc5e1b
   weights), re-exports every game.glb older than e8755ac (emissive hue + bake sliver/hole fix; _queue_reexport_first.txt
   first) via 3 repromote.sh streams, retries, stretch --all, audit -> _audit_final.txt (the honest count).
   Dec 24 03:31: mf-chain2 replaced by `mf-chain3` (_chain3.sh): 5 workers pull the re-export queue (per-id flock,
   skip done; exports still capped at 3 by run.sh slots), then retry, stretch --all, audit. Restartable: it recomputes the todo.
8. Memory: 8 jobs leave about 5 GB free. If export/bake OOM kills reappear (oni, sea-hag and vampire
   did once), lower to `--jobs 6`.

- 2026-12-24 01:21: mf-chain done; full Blender stretch sweep + audit: **330/330 pass every check** (textured, in
  budget, rigged, animated, stretch). mf-chain2 now re-exports every game mesh for the e8755ac bake fix, then re-audits.
- 2026-12-24 10:55: mf-chain3 done: all 330 game meshes re-exported with the e8755ac bake fix, re-rigged, re-animated;
  full stretch sweep + audit 329/330 (draft-horse run 7.06: never fully rebuilt with c98f97f EQUID weights).
  `mf-final-quads` rebuilds it + the other un-rebuilt c98f97f family members, then re-audits.
- 2026-12-24 11:07: draft-horse rebuilt with c98f97f weights; final audit **330/330 pass every check** (textured, in
  budget, rigged, animated, stretch). The other 7 c98f97f family members (ankylosaurus pony mule warhorse pegasus
  hippogriff centaur-trooper) were not rebuilt (newline bug in the unit's id list); they pass on their old weights.

## Polish backlog (after the final audit)
- weasel: fixed in f8445f9 (furred legs, bigger head; run 4.4, death 5.7).
- basilisk: fixed in e121a34 (single fangs, domed scales). Check: attack_melee frame 3 shows a blob near the floor (snout below ground?).
