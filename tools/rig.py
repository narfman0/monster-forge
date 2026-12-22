"""Rig stage: SkinTokens rolls -> best skeleton -> rigged GLB and rigged LODs.

SkinTokens samples without a seed, so every roll differs and some crash; the stage takes
N rolls, scores them and keeps the winner in rig/chosen.glb. That file is the rig's source
of truth: `--force` rebuilds the game files from it (a new albedo, new LODs), only
`--rig-reroll` rolls again, so a hand-fixed skeleton survives re-runs. model.glb stays the
static source for paint and lod; the game files are model_rigged.glb and
model_rigged_lod<k>.glb. Facing matters: a monster that does not point along -Z gets a
scrambled skeleton (docs/TODO.md), so before rolling the stage measures the body axis of
model.glb on its own (blender_rig.py "facing") and refuses to roll when it is more than
FACING_MAX_DEG off with good confidence; pin `yaw`, or set the `rig_facing_check`
override to false for a false alarm. Roll scoring: score() below, docs/rig-anim.md.
"""
import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import overrides  # noqa: E402
import paint  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SKINTOKENS = ROOT / "tools" / "skintokens"
BLENDER_RIG = ROOT / "tools" / "blender_rig.py"
ROLLS = 4
ROLL_TIMEOUT = 240
SPRAWLED = {"insectoid"}
# Legs a plan must have; insectoids are 6 or 8, FEET_BY_PLAN has the minimum.
FEET = overrides.FEET_BY_PLAN


def clear_rig_outputs(d: Path) -> None:
    """Drop the game files (paint or lod changed); rig/chosen.glb stays valid."""
    for f in d.glob("model_rigged*.glb"):
        f.unlink()
    (d / "rig.json").unlink(missing_ok=True)


def clear_rig(d: Path, man: dict | None = None) -> None:
    """Drop everything (qa or mesh changed the geometry): skeleton and clips are stale."""
    clear_rig_outputs(d)
    shutil.rmtree(d / "rig", ignore_errors=True)
    shutil.rmtree(d / "anims", ignore_errors=True)
    if man is not None:
        man.pop("rig", None)
        man.pop("anim", None)


def clear_stage_errors(man: dict, stage: str) -> None:
    """Drop manifest.errors entries of a stage that has now succeeded: forge.py appends one
    per failed run and nothing else removes them, so a fixed monster kept reading as broken."""
    errs = [e for e in man.get("errors") or [] if e.get("stage") != stage]
    if errs:
        man["errors"] = errs
    else:
        man.pop("errors", None)


def blender(fg, job: dict) -> dict:
    proc = subprocess.run([fg.BLENDER, "-b", "--factory-startup", "-P", str(BLENDER_RIG), "--", json.dumps(job)],
                          capture_output=True, text=True, timeout=600)
    if proc.returncode != 0 or "_OK" not in proc.stdout:
        sys.stderr.write(proc.stdout[-4000:] + proc.stderr[-4000:])
        raise RuntimeError(f"blender_rig {job['mode']} failed (rc={proc.returncode})")
    return json.loads(Path(job["report"]).read_text())


# Facing check (blender_rig.py "facing"): refuse to roll past this angle when the
# estimate's confidence is at least FACING_CONF. The rotated pilots are found to within
# about 1 degree; the dragon left at QA's auto yaw is ~60 degrees off.
FACING_MAX_DEG = 30.0
FACING_CONF = 0.5
# A refusal also needs this much confidence when a second opinion disputes the mirror axis:
# a front-view reference (QA turned it by 180 by construction, so only mesh asymmetry can
# put the axis off: half-dragon's curled tail, 64 deg at 0.5) or a legged horizontal body
# whose ground footprint runs 45+ deg off the mirror axis (young-bronze-dragon's spread
# wings, 84 deg at 0.61). Below it the result is `unverified` (paint waits for a look).
FACING_CONF_DISPUTED = 0.75
FOOTPRINT_DISPUTE_DEG = 45.0
FOOTPRINT_DISPUTE_ELONGATION = 1.5
# Plans whose mirror plane says little about where the head points: a snake lying in an
# S-curve (its best mirror plane cuts across the coils), a blob, a fungus, a swarm cluster,
# a radial octopus. The check still runs and is recorded, but never refuses to roll.
FACING_ADVISORY = {"serpentine", "amorphous", "plant_object", "swarm", "tentacled"}

# What a plan's skeleton should have (docs/body-plans.md). Upright plans have arms and
# no tail test (find_tail matches an arm there); spiders have no spine to speak of.
UPRIGHT = {"biped", "winged_biped", "centauroid", "merfolk_naga"}
# floating ghosts and wraiths are upright bodies with arms and no legs: score their arms and head
UPRIGHT_BODY = UPRIGHT | {"floating"}
TAILED = {"quadruped", "winged_quadruped"}
WINGED = {"winged_quadruped", "winged_biped"}
SPINED = {"biped", "winged_biped", "quadruped", "winged_quadruped", "avian", "centauroid", "merfolk_naga"}
HEADLESS = {"insectoid", "amorphous", "plant_object", "swarm"}  # no head term: spiders' is in the body, blobs have none
LEG_RANGE = {"insectoid": (6, 10)}  # 8 legs + pedipalps or claws reach the ground too
# Rig templates whose legs differ from their plan's: the drider is a centauroid (a torso with arms) on a
# spider's eight sprawled legs (2026-11-08). anim.py gives its clips the same (feet 8, sprawled).
LEG_RANGE_BY_TEMPLATE = {"custom.drider": (8, 10)}
SPRAWLED_TEMPLATES = {"custom.drider"}


def sprawled(mon: dict) -> bool:
    return mon["body_plan"] in SPRAWLED or mon.get("rig_template") in SPRAWLED_TEMPLATES
# plausible joint counts; SkinTokens gave goblin 29-37, wolf 22-28, owlbear 18-46,
# dragon 45-80, spider 37, harpy 22-43
JOINTS = {"biped": (24, 70), "winged_biped": (24, 80), "quadruped": (20, 70), "winged_quadruped": (36, 100),
          "insectoid": (24, 90), "avian": (18, 80)}
JOINTS_DEFAULT = (8, 100)

# Penalty weights (score = -sum of the weighted terms). The units: one missing structural
# part (a leg, an arm side, a wing side, the spine, the tail) costs 0.5, so any one of
# them outweighs the small-number terms, which rank rolls that have every part. The
# mesh and pose terms are fractions; their weights put a clearly bad value (a third of
# the far body moving, a tenth of the moving edges torn) at about one missing part.
WEIGHTS = {
    "symmetry": 5.0,        # v1: joint mirror error / height (0.003-0.02 good)
    "legs": 0.5,            # per leg missing or extra against the plan
    "leg_pairs": 0.3,       # per leg without a twin on the other side
    "feet_mirror": 1.0,     # feet mirror error / height
    "spine": 0.5,           # per torso bone short of 3 (hip, one between, shoulder)
    "head": 0.5,            # no head found
    "tail": 0.125,          # per tail bone short of 4, tailed plans
    "wings": 0.5,           # per wing side missing, winged plans
    "arms": 0.5,            # per arm side missing, upright plans
    "joints": 0.02,         # per joint outside the plan's band
    "dead_bones": 0.02,     # v1: per empty or zero-length bone
    "outside": 2.0,         # share of joints more than 5% of the height outside the mesh
    "bleed": 1.0,           # share of weight far from its bone + side bones' weight across the centre
    "torn": 10.0,           # pose test: mean share of moving edges stretched past 2x
    "stretch": 0.25,        # pose test: log2 of the worst edge stretch past 8x
    "stray": 2.0,           # pose test: mean share of far vertices that moved
    "follow": 0.5,          # pose test: per bend, how much of the part's own skin stays behind
}


def score_v1(st: dict, feet: int) -> float:
    """The first score (kept for comparison): a mirrored skeleton with all its legs and no
    dead bones. It picked a 22-joint wolf over a 28-joint one and cannot see a spine."""
    if st["unweighted_verts"]:
        return -10.0
    return -5.0 * st["symmetry"] - 0.5 * max(0, feet - st["legs"]) \
        - 0.02 * st["empty_bones"] - 0.02 * st["zero_length_bones"]


def score_terms(st: dict, plan: str, hands: bool = False, template: str | None = None) -> dict:
    """Weighted penalties per term (all >= 0) from blender_rig.py's score report."""
    w = WEIGHTS
    # a coiled snake, a blob or a radial octopus has no mirror plane to measure joints against
    t = {"symmetry": 0.0 if plan in FACING_ADVISORY else w["symmetry"] * st["symmetry"],
         "dead_bones": w["dead_bones"] * (st["empty_bones"] + st["zero_length_bones"])}
    if plan in FEET:
        lo, hi = LEG_RANGE_BY_TEMPLATE.get(template) or LEG_RANGE.get(plan, (FEET[plan], FEET[plan]))
        t["legs"] = w["legs"] * (max(0, lo - st["legs"]) + max(0, st["legs"] - hi))
        t["leg_pairs"] = w["leg_pairs"] * abs(st["legs_r"] - st["legs_l"])
        t["feet_mirror"] = w["feet_mirror"] * min(st["feet_mirror"], 1.0)
    if plan in SPINED:
        t["spine"] = w["spine"] * max(0, 3 - st["torso_bones"])
    if plan not in HEADLESS:
        t["head"] = w["head"] * (st["head"] is None)
    if plan in TAILED:
        t["tail"] = w["tail"] * max(0, 4 - st["tail_bones"])
    if plan in WINGED or (plan == "avian" and not st.get("wingless")):  # theropods: no wings
        t["wings"] = w["wings"] * max(0, 2 - st["wings"])
    if plan in UPRIGHT_BODY and hands:
        t["arms"] = w["arms"] * max(0, 2 - st["arms"])
    lo, hi = JOINTS.get(plan, JOINTS_DEFAULT)
    t["joints"] = w["joints"] * (max(0, lo - st["joints"]) + max(0, st["joints"] - hi))
    t["outside"] = w["outside"] * st["outside"]
    t["bleed"] = w["bleed"] * (st["bleed_far"] + st["bleed_cross"])
    pose = st.get("pose") or []
    if pose:
        t["torn"] = w["torn"] * sum(b["torn"] for b in pose) / len(pose)
        t["stretch"] = w["stretch"] * max(0.0, math.log2(max(b["stretch_max"] for b in pose) / 8))
        t["stray"] = w["stray"] * sum(b["stray"] for b in pose) / len(pose)
        t["follow"] = w["follow"] * sum(max(0.0, 1 - b["follow"]) for b in pose)
    return {k: round(v, 4) for k, v in t.items()}


def score(st: dict, plan: str, hands: bool = False, template: str | None = None) -> float:
    """Higher is better (0 is a perfect roll). Falls back to score_v1 for an old report
    without the quality terms."""
    if st["unweighted_verts"]:
        return -10.0
    if "torso_bones" not in st:
        return score_v1(st, FEET.get(plan, 0))
    return -sum(score_terms(st, plan, hands, template).values())


# Terms that mean a part the plan needs is missing or doubled: the anim stage cannot build
# that part's motion, so the stage logs them loudly and the viewer can flag the monster.
STRUCTURE = ("legs", "leg_pairs", "spine", "head", "tail", "wings", "arms")


def scored(st: dict, plan: str, hands: bool, template: str | None = None) -> dict:
    """st plus score, score_v1, terms and problems (what roll_<i>.json and manifest
    rig.rolls keep)."""
    st["score"] = round(score(st, plan, hands, template), 3)
    st["score_v1"] = round(score_v1(st, FEET.get(plan, 0)), 3)
    if "torso_bones" in st:
        st["terms"] = score_terms(st, plan, hands, template)
        st["problems"] = [k for k in STRUCTURE if st["terms"].get(k, 0) > 0]
    return st


def summary(st: dict) -> dict:
    """A roll report without the per-bone lists, for the manifest."""
    out = {k: v for k, v in st.items() if k not in ("parts", "pose")}
    if st.get("pose"):
        out["pose"] = [{k: b[k] for k in ("part", "bone", "torn", "stray", "follow")} for b in st["pose"]]
    return out


def score_job(mon: dict, src: Path, report: Path) -> dict:
    plan = mon["body_plan"]
    return {"mode": "score", "src": str(src), "report": str(report), "sprawl": sprawled(mon),
            "wingless": mon.get("rig_template") == "custom.theropod",
            "upright": plan in UPRIGHT_BODY, "plan": plan}


# How each plan gets its skeleton. "skintokens" rolls (above); anything else is a generated
# fallback skeleton (blender_rig.py mode "fallback": kind, bones) because SkinTokens gives
# that plan junk (docs/rig-anim.md "Body plans"). The rolls' scores are still recorded when
# --rig-reroll is asked for on a fallback plan, so a later SkinTokens can be compared.
RIG_STRATEGY = {
    "serpentine": {"kind": "spine_chain", "bones": 16},   # SkinTokens: 7-13 joint star, no chain
    "amorphous": {"kind": "vertical", "bones": 4},        # a blob: base-to-top chain, squash and stretch
    "plant_object": {"kind": "vertical", "bones": 5},     # SkinTokens roots a fungus at its cap, stalk hanging down
    "tentacled": {"kind": "tentacle_hub", "bones": 5},    # root + body + 5-bone chain per tentacle tip
    "swarm": {"kind": "root"},                            # one cluster on one bone; the game instances units
}
# A rig template that asks for a generated skeleton whatever its plan: the seahorses are `aquatic`
# with `custom.spine_chain` (an upright curled body). SkinTokens gave them a 15-16 joint star with no
# chain blender_clips.py could swim (find_body: one bone), so the anim stage built nothing and every
# batch run read "ran and exited 0 but still not done" (2026-11-08).
RIG_STRATEGY_BY_TEMPLATE = {
    "custom.spine_chain": {"kind": "spine_chain", "bones": 16},
    # the couatl: the chain plus a 3-bone chain per wing found on the mesh (blender_rig._chain_wings); the
    # flying snake (custom.spine_chain) asks for the same with the override rig_fallback {"wings": true}
    "custom.spine_chain_winged": {"kind": "spine_chain", "bones": 16, "wings": True},
}


def strategy(mon: dict) -> dict | None:
    """The generated-skeleton spec for this record (RIG_STRATEGY by plan, else by rig template), or None
    for SkinTokens."""
    return RIG_STRATEGY_BY_TEMPLATE.get(mon.get("rig_template")) or RIG_STRATEGY.get(mon.get("body_plan"))


def fallback_spec(mon: dict) -> dict:
    """The plan's fallback skeleton (RIG_STRATEGY), with the override rig_fallback over it."""
    return {**strategy(mon), **(overrides.load(mon["source"], mon["id"]).get("rig_fallback") or {})}


def fallback_stale(mon: dict, d: Path) -> bool:
    """The override rig_fallback asks for another skeleton than rig/fallback_build.json was built
    with: `rig --force` builds it again (CPU). Without the override nothing changes."""
    if not strategy(mon) or not overrides.load(mon["source"], mon["id"]).get("rig_fallback"):
        return False
    built = d / "rig" / "fallback_build.json"
    if not built.exists():
        return True
    rep, spec = json.loads(built.read_text()), fallback_spec(mon)
    return rep.get("kind") != spec["kind"] or ("bones" in spec and rep.get("bones") != spec["bones"]) or \
        bool(spec.get("wings")) != ("wings" in rep)


def fallback_rig(fg, mon: dict, d: Path) -> dict:
    """Generate the plan's fallback skeleton into rig/fallback.glb and keep it as chosen.glb."""
    rdir = d / "rig"
    rdir.mkdir(exist_ok=True)
    spec = fallback_spec(mon)
    out = rdir / "fallback.glb"
    rep = blender(fg, {"mode": "fallback", "src": str(d / "model.glb"), "dst": str(out),
                       "report": str(rdir / "fallback_build.json"), "plan": mon["body_plan"], **spec})
    st = scored(blender(fg, score_job(mon, out, rdir / "fallback.json")), mon["body_plan"], bool(mon.get("hands")),
                mon.get("rig_template"))
    st["file"] = out.name
    st["build"] = rep
    (rdir / "fallback.json").write_text(json.dumps(st, indent=1))
    fg.log(f"{mon['id']}: rig fallback {spec['kind']}: {st['joints']} joints, score {st['score']}, build {rep}")
    shutil.copyfile(out, rdir / "chosen.glb")
    return {"rolls": [summary(st)], "picked": out.name, "tool": f"fallback:{spec['kind']}"}


def facing_check(fg, mon: dict, d: Path) -> dict:
    """Body axis of model.glb vs +Y (blender_rig.py "facing"), before any roll. `ok` false =
    refuse to roll; `unverified` (a reason) = not refused, but the head end or the axis is not
    settled: the batch keeps it out of paint until a reviewer has looked at thumb.png and set
    `rig_facing_check` false (docs/rig-anim.md "Facing check", docs/batch.md)."""
    (d / "rig").mkdir(exist_ok=True)
    man = fg.load_manifest(d)
    qa = man.get("qa") or {}
    rep = blender(fg, {"mode": "facing", "src": str(d / "model.glb"), "report": str(d / "rig" / "facing.json"),
                       "plan": mon["body_plan"], "head_region": qa.get("head_region"),
                       # QA turned a front-view reference by 180 (no yaw override): face on +Y
                       "front_view": qa.get("facing_method") == "front_view",
                       "forward": overrides.load(mon["source"], mon["id"]).get("forward") or "-Z"})
    bad = rep["angle_deg"] > FACING_MAX_DEG
    advisory = mon["body_plan"] in FACING_ADVISORY
    unverified = None if advisory else rep.get("unverified")
    # below FACING_CONF the mirror axis means little (black-dragon-wyrmling 20.5 deg at 0.09,
    # salamander 76 deg at 0.28): an angle read off it passes nothing. A front-view reference
    # is on +Y by construction and keeps its prior.
    if not unverified and not advisory and rep["confidence"] < FACING_CONF and not rep.get("front_view_prior"):
        unverified = f"mirror axis confidence {rep['confidence']} < {FACING_CONF}"
    disputed = None
    if rep.get("front_view_prior"):
        disputed = "front-view reference"
    elif rep.get("footprint_vs_symmetry_deg", 0) >= FOOTPRINT_DISPUTE_DEG and \
            rep.get("footprint_elongation", 0) >= FOOTPRINT_DISPUTE_ELONGATION:
        disputed = f"footprint axis {rep['footprint_vs_symmetry_deg']} deg off the mirror axis"
    need = FACING_CONF_DISPUTED if disputed else FACING_CONF
    refuse = bad and not advisory and rep["confidence"] >= need
    if bad and not advisory and not refuse and disputed and rep["confidence"] >= FACING_CONF:
        unverified = (f"axis {rep['angle_deg']} deg off at confidence {rep['confidence']} < "
                      f"{FACING_CONF_DISPUTED} ({disputed})")
    out = {"method": "mirror_plane" + ("+" + rep["sign_rule"] if rep["head_known"] else ""),
           "angle_deg": rep["angle_deg"], "confidence": rep["confidence"], "ok": not refuse,
           **({"advisory": True} if advisory else {}),
           **({"unverified": unverified} if unverified else {}),
           "head_known": rep["head_known"], "bearing_deg": rep["bearing_deg"],
           "symmetry_error": rep["symmetry_error"], "symmetry_contrast": rep["symmetry_contrast"]}
    for k in ("footprint_axis_deg", "footprint_elongation", "head_region_bearing_deg", "cues", "cue_disagrees",
              "head_hint_bearing_deg"):
        if k in rep:
            out[k] = rep[k]
    yaw = qa.get("yaw_deg")
    if yaw is not None:  # QA turns by yaw about +Z; adding the bearing lands the estimate on +Y
        out["suggested_yaw"] = round(((yaw + rep["bearing_deg"] + 180) % 360) - 180, 1)
        if "head_hint_bearing_deg" in rep:  # unverified, but one cue named an end: its yaw
            out["hint_yaw"] = round(((yaw + rep["head_hint_bearing_deg"] + 180) % 360) - 180, 1)
    if bad or out["confidence"] < FACING_CONF or unverified:
        fg.log(f"{mon['id']}: WARNING rig facing: body axis {out['angle_deg']} deg off +Y "
               f"(confidence {out['confidence']}{', head end unknown' if not rep['head_known'] else ''})"
               + (f"; advisory only for {mon['body_plan']} (no mirror-plane body axis), rolling anyway" if advisory else
                  f"; pin `yaw` (about {out.get('suggested_yaw')}) in data/overrides and re-run qa" if refuse else
                  f"; UNVERIFIED ({unverified}): look at thumb.png" if unverified else
                  "; low confidence (asymmetric pose?), rolling anyway"))
    else:
        fg.log(f"{mon['id']}: rig facing ok: {out['angle_deg']} deg off +Y, confidence {out['confidence']}")
    return out


def roll(fg, mon: dict, d: Path, rolls: int) -> dict:
    rdir = d / "rig"
    rdir.mkdir(exist_ok=True)
    plan, hands = mon["body_plan"], bool(mon.get("hands"))
    fg.wait_idle()
    paint.free_comfy(fg)  # SkinTokens needs ~14 GB
    results = []
    for i in range(rolls):
        out = rdir / f"roll_{i}.glb"
        proc = subprocess.run([str(SKINTOKENS / ".venv/bin/python"), "demo.py", "--input", str(d / "model.glb"),
                               "--output", str(out), "--use_transfer"], cwd=SKINTOKENS,
                              capture_output=True, text=True, timeout=ROLL_TIMEOUT)
        if proc.returncode != 0 or not out.exists():
            fg.log(f"{mon['id']}: rig roll {i} failed ({proc.stderr.strip().splitlines()[-1][:120] if proc.stderr else proc.returncode})")
            continue
        st = scored(blender(fg, score_job(mon, out, rdir / f"roll_{i}.json")), plan, hands, mon.get("rig_template"))
        st["file"] = out.name
        (rdir / f"roll_{i}.json").write_text(json.dumps(st, indent=1))
        worst = sorted(st.get("terms", {}).items(), key=lambda kv: -kv[1])[:3]
        fg.log(f"{mon['id']}: rig roll {i}: {st['joints']} joints, {st['legs']} legs, "
               f"score {st['score']} (v1 {st['score_v1']}), worst {worst}")
        results.append(st)
    if not results:
        raise RuntimeError(f"{mon['id']}: all {rolls} SkinTokens rolls failed")
    best = max(results, key=lambda r: r["score"])
    if best.get("problems"):
        fg.log(f"{mon['id']}: WARNING best rig roll {best['file']} still has problems {best['problems']} "
               f"(terms {best['terms']}); consider --rig-reroll or a hand fix")
    shutil.copyfile(rdir / best["file"], rdir / "chosen.glb")
    return {"rolls": [summary(r) for r in results], "picked": best["file"]}


def wings_summary(w: dict) -> dict:
    """manifest rig.wings_added: bone names per side, the lobes' numbers, the weights' counts."""
    return {"bones": {s: c["bones"] for s, c in w["chains"].items()},
            # a SkinTokens chain short of find_wings' reach that owns the lobe: renamed, not doubled
            **({"adopted": w["adopted"]} if w.get("adopted") else {}),
            "parent": {s: c["parent"] for s, c in w["chains"].items()},
            "lobes": [{k: lb[k] for k in ("side", "reach", "verts", "share", "geodesic_m", "root_z", "tip_z")}
                      for lb in w["lobes"]],
            "weights": [{k: r[k] for k in ("bones", "moved_verts", "dominant", "reach", "bias", "blend")}
                        for r in w["weights"]],
            # the arm-wing seam re-split over the surface (blender_wing_weights.seam_blend)
            **({"seam": w["seam"]} if w.get("seam") else {}),
            # wing vs body and arm vs body over the surface (blender_wing_weights.body_seam)
            **({"body_seam": w["body_seam"]} if w.get("body_seam") else {})}


def wings_changed(rep: dict) -> bool:
    w = rep.get("wings_added") or {}
    return bool(w.get("chains") or w.get("adopted"))


def adds_wings(mon: dict) -> bool:
    """Plans whose rig gets wing chains found on the mesh when the skeleton has fewer than
    two (blender_wing_weights.py): the winged plans and avians but the theropods, the
    plans score_terms counts wings for; the override `rig_add_wings: false` turns it off."""
    plan = mon["body_plan"]
    if overrides.load(mon["source"], mon["id"]).get("rig_add_wings") is False:
        return False  # the roll's own wing chains (the gold dragon wyrmling: docs/rig-anim.md)
    return plan in WINGED or (plan == "avian" and mon.get("rig_template") != "custom.theropod")


def wing_seam(mon: dict) -> bool:
    """Winged quadrupeds: an inserted wing chain takes the membrane over the surface up to the
    body (blender_wing_weights.body_seam, as the winged bipeds' after their arm seam), not only
    the lobe the mesh search cut off MARGIN x the height from the centre line (the hippogriff's,
    adult bronze dragon's and brass wyrmling's inner wing stayed on the neck and tail bones and
    parted from the flapping outer half)."""
    return mon["body_plan"] == "winged_quadruped"


# Plans whose clips sway a tail (blender_clips: find_tail on every legged plan but the upright
# ones, whose tail test matches an arm) and whose rig gets a tail chain found on the mesh when
# find_tail has fewer than 4 bones (blender_tail_chain.py). Avians are left out: a bird's tail
# fan is find_tail(ground=True)'s and ground_feet's (the giant eagle), never a swaying chain.
TAIL_ADDED = {"quadruped", "winged_quadruped", "centauroid"}


def adds_tail(mon: dict) -> bool:
    """Tail insertion is on for the TAIL_ADDED plans (blender_clips.py drives hanging tails; the
    tail roots where it leaves the rump and the legs keep their side of the seam, so the owlbear,
    wolf and centaur pass, docs/rig-anim.md "Tail chains from the mesh"); the override
    `rig_tail_chain: false` turns it off for one monster."""
    if mon["body_plan"] not in TAIL_ADDED or tail_adopt(mon):
        return False
    return overrides.load(mon["source"], mon["id"]).get("rig_tail_chain") is not False


def tail_adopt(mon: dict) -> str | None:
    """Override `rig_tail_chain: {"adopt": "<bone>"}` (any plan): the SkinTokens chain from that
    bone is the tail, renamed tail_00.. with its own weights (blender_tail_chain.adopt_named),
    instead of a chain found on the mesh. For a tail the rear-profile detector cannot read, and
    for upright plans, whose clips then drive it (blender_clips.py "upright tail": the tarrasque)."""
    v = overrides.load(mon["source"], mon["id"]).get("rig_tail_chain")
    return v.get("adopt") if isinstance(v, dict) else None


def tail_fused(mon: dict) -> bool:
    """Override `rig_tail_chain: "fused"`: the tail chain is inserted (and kept by the clips) even
    where the tail is not isolated from a hind leg or the floor, which blender_tail_chain refuses by
    default (the centaur's tail sheet is fused to a hind leg; its seam weights handle that, and
    without the chain the sheet kicks with the hoof and tears in the death)."""
    return adds_tail(mon) and overrides.load(mon["source"], mon["id"]).get("rig_tail_chain") == "fused"


def fix_legs(mon: dict) -> str | None:
    """Override `rig_fix_legs`: "mirror" inserts a mirrored chain for each leg the roll left
    out whose twin is there (blender_leg_mirror.py), in finalize and the chosen-rig score. Off by
    default."""
    v = overrides.load(mon["source"], mon["id"]).get("rig_fix_legs")
    return v if v == "mirror" else None


def tail_summary(t: dict) -> dict:
    """manifest rig.tail_added: the chain, adoption, the profile's numbers, the weights' counts."""
    return {"bones": t["chain"]["bones"], "parent": t["chain"]["parent"],
            **({"adopted": t["adopted"]} if t.get("adopted") else {}),
            "had": t.get("had") or [],
            **{k: t[k] for k in ("bands", "verts", "length", "width", "body_width", "root_z", "tip_z", "root_behind",
                                 "tip_behind", "leg_dist", "low_share") if k in t},
            "weights": t["weights"]}


def tail_changed(rep: dict) -> bool:
    return bool((rep.get("tail_added") or {}).get("chain"))


def stage_rig(fg, mon: dict, d: Path, args) -> None:
    import rig_ual  # opt-in direct UAL rig (override rig_source "ual" / --rig-source ual), docs/anim-reuse.md
    if rig_ual.rig_source(mon, args) == "ual":
        if rig_ual.needs_skintokens_rig(mon, d):  # a fresh mesh (re-roll): SkinTokens first, the UAL fit reads it
            fg.log(f"{mon['id']}: UAL rig reads the SkinTokens rig, none for this mesh: rigging with SkinTokens first")
            stage_rig(fg, mon, d, argparse.Namespace(**{**vars(args), "rig_source": "skintokens", "force": True}))
        return rig_ual.stage(fg, mon, d, args)
    man = fg.load_manifest(d)
    if not (d / "model.glb").exists():
        raise RuntimeError(f"{mon['id']}: no model.glb; run `qa` first")
    lods = json.loads((d / "lods.json").read_text())["lods"] if (d / "lods.json").exists() else {}
    lod_paths = {k: str(d / v["file"]) for k, v in lods.items() if k != "0" and v.get("file")}
    done = (d / "model_rigged.glb").exists() and all((d / f"model_rigged_lod{k}.glb").exists() for k in lod_paths)
    if done and man.get("rig") and not args.force and not args.rig_reroll:
        fg.log(f"{mon['id']}: rig exists, skip")
        return
    t0 = time.time()
    chosen = d / "rig" / "chosen.glb"
    info = {}
    stale = not args.rig_reroll and chosen.exists() and fallback_stale(mon, d)
    if stale:
        fg.log(f"{mon['id']}: rig_fallback {fallback_spec(mon)} differs from the kept skeleton: building it again")
    rolling = args.rig_reroll or not chosen.exists() or stale
    facing = facing_check(fg, mon, d)
    check = overrides.load(mon["source"], mon["id"]).get("rig_facing_check")
    if rolling and not facing["ok"] and check is not False:
        man = fg.load_manifest(d)
        man.setdefault("rig", {"error": "facing check failed"})["facing"] = facing
        fg.save_manifest(d, man)
        raise RuntimeError(f"{mon['id']}: model.glb faces {facing['angle_deg']} deg off +Y (confidence "
                           f"{facing['confidence']}): SkinTokens scrambles misfaced meshes. Pin `yaw` "
                           f"(about {facing.get('suggested_yaw')}) and re-run qa, or set rig_facing_check false")
    if rolling and strategy(mon):
        if args.rig_reroll:  # still measure SkinTokens on the plan, for the record
            try:
                skt = roll(fg, mon, d, args.rig_rolls or ROLLS)
                fg.log(f"{mon['id']}: SkinTokens rolls for the record: "
                       f"{[(r['file'], r['score'], r['joints']) for r in skt['rolls']]}")
            except RuntimeError as e:
                fg.log(f"{mon['id']}: SkinTokens rolls failed ({e})")
        info = fallback_rig(fg, mon, d)
    elif rolling:
        info = roll(fg, mon, d, args.rig_rolls or ROLLS)
    else:
        fg.log(f"{mon['id']}: rig uses the kept skeleton rig/chosen.glb")
    clear_rig_outputs(d)
    tex = d / "textures"
    albedo = tex / "base_color_painted.png"
    rep = blender(fg, {"mode": "finalize", "src": str(chosen), "base_color": str(albedo if albedo.exists() else tex / "base_color.png"),
                       "keep_materials": mon["source"] == "srd-built",
                       "lods": lod_paths, "out_dir": str(d), "report": str(d / "rig.json"),
                       "sprawl": sprawled(mon), "hands": bool(mon.get("hands")),
                       "sockets": mon.get("sockets") or [], "feet": FEET.get(mon["body_plan"], 0),
                       "upright": mon["body_plan"] in UPRIGHT_BODY, "add_wings": adds_wings(mon), "wing_seam": wing_seam(mon),
                       "add_tail": adds_tail(mon), "tail_fused": tail_fused(mon), "fix_legs": fix_legs(mon),
                       **({"tail_adopt": tail_adopt(mon)} if tail_adopt(mon) else {}),
                       "reweight": overrides.load(mon["source"], mon["id"]).get("rig_reweight") or [],
                       "leg_seams": overrides.load(mon["source"], mon["id"]).get("rig_leg_seams") is True})
    # the kept skeleton's quality terms, also when it was not rolled now (a hand-fixed rig);
    # with the wing chains finalize inserted, so the score is that of the game skeleton
    q = scored(blender(fg, {**score_job(mon, chosen, d / "rig" / "chosen.json"), "add_wings": adds_wings(mon),
                            "wing_seam": wing_seam(mon),
                            "add_tail": adds_tail(mon), "tail_fused": tail_fused(mon), "fix_legs": fix_legs(mon),
                            **({"tail_adopt": tail_adopt(mon)} if tail_adopt(mon) else {}),
                            "feet": FEET.get(mon["body_plan"], 0)}), mon["body_plan"], bool(mon.get("hands")),
                mon.get("rig_template"))
    (d / "rig" / "chosen.json").write_text(json.dumps(q, indent=1))
    man = fg.load_manifest(d)
    missing = [s for s in (mon.get("sockets") or []) if s not in rep["sockets"]]
    if missing:
        fg.log(f"{mon['id']}: rig could not place sockets {missing}")
    prev = (man.get("rig") or {}).get("tool")  # a UAL rig replaced by this one (rig_source back to skintokens)
    tool = info.get("tool") or (prev if prev != "ual" else None) or \
        (f"fallback:{strategy(mon)['kind']}" if strategy(mon) else "skintokens")
    man["rig"] = {"tool": tool, "joints": rep["joints"], "legs": rep["legs"], "symmetry": rep["symmetry"],
                  "sockets": rep["sockets"], "sockets_missing": missing,
                  "empty_bones": rep["empty_bones"], "seconds": round(time.time() - t0, 1),
                  "facing": facing, "quality": summary(q),
                  # rest pose lowered onto the feet (blender_rig.ground_feet), e.g. off a tail fan
                  **({"grounded": rep["grounded"]} if rep.get("grounded") else {}),
                  # wing chains found on the mesh and inserted (blender_wing_weights.py)
                  **({"wings_added": wings_summary(rep["wings_added"])} if wings_changed(rep) else {}),
                  # a tail chain found on the mesh, inserted or adopted (blender_tail_chain.py)
                  **({"tail_added": tail_summary(rep["tail_added"])} if tail_changed(rep) else {}),
                  # legs the roll left out, mirrored from the other side (rig_fix_legs "mirror", blender_leg_mirror.py)
                  **({"legs_mirrored": rep["legs_mirrored"]} if rep.get("legs_mirrored") else {}),
                  **({"picked": info["picked"], "rolls": info["rolls"]} if info else
                     {k: v for k, v in (man.get("rig") or {}).items() if k in ("picked", "rolls")} or {"picked": "chosen.glb"})}
    if wings_changed(rep):
        fg.log(f"{mon['id']}: rig added wing chains {man['rig']['wings_added']['bones']} (found on the mesh)"
               + (f", adopted {man['rig']['wings_added']['adopted']}" if man["rig"]["wings_added"].get("adopted") else ""))
    elif rep.get("wings_added"):
        fg.log(f"{mon['id']}: WARNING rig has wings on {sorted(rep['wings_added']['had'])} only and found no "
               f"wing lobe on the mesh for {rep['wings_added']['missing']}")
    lm = rep.get("legs_mirrored")
    if lm and lm.get("added"):
        fg.log(f"{mon['id']}: rig mirrored legs {[a['source'][0] for a in lm['added']]} -> "
               f"{[a['bones'][0] for a in lm['added']]} ({lm['legs_found']} of {lm['need']} legs found)")
    if lm and lm.get("skipped"):
        fg.log(f"{mon['id']}: WARNING rig_fix_legs mirror skipped {lm['skipped']}")
    if tail_changed(rep):
        ta = man["rig"]["tail_added"]
        fg.log(f"{mon['id']}: rig added tail chain {ta['bones']} on {ta['parent']} "
               + ("(rig_tail_chain adopt)" if (ta.get("adopted") or {}).get("named") else "(found on the mesh)")
               + (f", adopted {ta['adopted']['was']}" if ta.get("adopted") else ""))
    elif rep.get("tail_added"):
        fg.log(f"{mon['id']}: WARNING rig has a {len(rep['tail_added'].get('had') or [])}-bone tail and found no tail "
               f"on the mesh ({rep['tail_added'].get('reason')})")
    man.setdefault("timings", {})["rig"] = man["rig"]["seconds"]
    clear_stage_errors(man, "rig")
    fg.save_manifest(d, man)
    fg.log(f"{mon['id']}: rig done in {man['rig']['seconds']}s, {rep['joints']} joints, {rep['legs']} legs, "
           f"sockets {sorted(rep['sockets'])}")
    import quadcanon  # quadrupeds: the standard skeleton's names (override rig_canon false: bone_N)
    quadcanon.stage(fg, mon, d)
