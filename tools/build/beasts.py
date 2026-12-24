"""The SRD's furred four-legged beasts (dogs, wolves, cats, bears, boars, horses, deer, goats, rats, weasels, badgers)
as settings of tools/build/quadruped.py, with a few extras (antlers, horns, tusks, sabre teeth) and coat patterns.

A recipe is two lines:   from beasts import make;  build, LOOK = make("lion")
Entry: `look`, `q` (quadruped.Quad settings; fur lengths in metres), `coat` (base, dark, pale, accent colours),
`pattern` (plain | saddle | stripes | spots | dorsal), `eye`, `extras` [(kind, settings)].
"""
import math
import numpy as np
import kit as K
from kit import sstep, ellipsoid, sphere, cone, chain, unit, A
from quadruped import Quad

CANID = dict(legs="digitigrade", ear_shape="point")
FELID = dict(head_style="felid", tail_r=0.7, tail_fur=1.0, waist=0.95, hips=1.05, depth=0.9, leg_r=1.3, paws=1.35, legs="digitigrade", ear_shape="round", muzzle=0.4, muzzle_w=1.15, cranium=1.12, ears=0.55, head=1.35, nose=0.7, eyes=1.2, junction_all=1.0, knee=2.5)
# felids, suids, mustelids: junction_all + knee (stretch: the brisket on the forearms and the stifle tore in the run;
# giant boar 8.9 -> ~4.7, sabre-tooth 7.2 -> ~5.4, lion 6.8 -> ~5.1 in a re-weight surrogate). Small builds (cat,
# badger, sphinx of wonder) also cap the leg blends (leg_blend) and spread the legs (leg_gap): their 4-5 cm absolute leg
# blends bridged the pair of lower legs under the belly, and that web tore 10-20x in run and death
URSID = dict(waist=1.0, hips=1.05, belly=0.3, legs="plantigrade", ear_shape="round", muzzle=0.62, muzzle_w=1.3, cranium=1.3, ears=0.42, tail=0.08,
             tail_r=1.3, head=1.3, depth=1.3, leg_r=1.6, leg_fur=1.0, jowl=0.4, head_down=22.0,
             leg_gap=1.0, junction_all=1.0, knee=2.5)   # stretch: the heavy hind legs fused from the knee down (death 17-19x), the belly on the forearms
# bear tails (entries): long enough to poke out of the fur, or the stub owns no skin, the rig prunes it and finds a "tail"
# on the rear profile instead (with the hind legs apart, a chain down the rump into a hind leg: brown bear run 8.7x)
EQUID = dict(head_style="equine", equine=1.0, waist=1.15, hips=1.12, belly=0.0, depth=0.75, tail_lift=-15.0, legs="unguligrade", ear_shape="point",
             muzzle=1.35, muzzle_w=0.8, cranium=1.0, ears=0.8, neck_up=45.0, head_down=52.0, toes=0, tail=0.35, tail_droop=80.0, tail_r=0.8,
             junction_all=1.0, knee=2.5)   # stretch: the gallop tore the inner gaskin at the stifle (run 7.1-7.9x)
_EQ0 = dict(head_style="equine", waist=1.02, hips=1.1, belly=0.2, depth=0.72, tail_lift=-15.0, legs="unguligrade", ear_shape="point", muzzle=1.35,
            muzzle_w=0.85, cranium=0.9, ears=0.5, neck_up=58.0, head_down=48.0, toes=0)     # the plain hoofed build (camel, bare skeleton)
CERVID = dict(waist=0.95, hips=1.05, depth=0.7, legs="unguligrade", ear_shape="point", muzzle=1.2, muzzle_w=0.75, cranium=0.95, ears=0.62, neck_up=52.0, head_down=30.0, toes=0)
SUID = dict(head_style="suid", waist=1.05, hips=1.0, belly=0.4, legs="unguligrade", ear_shape="point", muzzle=1.0, muzzle_w=1.05, cranium=1.05, ears=0.5, neck=0.1, neck_up=10.0, head_down=25.0, toes=0, junction_all=1.0, knee=2.5)
MUSTELID = dict(legs="plantigrade", ear_shape="round", muzzle=0.6, ears=0.35, neck_up=25.0, junction_all=1.0, knee=2.5)

BEASTS = {
    # ---------------------------------------------------------------- canids
    "jackal": dict(look="a small, lean golden-tan jackal with big pointed ears, a dark saddle and a black-tipped bushy tail",
                   q=dict(CANID, height=0.45, length=0.38, bulk=0.8, neck=0.14, head=1.5, muzzle=1.05, ears=0.95, tail=0.3, fur=0.012, fur_cell=0.022, tail_fur=2.0),
                   coat=((0.32, 0.2, 0.09), (0.05, 0.04, 0.035), (0.6, 0.52, 0.4), (0.4, 0.22, 0.08)), pattern="saddle", eye=(0.55, 0.32, 0.05)),
    "mastiff": dict(look="a heavy, short-coated fawn mastiff with a broad black-masked muzzle, drooping jowls and folded ears",
                    q=dict(CANID, head_style="mastiff", height=0.78, length=0.62, bulk=1.45, chest=1.15, neck=0.18, head=1.45, muzzle=0.6, muzzle_w=1.3, jowl=1.6,
                           nose=0.85, ears=0.45,
                           ear_shape="round", tail=0.45, fur=0.005, fur_cell=0.02, ruff=1.0, tail_fur=1.0),
                    coat=((0.36, 0.24, 0.12), (0.04, 0.03, 0.025), (0.5, 0.38, 0.22), None), pattern="plain", eye=(0.3, 0.15, 0.05), mask=True),
    "dire-wolf": dict(look="a wolf the size of a horse: shaggy charcoal-grey fur, a heavy mane, pale belly, yellow eyes",
                      q=dict(CANID, height=1.4, length=1.15, bulk=1.35, chest=1.05, waist=0.72, neck=0.38, neck_up=40.0, neck_r=1.2, head=1.4, muzzle=0.95,
                             ears=0.68, tail=0.85, tail_droop=60.0, fur=0.04, fur_cell=0.05, ruff=1.7, tail_fur=1.9, leg_fur=0.5),
                      coat=((0.08, 0.08, 0.08), (0.02, 0.02, 0.02), (0.4, 0.38, 0.35), (0.2, 0.16, 0.12)), pattern="saddle", eye=(0.75, 0.55, 0.05)),
    "winter-wolf": dict(look="a huge arctic wolf with thick snow-white fur tinged ice-blue on the back, a frosted mane and pale blue eyes",
                        q=dict(CANID, height=1.3, length=1.05, bulk=1.35, neck=0.36, head=1.4, ears=0.6, tail=0.8, fur=0.05, fur_cell=0.055, ruff=1.8, tail_fur=2.0),
                        coat=((0.7, 0.72, 0.75), (0.42, 0.5, 0.6), (0.82, 0.82, 0.8), None), pattern="saddle", eye=(0.45, 0.7, 0.95)),
    "worg": dict(look="a hulking, malevolent black-brown wolf with a ridge of bristling hair along the spine, scarred muzzle and red eyes",
                 q=dict(CANID, height=1.2, length=1.0, bulk=1.4, chest=1.15, neck=0.32, head=1.5, muzzle=0.9, ears=0.6, tail=0.7, fur=0.035, fur_cell=0.045,
                        ruff=1.9, tail_fur=1.6, junction_all=1.0, knee=2.5),
                 coat=((0.06, 0.04, 0.03), (0.015, 0.012, 0.01), (0.2, 0.15, 0.1), None), pattern="dorsal", eye=(0.8, 0.08, 0.03)),
    "hell-hound": dict(look="a soot-black hound with ember-red eyes, smouldering patches of orange glowing through cracks in the coat at "
                            "the throat and flanks, and a short spiked ridge down its spine",
                       q=dict(CANID, height=0.9, length=0.72, bulk=1.2, neck=0.24, head=1.5, muzzle=0.85, ears=0.65, tail=0.5, fur=0.012, fur_cell=0.025),
                       coat=((0.03, 0.025, 0.022), (0.008, 0.007, 0.007), (0.12, 0.06, 0.04), (0.9, 0.25, 0.03)), pattern="embers", eye=(1.0, 0.3, 0.02)),
    "blink-dog": dict(look="a lean, golden-yellow dog with a sleek short coat, large upright ears, dark-tipped tail and bright eyes",
                      q=dict(CANID, height=0.72, length=0.55, bulk=0.9, neck=0.2, head=1.45, muzzle=1.0, ears=0.85, tail=0.45, fur=0.008, fur_cell=0.022),
                      coat=((0.5, 0.36, 0.12), (0.18, 0.1, 0.04), (0.72, 0.62, 0.42), None), pattern="saddle", eye=(0.35, 0.55, 0.85)),
    "hyena": dict(look="a hunch-backed spotted hyena: sandy coat with dark spots, a bristly dark mane down the neck, round ears, heavy jaws",
                  q=dict(CANID, height=0.8, length=0.6, bulk=1.15, chest=1.15, hips=0.85, neck=0.26, neck_up=30.0, head=1.6, muzzle=0.75, muzzle_w=1.15,
                         ear_shape="round", ears=0.55, tail=0.3, fur=0.012, fur_cell=0.025, ruff=1.8),
                  coat=((0.38, 0.3, 0.18), (0.05, 0.04, 0.03), (0.55, 0.48, 0.36), None), pattern="spots", eye=(0.25, 0.15, 0.05), hunch=True),
    "giant-hyena": dict(look="a hyena the size of a bear: hunched shoulders, dark-spotted sandy coat, bristling mane, huge jaws",
                        q=dict(CANID, height=1.3, length=1.0, bulk=1.3, chest=1.2, hips=0.85, neck=0.36, neck_up=30.0, head=1.6, muzzle=0.75, muzzle_w=1.2,
                               ear_shape="round", ears=0.5, tail=0.45, fur=0.02, fur_cell=0.035, ruff=1.9, junction_all=1.0, knee=2.5),
                        coat=((0.36, 0.28, 0.16), (0.05, 0.04, 0.03), (0.52, 0.45, 0.33), None), pattern="spots", eye=(0.3, 0.15, 0.05), hunch=True),
    # ---------------------------------------------------------------- felids
    "cat": dict(look="a tabby house cat: grey-brown with dark stripes, white chest and paws, green eyes",
                q=dict(FELID, height=0.26, length=0.26, bulk=0.62, neck=0.07, tail=0.3, tail_droop=-20.0, tail_lift=30.0, fur=0.0045, fur_cell=0.01,
                       head=1.75, leg_r=1.0, depth=0.85, leg_blend=0.06, leg_gap=1.0),
                coat=((0.1, 0.08, 0.055), (0.02, 0.017, 0.014), (0.6, 0.57, 0.5), None), pattern="stripes", eye=(0.4, 0.7, 0.15), face="felid"),
    "panther": dict(look="a sleek black panther, faint rosettes in the glossy coat, long tail, yellow-green eyes",
                    q=dict(FELID, height=0.7, length=0.6, bulk=1.25, neck=0.2, tail=0.8, tail_droop=40.0, fur=0.007, fur_cell=0.02),
                    coat=((0.025, 0.022, 0.022), (0.006, 0.006, 0.006), (0.06, 0.055, 0.05), None), pattern="spots", eye=(0.75, 0.8, 0.15)),
    "lion": dict(look="a male lion: tawny coat, a great dark-brown mane over the head, neck and chest, a tufted tail, amber eyes",
                 q=dict(FELID, height=1.15, length=0.8, bulk=1.6, chest=1.15, neck=0.28, head=1.8, muzzle=0.52, muzzle_w=1.05, nose=0.9, tail=0.95, tail_droop=60.0,
                        fur=0.008, fur_cell=0.025, ruff=5.0, face_fur=0.25),
                 coat=((0.48, 0.32, 0.14), (0.12, 0.06, 0.03), (0.62, 0.5, 0.33), (0.06, 0.03, 0.013)), pattern="plain", eye=(0.75, 0.48, 0.08), mane="lion",
                 face="felid"),
    "tiger": dict(look="a tiger: vivid orange with bold black stripes, white belly, cheeks and eye spots",
                  q=dict(FELID, height=1.0, length=0.78, bulk=1.6, neck=0.26, head=1.55, tail=0.95, tail_droop=55.0, fur=0.01, fur_cell=0.025, ruff=1.6),
                  coat=((0.6, 0.22, 0.03), (0.012, 0.01, 0.008), (0.78, 0.74, 0.66), None), pattern="stripes", eye=(0.75, 0.55, 0.08), face="felid"),
    "saber-toothed-tiger": dict(look="a massive ice-age cat: tawny coat with faint stripes, a short tail, and two long curved sabre teeth",
                                q=dict(FELID, height=1.2, length=0.82, bulk=1.75, chest=1.2, neck=0.3, head=1.55, tail=0.3, fur=0.018, fur_cell=0.03, ruff=1.6),
                                coat=((0.45, 0.3, 0.14), (0.08, 0.05, 0.03), (0.66, 0.58, 0.44), None), pattern="stripes", eye=(0.7, 0.5, 0.1), face="felid",
                                extras=[("sabres", dict(length=1.0))]),
    # ---------------------------------------------------------------- ursids
    "black-bear": dict(look="an American black bear: glossy black shaggy coat, tan muzzle, round ears",
                       q=dict(URSID, height=0.9, length=0.75, bulk=1.6, neck=0.18, fur=0.03, fur_cell=0.04, ruff=1.2, tail=0.1),
                       coat=((0.03, 0.025, 0.022), (0.01, 0.009, 0.008), (0.1, 0.075, 0.05), None), pattern="plain", eye=(0.15, 0.08, 0.03), muzzle_pale=True),
    "brown-bear": dict(look="a grizzly: massive shoulder hump, shaggy brown coat frosted with silver tips, long pale claws",
                       q=dict(URSID, height=1.35, length=1.05, bulk=1.85, neck=0.24, fur=0.04, fur_cell=0.05, ruff=1.4, paws=1.3, head=1.45, ears=0.45, tail=0.17),
                       coat=((0.07, 0.038, 0.018), (0.022, 0.013, 0.008), (0.2, 0.14, 0.09), (0.12, 0.085, 0.055)), pattern="saddle", eye=(0.15, 0.08, 0.03), hump=True),
    "polar-bear": dict(look="a polar bear: long-necked, cream-white thick fur, black nose and lips, broad paws",
                       q=dict(URSID, height=1.4, length=1.25, bulk=1.75, neck=0.4, neck_up=25.0, head=1.15, muzzle=1.0, fur=0.045, fur_cell=0.05, paws=1.4, tail=0.17),
                       coat=((0.72, 0.68, 0.58), (0.55, 0.5, 0.42), (0.8, 0.77, 0.7), None), pattern="plain", eye=(0.08, 0.05, 0.03)),
    # ---------------------------------------------------------------- suids
    "boar": dict(look="a wild boar: coarse bristly dark-brown coat, a bristle crest along the spine, small eyes, upcurved tusks",
                 q=dict(SUID, height=0.85, length=0.8, bulk=1.5, chest=1.25, hips=0.9, head=1.9, tail=0.25, fur=0.022, fur_cell=0.03, ruff=2.0),
                 coat=((0.1, 0.07, 0.045), (0.03, 0.022, 0.016), (0.25, 0.2, 0.15), None), pattern="dorsal", eye=(0.12, 0.06, 0.03),
                 extras=[("tusks", dict(size=1.0))]),
    "giant-boar": dict(look="a boar the size of a horse: shaggy black-brown bristles, a towering crest, huge curved tusks, scarred hide",
                       q=dict(SUID, height=1.6, length=1.45, bulk=1.55, chest=1.3, hips=0.9, head=1.9, tail=0.4, fur=0.035, fur_cell=0.045, ruff=2.2),
                       coat=((0.07, 0.05, 0.035), (0.02, 0.016, 0.012), (0.2, 0.16, 0.12), None), pattern="dorsal", eye=(0.25, 0.08, 0.03),
                       extras=[("tusks", dict(size=1.4))]),
    # ---------------------------------------------------------------- equids
    "pony": dict(look="a stocky shaggy pony: dun coat, dark mane and tail, short legs",
                 q=dict(EQUID, height=1.25, length=0.86, bulk=1.4, neck=0.62, head=1.05, tail=0.35, tail_droop=80.0, fur=0.012, fur_cell=0.03, ruff=1.2),
                 coat=((0.4, 0.3, 0.17), (0.05, 0.035, 0.025), (0.55, 0.46, 0.34), None), pattern="plain", eye=(0.08, 0.05, 0.03), mane=(0.04, 0.035, 0.03)),
    "mule": dict(look="a mule: brown short coat, long ears, short upright mane, pale muzzle and belly",
                 q=dict(EQUID, height=1.45, length=1.0, bulk=1.2, neck=0.74, head=1.05, ears=1.3, tail=0.35, tail_droop=80.0, fur=0.005, fur_cell=0.02),
                 coat=((0.2, 0.12, 0.07), (0.05, 0.035, 0.025), (0.5, 0.42, 0.33), None), pattern="plain", eye=(0.08, 0.05, 0.03), muzzle_pale=True,
                 mane=(0.05, 0.035, 0.025)),
    "riding-horse": dict(look="a chestnut riding horse: glossy short coat, flaxen mane and tail, white blaze",
                         q=dict(EQUID, height=1.6, length=1.1, bulk=1.15, neck=0.86, head=1.05, tail=0.35, tail_droop=80.0, fur=0.004, fur_cell=0.02),
                         coat=((0.32, 0.12, 0.04), (0.1, 0.04, 0.015), (0.55, 0.4, 0.25), None), pattern="plain", eye=(0.06, 0.04, 0.02), mane=(0.45, 0.35, 0.2)),
    "draft-horse": dict(look="a massive bay draft horse: dark brown coat, black mane and tail, heavy white feathering at the hooves",
                        q=dict(EQUID, height=1.8, length=1.26, bulk=1.6, chest=1.2, neck=0.9, head=1.05, tail=0.35, tail_droop=80.0, fur=0.005, fur_cell=0.02,
                               leg_fur=3.0),
                        coat=((0.16, 0.07, 0.03), (0.02, 0.015, 0.012), (0.6, 0.57, 0.52), None), pattern="socks", eye=(0.06, 0.04, 0.02), mane=(0.02, 0.016, 0.014)),
    "warhorse": dict(look="a powerful grey warhorse: dappled grey coat, dark legs, long dark-grey mane and tail",
                     q=dict(EQUID, height=1.7, length=1.17, bulk=1.35, chest=1.15, neck=0.9, head=1.05, tail=0.35, tail_droop=80.0, fur=0.004, fur_cell=0.02),
                     coat=((0.35, 0.35, 0.36), (0.08, 0.08, 0.085), (0.55, 0.55, 0.56), None), pattern="dapple", eye=(0.06, 0.04, 0.02), mane=(0.12, 0.12, 0.13)),
    "nightmare": dict(look="a demonic black horse with a mane and tail of flickering orange fire, glowing red eyes, smoking hooves",
                      q=dict(EQUID, height=1.7, length=1.17, bulk=1.25, neck=0.88, head=1.05, tail=0.35, tail_droop=70.0, fur=0.004, fur_cell=0.02),
                      coat=((0.02, 0.018, 0.018), (0.005, 0.005, 0.005), (0.05, 0.04, 0.04), (0.9, 0.3, 0.03)), pattern="embers", eye=(1.0, 0.25, 0.02),
                      mane=(1.0, 0.38, 0.05), mane_glow=6.0),
    "unicorn": dict(look="a pure white unicorn with a silver-white mane and tail, golden spiral horn, cloven gleaming hooves, deep blue eyes",
                    q=dict(EQUID, height=1.6, length=1.1, bulk=1.1, neck=0.88, head=1.05, tail=0.35, tail_droop=70.0, fur=0.004, fur_cell=0.02),
                    coat=((0.78, 0.78, 0.8), (0.55, 0.56, 0.6), (0.86, 0.86, 0.88), None), pattern="plain", eye=(0.1, 0.2, 0.6), mane=(0.85, 0.86, 0.9),
                    extras=[("unicorn_horn", {})]),
    # ---------------------------------------------------------------- cervids, caprids
    "deer": dict(look="a white-tailed deer buck: reddish-brown coat, white belly and throat, a small rack of antlers",
                 q=dict(CERVID, height=1.0, length=0.8, bulk=0.95, neck=0.45, head=1.1, tail=0.18, fur=0.006, fur_cell=0.02),
                 coat=((0.33, 0.18, 0.08), (0.1, 0.06, 0.03), (0.75, 0.7, 0.62), None), pattern="plain", eye=(0.06, 0.04, 0.02), extras=[("antlers", dict(size=0.8, tines=3))]),
    "elk": dict(look="a bull elk: tan body, dark brown shaggy neck and legs, pale rump, huge branching antlers",
                q=dict(CERVID, height=1.5, length=1.2, bulk=1.2, neck=0.6, head=1.1, tail=0.12, fur=0.01, fur_cell=0.025, ruff=2.5),
                coat=((0.45, 0.33, 0.2), (0.12, 0.07, 0.04), (0.65, 0.55, 0.4), None), pattern="elk", eye=(0.06, 0.04, 0.02), extras=[("antlers", dict(size=1.25, tines=5))]),
    "giant-elk": dict(look="a colossal elk: shaggy brown neck mane, tan body, a vast palmate rack of antlers",
                      q=dict(CERVID, height=2.7, length=2.1, bulk=1.3, neck=1.0, head=1.1, tail=0.2, fur=0.02, fur_cell=0.04, ruff=2.5),
                      coat=((0.4, 0.28, 0.16), (0.1, 0.06, 0.03), (0.6, 0.5, 0.36), None), pattern="elk", eye=(0.06, 0.04, 0.02), extras=[("antlers", dict(size=1.4, tines=7))]),
    "goat": dict(look="a shaggy mountain goat: white-and-grey coat, a beard, ridged horns curving back",
                 q=dict(CERVID, head_style="caprine", height=0.75, length=0.65, bulk=1.15, neck=0.2, neck_up=38.0, neck_r=1.15, head=1.25, muzzle=0.75,
                        head_down=40.0, ears=0.5, tail=0.1, fur=0.02, fur_cell=0.03),
                 coat=((0.62, 0.6, 0.55), (0.3, 0.28, 0.25), (0.75, 0.73, 0.68), None), pattern="plain", eye=(0.6, 0.45, 0.1), extras=[("goat_horns", dict(size=1.0))]),
    "giant-goat": dict(look="a goat as big as a horse: grey-brown shaggy coat, a long beard, massive spiralled ram horns",
                       q=dict(CERVID, height=1.5, length=1.25, bulk=1.3, neck=0.55, head=1.1, muzzle=0.95, tail=0.15, fur=0.035, fur_cell=0.04),
                       coat=((0.32, 0.27, 0.2), (0.1, 0.08, 0.06), (0.55, 0.5, 0.42), None), pattern="saddle", eye=(0.6, 0.45, 0.1), extras=[("ram_horns", dict(size=1.0))]),
    # ---------------------------------------------------------------- small mammals
    "rat": dict(look="a brown rat: sleek brown-grey fur, pink naked ears, paws and long scaly tail, beady black eyes",
                q=dict(MUSTELID, height=0.08, length=0.11, bulk=1.1, neck=0.03, head=1.6, muzzle=1.0, ears=0.85, tail=0.2, tail_droop=0.0, tail_lift=5.0,
                       fur=0.003, fur_cell=0.005, tail_fur=0.0, leg_blend=0.05, leg_fur=0.35),
                coat=((0.2, 0.16, 0.12), (0.06, 0.05, 0.04), (0.45, 0.4, 0.35), None), pattern="saddle", eye=(0.01, 0.01, 0.01),
                slender=(0.22, 0.9)),
    "giant-rat": dict(look="a dog-sized rat: mangy grey-brown fur, pink naked ears, paws and long scaly tail, yellow teeth, red eyes",
                      q=dict(MUSTELID, height=0.35, length=0.42, bulk=1.15, neck=0.1, head=1.6, muzzle=1.0, ears=0.5, tail=0.65, tail_droop=0.0, tail_lift=5.0,
                             fur=0.01, fur_cell=0.016, tail_fur=0.0),
                      coat=((0.16, 0.13, 0.1), (0.05, 0.04, 0.03), (0.38, 0.33, 0.28), None), pattern="saddle", eye=(0.5, 0.05, 0.03)),
    "weasel": dict(look="a weasel: long slender body, rich brown back, cream belly, short legs, small round ears",
                   q=dict(MUSTELID, height=0.07, length=0.15, bulk=0.75, neck=0.05, neck_r=1.5, head=2.4, muzzle_w=0.8, ears=0.55, nose=0.8, mouth_n=30, tail=0.07,
                          fur=0.0025, fur_cell=0.005, leg_blend=0.05, leg_r=1.5, wrist=0.65, paws=0.8, leg_fur=0.7),
                   coat=((0.3, 0.16, 0.06), (0.12, 0.06, 0.02), (0.75, 0.68, 0.5), None), pattern="weasel", eye=(0.01, 0.01, 0.01),
                   slender=0.17, dark_legs=True),
    "giant-weasel": dict(look="a weasel the size of a wolf: long sinuous body, chestnut back, cream belly and throat",
                         q=dict(MUSTELID, height=0.45, length=0.85, bulk=0.85, neck=0.2, head=1.35, tail=0.4, fur=0.012, fur_cell=0.02),
                         coat=((0.3, 0.15, 0.05), (0.1, 0.05, 0.02), (0.75, 0.68, 0.5), None), pattern="weasel", eye=(0.02, 0.01, 0.01)),
    "badger": dict(look="a badger: squat grey body, black legs, a black-and-white striped face, long digging claws",
                   q=dict(MUSTELID, height=0.22, length=0.36, bulk=1.6, neck=0.05, head=1.35, muzzle=0.8, tail=0.1, fur=0.014, fur_cell=0.016, paws=1.3, leg_blend=0.06, leg_gap=1.0),
                   coat=((0.35, 0.33, 0.3), (0.015, 0.014, 0.014), (0.8, 0.78, 0.74), None), pattern="badger", eye=(0.02, 0.01, 0.01),
                   slender=(0.19, 1.5)),
    "giant-badger": dict(look="a badger the size of a bear: grizzled grey back, black legs and belly, a bold black-and-white striped face, huge claws",
                         q=dict(MUSTELID, height=0.7, length=1.0, bulk=1.7, neck=0.14, head=1.35, muzzle=0.8, tail=0.25, fur=0.03, fur_cell=0.035, paws=1.4),
                         coat=((0.32, 0.3, 0.27), (0.015, 0.014, 0.014), (0.8, 0.78, 0.74), None), pattern="badger", eye=(0.03, 0.01, 0.01)),
}

PACHY = dict(head_style="canine", waist=1.05, hips=1.05, belly=0.5, depth=0.95, legs="plantigrade", ear_shape=None, toes=0)
# elephants: column legs and feet (Quad pillar), the head built here (_proboscid: domed skull, trunk, tusks, fan ears)
PILLAR = dict(pillar=1.0, head_style="none", head=1.0, neck_up=5.0, leg_r=1.0, paws=1.0, toes=4,
              junction_all=1.0, knee=2.5)   # stretch: the belly hangs below the elbows and knees, on the forearms and shins (hippo run 10x)
BEASTS.update({
    "elephant": dict(look="an African elephant: wrinkled grey hide, huge ear flaps, a long trunk, curved ivory tusks, pillar legs",
                     q=dict(PACHY, **dict(PILLAR, height=3.2, length=1.9, bulk=2.0, chest=1.2, neck=0.25, head=1.1, leg_r=1.12, croup_drop=0.05, tail=0.9,
                            tail_lift=-50.0, tail_droop=85.0, tail_r=0.6,
                            fur=0.0)),
                     coat=((0.17, 0.16, 0.15), (0.07, 0.065, 0.06), (0.3, 0.28, 0.26), None), pattern="plain", eye=(0.08, 0.05, 0.03),
                     proboscid=dict(crown=0.97, dome=0.0, tusks="elephant", tip=0.1), claw=(0.2, 0.18, 0.15),
                     extras=[("trunk", dict(size=1.0)), ("elephant_tusks", dict(size=1.0)), ("ear_flaps", dict(size=1.0))]),
    "mammoth": dict(look="a woolly mammoth: a domed head, a sloping back, shaggy red-brown fur, small ears, a long trunk and huge "
                          "curving tusks",
                    q=dict(PACHY, **dict(PILLAR, height=3.6, length=1.8, bulk=2.1, chest=1.3, hips=0.9, neck=0.5, head=1.25, leg_r=1.0, croup_drop=0.14, tail=0.6,
                           tail_lift=-50.0, tail_droop=85.0, tail_r=0.6, fur=0.16, fur_cell=0.12, fur_stretch=3.5, ruff=1.3, leg_fur=0.8,
                           tail_clear=5.0)),
                    coat=((0.2, 0.09, 0.04), (0.06, 0.03, 0.015), (0.35, 0.22, 0.12), None), pattern="plain", eye=(0.06, 0.04, 0.02), hump=1.0,
                    proboscid=dict(crown=0.97, dome=1.4, tusks="mammoth", tip=0.14), claw=(0.2, 0.18, 0.15),
                    extras=[("trunk", dict(size=1.0)), ("elephant_tusks", dict(size=1.6)), ("ear_flaps", dict(size=0.35))]),
    "rhinoceros": dict(look="a rhinoceros: thick grey folded armour-like hide, a big front horn and a smaller one behind it, small "
                             "ears, a heavy low head",
                       q=dict(PACHY, **dict(PILLAR, height=1.7, length=1.55, bulk=2.0, chest=1.4, waist=1.25, hips=1.15, depth=1.25, belly=0.3,
                              neck=0.4, neck_up=-30.0, head=2.0, head_down=42.0, leg_r=1.15, thigh=1.1, paws=1.0, stance=1.25, toes=3,
                              toes_hind=3, nail=1.35, ears=1.0, tail=0.55, tail_r=0.5, tail_lift=-40.0, tail_droop=80.0, fur=0.0)),
                       coat=((0.2, 0.19, 0.18), (0.08, 0.075, 0.07), (0.32, 0.3, 0.28), None), pattern="plain", eye=(0.05, 0.03, 0.02),
                       rhino=dict(front=1.5, rear=0.65, hook=1.0, hump=1.0, folds=1.0, long=1.22), claw=(0.03, 0.028, 0.025), rough=0.85, spec=0.1,
                       extras=[("nose_horns", dict(size=1.0, n=2))]),
    "hippopotamus": dict(look="a hippopotamus: a barrel body of smooth grey-pink hide, a vast square muzzle, small ears and eyes on "
                               "top of the head, short legs",
                         q=dict(PACHY, **dict(PILLAR, height=1.5, length=1.45, bulk=2.6, chest=1.35, waist=1.3, hips=1.25, depth=1.5, belly=0.6,
                                neck=0.3, neck_up=-35.0, head=2.8, head_down=12.0, leg_r=1.5, thigh=1.5, paws=1.05, stance=1.45, toes=4,
                                toes_hind=4, nail=0.9, ears=0.3, tail=0.35, tail_r=0.55, tail_lift=-30.0, tail_droop=70.0, fur=0.0)),
                         coat=((0.17, 0.13, 0.125), (0.07, 0.055, 0.055), (0.42, 0.22, 0.19), None), pattern="hippo", eye=(0.08, 0.04, 0.02),
                         hippo=dict(muzzle_w=1.25), claw=(0.05, 0.035, 0.03), rough=0.45, spec=0.3),
    "camel": dict(look="a dromedary camel: sandy tan coat, one tall hump, a long curved neck, a drooping lip, knobbly long legs",
                  q=dict(_EQ0, head_style="camel", height=2.0, length=1.35, bulk=1.15, depth=0.7, neck=1.0, neck_up=42.0, head=1.3, muzzle=1.0,
                         muzzle_w=0.9, ears=0.4, head_down=8.0, leg_r=0.95, tail=0.45, fur=0.012, fur_cell=0.03, ruff=1.5),
                  coat=((0.48, 0.36, 0.2), (0.25, 0.17, 0.08), (0.62, 0.52, 0.36), None), pattern="plain", eye=(0.06, 0.04, 0.02),
                  camel_neck=0.14, hump=0.26),
    "triceratops": dict(look="a triceratops: a massive grey-green barrel of a body on pillar legs, the hips higher than the shoulders, "
                              "a short thick tail, a great bony neck frill with a scalloped rim, two long brow horns and a short "
                              "nose horn above a hooked parrot beak",
                        q=dict(PACHY, **dict(PILLAR, height=2.6, length=2.3, bulk=2.4, chest=1.3, waist=1.25, hips=1.25, depth=1.3, belly=0.5,
                               neck=0.35, neck_up=-30.0, head=2.45, head_down=28.0, leg_r=1.5, thigh=1.75, paws=1.05, stance=1.3, splay=1.3,
                               toes=5, toes_hind=4, nail=1.1, croup_drop=-0.1, tail=1.9, tail_r=2.5, tail_lift=0.0, tail_droop=40.0,
                               tail_bones=7, fur=0.0)),
                        coat=((0.13, 0.14, 0.09), (0.04, 0.045, 0.03), (0.3, 0.28, 0.2), (0.09, 0.022, 0.008)), pattern="ceratops",
                        eye=(0.5, 0.3, 0.05), scales=True, ceratops=dict(frill=1.1, brow=1.0, nose=1.0), claw=(0.06, 0.05, 0.04),
                        extras=[("ceratops", dict(size=1.0))]),
    "ankylosaurus": dict(look="an ankylosaurus: a very wide, low, flat body under a carapace of bony plates in rows, spikes along the "
                               "flanks, short sturdy legs, a small broad armoured head with horns at its back corners and a beak, "
                               "and a long stiff tail ending in a heavy two-lobed bone club",
                         q=dict(PACHY, **dict(PILLAR, height=1.3, length=2.0, bulk=2.6, chest=1.2, waist=1.3, hips=1.25, depth=1.3, belly=0.3,
                                neck=0.5, neck_up=-15.0, head=1.65, head_down=12.0, leg_r=1.6, thigh=1.7, paws=1.15, stance=1.7, splay=0.6,
                                toes=5, toes_hind=4, nail=1.0, croup_drop=-0.04, tail=2.5, tail_r=2.7, tail_lift=4.0, tail_droop=8.0,
                                tail_bones=7, fur=0.0)),
                         coat=((0.11, 0.085, 0.055), (0.035, 0.03, 0.02), (0.28, 0.23, 0.16), None), pattern="saddle", eye=(0.5, 0.3, 0.05),
                         scales=True, ankylo=dict(wide=0.62), claw=(0.06, 0.05, 0.04), extras=[("ankylo_armor", dict(size=1.0))]),
    "baboon": dict(look="a baboon: shaggy olive-brown fur, a long dog-like muzzle, close-set eyes, a bare pink rump, long arms",
                   q=dict(CANID, head_style="baboon", legs="plantigrade", ear_shape="round", height=0.6, length=0.45, bulk=1.1, hips=0.85, neck=0.12,
                          neck_up=20.0, head=1.6, head_down=22.0, muzzle=1.0, muzzle_w=0.9, nose=0.7, ears=0.3, croup_drop=0.14, tail=0.45, tail_droop=60.0, fur=0.02,
                          fur_cell=0.025, ruff=1.8),
                   coat=((0.18, 0.15, 0.08), (0.05, 0.04, 0.025), (0.35, 0.3, 0.2), (0.55, 0.12, 0.12)), pattern="plain", eye=(0.25, 0.12, 0.04),
                   muzzle_pale=False, rump=True, bare_face=0.9),
})

REPTILE_Q = dict(head_style="canine", ear_shape=None, legs="plantigrade", toes=4, fur=0.0, neck_up=10.0, head_down=0.0, depth=0.9, tail_droop=6.0, tail_lift=0.0, tail_bones=6)
_LION = dict(FELID, height=1.1, length=0.85, bulk=1.5, chest=1.1, neck=0.3, tail=0.95, tail_droop=55.0, fur=0.008, fur_cell=0.025)
BEASTS.update({
    "griffon": dict(look="a griffon: the head, forelegs and wings of a golden eagle on the body of a tawny lion; a white-feathered "
                           "head, a hooked yellow beak, brown flight feathers, taloned forelegs",
                    q=dict(_LION, head_style="none", ear_shape=None, height=1.3, neck=0.38, neck_up=45.0, head=1.6, fur=0.012, fur_cell=0.03),
                    coat=((0.32, 0.2, 0.08), (0.06, 0.04, 0.02), (0.6, 0.5, 0.35), (0.7, 0.68, 0.62)), pattern="plain", eye=(0.85, 0.6, 0.05),
                    head="eagle", feather_front=0.35, beak_col=(0.7, 0.55, 0.08),
                    wings=dict(kind="feather", at=dict(span=2.4, fold=0.45), col=((0.12, 0.07, 0.03), (0.4, 0.3, 0.17)), bars=0.15)),
    "hippogriff": dict(look="a hippogriff: the head, forelegs and wings of an eagle on the body of a bay horse; grey-brown feathers, a "
                               "hooked beak, hooves behind",
                       q=dict(EQUID, head_style="none", ear_shape=None, height=1.5, length=0.9, bulk=1.1, neck=0.5, neck_up=50.0, head_down=8.0, head=1.5, fur=0.008, fur_cell=0.025),
                       coat=((0.18, 0.1, 0.05), (0.03, 0.02, 0.015), (0.45, 0.4, 0.33), None), pattern="plain", eye=(0.8, 0.5, 0.05),
                       head="eagle", feather_front=0.3, beak_col=(0.45, 0.4, 0.3),
                       wings=dict(kind="feather", at=dict(span=2.3, fold=0.5), col=((0.1, 0.08, 0.06), (0.45, 0.42, 0.36)), bars=0.2)),
    "pegasus": dict(look="a pegasus: a white horse with great white feathered wings, a flowing silver mane and tail",
                    q=dict(EQUID, height=1.6, length=1.0, bulk=1.1, neck=0.76, head=1.05, fur=0.006, fur_cell=0.02),
                    coat=((0.75, 0.74, 0.72), (0.4, 0.4, 0.42), (0.85, 0.85, 0.84), None), pattern="plain", eye=(0.15, 0.1, 0.06),
                    mane=(0.7, 0.72, 0.75),
                    wings=dict(kind="feather", at=dict(span=2.4, fold=0.5), col=((0.6, 0.6, 0.6), (0.85, 0.85, 0.85)))),
    "manticore": dict(look="a manticore: a lion's body, great leathery dragon wings, a long tail ending in a ball of iron spikes, and a "
                             "grimacing bearded man's face in a dark shaggy mane",
                      q=dict(_LION, head_style="none", ear_shape=None, height=1.4, neck=0.3, head=1.5, ruff=5.0, tail=1.3, tail_bones=6),
                      coat=((0.3, 0.17, 0.07), (0.05, 0.03, 0.015), (0.55, 0.42, 0.25), (0.035, 0.02, 0.012)), pattern="plain", eye=(0.5, 0.3, 0.05),
                      head="human", mane="lion", mane_face=1.0, tail_spikes=1.0, face_col=(0.24, 0.13, 0.065),
                      graft=dict(scale=1.0, face=dict(brow=1.4, jaw=1.15, cheek=0.85, nose=1.15), hair=(0.03, 0.02, 0.014), beard=0.6,
                                 hair_len=1.0, hair_style="wild"),
                      wings=dict(kind="bat", at=dict(span=2.2, fold=0.55), col=((0.12, 0.06, 0.04), (0.25, 0.08, 0.05)))),
    "sphinx-of-valor": dict(look="a sphinx of valor: a 3 m lion with great golden-feathered wings and a noble bearded man's face "
                                   "framed in a royal headdress-like mane",
                            q=dict(_LION, head_style="none", ear_shape=None, height=2.0, length=1.6, neck=0.4, head=1.6, ruff=5.0),
                            coat=((0.38, 0.25, 0.1), (0.08, 0.05, 0.02), (0.6, 0.5, 0.32), None), pattern="plain", eye=(0.5, 0.35, 0.1),
                            head="human", face_col=(0.3, 0.18, 0.085),
                            graft=dict(scale=1.3, face=dict(brow=1.2), hair=(0.025, 0.018, 0.012), beard=0.3, beard_style="goatee",
                                       nemes=((0.03, 0.06, 0.2), (0.8, 0.58, 0.18))),
                            wings=dict(kind="feather", at=dict(span=2.2, fold=0.55), col=((0.35, 0.22, 0.06), (0.75, 0.6, 0.25)))),
    "sphinx-of-lore": dict(look="a sphinx of lore: a lioness with tawny fur, soaring brown-and-cream feathered wings and a woman's "
                                  "serene face framed by a sleek dark mane",
                           q=dict(_LION, head_style="none", ear_shape=None, height=1.6, length=1.25, neck=0.4, head=1.45, bulk=1.3, ruff=3.0),
                           coat=((0.36, 0.24, 0.1), (0.06, 0.04, 0.02), (0.6, 0.5, 0.32), None), pattern="plain", eye=(0.4, 0.3, 0.12),
                           head="human", face_col=(0.28, 0.17, 0.085),
                           graft=dict(scale=1.25, female=True, nemes=((0.02, 0.02, 0.03), (0.75, 0.6, 0.3))),
                           wings=dict(kind="feather", at=dict(span=2.2, fold=0.55), col=((0.15, 0.09, 0.04), (0.6, 0.52, 0.38)))),
    "sphinx-of-wonder": dict(look="a sphinx of wonder: a tiny winged lion the size of a cat with a wise little human face, golden fur, "
                                    "iridescent blue-green wings",
                             q=dict(_LION, head_style="none", ear_shape=None, height=0.3, length=0.25, neck=0.1, head=1.6, ruff=3.0, leg_blend=0.06, leg_gap=1.0),
                             coat=((0.4, 0.28, 0.1), (0.08, 0.05, 0.02), (0.65, 0.55, 0.35), None), pattern="plain", eye=(0.3, 0.5, 0.6),
                             head="human", face_col=(0.32, 0.2, 0.085),
                             graft=dict(scale=1.3, nemes=((0.02, 0.1, 0.12), (0.8, 0.6, 0.2))),
                             wings=dict(kind="feather", at=dict(span=2.4, fold=0.4), col=((0.03, 0.12, 0.15), (0.1, 0.45, 0.4)))),
})

BEASTS.update({
    "death-dog": dict(look="a death dog: a gaunt two-headed black hound the size of a wolf, with mangy fur, bared fangs and red eyes",
                      q=dict(CANID, height=0.75, length=0.62, bulk=1.0, neck=0.32, head=1.1, muzzle=1.1, ears=0.6, fur=0.012, fur_cell=0.022),
                      coat=((0.03, 0.028, 0.026), (0.01, 0.01, 0.01), (0.12, 0.1, 0.09), None), pattern="plain", eye=(0.9, 0.08, 0.03), heads=(-0.11, 0.11)),
    "gorgon": dict(look="a gorgon: a massive bull covered in overlapping plates of dark iron, with great curving horns and smoke "
                          "curling from its nostrils", q=dict(SUID, head_style="canine", height=1.8, length=1.15, bulk=1.6, chest=1.25, neck=0.3, head=1.4, muzzle=0.9,
                                                              ears=0.4, tail=0.5, fur=0.0, junction_all=1.0, knee=2.5),
                   coat=((0.16, 0.15, 0.15), (0.04, 0.04, 0.04), (0.3, 0.29, 0.28), None), pattern="plain", eye=(0.9, 0.35, 0.05), metal=True,
                   extras=[("brow_horns", dict(size=1.2))]),
    "rust-monster": dict(look="a rust monster: a squat insect-like quadruped with a carapace of rust-orange and red plates, a long "
                                "armoured tail ending in a bony paddle, and two long feathery antennae",
                         q=dict(REPTILE_Q, height=0.8, length=0.8, bulk=1.5, neck=0.12, head=1.3, muzzle=0.6, tail=1.2, tail_r=1.3, fur=0.0),
                         coat=((0.35, 0.13, 0.04), (0.1, 0.03, 0.01), (0.55, 0.35, 0.15), None), pattern="saddle", eye=(0.05, 0.05, 0.05), scales=True,
                         extras=[("antennae", dict(size=1.0))]),
    "bulette": dict(look="a bulette: a 3 m 'landshark' with a massive domed back of overlapping bluish-grey shell plates and a raised "
                           "dorsal crest, a huge wedge-shaped head with a gaping beaked and toothed maw, short powerful legs with big "
                           "digging claws, the front ones larger",
                    q=dict(PACHY, **dict(PILLAR, height=1.6, length=1.25, bulk=2.3, chest=1.4, waist=1.15, hips=1.05, depth=1.25, belly=0.3,
                           neck=0.2, neck_up=-20.0, head=2.8, head_down=6.0, leg_r=1.55, thigh=1.6, paws=1.15, stance=1.35, toes=0,
                           croup_drop=0.1, tail=0.45, tail_r=1.5, tail_lift=-30.0, tail_droop=40.0, fur=0.0)),
                    coat=((0.09, 0.085, 0.08), (0.03, 0.03, 0.03), (0.25, 0.22, 0.18), None), pattern="saddle", eye=(0.8, 0.6, 0.05), scales=True,
                    bulette=dict(gape=28.0), extras=[("bulette_shell", dict(size=1.0))]),
    "chimera": dict(look="a chimera: a lion's body with leathery dragon wings and three heads side by side — a lion, a horned goat, "
                           "and a scaled dragon", q=dict(_LION, head_style="felid", height=1.4, neck=0.42, neck_up=48.0, neck_r=0.85, head=1.6, muzzle=0.5,
                                                                 ruff=1.5),
                    coat=((0.32, 0.2, 0.08), (0.06, 0.04, 0.02), (0.55, 0.45, 0.3), (0.07, 0.035, 0.015)), pattern="plain", eye=(0.85, 0.5, 0.05),
                    mane="lion", mane_face=0.85, mane_size=0.62, face="felid", heads=(-0.25, 0.0, 0.25),
                    head_styles=(("caprine", "point"), ("felid", "round"), ("reptile", None)), extras=[("goat_horns", dict(size=0.9))],
                    wings=dict(kind="bat", at=dict(span=2.2, fold=0.55), col=((0.2, 0.06, 0.03), (0.35, 0.1, 0.05)))),
})

BEASTS.update({
    "warhorse-skeleton": dict(look="the animated skeleton of a warhorse: yellowed bones, a bare ribcage and spine, a long horse skull "
                                     "with empty sockets glowing faintly, scraps of rusted barding",
                              q=dict(_EQ0, head_style="none", ear_shape=None, height=1.6, length=0.95, bulk=1.0, depth=0.75, neck=0.62, leg_r=0.8,
                                     fur=0.0),
                              coat=((0.36, 0.3, 0.19), (0.2, 0.17, 0.12), (0.62, 0.58, 0.48), None), pattern="plain", eye=(1.0, 0.3, 0.1),
                              skeleton=dict(bone=1.0), claw=(0.14, 0.12, 0.09)),
})

BEASTS.update({
    "centaur-trooper": dict(look="a centaur: the body and legs of a chestnut horse and, where its neck would be, the torso, arms and head of "
                                   "a tanned bearded man with long brown hair; a longbow and pike are props",
                            q=dict(EQUID, head_style="none", ear_shape=None, height=1.6, length=0.95, bulk=1.15, neck=0.1, fur=0.006, fur_cell=0.02),
                            coat=((0.12, 0.05, 0.02), (0.03, 0.015, 0.008), (0.3, 0.18, 0.1), None), pattern="plain", eye=(0.2, 0.12, 0.05),
                            mane=(0.08, 0.04, 0.02), face_col=(0.27, 0.15, 0.09),
                            torso=dict(scale=1.15, hair=(0.08, 0.045, 0.02), hair_len=1.2, beard=0.45, eye=(0.25, 0.15, 0.06),
                                       armor=((0.13, 0.1, 0.06), (0.05, 0.028, 0.014)))),
    "lamia": dict(look="a lamia: the body of a tawny lion with the torso, arms and head of a beautiful dark-haired woman; golden "
                         "jewellery", q=dict(_LION, head_style="none", ear_shape=None, height=1.2, neck=0.1, ruff=1.0),
                  coat=((0.34, 0.22, 0.09), (0.07, 0.045, 0.02), (0.6, 0.5, 0.32), None), pattern="plain", eye=(0.5, 0.3, 0.1),
                  face_col=(0.3, 0.17, 0.11), torso=dict(scale=1.0, female=True, bulk=0.85, hair=(0.02, 0.015, 0.012), hair_len=1.4, eye=(0.6, 0.4, 0.05))),
})


def _felid_face(Q, V, off=(0.0, 0.0, 0.0), spots=True):
    """0..1: a cat's pale face marks (Quad head_style "felid"): the muzzle and whisker pads below the nose, the chin,
    a band along the lower cheeks to the jaw, spots over the eyes; the nose bridge and forehead keep the coat."""
    H, X, HF, HU = Q.HS, np.array([1.0, 0, 0]), Q.HF, Q.HU
    tip = 1.35 + 1.25 * Q.muzzle
    mw = Q.muzzle_w
    R = np.stack([X, HF, HU], 1)

    def blob(f, x, up, r):
        c = A(Q.hp(f, x, up) + np.asarray(off))
        d = np.linalg.norm(((V - c) @ A(R)) / A(np.array(r) * H), axis=1)
        return sstep(1.0, 0.65, d)
    m = np.zeros(len(V))
    for sg in (1, -1):
        m = np.maximum(m, blob(tip - 0.28, sg * 0.16 * mw, -0.24, (0.26 * mw, 0.32, 0.2)))      # whisker pads
        m = np.maximum(m, blob(0.85, sg * 0.44 * mw, -0.24, (0.22, 0.5, 0.17)))                 # lower cheeks
    m = np.maximum(m, blob(tip - 0.38, 0, -0.42, (0.28 * mw, 0.4, 0.2)))                       # chin
    for c_, _, er in (Q.EYES if spots else []):                                                  # spots over the eyes
        d = np.linalg.norm(V - A(np.asarray(c_) + np.asarray(off) + Q.HU * 2.2 * er - Q.HF * 0.5 * er), axis=1) / er
        m = np.maximum(m, sstep(1.25, 0.7, d))
    return m


def _coat(Q, E):
    """tone (0 pale .. 0.5 base .. 1 dark) and accent (0..1) per vertex for the entry's pattern."""
    pat = E["pattern"]
    u, hs = Q.u, Q.height

    def tone(V, N):
        z, nz = V[:, 2], N[:, 2]
        back = sstep(0.25, 0.85, nz) * sstep(hs * 0.6, hs * 0.85, z)
        under = sstep(-0.05, -0.6, nz) * sstep(hs * 0.75, hs * 0.5, z) + sstep(0.0, -0.4, nz) * sstep(0.25, 0.05, np.linalg.norm(V - A(Q.hp(0.8, 0, -0.6)), axis=1) / u)
        t = 0.5 + 0.2 * back - 0.45 * np.clip(under, 0, 1)
        y = V[:, 1] / u; x = V[:, 0] / u
        if pat in ("saddle", "ceratops"):
            t += 0.3 * back
        if pat == "ceratops" and getattr(Q, "frill", None):                # the frill: a dark scalloped rim
            ff, rho = Q.frill
            on = sstep(0.1 * Q.HS, 0.02 * Q.HS, ff(V.astype(K.F)))
            t = t + 0.35 * on * sstep(0.85, 1.0, rho(V.astype(K.F)))
        elif pat == "dorsal":
            t += 0.45 * back * sstep(0.12, 0.03, np.abs(x))
        elif pat == "stripes":
            w = np.sin(y * 70.0 + 3.0 * np.sin(z / u * 14.0) + 2.0 * np.sin(x * 17.0) + 1.5 * np.sin(y * 23.0 + z / u * 31.0))
            band = sstep(0.72, 0.9, w) * sstep(0.25, 0.6, np.abs(np.sin(z / u * 7.0 + y * 11.0)) + 0.3) * (1 - sstep(-0.1, -0.5, nz) * sstep(hs * 0.6, hs * 0.4, z))
            if E.get("face") == "felid":                                 # on the head: thin stripes on the brow and cheeks only
                dh = np.linalg.norm(V - A(Q.hp(0.8, 0, 0.0)), axis=1) / Q.HS
                rel = (V - A(Q.N2)) / Q.HS
                brow = sstep(0.05, 0.25, rel @ A(Q.HU)) * sstep(0.3, 0.6, rel @ A(Q.HF))
                band = band * (1 - sstep(1.6, 1.0, dh) * (1 - 0.6 * brow)) + sstep(1.6, 1.0, dh) * brow * sstep(0.55, 0.85, np.abs(np.sin(rel @ A(Q.HF) * 9.0 + 4.0 * np.abs(x) / Q.HS * Q.u)))
            t = np.maximum(t, 0.5 + 0.5 * band)
            if E.get("face") == "felid":                                 # pale muzzle, chin, cheeks and brow spots; no stripes there
                face = _felid_face(Q, V)
                t = t * (1 - face) + 0.04 * face
            elif Q.head_style == "feline":                                 # white muzzle, cheeks and brow spots; no stripes there
                dn = np.linalg.norm(V - A(Q.NOSE), axis=1) / Q.HS
                cheek = np.zeros(len(V))
                for c_, _, er in Q.EYES:
                    cheek = np.maximum(cheek, sstep(1.0 * er / Q.HS, 0.5 * er / Q.HS, np.linalg.norm(V - A(c_ + Q.HU * 2.0 * er), axis=1) / Q.HS))
                lowface = sstep(0.0, -0.4, (V - A(Q.NOSE)) @ A(Q.HU) / Q.HS) * sstep(1.4, 0.9, dn)   # chin and the cheeks below
                face = np.clip(np.maximum.reduce([sstep(0.75, 0.45, dn), cheek, lowface]), 0, 1)
                t = t * (1 - face) + 0.02 * face
        elif pat == "spots":
            f = K.worley(V.astype(K.F) / (0.07 * u), 5)
            spot = sstep(0.42, 0.28, np.asarray(f[0] if isinstance(f, tuple) else f))
            t = np.maximum(t, 0.5 + 0.48 * spot * sstep(-0.3, 0.2, nz))
        elif pat == "dapple":
            f = K.worley(V.astype(K.F) / (0.06 * u), 9)
            d = np.asarray(f[0] if isinstance(f, tuple) else f)
            t = t - 0.25 * sstep(0.45, 0.2, d) * sstep(hs * 0.4, hs * 0.6, z) + 0.45 * sstep(hs * 0.35, hs * 0.15, z)
        elif pat == "socks":
            t = t + 0.4 * sstep(hs * 0.4, hs * 0.3, z) - 1.2 * sstep(hs * 0.12, hs * 0.04, z)
        elif pat == "elk":
            neck = sstep(Q.Ys + 0.1 * u, Q.Ys - 0.15 * u, V[:, 1]) + sstep(hs * 0.45, hs * 0.3, z)
            rump = sstep(Q.Yh, Q.Yh + 0.15 * u, V[:, 1]) * sstep(hs * 0.6, hs * 0.75, z)
            t = t + 0.4 * np.clip(neck, 0, 1) - 0.4 * rump
        elif pat == "weasel" and E.get("dark_legs"):                # cream belly, throat and chin only: brown back, sides, legs
            # the smooth body's normal, not the fur mesh's: on the clumped fur every downward-facing tuft side went cream,
            # streaking the brown flanks and crown with pale flecks
            ns = K.grad(Q.S, V.astype(K.F), 0.01 * u)[:, 2]
            body = sstep(hs * 0.22, hs * 0.36, z)                       # the belly, not the legs under it
            belly = sstep(-0.2, -0.45, ns) * body
            fwd = sstep(Q.Ys + 0.04 * u, Q.Ys - 0.12 * u, V[:, 1])      # the throat, chin and lower jaw, in front of the shoulders
            throat = fwd * sstep(-0.05, -0.35, ns) * body
            t = 0.72 - 0.7 * np.clip(belly + throat, 0, 1) * sstep(Q.Yh + 0.05 * u, Q.Yh - 0.05 * u, V[:, 1]) + 0.12 * sstep(hs * 0.12, hs * 0.03, z)
        elif pat == "weasel":
            t = 0.65 * sstep(hs * 0.45, hs * 0.6, z) + 0.05 * (1 - sstep(-0.2, 0.2, nz))
        elif pat == "badger":
            face = sstep(0.06, 0.02, np.abs(x) - 0.05 * u / u) * sstep(Q.Ys - 0.05 * u, Q.Ys - 0.25 * u, V[:, 1])
            stripe = sstep(0.05, 0.025, np.abs(np.abs(x) - 0.06)) * face
            low = sstep(hs * 0.45, hs * 0.3, z)
            t = 0.5 + 0.5 * np.clip(low + stripe, 0, 1) - 0.5 * face * (1 - stripe)
        elif pat == "embers":
            t = t + 0.3
        elif pat == "hippo":                                        # pink round the eyes and the lips
            pk = np.zeros(len(V))
            for c_, _, er in Q.EYES:
                pk = np.maximum(pk, sstep(4.5 * er, 2.0 * er, np.linalg.norm(V - A(c_), axis=1)))
            if Q.MOUTH:
                M = np.concatenate(Q.MOUTH)
                dm = np.min([np.linalg.norm(V - A(m), axis=1) for m in M], axis=0)
                pk = np.maximum(pk, sstep(0.45 * Q.HS, 0.15 * Q.HS, dm))
            t = t - 0.45 * pk
        if E.get("face") == "felid" and pat != "stripes":           # a lion's pale muzzle and chin
            fm = 0.6 * _felid_face(Q, V, spots=False)
            t = t * (1 - fm) + 0.15 * fm
        if E.get("mask"):
            mz = np.linalg.norm(V - A(Q.NOSE), axis=1) / Q.HS
            t = np.maximum(t, 0.85 * sstep(1.0, 0.55, mz))
        if E.get("muzzle_pale"):
            mz = np.linalg.norm(V - A(Q.NOSE), axis=1) / Q.HS
            t = np.minimum(t, 1 - 0.9 * sstep(1.0, 0.6, mz) + 0.0)
        return np.clip(t, 0, 1)

    def accent(V, N):
        if E["coat"][3] is None:
            return np.zeros(len(V))
        if pat == "embers":
            f = K.worley(V.astype(K.F) / (0.05 * u), 3)
            d = np.asarray(f[0] if isinstance(f, tuple) else f)
            return sstep(0.12, 0.04, d) * sstep(0.3, -0.2, N[:, 2])
        if pat == "ceratops" and getattr(Q, "frill", None):           # a bold band round the frill
            ff, rho = Q.frill
            r_ = rho(V.astype(K.F))
            return sstep(0.1 * Q.HS, 0.02 * Q.HS, ff(V.astype(K.F))) * sstep(0.45, 0.58, r_) * sstep(0.84, 0.72, r_)
        if E.get("mane") == "lion" and getattr(Q, "mane", None) is not None:   # dark over the whole mane, the face left clear
            return sstep(0.05 * u, 0.0, Q.mane(V.astype(K.F)))
        if E.get("rump"):                                               # bare pink seat pads under the tail
            c = A(np.array([0.0, Q.Yh + 0.14 * u, Q.TAIL[0][2] - 0.13 * u]))
            return sstep(0.2, 0.13, np.linalg.norm((V - c) * A((1.0, 1.6, 1.0)), axis=1) / u)
        if E.get("mane") is True:                                       # a lion's mane: dark round the head and chest
            d = np.linalg.norm(V - A(Q.N1), axis=1) / u
            return sstep(0.5, 0.3, d)
        z = V[:, 2]
        return 0.6 * sstep(0.1, 0.6, np.abs(N[:, 0])) * sstep(Q.height * 0.3, Q.height * 0.5, z)
    return tone, accent


def _lion_mane(Q, E, off=(0.0, 0.0, 0.0), face=1.0, size=1.0):
    """A full mane round a felid head: a ruff behind the cheeks framing the face, over the crown and ears, down the
    neck to a bib on the chest; the volume is shapes (the game mesh keeps it), the fur on it twice as long. Q.mane is
    its field (the dark accent). off: the head's offset (several heads); face: how far forward the ruff reaches; size:
    its width and depth (a chimera's, between two other heads, is narrower)."""
    u, H = Q.u, Q.HS
    o = np.asarray(off, float)
    Rh = np.stack([np.array([1.0, 0, 0]), Q.HF, Q.HU], 1)
    M = K.Shape()
    z = size
    pieces = [(ellipsoid(Q.hp(0.35 * face, 0, 0.0) + o, np.array((1.05 * z, 0.55, 0.95 * z)) * H, Rh), "head"),       # the ruff round the face
              (ellipsoid(Q.hp(0.05, 0, 0.25) + o, np.array((0.85 * z, 0.65, 0.8 * z)) * H, Rh), "neck_02"),            # over the crown, behind
              (ellipsoid((Q.N1 + Q.N2) / 2 + o + np.array([0, 0.03, 0.02]) * u, (0.2 * u * z, 0.2 * u, 0.24 * u * z)), "neck_02"),
              (ellipsoid((Q.N0 + Q.N1) / 2 + o + np.array([0, 0.02, -0.03]) * u, (0.21 * u * z, 0.2 * u, 0.25 * u * z)), "neck_01"),
              (ellipsoid(Q.N0 + o + np.array([0, -0.06, -0.17]) * u, (0.15 * u * z, 0.13 * u, 0.22 * u)), "chest")]      # the bib
    for f, bone in pieces:
        Q.S.add(f, 0.08 * u, bone, 0.15 * u)
        M.add(f, 0.08 * u)
    hf = A(Q.HF); fc = A(Q.hp(0.62 * face, 0, -0.1) + o); rf = K.F(0.62 * H)

    def face_(P):                                                               # the face stays clear: a round column forward
        v = P - fc
        al = v @ hf
        lat = np.linalg.norm(v - al[:, None] * hf[None, :], axis=1)
        return np.maximum(-al, lat - rf).astype(P.dtype)
    M.cut(face_, 0.05 * u)
    prev = Q.mane if getattr(Q, "mane", None) is not None else None
    Q.mane = M if prev is None else (lambda P, a=prev, b=M: np.minimum(a(P), b(P)))
    fl0 = Q.fur_length
    L = E.get("mane_fur", 2.2)
    Q.fur_length = lambda P, fl0=fl0, M=M: fl0(P) * (1 + (L - 1) * sstep(0.04 * u, -0.01 * u, M(P)))


def _horse_skeleton(Q, E):
    """A horse's skeleton in place of the whole body (Quad head_style "none"): vertebrae from the skull to the tail tip
    with tall withers spines, an open ribcage (ribs arching from the spine to a sternum, the last ones floating), the
    pelvis, flat shoulder blades, thin limb bones with knobbly joints down to the hooves, and a long bare skull with
    empty orbits (pinpoint eyes deep inside), nasal notches and a separate deep jaw. Every bone is tagged, so the
    weights come from the same shapes. Sets Q.EYES, Q.NOSE, Q.MOUTH."""
    u, hs, sz = Q.u, Q.height, Q.spine_z
    Ys, Yh = Q.Ys, Q.Yh
    S = Q.S
    H, hp, X, Rh, e, rb, fc = _head_kit(Q)                                       # (head-frame helpers)
    real = Q.S
    S = Q.S = _Groups()                                                         # ~220 bone pieces: grouped per bone, bounded
    Q.bare_regions = []
    MIR = np.array([-1.0, 1.0, 1.0])
    sk = E.get("skeleton", {})
    b = sk.get("bone", 1.0)

    def c(a, b_, ra, rb, bone, k=0.012):
        S.add(cone(np.asarray(a, float), np.asarray(b_, float), ra * u, rb * u), k * u, bone, 0.04 * u)

    def sp(p_, r, bone, k=0.01):
        S.add(sphere(np.asarray(p_, float), r * u), k * u, bone, 0.04 * u)
    # the spine: sacrum to withers, thoracic spines tall over the withers
    sp_pts = [Q.TAIL[0], np.array([0, Yh + 0.08 * u, sz]), np.array([0, (Ys + Yh) / 2, sz + 0.008 * u]), np.array([0, Ys + 0.12 * u, sz + 0.01 * u]),
              np.array([0, Ys - 0.02 * u, sz - 0.03 * u]), Q.N0]
    path = K.smooth_path(sp_pts, 30)
    for i in range(len(path) - 1):
        y = path[i][1]
        bone = "pelvis" if y > Yh - 0.12 * u else _tbone(Q, y)
        c(path[i], path[i + 1], 0.016 * b, 0.016 * b, bone, 0.008)
        S.add(ellipsoid(path[i], (0.026 * u * b, 0.012 * u, 0.024 * u * b)), 0.006 * u, bone, 0.04 * u)      # vertebral body
        t = (y - (Ys - 0.05 * u)) / (Yh - Ys)
        h_ = (0.13 * sstep(0.75, 0.05, t) + 0.04) * u                                  # spinous process: tall at the withers
        top = path[i] + np.array([0, 0.25 * h_, h_])
        S.add(Quad._flat_cone(path[i], top, 0.012 * u, 0.008 * u, (1.0, 0, 0), 0.5), 0.006 * u, bone, 0.04 * u)
        if Yh - 0.15 * u > y > (Ys + Yh) / 2 - 0.05 * u:                                # lumbar transverse processes
            for sg in (1, -1):
                c(path[i], path[i] + np.array([sg * 0.07, 0, 0.005]) * u, 0.008, 0.006, bone, 0.005)
    # the neck: big cervical vertebrae
    for a, b2, bone in ((Q.N0, Q.N1, "neck_01"), (Q.N1, Q.N2, "neck_02")):
        for t in np.linspace(0, 1, 4)[:-1]:
            p0 = a + (b2 - a) * t; p1 = a + (b2 - a) * (t + 1 / 3)
            c(p0, p1, 0.022 * b, 0.02 * b, bone, 0.01)
            S.add(ellipsoid((p0 + p1) / 2, (0.036 * u * b, 0.035 * u, 0.03 * u * b)), 0.012 * u, bone, 0.05 * u)
    # the ribcage: 16 pairs arching out and down; the first 9 meet the sternum, the rest float
    zb = hs - 0.58 * hs * Q.depth / 0.75 * 0.75                                        # the girth, a horse's barrel bottom
    st0, st1 = np.array([0, Ys - 0.07 * u, zb + 0.05 * u]), np.array([0, Ys + 0.33 * u, zb])
    c(st0, st1, 0.02 * b, 0.016 * b, "chest", 0.01)                                     # sternum
    nrib = 12
    for k in range(nrib):
        t = k / (nrib - 1)
        y = Ys - 0.02 * u + (Yh - Ys - 0.18 * u) * t
        top = np.array([0, y, sz - 0.005 * u])
        wid = (0.1 + 0.05 * math.sin(math.pi * min(1.0, 0.25 + t))) * u * math.sqrt(Q.bulk)
        true_ = k < 7
        low = st0 + (st1 - st0) * min(1.0, t / 0.55) if true_ else None
        bone = _tbone(Q, y + 0.04 * u)
        for sg in (1, -1):
            Xs = np.array([sg, 0, 0.0])
            pts = [top + Xs * 0.025 * u, top + Xs * wid * 0.75 + np.array([0, 0.03, -0.05]) * u, top + Xs * wid + np.array([0, 0.07, -0.18]) * u]
            if true_:
                pts += [np.array([sg * wid * 0.85, y + 0.1 * u, (top[2] + low[2]) / 2 - 0.06 * u]), low + Xs * 0.04 * u + np.array([0, 0.0, 0.02 * u])]
            else:
                f = (k - 6) / (nrib - 7)
                pts += [np.array([sg * wid * 0.9, y + 0.1 * u, top[2] - (0.32 - 0.16 * f) * u])]
            P = K.smooth_path(pts, 12)
            S.add(chain(P, list(np.linspace(0.013, 0.01, 12) * u * b)), 0.005 * u, bone, 0.04 * u)
    # pelvis: ilium wings out to the hip points, the hip sockets, the seat bones
    sac = np.array([0, Yh - 0.02 * u, sz + 0.01 * u])
    for sg in (1, -1):
        Xs = np.array([sg, 0, 0.0])
        hip = Q.H["hip"] * (1 if sg > 0 else MIR)
        coxae = np.array([sg * 0.13 * u, Yh - 0.12 * u, sz - 0.04 * u])
        isch = np.array([sg * 0.06 * u, Yh + 0.14 * u, sz - 0.1 * u])
        S.add(Quad._flat_cone(sac + Xs * 0.02 * u, coxae, 0.045 * u * b, 0.03 * u * b, (0, 0, 1.0), 0.4), 0.01 * u, "pelvis", 0.05 * u)
        c(coxae, hip, 0.026 * b, 0.03 * b, "pelvis", 0.01)
        c(hip, isch, 0.026 * b, 0.022 * b, "pelvis", 0.01)
        c(sac + np.array([0, 0.1, -0.02]) * u, isch, 0.016 * b, 0.02 * b, "pelvis", 0.01)
    # legs
    for leg in ("front_l", "front_r", "hind_l", "hind_r"):
        sg = 1 if leg.endswith("_l") else -1
        m = MIR if sg < 0 else np.ones(3)
        front = leg.startswith("front")
        P = {k: v * m for k, v in (Q.F if front else Q.H).items()}
        if front:
            ax = unit(P["sh"] - P["top"])
            S.add(Quad._flat_cone(P["top"] + np.array([0, 0.03, 0.02]) * u, P["sh"], 0.045 * u * b, 0.02 * u * b, (1.0, 0, 0), 0.2), 0.006 * u, f"{leg}_shoulder", 0.05 * u)  # scapula
            sp(P["sh"], 0.034 * b, f"{leg}_upper")
            c(P["sh"], P["elbow"], 0.028 * b, 0.022 * b, f"{leg}_upper")                 # humerus
            sp(P["elbow"], 0.026 * b, f"{leg}_lower")
            c(P["elbow"], P["elbow"] + np.array([0, 0.06, 0.04]) * u, 0.02 * b, 0.016 * b, f"{leg}_lower")   # the point of the elbow
            c(P["elbow"], P["wrist"], 0.02 * b, 0.017 * b, f"{leg}_lower")                # radius
            sp(P["wrist"], 0.025 * b, f"{leg}_lower")                                      # knee (carpus)
            top_ = P["wrist"]
        else:
            sp(P["hip"], 0.036 * b, f"{leg}_upper")
            c(P["hip"], P["knee"], 0.03 * b, 0.024 * b, f"{leg}_upper")                  # femur
            sp(P["knee"] + np.array([0, -0.025, 0.0]) * u, 0.022 * b, f"{leg}_lower")      # patella
            c(P["knee"], P["hock"], 0.021 * b, 0.017 * b, f"{leg}_lower")                 # tibia
            sp(P["hock"], 0.024 * b, f"{leg}_ankle")
            c(P["hock"], P["hock"] + np.array([0, 0.06, 0.03]) * u, 0.018 * b, 0.016 * b, f"{leg}_ankle")    # the point of the hock
            top_ = P["hock"]
        c(top_, P["paw"], 0.016 * b, 0.016 * b, f"{leg}_ankle")                           # cannon
        sp(P["paw"], 0.022 * b, f"{leg}_ankle")                                            # fetlock
        hoof = np.array([P["paw"][0], (P["paw"][1] + P["toe"][1]) / 2, 0.05 * u])
        c(P["paw"], hoof, 0.017 * b, 0.02 * b, f"{leg}_foot")                             # pastern
    # tail: a string of shrinking vertebrae
    T = Q.TAIL
    for i in range(len(T) - 1):
        for t in np.linspace(0, 1, 4)[:-1]:
            p0 = T[i] + (T[i + 1] - T[i]) * t
            S.add(ellipsoid(p0, np.full(3, (0.022 - 0.012 * i / len(T)) * u * b)), 0.008 * u, f"tail_{i + 1:02d}", 0.04 * u)
        c(T[i], T[i + 1], 0.009 * b, 0.007 * b, f"tail_{i + 1:02d}", 0.006)
    # the skull (head units): long face, orbits, nasal notches, the deep jaw apart
    e(0.35, 0, 0.1, (0.4, 0.45, 0.38), 0.08)                                       # cranium
    e(0.3, 0, 0.42, (0.1, 0.3, 0.08), 0.05)                                        # the crest on top
    fc((0.6, 0, 0.1), (2.3, 0, -0.1), 0.32, 0.15, 0.85, 0.08)                      # the long face (nasal bones)
    fc((0.7, 0, -0.2), (2.25, 0, -0.25), 0.32, 0.14, 0.95, 0.08)                   # upper jaw and teeth
    for sg in (1, -1):
        c(hp(0.3, sg * 0.28, -0.02), hp(1.15, sg * 0.33, -0.08), 0.045 * H / u, 0.04 * H / u, "head", 0.006)   # cheek arch
        S.add(Quad._flat_cone(hp(0.55, sg * 0.2, -0.3), hp(0.5, sg * 0.2, -0.85), 0.3 * H, 0.26 * H, X, 0.3), 0.04 * H, "head", 0.4 * H)   # jaw: deep back
        c(hp(0.55, sg * 0.18, -0.8), hp(2.15, sg * 0.06, -0.5), 0.12 * H / u, 0.08 * H / u, "head", 0.01)       # jaw: body to the chin
    Q.EYES = []
    for sg in (1, -1):                                                          # empty orbits ringed with bone, a pinpoint deep inside
        oc = hp(0.95, sg * 0.32, 0.12)
        look = unit(X * sg + Q.HF * 0.35 + Q.HU * 0.1)
        S.add(K.torus(oc + look * 0.06 * H, look, 0.17 * H, 0.045 * H), 0.03 * H, "head", 0.3 * H)
        S.cut(sphere(oc + look * 0.05 * H, 0.16 * H), 0.02 * H)
        Q.EYES.append((oc - look * 0.05 * H, look, 0.045 * H))
    for sg in (1, -1):                                                          # nasal notches
        S.cut(ellipsoid(hp(2.0, sg * 0.14, -0.06), np.array((0.08, 0.42, 0.08)) * H, Rh), 0.02 * H)
    S.cut(chain(np.array([hp(f, 0, -0.4 + 0.05 * (f - 1.4)) for f in np.linspace(1.4, 2.3, 10)]), [0.02 * H] * 10), 0.01 * H)   # the gap between the jaws
    Q.NOSE = hp(2.35, 0, -0.2)
    Q.MOUTH = []
    Q.toe_tips = []
    Q.S = real
    real.ops = []
    J = np.concatenate([Q.TAIL, [Q.NOSE, hp(0.4, 0, 1.0), Q.N0], list(Q.F.values()), list(Q.H.values())])
    lo, hi = J.min(0) - 0.25 * u, J.max(0) + 0.25 * u
    lo[0], hi[0] = -0.4 * u, 0.4 * u; lo[2] = -0.02 * u
    S.flush(real, lo, hi, 0.06 * u)


class _Groups:
    """Collects Shape ops per bone, then adds each bone's pieces as ONE op bounded by its box (Shape evaluates every op
    at every point: a skeleton's ~220 small bones made meshing crawl). Cuts go to the head."""
    def __init__(self):
        self.g = {}

    def add(self, f, k=0.015, bone=None, r=0.05):
        self.g.setdefault(bone, []).append(("u", f, k, bone, r))

    def cut(self, f, k=0.004):
        self.g.setdefault("head", []).append(("c", f, k, None, 0))

    def flush(self, S, lo, hi, margin, n=48):
        G = np.stack(np.meshgrid(*[np.linspace(lo[a], hi[a], n) for a in range(3)], indexing="ij"), -1).reshape(-1, 3).astype(K.F)
        cell = float(np.max(hi - lo)) / (n - 1)
        for bone, ops in self.g.items():
            sub = K.Shape(); sub.ops = ops
            kmax = max(o[2] for o in ops)
            m = sub(G) < cell + kmax
            if not m.any():
                continue
            blo, bhi = A(G[m].min(0) - cell - kmax), A(G[m].max(0) + cell + kmax)

            def g(P, sub=sub, blo=blo, bhi=bhi):
                d = np.linalg.norm(np.maximum(np.maximum(blo - P, P - bhi), 0.0), axis=1).astype(P.dtype)
                near = d < margin
                if near.any():
                    d[near] = sub(P[near])
                return d
            S.add(g, kmax, bone, max(o[4] for o in ops if o[0] == "u"))


def _camel_neck(Q, E):
    """A dromedary's neck and back: the straight neck cones replaced by a thick neck sagging in a U from the chest and
    rising to the head; the withers filled into the slope of one big hump."""
    u = Q.u
    Q.S.ops = [o for o in Q.S.ops if not (o[0] == "u" and str(o[3]).startswith("neck"))]
    N0, N2 = Q.N0, Q.N2
    up = np.array([0.0, 0.0, 1.0])
    sag = E["camel_neck"] * u
    P = [N0 + np.array([0, 0.02, -0.06]) * u, N0 + (N2 - N0) * 0.33 - up * sag, N0 + (N2 - N0) * 0.68 - up * sag * 0.55, N2 - up * 0.02 * u]
    path = K.smooth_path(P, 9)
    rr = np.linspace(0.13, 0.065, len(path)) * u * Q.neck_r
    for i in range(len(path) - 1):
        Q.S.add(cone(path[i], path[i + 1], rr[i], rr[i + 1]), 0.04 * u, "neck_01" if i < 4 else "neck_02", 0.1 * u)
    hz = E.get("hump", 0.25) * u                                                   # one big hump, the back rising into it
    Q.S.add(ellipsoid((0, (Q.Ys + Q.Yh) / 2 + 0.02 * u, Q.height - 0.04 * u), (0.115 * u, 0.24 * u, hz + 0.04 * u)), 0.12 * u, "spine_02", 0.15 * u)
    Q.S.add(ellipsoid((0, Q.Ys + 0.2 * u, Q.height - 0.06 * u), (0.09 * u, 0.2 * u, 0.08 * u)), 0.1 * u, "chest", 0.12 * u)


def _tube_part(p, mat, pts, r0, bone, n=22, ring=12, tip=0.06):
    path = K.smooth_path(pts, n)
    rr = r0 * np.linspace(1.0, tip, n) ** 0.8
    V, Fs = K.tube(path, rr, ring)
    along = np.concatenate([np.repeat(np.linspace(0, 1, n), ring), [0.0, 1.0]])
    p.add((V, Fs), mat, bone=bone, attrs={"along": along})


def _proboscid(Q, E):
    """An elephant's head and neck in Q.S (Quad head_style "none"): a short neck as thick as the head, a domed skull
    (mammoth: a tall single dome), the face narrowing down to the trunk root, tusk sheaths, a small chin; small eyes
    low on the side. Lengths in head units D (Q.HS) from the crown T, forward = -Y. Sets Q.prob for the trunk, tusks
    and ears (_extras) and Q.EYES / Q.NOSE."""
    P = E["proboscid"]
    u, hs, D = Q.u, Q.height, Q.HS
    Q.S.ops = [o for o in Q.S.ops if not (o[0] == "u" and str(o[3]).startswith(("neck", "head")))]
    T = np.array([0.0, Q.N2[1] - 0.35 * D, hs * P.get("crown", 0.97)])

    def p(f, x, z):
        return T + np.array([x, -f, z]) * D

    def e(f, x, z, r, k=0.25, bone="head"):
        Q.S.add(ellipsoid(p(f, x, z), np.array(r) * D), k * D, bone, 0.6 * D)
    nk0 = np.array([0.0, Q.Ys - 0.02 * u, hs - 0.2 * u]); nk2 = p(-0.4, 0, -1.2)
    nk1 = (nk0 + nk2) / 2
    r0, r2 = 0.125 * u * Q.neck_r, 1.05 * D
    Q.S.add(cone(nk0, nk1, r0, (r0 + r2) / 2), 0.1 * u, "neck_01", 0.12 * u)
    Q.S.add(cone(nk1, nk2, (r0 + r2) / 2, r2), 0.08 * u, "neck_02", 0.1 * u)
    e(0.05, 0, -1.1, (1.0, 1.0, 1.15))                                          # cranium
    e(0.45, 0, -0.75, (0.85, 0.7, 0.75))                                        # forehead
    dome = P.get("dome", 0.0)
    if dome:                                                                    # a mammoth's tall peaked dome
        e(-0.15, 0, -0.35, (0.72, 0.8, 0.95 * dome), 0.35)
    Q.S.add(cone(p(0.95, 0, -1.4), p(1.15, 0, -2.55), 0.62 * D, 0.42 * D), 0.25 * D, "head", 0.6 * D)   # face to the trunk root
    for sg in (1, -1):
        e(0.45, sg * 0.55, -1.75, (0.45, 0.6, 0.6))                             # cheeks
        Q.S.add(cone(p(0.75, sg * 0.45, -1.9), p(1.02, sg * 0.5, -2.5), 0.26 * D, 0.2 * D), 0.2 * D, "head", 0.6 * D)   # tusk sheath
    e(0.6, 0, -2.55, (0.45, 0.45, 0.32), 0.2)                                   # chin, the lower lip under the trunk
    Q.EYES = []
    S0 = Q.S.only(lambda b: b == "head")
    for sg in (1, -1):
        look = unit(np.array([sg * 1.0, -0.45, 0.05]))
        er = 0.09 * D * Q.eyes
        surf = S0.trace(p(0.6, sg * 0.3, -1.4), look, 2.0 * D)
        c = surf - look * er * 0.45
        Q.S.cut(sphere(c, er * 1.12), 0.015 * D)
        Q.S.add(K.torus(c + look * er * 0.25, look, er * 1.0, er * 0.3), 0.02 * D, "head", 0.5 * D)
        Q.EYES.append((c, look, er))
        Q.bare_regions.append((lambda P_, c=c, er=er: 1.0 - (np.linalg.norm(P_ - A(c), axis=1) - er * 1.25) / (er * 0.6), 1.0))
    Q.NOSE = p(1.15, 0, -2.5)
    Q.MOUTH = []
    Q.prob = dict(p=p, D=D, T=T, tip=P.get("tip", 0.1) * hs, tusks=P.get("tusks", "elephant"))


def _head_kit(Q, lf=1.0):
    """Strip Quad's neck and give head-frame helpers: e (ellipsoid), rb (rounded box), fc (flat capsule, x-thickness
    ratio), all in head units H from the neck end N2 (f forward along HF, x left, up along HU); lf stretches f."""
    Q.S.ops = [o for o in Q.S.ops if not (o[0] == "u" and str(o[3]).startswith(("neck", "head")))]
    H, X = Q.HS, np.array([1.0, 0, 0])
    hp = (lambda f, x, up: Q.hp(f * lf, x, up)) if lf != 1.0 else Q.hp
    Rh = np.stack([X, Q.HF, Q.HU], 1)
    st = np.array([1.0, lf, 1.0])

    def e(f, x, up, r, k=0.2):
        Q.S.add(ellipsoid(hp(f, x, up), np.array(r) * st * H, Rh), k * H, "head", 0.5 * H)

    def rb(f, x, up, half, rnd, k=0.2):
        Q.S.add(K.rbox(hp(f, x, up), np.array(half) * st * H, Rh, rnd * H), k * H, "head", 0.5 * H)

    def fc(a, b, ra, rb_, ratio, k=0.2):
        Q.S.add(Quad._flat_cone(hp(*a), hp(*b), ra * H, rb_ * H, X, ratio), k * H, "head", 0.5 * H)
    return H, hp, X, Rh, e, rb, fc


def _eye(Q, origin, look, er):
    """A small eye where a ray from inside the head leaves it: socket cut, lid ring, bare rim."""
    surf = Q.S.trace(origin, look, 2.0 * Q.HS)
    c = surf - look * er * 0.45
    Q.S.cut(sphere(c, er * 1.12), 0.015 * Q.HS)
    Q.S.add(K.torus(c + look * er * 0.25, look, er * 1.0, er * 0.32), 0.02 * Q.HS, "head", 0.5 * Q.HS)
    Q.EYES.append((c, look, er))
    Q.bare_regions.append((lambda P_, c=c, er=er: 1.0 - (np.linalg.norm(P_ - A(c), axis=1) - er * 1.25) / (er * 0.6), 1.0))


def _ridge(Q, pts, r, bone, groove=None):
    """A skin fold: a low ridge along surface points (pulled in to stand ~0.5r proud) and, if `groove` (a unit
    direction), a shallow crease cut just past it on that side."""
    P = K.smooth_path([np.asarray(p, float) for p in pts], 16)
    C = Q.S
    G = K.grad(C, P.astype(K.F))
    Q.S.add(chain(P - G * 0.65 * r, [r] * len(P)), 0.8 * r, bone, 2.0 * r)
    if groove is not None:
        Q.S.cut(chain(P + A(groove) * 1.5 * r + G * 0.2 * r, [0.5 * r] * len(P)), 0.8 * r)


def _rhino(Q, E):
    """A rhinoceros head and neck in Q.S (Quad head_style "none"): a deep short neck with a hump at the nape, a long
    low head (poll and tube ears high at the back, a concave forehead, the nasal boss under the horns, a square muzzle
    with a pointed upper lip), small eyes low on the sides; skin folds behind the shoulder, before the thigh and round
    the throat. Sets Q.rhino (horn roots for _extras), Q.EYES, Q.NOSE, Q.MOUTH."""
    R = E["rhino"]
    u, hs = Q.u, Q.height
    H, hp, X, Rh, e, rb, fc = _head_kit(Q, R.get("long", 1.0))
    S, HF, HU = Q.S, Q.HF, Q.HU
    a = Q.N0 + np.array([0, 0.06, -0.1]) * u
    S.add(Quad._flat_cone(a, Q.N1, 0.2 * u, 0.17 * u, X, 0.78), 0.08 * u, "neck_01", 0.15 * u)
    S.add(Quad._flat_cone(Q.N1, hp(0.4, 0, -0.22), 0.17 * u, 0.5 * H, X, 0.8), 0.08 * u, "neck_02", 0.12 * u)
    S.add(ellipsoid(Q.N1 + np.array([0, 0.03, 0.14]) * u, (0.09 * u, 0.15 * u, 0.07 * u * R.get("hump", 1.0))), 0.06 * u, "neck_01", 0.12 * u)  # nape hump
    e(0.25, 0, 0.08, (0.4, 0.42, 0.42))                                         # back of the skull, the poll
    e(0.7, 0, -0.3, (0.42, 0.55, 0.45))                                         # deep cheeks and jaw
    fc((0.55, 0, -0.04), (1.6, 0, -0.14), 0.36, 0.29, 0.86)                     # the long face
    fc((0.9, 0, -0.55), (1.7, 0, -0.6), 0.24, 0.19, 1.15)                       # lower jaw
    e(1.42, 0, 0.08, (0.25, 0.45, 0.2))                                         # nasal boss under the horns
    rb(1.76, 0, -0.32, (0.33, 0.25, 0.3), 0.15)                                 # square muzzle
    e(1.72, 0, -0.6, (0.24, 0.2, 0.12))                                         # chin
    if R.get("hook"):                                                           # a black rhino's pointed upper lip
        e(1.96, 0, -0.42, (0.11, 0.11, 0.14), 0.12)
    for sg in (1, -1):
        e(0.95, sg * 0.3, 0.1, (0.11, 0.16, 0.08), 0.1)                         # brow over the eye
    Q.EYES = []
    for sg in (1, -1):
        look = unit(X * sg + HF * 0.35 + HU * 0.1)
        _eye(Q, hp(0.95, sg * 0.05, -0.05), look, 0.055 * H * Q.eyes)
    for sg in (1, -1):                                                          # tube ears, open to the front
        d = unit(HU * 0.6 + np.array([0, 0, 0.6]) + X * sg * 0.4 + np.array([0, 0.25, 0]))
        base = S.trace(hp(0.2, sg * 0.24, 0.3), unit(HU + X * sg * 0.4), u) - d * 0.05 * H
        L = 0.62 * H * Q.ears
        S.add(cone(base, base + d * L, 0.1 * H, 0.13 * H), 0.06 * H, "head", 0.3 * H)
        fw = unit(np.array([sg * 0.35, -1.0, 0.25]) - d * (d @ np.array([sg * 0.35, -1.0, 0.25])))
        S.cut(Quad._flat_cone(base + d * L * 0.45 + fw * 0.03 * H, base + d * L * 1.1 + fw * 0.06 * H, 0.05 * H, 0.1 * H, fw, 0.7), 0.02 * H)
    Q.NOSE = S.trace(hp(1.7, 0, -0.32), HF, u)
    for sg in (1, -1):                                                          # nostrils: slits on the muzzle's front corners
        o = S.trace(hp(1.75, sg * 0.1, -0.22), unit(HF + X * sg * 0.9), u)
        S.cut(ellipsoid(o, np.array((0.04, 0.05, 0.09)) * H, Rh), 0.01 * H)
    Q.MOUTH = [np.array([S.trace(hp(f, 0, -0.5), X * sg, u) for f in np.linspace(1.35, 1.98, 24)]) for sg in (1, -1)]
    Q.bare_regions.append((Q._near_mouth, 0.55))
    up = unit(HU + np.array([0, 0, 0.6]))
    horns = []
    for f, L, r0 in ((1.62, R.get("front", 1.5), 0.28), (1.17, R.get("rear", 0.65), 0.21)):
        base = S.trace(hp(f, 0, -0.1), HU, u) - up * 0.06 * H
        horns.append((base, up, L * H, r0 * H))
    Q.rhino = dict(horns=horns)
    if R.get("folds", 1.0):                                                     # skin folds (subtle)
        Ys, Yh = Q.Ys, Q.Yh
        bz = hs * (1 - 0.56 * Q.depth)
        rr = 0.022 * u * R.get("folds", 1.0)
        for sg in (1, -1):
            sd = np.array([sg, 0, 0.0])
            sh = [S.trace(np.array([0, y, z]), sd, u) for y, z in ((Ys + 0.15 * u, hs - 0.06 * u), (Ys + 0.21 * u, hs - 0.2 * u),
                                                                   (Ys + 0.21 * u, (hs + bz) / 2 - 0.06 * u), (Ys + 0.14 * u, bz + 0.03 * u))]
            _ridge(Q, sh, rr, "chest", groove=(0, 1.0, 0))
            th = [S.trace(np.array([0, y, z]), sd, u) for y, z in ((Yh - 0.1 * u, bz + 0.02 * u), (Yh - 0.17 * u, (hs + bz) / 2 - 0.04 * u),
                                                                   (Yh - 0.16 * u, hs - 0.2 * u), (Yh - 0.08 * u, hs - 0.1 * u))]
            _ridge(Q, th, rr, "spine_01", groove=(0, -1.0, 0))
        for t, bone in ((0.35, "neck_01"), (0.8, "neck_02")):                    # round the throat, side to side underneath
            c = Q.N0 + (hp(0.4, 0, -0.22) - Q.N0) * t
            ring = [S.trace(c, np.array([math.sin(a_), 0, math.cos(a_)]), u) for a_ in np.linspace(1.35, 2 * math.pi - 1.35, 9)]
            _ridge(Q, ring, rr * 0.9, bone)


def _hippo(Q, E):
    """A hippopotamus head in Q.S (Quad head_style "none"): a short neck nearly as thick as the body, an enormous box
    of a head (cranium, a narrower face, then a broad flat muzzle with swollen lip pads over a deep flat-bottomed jaw),
    eyes on raised turrets, small ears and nostril mounds all on top, a wide mouth line curving up at the back.
    Sets Q.EYES, Q.NOSE, Q.MOUTH."""
    P = E["hippo"]
    u = Q.u
    H, hp, X, Rh, e, rb, fc = _head_kit(Q)
    S, HF, HU = Q.S, Q.HF, Q.HU
    a = Q.N0 + np.array([0, 0.08, -0.12]) * u
    S.add(Quad._flat_cone(a, Q.N1, 0.24 * u, 0.21 * u, X, 0.92), 0.08 * u, "neck_01", 0.15 * u)
    S.add(Quad._flat_cone(Q.N1, hp(0.45, 0, -0.2), 0.21 * u, 0.6 * H, X, 0.92), 0.08 * u, "neck_02", 0.12 * u)
    S.add(ellipsoid((0, (Q.Ys + Q.Yh) / 2, Q.height - 0.25 * u), (0.2 * u, 0.42 * u, 0.22 * u)), 0.1 * u, "spine_02", 0.15 * u)  # level back
    rb(0.4, 0, 0.0, (0.46, 0.44, 0.42), 0.3)                                    # cranium
    e(0.62, 0, -0.38, (0.48, 0.48, 0.4))                                        # deep jaw at the back
    rb(1.05, 0, -0.08, (0.34, 0.45, 0.34), 0.26)                                # the narrower face behind the muzzle
    w = P.get("muzzle_w", 1.0)
    rb(1.72, 0, -0.12, (0.5 * w, 0.36, 0.38), 0.32)                             # broad flat muzzle
    for sg in (1, -1):
        e(1.66, sg * 0.32 * w, -0.32, (0.27, 0.36, 0.3))                        # swollen upper lip pads
    rb(1.3, 0, -0.6, (0.45 * w, 0.74, 0.2), 0.18)                               # the deep, flat-bottomed lower jaw
    e(1.85, 0, -0.62, (0.4 * w, 0.22, 0.16))                                    # chin
    for sg in (1, -1):
        e(0.58, sg * 0.25, 0.42, (0.15, 0.17, 0.14), 0.1)                       # eye turrets
        e(1.86, sg * 0.16, 0.2, (0.11, 0.12, 0.08), 0.1)                        # nostril mounds
    Q.EYES = []
    for sg in (1, -1):
        look = unit(HU * 0.5 + X * sg * 0.8 + HF * 0.45)
        _eye(Q, hp(0.58, sg * 0.18, 0.4), look, 0.06 * H * Q.eyes)
    for sg in (1, -1):                                                          # small round ears behind the eyes
        d = unit(HU + X * sg * 0.55 - HF * 0.45)
        base = S.trace(hp(0.18, sg * 0.27, 0.3), unit(HU + X * sg * 0.4), u) - d * 0.04 * H
        L = 0.3 * H * Q.ears / 0.3
        nf = -unit(HF - (HF @ d) * d)
        S.add(Quad._flat_cone(base, base + d * L, 0.1 * H, 0.07 * H, -nf, 0.45), 0.04 * H, "head", 0.3 * H)
        S.cut(Quad._flat_cone(base + d * L * 0.25 - nf * 0.04 * H, base + d * L * 0.9 - nf * 0.03 * H, 0.06 * H, 0.04 * H, -nf, 0.3), 0.01 * H)
    for sg in (1, -1):                                                          # nostril slits on the mounds
        o = S.trace(hp(1.86, sg * 0.16, 0.1), HU, u)
        nf_ = ellipsoid(o, np.array((0.035, 0.08, 0.05)) * H, Rh @ K.rotz(sg * 25)[:3, :3])
        S.cut(nf_, 0.01 * H)
        Q.bare_regions.append((lambda P_, f=nf_: 1.0 - f(P_) / (0.03 * H), 0.8))
    Q.NOSE = S.trace(hp(1.7, 0, -0.1), HF, u)
    Q.MOUTH = []
    um = -0.44
    for sg in (1, -1):                                                          # the wide mouth line, curving up at the back
        pts = [S.trace(hp(f, 0, um + 0.11 * sstep(1.2, 0.8, f)), X * sg, u) for f in np.linspace(0.78, 1.9, 34)]
        pts += [S.trace(hp(1.6, 0, um), unit(HF * math.sin(b) + X * sg * math.cos(b)), u) for b in np.linspace(0.35, math.pi / 2, 10)]
        M = np.array(pts)
        Q.MOUTH.append(M)
        S.cut(chain(M, [0.035 * H] * len(M)), 0.02 * H)
    Q.bare_regions.append((Q._near_mouth, 0.6))


def _tbone(Q, y):
    """The trunk bone over body position y (front to back: chest, spine_02, spine_01, pelvis)."""
    if y < Q.Ys + 0.12 * Q.u:
        return "chest"
    if y < (Q.Ys + Q.Yh) / 2:
        return "spine_02"
    return "spine_01" if y < Q.Yh - 0.12 * Q.u else "pelvis"


def _stud(p, mat, c, nrm, r, h, bone, n=8, sink=0.35):
    """A bony stud or spike: a cone of base radius r and height h standing on the surface at c along nrm."""
    nrm = unit(nrm); c = np.asarray(c, float)
    prof = [(r * 0.9, -sink * h), (r, 0.0), (r * 0.72, 0.4 * h), (r * 0.32, 0.8 * h), (0.01 * r, h)]
    V, Fs = K.lathe(prof, n, K.frame(c, nrm))
    p.add((V, Fs), mat, bone=bone, attrs={"along": np.clip(((V - c) @ nrm) / h, 0, 1)})


def _flat_tube(p, mat, pts, r, bone, squash, n=18, ring=12):
    """A tube flattened side to side (a beak, a blade): radii r (one per sample) along a smooth path."""
    path = K.smooth_path([np.asarray(q, float) for q in pts], n)
    V, Fs = K.tube(path, np.asarray(r, float), ring, up=(1.0, 0, 0), squash=squash)
    p.add((V, Fs), mat, bone=bone, attrs={"along": np.concatenate([np.repeat(np.linspace(0, 1, n), ring), [0.0, 1.0]])})


def _carapace(Q, w, hz, y0, z0, y1, z1, k, taper=(1.0, 1.0, 1.0, 1.0, 1.0)):
    """A broad shell over the trunk: end-to-end capsules (chest, spine_02, spine_01, pelvis, for the weights) w wide and
    hz deep (half sizes) from (y0, z0) to (y1, z1), scaled by `taper` at each joint (continuous sections, so no waist
    where they meet)."""
    r, td, ratio = (w, (0, 0, 1.0), hz / w) if hz <= w else (hz, (1.0, 0, 0), w / hz)
    P = [np.array([0.0, y0 + (y1 - y0) * t, z0 + (z1 - z0) * t]) for t in (0.0, 0.25, 0.5, 0.75, 1.0)]
    for i, bone in enumerate(("chest", "spine_02", "spine_01", "pelvis")):
        Q.S.add(Quad._flat_cone(P[i], P[i + 1], r * taper[i], r * taper[i + 1], td, ratio), k, bone, 0.15 * Q.u)


def _frill_field(M, X, e2, nF, Rs, ax, ay, t, n_sc, amp):
    """A curved bony plate: part of a sphere of radius Rs round M (concave toward nF), an ellipse ax (along X) by ay
    (along e2) in arc length, the upper rim scalloped (n_sc bumps round the whole ellipse, amp of its radius), thicker
    toward the middle. Returns (field, rho): rho(P) is the elliptic radius (0 at the middle, 1 at the rim)."""
    C = A(np.asarray(M, float) + np.asarray(nF, float) * Rs); Xa, E2, Ax = A(X), A(e2), A(-np.asarray(nF, float))

    def coords(P):
        v = P - C
        r = np.linalg.norm(v, axis=1) + 1e-9
        wa = v @ Ax
        return r, Rs * np.arctan2(v @ Xa, wa) / ax, Rs * np.arctan2(v @ E2, wa) / ay

    def rho(P):
        _, a, b = coords(P)
        return np.sqrt(a * a + b * b)

    def f(P):
        r, a, b = coords(P)
        ro = np.sqrt(a * a + b * b)
        phi = np.arctan2(b, a)
        up = np.clip((np.sin(phi) + 0.35) / 0.7, 0, 1)
        rim = 1.0 + amp * up * (np.abs(np.cos(phi * n_sc / 2)) ** 3 - 0.5)
        d_rim = (ro - rim) * min(ax, ay) * 0.7
        d_sh = np.abs(r - Rs) - t * (1.0 - 0.5 * np.clip(ro, 0, 1))
        return np.maximum(d_sh, d_rim).astype(K.F)
    return f, rho


def _ceratops(Q, E):
    """A triceratops head in Q.S (Quad head_style "none"): a short thick neck hidden under the frill, a long deep skull
    (cranium, cheeks flaring to a jugal point, a narrow deep face and snout), a toothless jaw, horn bosses over the
    eyes and the great curved neck frill with a scalloped rim rising behind the skull. Sets Q.cera (horn roots and the
    beak for _extras), Q.frill (its field, for the colour band), Q.EYES, Q.NOSE, Q.MOUTH."""
    C_ = E["ceratops"]
    u = Q.u
    H, hp, X, Rh, e, rb, fc = _head_kit(Q)
    S, HF, HU = Q.S, Q.HF, Q.HU
    a = Q.N0 + np.array([0, 0.08, -0.12]) * u
    S.add(Quad._flat_cone(a, Q.N1, 0.22 * u, 0.19 * u, X, 0.9), 0.08 * u, "neck_01", 0.15 * u)
    S.add(Quad._flat_cone(Q.N1, hp(0.45, 0, -0.3), 0.19 * u, 0.5 * H, X, 0.9), 0.08 * u, "neck_02", 0.12 * u)
    e(0.45, 0, 0.0, (0.46, 0.5, 0.5), 0.25)                                    # back of the skull
    e(0.85, 0, -0.32, (0.48, 0.55, 0.42), 0.25)                                # cheeks and jaw muscles
    fc((0.6, 0, -0.05), (1.75, 0, -0.28), 0.42, 0.24, 0.72)                    # the deep, narrow face
    fc((0.85, 0, -0.58), (1.8, 0, -0.66), 0.26, 0.14, 0.95)                    # lower jaw
    e(1.65, 0, -0.22, (0.2, 0.4, 0.42), 0.2)                                   # the snout, deep
    bb = math.sqrt(Q.bulk); r_ = 0.15 * u * bb                                 # the back line, rising smoothly to the hips
    za, zb = Q.height - 0.03 * u - 0.6 * r_, Q.H["top"][2] + 0.02 * u - 0.6 * r_
    S.add(Quad._flat_cone(np.array([0, Q.Ys + 0.2 * u, za]), np.array([0, Q.Yh - 0.1 * u, zb]), r_, r_, (0, 0, 1.0), 0.6), 0.1 * u, "spine_02", 0.15 * u)
    for sg in (1, -1):
        e(0.8, sg * 0.3, 0.3, (0.17, 0.22, 0.18), 0.12)                        # horn bosses over the eyes
        S.add(cone(hp(0.8, sg * 0.36, -0.28), hp(0.9, sg * 0.66, -0.66), 0.2 * H, 0.05 * H), 0.12 * H, "head", 0.4 * H)   # jugal point
    sz = C_.get("frill", 1.0)                                                  # the frill: rising up and back from the skull roof
    e2 = unit(HU - HF * 1.5); nF = unit(HF + HU * 1.5)
    M = hp(0.3, 0, 0.15) + e2 * 0.85 * H * sz
    ff, rho = _frill_field(M, X, e2, nF, 2.6 * H, 1.22 * H * sz, 1.0 * H * sz, 0.075 * H, 26, 0.16)
    S.add(ff, 0.14 * H, "head", 0.5 * H)
    Q.frill = (ff, rho)
    Q.EYES = []
    for sg in (1, -1):
        _eye(Q, hp(0.85, sg * 0.1, 0.08), unit(X * sg + HF * 0.35 + HU * 0.05), 0.05 * H * Q.eyes)
    for sg in (1, -1):                                                         # nostril: high on the side of the snout
        o = S.trace(hp(1.55, 0, 0.0), unit(X * sg + HF * 0.3), u)
        S.cut(ellipsoid(o, np.array((0.06, 0.12, 0.08)) * H, Rh), 0.01 * H)
    Q.NOSE = hp(2.1, 0, -0.35)
    Q.MOUTH = [np.array([S.trace(hp(f, 0, -0.47 - 0.05 * sstep(1.3, 1.8, f)), X * sg, u) for f in np.linspace(0.95, 1.85, 30)]) for sg in (1, -1)]
    for M_ in Q.MOUTH:
        S.cut(chain(M_, [0.025 * H] * len(M_)), 0.015 * H)
    Q.bare_regions.append((Q._near_mouth, 0.6))
    brow = []
    for sg in (1, -1):
        b = S.trace(hp(0.8, sg * 0.3, 0.2), unit(HU + X * sg * 0.3), u) - HU * 0.06 * H
        brow.append((sg, b))
    nose = S.trace(hp(1.62, 0, 0.0), unit(HU + HF * 0.25), u) - HU * 0.05 * H
    Q.cera = dict(brow=brow, nose=nose, H=H, size_brow=C_.get("brow", 1.0), size_nose=C_.get("nose", 1.0),
                  beak=[([hp(1.55, 0, 0.0), hp(1.93, 0, -0.1), hp(2.1, 0, -0.32), hp(2.04, 0, -0.52)], (0.24, 0.05), 0.55),
                        ([hp(1.55, 0, -0.74), hp(1.88, 0, -0.76), hp(2.05, 0, -0.66)], (0.17, 0.04), 0.7)])


def _ankylo(Q, E):
    """An ankylosaur: a broad low carapace over the trunk and a small broad armoured head (a wide flat skull widest at
    the back, a short snout to a narrow beak, brow ridges). The armour (osteoderm rows, flank spikes, neck rings, head
    horns, tail club) is parts: _extras "ankylo_armor". Sets Q.anky, Q.EYES, Q.NOSE, Q.MOUTH."""
    P_ = E["ankylo"]
    u, hs = Q.u, Q.height
    S = Q.S
    w = P_.get("wide", 0.44) * u
    zc = hs - 0.3 * u
    _carapace(Q, w, 0.25 * u, Q.Ys + 0.25 * u, zc, Q.Yh - 0.02 * u, zc + 0.02 * u, 0.1 * u, taper=(0.72, 0.86, 0.96, 1.0, 0.97))
    Q.anky = dict(w=w, zc=zc)
    H, hp, X, Rh, e, rb, fc = _head_kit(Q)
    HF, HU = Q.HF, Q.HU
    a = Q.N0 + np.array([0, 0.06, -0.08]) * u
    S.add(Quad._flat_cone(a, Q.N1, 0.16 * u, 0.14 * u, (0, 0, 1.0), 0.75), 0.06 * u, "neck_01", 0.12 * u)
    S.add(Quad._flat_cone(Q.N1, hp(0.4, 0, -0.1), 0.14 * u, 0.6 * H, (0, 0, 1.0), 0.75), 0.06 * u, "neck_02", 0.1 * u)
    rb(0.5, 0, 0.0, (0.8, 0.5, 0.36), 0.22, 0.15)                              # broad flat skull, widest at the back
    S.add(Quad._flat_cone(hp(0.7, 0, -0.05), hp(1.45, 0, -0.12), 0.62 * H, 0.3 * H, HU, 0.6), 0.15 * H, "head", 0.5 * H)   # snout
    e(0.95, 0, -0.3, (0.5, 0.52, 0.2), 0.12)                                   # jaw
    e(1.5, 0, -0.2, (0.2, 0.14, 0.18), 0.08)                                   # beak tip
    for sg in (1, -1):
        e(0.72, sg * 0.46, 0.2, (0.2, 0.3, 0.13), 0.08)                        # brow ridges
    Q.EYES = []
    for sg in (1, -1):
        _eye(Q, hp(0.78, sg * 0.25, 0.0), unit(X * sg + HF * 0.3 + HU * 0.05), 0.05 * H * Q.eyes)
    Q.NOSE = hp(1.62, 0, -0.18)
    Q.MOUTH = [np.array([S.trace(hp(f, 0, -0.3), X * sg, u) for f in np.linspace(0.75, 1.6, 30)]) for sg in (1, -1)]
    for M_ in Q.MOUTH:
        S.cut(chain(M_, [0.03 * H] * len(M_)), 0.015 * H)
    Q.bare_regions.append((Q._near_mouth, 0.6))
    horns = []
    c0 = hp(0.45, 0, 0.0)
    for sg in (1, -1):
        for tgt, d, L, r in ((hp(0.12, sg * 0.75, 0.18), X * sg * 0.75 - HF * 0.55 + HU * 0.25, 0.45, 0.14),     # squamosal, back corner
                             (hp(0.4, sg * 0.75, -0.28), X * sg * 0.6 - HU * 0.75 - HF * 0.1, 0.36, 0.12)):  # quadratojugal, below
            b = S.trace(c0, unit(tgt - c0), u)
            horns.append((b, unit(d), L * H, r * H))
    Q.anky.update(horns=horns, H=H, hp=hp,
                  beak=[([hp(1.25, 0, 0.02), hp(1.55, 0, -0.08), hp(1.68, 0, -0.26)], (0.2, 0.05), 0.65)])


def _bulette(Q, E):
    """A bulette: a high domed shell over the trunk (its plates, crest and claws are parts: _extras "bulette_shell")
    and a huge wedge of a head with a gaping maw: a broad upper jaw hooked to a beak, the lower jaw dropped open, a dark
    gullet; small eyes under a heavy brow. Sets Q.bul (tooth rows), Q.EYES, Q.NOSE, Q.MOUTH."""
    B = E["bulette"]
    u, hs = Q.u, Q.height
    S = Q.S
    bb = math.sqrt(Q.bulk)
    _carapace(Q, 0.17 * u * bb, 0.17 * u, Q.Ys - 0.02 * u, hs - 0.1 * u, Q.Yh - 0.04 * u, hs - 0.2 * u - Q.croup_drop * u, 0.1 * u)
    H, hp, X, Rh, e, rb, fc = _head_kit(Q)
    HF, HU = Q.HF, Q.HU
    a = Q.N0 + np.array([0, 0.06, -0.1]) * u
    S.add(Quad._flat_cone(a, Q.N1, 0.21 * u, 0.2 * u, X, 0.95), 0.08 * u, "neck_01", 0.15 * u)
    S.add(Quad._flat_cone(Q.N1, hp(0.4, 0, -0.25), 0.2 * u, 0.75 * H, X, 0.95), 0.08 * u, "neck_02", 0.12 * u)
    e(0.45, 0, 0.0, (0.78, 0.62, 0.6), 0.25)                                   # broad back of the head
    ua, ub = hp(0.5, 0, 0.05), hp(1.95, 0, -0.15)
    upper = Quad._flat_cone(ua, ub, 0.74 * H, 0.16 * H, HU, 0.6)               # the upper jaw: a broad wedge
    S.add(upper, 0.2 * H, "head", 0.5 * H)
    e(1.98, 0, -0.28, (0.15, 0.13, 0.2), 0.1)                                  # the hooked beak tip
    g = math.radians(B.get("gape", 28.0))
    jd = unit(HF * math.cos(g) - HU * math.sin(g)); ju = unit(np.cross(jd, X))
    hinge = hp(0.55, 0, -0.45)
    lower = Quad._flat_cone(hinge, hinge + jd * 1.4 * H, 0.6 * H, 0.15 * H, ju, 0.5)
    S.add(lower, 0.15 * H, "head", 0.5 * H)
    bis = unit(HF * math.cos(g / 2) - HU * math.sin(g / 2)); bu = unit(np.cross(bis, X))
    m0 = hp(0.7, 0, -0.4)
    gul = Quad._flat_cone(m0, m0 + bis * 1.4 * H, 0.12 * H, 0.42 * H, bu, 0.55)  # the gullet, opening to the front
    S.cut(gul, 0.06 * H)
    Q.bare_regions.append((lambda P_, f=gul: 1.0 - (f(P_) + 0.0) / (0.06 * H), 1.0))
    for sg in (1, -1):
        e(0.95, sg * 0.42, 0.3, (0.22, 0.35, 0.14), 0.1)                       # heavy brow
    Q.EYES = []
    for sg in (1, -1):
        _eye(Q, hp(1.0, sg * 0.25, 0.15), unit(X * sg + HF * 0.45 + HU * 0.15), 0.045 * H * Q.eyes)
    Q.NOSE = hp(2.05, 0, -0.25)
    Q.MOUTH = []
    UJ = K.Shape(); UJ.add(upper); UJ.cut(gul, 0.06 * H)
    LJ = K.Shape(); LJ.add(lower); LJ.cut(gul, 0.06 * H)
    teeth = []
    for sg in (1, -1):
        for f in np.linspace(0.95, 1.85, 9):                                   # upper row, pointing down
            t = (f - 0.5) / 1.45
            o = ua + (ub - ua) * t
            teeth.append((UJ.trace(o, unit(X * sg * 0.8 - HU * 0.6), H) - HU * 0.02 * H, unit(-HU - X * sg * 0.15), 1.0 - 0.4 * t))
        for t in np.linspace(0.3, 0.9, 8):                                     # lower row, pointing up
            o = hinge + jd * 1.4 * H * t
            teeth.append((LJ.trace(o, unit(X * sg * 0.8 + ju * 0.6), H) + ju * 0.02 * H, unit(ju - X * sg * 0.15), 1.0 - 0.4 * t))
    Q.bul = dict(teeth=teeth, H=H, hp=hp)


def _ceratops_parts(Q, arm, p, horn, size):
    """A triceratops's horns (two long brow horns rising and sweeping forward, a short nose horn) on `p`, and its
    hooked parrot beak (upper rostral over the snout tip, lower predentary) as a dark keratin part."""
    C_ = Q.cera; H, HF, HU = C_["H"], Q.HF, Q.HU
    X = np.array([1.0, 0, 0])
    for sg, b in C_["brow"]:
        L = 1.45 * H * size * C_["size_brow"]
        pts = [b, b + (HU * 0.85 + HF * 0.3 + X * sg * 0.12) * 0.3 * L, b + (HU * 0.62 + HF * 0.72 + X * sg * 0.14) * 0.68 * L,
               b + (HU * 0.38 + HF * 0.96 + X * sg * 0.1) * L]
        _tube_part(p, horn, pts, 0.17 * H * size, "head", 26, 14, 0.04)
    b = C_["nose"]; L = 0.75 * H * size * C_["size_nose"]
    _tube_part(p, horn, [b, b + (HU * 0.8 + HF * 0.3) * 0.5 * L, b + (HU * 0.8 + HF * 0.55) * L], 0.15 * H * size, "head", 14, 12, 0.05)
    _beak_part(Q, arm, C_["beak"], H)


def _beak_part(Q, arm, beaks, H):
    bp = K.Part(f"{Q.prefix}_Beak")
    bm = _ramp(f"{Q.prefix}_BeakMat", (0.015, 0.013, 0.012), (0.07, 0.06, 0.05))
    for pts, (r0, r1), sq in beaks:
        n = 18
        _flat_tube(bp, bm, pts, np.linspace(r0, r1, n) ** 1.0 * H, "head", sq, n, 14)
    bp.object(arm, sharp=50)


def _ankylo_parts(Q, arm, p, horn, size):
    """An ankylosaur's armour on `p`: transverse rows of keeled osteoderms over the carapace (spikier toward the
    edge), a row of spikes along each flank (big ones at the shoulder), half-rings of plates on the neck, studs on the
    skull and horns at its back corners, side spikes down the tail and the two-lobed bony club at its end; the beak."""
    u, S = Q.u, Q.S
    S0 = S.only(lambda b: b in ("chest", "spine_02", "spine_01", "pelvis"))
    zc = Q.anky["zc"]
    Ys, Yh = Q.Ys, Q.Yh
    rows = np.linspace(Ys - 0.3 * u, Yh + 0.32 * u, 11)
    for j, y in enumerate(rows):
        n = 7 if j % 2 == 0 else 6
        for a in np.linspace(-1.2, 1.2, n):
            o = np.array([0.0, y, zc - 0.05 * u])
            d = unit(np.array([math.sin(a), 0.0, math.cos(a)]))
            c = S0.trace(o, d, 1.2 * u)
            if np.linalg.norm(c - o) < 0.05 * u:
                continue
            nrm = unit(K.grad(S0, c[None].astype(K.F))[0])
            edge = sstep(0.75, 1.2, abs(a))
            _stud(p, horn, c, unit(nrm + np.array([0, 0.25 * edge, 0])), (0.062 - 0.017 * edge) * u * size, (0.03 + 0.05 * edge) * u * size, _tbone(Q, y))
    for k, y in enumerate(np.linspace(Ys - 0.18 * u, Yh + 0.25 * u, 8)):          # flank spikes along the carapace rim
        for sg in (1, -1):
            o = np.array([0.0, y, zc])
            c = S0.trace(o, unit(np.array([sg, 0.0, -0.05])), 1.5 * u)
            big = k < 2
            _stud(p, horn, c, unit(np.array([sg, 0.3 if big else 0.4, -0.05])), (0.055 if big else 0.045) * u * size,
                  (0.22 if big else 0.15) * u * size, _tbone(Q, y), 10)
    SN = S.only(lambda b: b in ("neck_01", "neck_02"))                            # neck half-rings
    for t, bone in ((0.3, "neck_01"), (0.8, "neck_02")):
        o = Q.N0 + (Q.N2 - Q.N0) * t
        for a in (-1.15, -0.4, 0.4, 1.15):
            c = SN.trace(o, unit(np.array([math.sin(a), 0, math.cos(a)])), u)
            _stud(p, horn, c, unit(np.array([math.sin(a), 0.2, math.cos(a)])), 0.055 * u * size, 0.06 * u * size, bone)
    A_ = Q.anky; H, hp = A_["H"], A_["hp"]
    SH = S.only(lambda b: b == "head")
    for f, x in ((0.3, 0.0), (0.4, 0.38), (0.4, -0.38), (0.75, 0.18), (0.75, -0.18), (1.1, 0.0)):   # skull studs
        c = SH.trace(hp(f, x, -0.1), Q.HU, H * 2)
        _stud(p, horn, c, unit(Q.HU + np.array([x, 0, 0])), 0.14 * H, 0.08 * H, "head")
    for b, d, L, r in A_["horns"]:
        _stud(p, horn, b, d, r * size, L * size, "head", 10, sink=0.5)
    T = Q.TAIL; n = len(T) - 1
    ST = S.only(lambda b: bool(b) and b.startswith("tail_"))
    for i in range(n - 1):                                                       # tail: side spikes and top studs
        c0 = (T[i] + T[i + 1]) / 2; bone = f"tail_{i + 1:02d}"
        tdir = unit(T[i + 1] - T[i])
        s_ = 1.0 - 0.6 * i / max(1, n - 2)
        for sg in (1, -1):
            c = ST.trace(c0, unit(np.array([sg, 0.0, 0.1])), u)
            _stud(p, horn, c, unit(np.array([sg, 0.0, 0.05]) + tdir * 0.6), 0.035 * u * s_ * size, 0.09 * u * s_ * size, bone)
        c = ST.trace(c0, (0, 0, 1.0), u)
        _stud(p, horn, c, (0, 0, 1.0), 0.04 * u * s_ * size, 0.03 * u * s_ * size, bone)
    tdir = unit(T[-1] - T[-2]); c0 = T[-1] - tdir * 0.02 * u; bone = f"tail_{n:02d}"
    for off, r, sq in (((0.11, 0.0, 0.0), 0.14, (1.0, 1.2, 0.6)), ((-0.11, 0.0, 0.0), 0.14, (1.0, 1.2, 0.6)),
                       ((0.0, 0.13, 0.0), 0.09, (1.0, 1.0, 0.7)), ((0.0, -0.08, 0.0), 0.08, (1.2, 1.0, 0.75))):
        V, Fs = K.ball(c0 + np.array(off) * 1.35 * u * size, r * 1.35 * u * size, 18, squash=sq)
        p.add((V, Fs), horn, bone=bone, attrs={"along": np.full(len(V), 0.55)})
    _beak_part(Q, arm, A_["beak"], H)


def _bulette_parts(Q, arm, p, horn, size):
    """A bulette's armour on `p`: overlapping shell plates across the back (each band's rear edge raised over the
    next), helm plates over the head, a crest of tall swept-back blades down the spine; its teeth and the big digging
    claws (front larger) as their own parts."""
    u, S = Q.u, Q.S
    S0 = S.only(lambda b: b in ("chest", "spine_02", "spine_01", "pelvis", "neck_01", "neck_02"))
    zc = Q.height * 0.55
    nb = 7
    y0s = np.linspace(Q.Ys - 0.3 * u, Q.Yh + 0.05 * u, nb)
    sp = y0s[1] - y0s[0]
    for i, y0 in enumerate(y0s):
        nu, nv = 18, 4
        G = np.zeros((nu, nv, 3)); al = np.zeros((nu, nv))
        for a_i, a in enumerate(np.linspace(-1.35, 1.35, nu)):
            d = np.array([math.sin(a), 0, math.cos(a)])
            for j, s_ in enumerate(np.linspace(0, 1, nv)):
                y = y0 + sp * 1.35 * s_
                o = np.array([0.0, y, zc])
                c = S0.trace(o, d, 1.5 * u)
                G[a_i, j] = c + d * (0.006 * u + 0.045 * u * s_ ** 1.5)
                al[a_i, j] = s_
        V, Fs = K.sheet(G, 0.03 * u)
        p.add((V, Fs), horn, bone=_tbone(Q, y0 + sp * 0.6), attrs={"along": np.concatenate([al.ravel(), al.ravel()])})
    B = Q.bul; H, hp = B["H"], B["hp"]
    SH = S.only(lambda b: b == "head")
    X, HF, HU = np.array([1.0, 0, 0]), Q.HF, Q.HU
    for f0, f1 in ((0.15, 0.85), (0.7, 1.4)):                                    # helm plates over the head
        nu, nv = 16, 4
        G = np.zeros((nu, nv, 3)); al = np.zeros((nu, nv))
        for a_i, a in enumerate(np.linspace(-1.05, 1.05, nu)):
            d = X * math.sin(a) + HU * math.cos(a)
            for j, s_ in enumerate(np.linspace(0, 1, nv)):
                f = f1 - (f1 - f0) * s_                                         # front edge first: the back edge lifts
                c = SH.trace(hp(f, 0, -0.1), d, 2 * H)
                G[a_i, j] = c + d * (0.015 * H + 0.08 * H * s_ ** 1.5)
                al[a_i, j] = s_
        V, Fs = K.sheet(G, 0.06 * H, flip=True)
        p.add((V, Fs), horn, bone="head", attrs={"along": np.concatenate([al.ravel(), al.ravel()])})
    mid = (Q.Ys + Q.Yh) / 2
    for k, (t, h) in enumerate(zip(np.linspace(0.0, 1.0, 6), (0.16, 0.24, 0.28, 0.26, 0.2, 0.13))):   # the dorsal crest
        y = Q.Ys - 0.05 * u + (mid + 0.25 * u - Q.Ys + 0.05 * u) * t
        top = S0.trace(np.array([0, y, zc]), (0, 0, 1.0), 1.5 * u)
        hh = h * u * size
        pts = [top - np.array([0, 0, 0.04 * u]), top + np.array([0, 0.12, 0.55]) * hh, top + np.array([0, 0.35, 0.85]) * hh, top + np.array([0, 0.6, 1.0]) * hh]
        _flat_tube(p, horn, pts, np.linspace(0.42, 0.02, 16) * hh, _tbone(Q, y), 0.22, 16, 12)
    tp = K.Part(f"{Q.prefix}_Teeth")
    tm = _ramp(f"{Q.prefix}_ToothMat", (0.5, 0.45, 0.35), (0.85, 0.82, 0.72))
    for root, d, s_ in B["teeth"]:
        L = 0.24 * H * s_
        _tube_part(tp, tm, [root - d * 0.04 * H, root + d * 0.45 * L, root + d * L], 0.06 * H * s_, "head", 8, 8, 0.05)
    tp.object(arm, sharp=50)
    cp = K.Part(f"{Q.prefix}_BigClaws")
    cm = _ramp(f"{Q.prefix}_ClawMat", (0.04, 0.035, 0.03), (0.4, 0.37, 0.3))
    MIR = np.array([-1.0, 1.0, 1.0])
    for leg in ("front_l", "front_r", "hind_l", "hind_r"):
        sg = 1 if leg.endswith("_l") else -1
        front = leg.startswith("front")
        P = (Q.F if front else Q.H)["paw"] * (MIR if sg < 0 else 1.0)
        c = np.array([P[0], P[1] - 0.01 * u, 0.05 * u])
        rf = (0.066 if front else 0.062) * u * Q.leg_r * Q.paws
        L, r = (0.17, 0.05) if front else (0.11, 0.036)
        for a in (-38, 0, 38):
            ar = math.radians(a)
            d = np.array([math.sin(ar), -math.cos(ar), 0.0])
            b = c + d * rf * 0.8 + np.array([0, 0, 0.04 * u])
            pts = [b, b + d * L * u * 0.45 + np.array([0, 0, 0.035 * u]), b + d * L * u * 0.85 + np.array([0, 0, 0.0]),
                   np.array([*(b + d * L * u * 0.95)[:2], 0.006 * u])]
            _tube_part(cp, cm, pts, r * u * size, f"{leg}_foot", 14, 10, 0.12)
    cp.object(arm, sharp=50)


def _extras(Q, arm, E, horn):
    hp, H = Q.hp, Q.HS
    for kind, kw in E.get("extras", []):
        p = K.Part(f"{Q.prefix}_{kind}")
        size = kw.get("size", 1.0)
        for sg in (1, -1):
            if kind == "antlers":
                base = Q.S.trace(hp(0.55, sg * 0.25, 0.3), unit(Q.HU + np.array([sg * 0.4, 0, 0])), Q.u) - Q.HU * 0.03 * H
                L = 2.6 * H * size
                side = np.array([sg * 1.0, 0, 0])
                beam = [base, base + (Q.HU * 0.6 + side * 0.45 - Q.HF * 0.5) * L * 0.35,
                        base + (Q.HU * 1.0 + side * 0.75 - Q.HF * 1.0) * L * 0.65,
                        base + (Q.HU * 1.45 + side * 0.7 - Q.HF * 1.05) * L]
                _tube_part(p, horn, beam, 0.16 * H * size, "head", 26, 12, 0.2)
                path = K.smooth_path(beam, 30)
                nt = kw.get("tines", 3)
                for k in range(nt):
                    t = 0.12 + 0.8 * k / max(1, nt - 1)
                    q_ = path[int(t * 29)]
                    d = unit(Q.HF * 0.75 + Q.HU * 0.85 + side * 0.15)
                    _tube_part(p, horn, [q_, q_ + d * L * 0.17, q_ + (d + Q.HU * 0.4) * L * (0.32 - 0.1 * t)], 0.085 * H * size, "head", 10, 8)
            elif kind == "goat_horns":                             # thick, ridged, rising and sweeping back in an arc
                o = np.asarray(getattr(Q, "horn_off", np.zeros(3)), float)
                base = Q.S.trace(hp(0.72, sg * 0.17, 0.3) + o, Q.HU, Q.u) - Q.HU * 0.06 * H
                L = 1.5 * H * size
                sd = np.array([sg * 1.0, 0, 0])
                pts = [base, base + (Q.HU * 0.85 - Q.HF * 0.2 + sd * 0.08) * L * 0.4, base + (Q.HU * 0.75 - Q.HF * 0.7 + sd * 0.18) * L * 0.75,
                       base + (Q.HU * 0.3 - Q.HF * 1.15 + sd * 0.26) * L]
                n = 30
                path = K.smooth_path(pts, n)
                t = np.linspace(0, 1, n)
                rr = 0.2 * H * size * (1 - 0.85 * t) ** 0.9 * (1 + 0.09 * np.sin(t * 46) * (1 - t))
                V, Fs = K.tube(path, rr, 12)
                p.add((V, Fs), horn, bone="head", attrs={"along": np.concatenate([np.repeat(t, 12), [0.0, 1.0]])})
            elif kind == "ram_horns":
                base = Q.S.trace(hp(0.65, sg * 0.22, 0.3), Q.HU, Q.u) - Q.HU * 0.05 * H
                L = 1.1 * H * size
                pts = [base, base + (Q.HU * 0.6 - Q.HF * 0.5 + np.array([sg * 0.4, 0, 0])) * L, base + (Q.HU * 0.1 - Q.HF * 1.0 + np.array([sg * 0.9, 0, 0])) * L,
                       base + (-Q.HU * 0.7 - Q.HF * 0.6 + np.array([sg * 1.1, 0, 0])) * L, base + (-Q.HU * 0.8 + Q.HF * 0.2 + np.array([sg * 1.0, 0, 0])) * L]
                _tube_part(p, horn, pts, 0.26 * H * size, "head", 28, 14, 0.25)
            elif kind == "tusks":
                tip = Q.NOSE
                b = hp(1.3 + 0.9 * Q.muzzle, sg * 0.3 * Q.muzzle_w, -0.3)
                _tube_part(p, horn, [b, b + (np.array([sg * 0.25, 0, 0]) + Q.HU * 0.4 + Q.HF * 0.15) * H * size,
                                     b + (np.array([sg * 0.35, 0, 0]) + Q.HU * 0.75 - Q.HF * 0.1) * H * size], 0.07 * H * size, "head", 12, 10)
            elif kind == "sabres":
                b = hp(1.6, sg * 0.18, -0.3)
                _tube_part(p, horn, [b, b - Q.HU * 0.6 * H * size + Q.HF * 0.05 * H, b - Q.HU * 1.1 * H * size - Q.HF * 0.12 * H], 0.07 * H, "head", 14, 10, 0.08)
            elif kind == "trunk" and sg > 0 and getattr(Q, "prob", None):   # from the face down to near the ground, the tip curled
                pb = Q.prob; p_, D = pb["p"], pb["D"]
                a = p_(1.08, 0, -2.25)
                L = a[2] - pb["tip"]
                fw = np.array([0.0, -1.0, 0.0]); dn = np.array([0.0, 0.0, -1.0])
                pts = [a, a + fw * 0.22 * D + dn * 0.3 * L, a + fw * 0.3 * D + dn * 0.62 * L, a + fw * 0.3 * D + dn * 0.88 * L,
                       a + fw * 0.55 * D + dn * 0.99 * L, a + fw * 0.85 * D + dn * 0.93 * L]
                n = 34
                path = K.smooth_path(pts, n)
                rr = np.linspace(0.46, 0.15, n) ** 1.0 * D * size
                V, Fs = K.tube(path, rr, 16)
                ring_t = np.concatenate([np.repeat(np.linspace(0, 1, n), 16), [0.0, 1.0]])
                p.add((V, Fs), Q.skin_mat, bone="head", attrs={"tone": np.full(len(V), 0.5), "groove": 0.5 + 0.5 * np.sin(ring_t * 140),
                                                             "bare": np.zeros(len(V)), "accent": np.zeros(len(V))})
            elif kind == "elephant_tusks" and getattr(Q, "prob", None):     # out of the sheaths, forward and up (mammoth: a spiral)
                pb = Q.prob; b = pb["p"](0.95, sg * 0.48, -2.35)
                L = Q.height * 0.45 * size
                if pb["tusks"] == "mammoth":
                    rel = [(0.0, 0.0, 0.0), (0.2, 0.1, -0.3), (0.5, 0.28, -0.4), (0.8, 0.33, -0.22), (0.95, 0.2, 0.04), (0.88, 0.03, 0.16)]
                else:
                    rel = [(0.0, 0.0, 0.0), (0.25, 0.03, -0.3), (0.6, 0.08, -0.4), (0.9, 0.07, -0.26)]
                pts = [b + np.array([sg * x, -f, z]) * L for f, x, z in rel]
                _tube_part(p, horn, pts, 0.21 * pb["D"] * (1.0 if size < 1.2 else 1.25), "head", 30, 14, 0.2)
            elif kind == "ear_flaps" and getattr(Q, "prob", None):          # fans from the side of the head back over the shoulder
                pb = Q.prob; p_, D = pb["p"], pb["D"]
                rim = np.array([(2.0, -0.3), (3.0, 0.6), (3.1, 2.0), (2.3, 3.4), (1.0, 4.3)]) * size      # (back, down) round the edge
                top, bot = np.array([0.0, 0.0]), np.array([0.25, 1.9]) * max(size, 0.6)
                nu, nv = 14, 10
                rimP = K.smooth_path([(x, y, 0.0) for x, y in rim], nu)[:, :2]
                G = np.zeros((nu, nv, 3))
                for i in range(nu):
                    t = i / (nu - 1)
                    r0 = top + (bot - top) * t
                    for j in range(nv):
                        s_ = j / (nv - 1)
                        b_, d_ = r0 + (rimP[i] - r0) * s_
                        x = sg * (0.95 + 0.42 * b_ + 0.25 * math.sin(math.pi * s_) * math.sin(math.pi * t))
                        G[i, j] = p_(0.15, 0, -0.35) + np.array([x * D, b_ * D, -d_ * D])
                V, Fs = K.sheet(G, 0.05 * D, flip=sg < 0)
                p.add((V, Fs), Q.skin_mat, bone="head", attrs={"tone": np.full(len(V), 0.5), "groove": np.zeros(len(V)), "bare": np.zeros(len(V)), "accent": np.zeros(len(V))})
            elif kind == "trunk" and sg > 0:                     # a trunk hanging from the muzzle tip, curling at the end
                tip = Q.NOSE
                L = Q.height * 0.85 * size
                pts = [tip - Q.HF * 0.2 * H, tip + Q.HF * 0.15 * H - Q.HU * 0.3 * L, tip + Q.HF * 0.1 * H - Q.HU * 0.65 * L,
                       tip + Q.HF * 0.25 * H - Q.HU * 0.9 * L, tip + Q.HF * 0.45 * H - Q.HU * 0.95 * L]
                n = 30
                path = K.smooth_path(pts, n)
                rr = np.linspace(0.42, 0.14, n) * H * size
                V, Fs = K.tube(path, rr, 16)
                ring_t = np.concatenate([np.repeat(np.linspace(0, 1, n), 16), [0.0, 1.0]])
                p.add((V, Fs), Q.skin_mat, bone="head", attrs={"tone": np.full(len(V), 0.5), "groove": 0.5 + 0.5 * np.sin(ring_t * 140),
                                                             "bare": np.zeros(len(V)), "accent": np.zeros(len(V))})
            elif kind == "elephant_tusks":
                b = hp(1.3 + 1.0 * Q.muzzle, sg * 0.35 * Q.muzzle_w, -0.45)
                L = Q.height * 0.45 * size
                pts = [b, b - Q.HU * 0.35 * L + Q.HF * 0.35 * L + np.array([sg * 0.05 * L, 0, 0]), b - Q.HU * 0.45 * L + Q.HF * 0.85 * L + np.array([sg * 0.12 * L, 0, 0]),
                       b + Q.HU * 0.0 * L + Q.HF * 1.15 * L + np.array([sg * 0.05 * L, 0, 0])][: 3 if size < 1.2 else 4]
                _tube_part(p, horn, pts, 0.2 * H * size, "head", 24, 14, 0.25)
            elif kind == "ear_flaps":
                root = hp(0.55, sg * 0.75, 0.2)
                d1 = np.array([sg * 0.3, 0.35, -0.85]); d2 = np.array([sg * 0.5, 0.6, 0.2])
                Ld = Q.HS * 2.2 * size
                G = np.array([[root + unit(d1) * Ld * v * math.sin(math.pi * (0.08 + 0.84 * u_)) ** 0.7 + unit(d2) * Ld * u_ * 0.75
                               + np.array([sg * 0.12, 0.0, 0.0]) * Ld * math.sin(math.pi * v) * math.sin(math.pi * u_) for v in np.linspace(0, 1, 10)] for u_ in np.linspace(0, 1, 12)])
                V, Fs = K.sheet(G, 0.04 * H)
                p.add((V, Fs), Q.skin_mat, bone="head", attrs={"tone": np.full(len(V), 0.5), "groove": np.zeros(len(V)), "bare": np.zeros(len(V)), "accent": np.zeros(len(V))})
            elif kind == "nose_horns" and sg > 0 and getattr(Q, "rhino", None):     # a rhino's: rising, curving back
                bk = np.array([0.0, 1.0, 0.0])
                for k, (base, up, L, r0) in enumerate(Q.rhino["horns"][:kw.get("n", 2)]):
                    L, r0 = L * size, r0 * size
                    c = 0.32 if k == 0 else 0.12
                    _tube_part(p, horn, [base, base + up * 0.4 * L, base + up * 0.72 * L + bk * c * 0.35 * L, base + up * 0.95 * L + bk * c * L],
                               r0, "head", 22, 16, 0.05)
            elif kind == "nose_horns" and sg > 0:
                for k, (f, L) in enumerate(((1.3 + 1.1 * Q.muzzle, 1.5), (0.9 + 0.9 * Q.muzzle, 0.75))[:kw.get("n", 2)]):
                    base = Q.S.trace(hp(f, 0, 0.0), Q.HU, Q.u) - Q.HU * 0.08 * H
                    _tube_part(p, horn, [base, base + (Q.HU * 0.75 + Q.HF * 0.15) * L * H * size, base + (Q.HU * 1.25 - Q.HF * 0.15) * L * H * size], 0.42 * H * size * (1 - 0.3 * k), "head", 18, 14, 0.04)
            elif kind == "brow_horns":
                base = Q.S.trace(hp(0.85, sg * 0.32, 0.3), unit(Q.HU + np.array([sg * 0.3, 0, 0])), Q.u) - Q.HU * 0.05 * H
                L = 2.4 * H * size
                _tube_part(p, horn, [base, base + (Q.HU * 0.6 + Q.HF * 0.6 + np.array([sg * 0.15, 0, 0])) * L * 0.5, base + (Q.HU * 0.55 + Q.HF * 1.0 + np.array([sg * 0.2, 0, 0])) * L],
                           0.2 * H * size, "head", 22, 14, 0.05)
            elif kind == "frill" and sg > 0:                       # a bony neck shield fanned up behind the skull
                c = hp(0.15, 0, 0.0)
                nu, nv = 24, 10
                G = np.zeros((nu, nv, 3))
                for i, a in enumerate(np.linspace(-1.2, 1.2, nu)):
                    for j, r_ in enumerate(np.linspace(0.45, 1.0, nv)):
                        dirn = np.array([math.sin(a), 0, 0]) * 1.1 + Q.HU * math.cos(a) * 0.8 - Q.HF * 0.9
                        G[i, j] = c + unit(dirn) * r_ * 1.25 * H * size
                V, Fs = K.sheet(G, 0.12 * H)
                p.add((V, Fs), horn, bone="head", attrs={"along": np.full(len(V), 0.3)})
                rim = G[:, -1]
                for q_ in rim[::3]:
                    _tube_part(p, horn, [q_, q_ + unit(q_ - c) * 0.17 * H * size, q_ + unit(q_ - c) * 0.35 * H * size], 0.1 * H * size, "head", 6, 8, 0.05)
            elif kind == "armor" and sg > 0:                       # rows of bony plates and spikes on the back, a tail club
                rng_ = np.random.default_rng(6)
                for k in range(60):
                    y = Q.Ys - 0.1 * Q.u + (Q.Yh - Q.Ys + 0.25 * Q.u) * rng_.uniform(0, 1)
                    x = rng_.uniform(-1, 1) * 0.15 * Q.u * math.sqrt(Q.bulk)
                    top = Q.S.trace(np.array([x * 0.3, y, Q.height * 0.62]), unit(np.array([x * 2.5 / Q.u, 0, 1.0])), Q.u)
                    nrm = unit(np.array([x * 3 / Q.u, 0, 1.0]))
                    big = abs(x) > 0.11 * Q.u * math.sqrt(Q.bulk)
                    L_ = (0.09 if big else 0.04) * Q.u * size
                    _tube_part(p, horn, [top - nrm * 0.02 * Q.u, top + nrm * L_ * 0.5, top + nrm * L_], (0.05 if big else 0.06) * Q.u * size,
                               "spine_02" if y < (Q.Ys + Q.Yh) / 2 else "spine_01", 6, 8, 0.05 if big else 0.6)
                T = Q.TAIL
                club = T[-1]
                V, Fs = K.ball(club, 0.11 * Q.u * size, 18, squash=(1.3, 1.0, 0.7))
                p.add((V, Fs), horn, bone=f"tail_{len(T) - 1:02d}", attrs={"along": np.full(len(V), 0.4)})
            elif kind == "ceratops" and sg > 0:
                _ceratops_parts(Q, arm, p, horn, size)
            elif kind == "ankylo_armor" and sg > 0:
                _ankylo_parts(Q, arm, p, horn, size)
            elif kind == "bulette_shell" and sg > 0:
                _bulette_parts(Q, arm, p, horn, size)
            elif kind == "humps" and sg > 0:
                for k in range(kw.get("n", 1)):
                    y = (Q.Ys + Q.Yh) / 2 + (0 if kw.get("n", 1) == 1 else (-0.15 + 0.3 * k) * Q.u)
                    pass                                            # humps are added to the body shape before build (see make)
            elif kind == "antennae":                            # long feathery-tipped feelers from the brow
                base = Q.S.trace(hp(0.9, sg * 0.25, 0.3), Q.HU, Q.u) - Q.HU * 0.03 * H
                L = 2.4 * H * size
                pts = [base, base + (Q.HU * 0.7 + Q.HF * 0.5 + np.array([sg * 0.25, 0, 0])) * L * 0.5, base + (Q.HU * 0.6 + Q.HF * 1.0 + np.array([sg * 0.4, 0, 0])) * L]
                _tube_part(p, horn, pts, 0.05 * H * size, "head", 20, 8, 0.4)
                tip = pts[-1]
                for k in range(8):
                    a = k / 8 * 2 * np.pi
                    d = unit(np.array([math.cos(a), 0.3, math.sin(a)]) * 0.5 + unit(pts[-1] - pts[-2]))
                    _tube_part(p, horn, [tip, tip + d * 0.15 * H, tip + d * 0.3 * H], 0.025 * H, "head", 6, 6, 0.2)
            elif kind == "fin" and sg > 0:                         # a bulette's dorsal crest of plates
                for k in range(5):
                    y = Q.Ys + (Q.Yh - Q.Ys) * (0.1 + 0.2 * k)
                    top = Q.S.trace(np.array([0, y, Q.height * 0.6]), (0, 0, 1.0), Q.u)
                    _tube_part(p, horn, [top - np.array([0, 0, 0.03]) * Q.u, top + np.array([0, 0.06, 0.14]) * Q.u * size, top + np.array([0, 0.14, 0.26]) * Q.u * size],
                               0.07 * Q.u * size, "spine_02" if y < (Q.Ys + Q.Yh) / 2 else "spine_01", 10, 8, 0.1)
            elif kind == "ribs" and sg > 0:                          # a skeleton's ribcage, spine ridge and skull ridges
                for k in range(12):
                    y = Q.Ys + 0.05 * Q.u + (Q.Yh - Q.Ys - 0.1 * Q.u) * k / 11
                    top = np.array([0, y, Q.spine_z])
                    for s2 in (1, -1):
                        arc = [top, top + np.array([s2 * 0.12, 0, -0.06]) * Q.u, top + np.array([s2 * 0.15, 0, -0.2]) * Q.u * (1.0 if k < 9 else 0.7),
                               top + np.array([s2 * 0.06, -0.02, -0.33]) * Q.u * (1.0 if k < 9 else 0.6)]
                        _tube_part(p, horn, arc, 0.022 * Q.u * size, "spine_02" if y < (Q.Ys + Q.Yh) / 2 else "spine_01", 14, 8, 0.6)
            elif kind == "unicorn_horn" and sg > 0:
                base = Q.S.trace(hp(1.05, 0, 0.3), unit(Q.HU + Q.HF * 0.6), Q.u) - unit(Q.HU + Q.HF * 0.6) * 0.04 * H
                d = unit(Q.HU * 0.9 + Q.HF * (0.15 if Q.equine else 0.75))          # rising ~30 degrees from the brow
                L = 2.4 * H
                n = 40
                t = np.linspace(0, 1, n)
                side = unit(np.cross(d, (1.0, 0, 0)))
                side2 = np.cross(d, side)
                pts = base + d * (t * L)[:, None] + (np.cos(t * 22) [:, None] * side + np.sin(t * 22)[:, None] * side2) * (0.03 * H * (1 - t))[:, None]
                V, Fs = K.tube(pts, 0.12 * H * (1 - t) ** 0.9 + 0.003, 12)
                p.add((V, Fs), horn, bone="head", attrs={"along": np.concatenate([np.repeat(t, 12), [0.0, 1.0]])})
        if p.V:                                                     # shape-only extras (a camel's humps) leave no part
            p.object(arm, sharp=50)


def _mane(Q, arm, E, mat):
    """A horse's mane (flat locks from the crest lying down the off (right) side of the neck, and a forelock) and a full
    tail: locks leaving the whole dock, arching out and falling in a fan to below the hocks."""
    rng = np.random.default_rng(4)
    p = K.Part(f"{Q.prefix}_Mane")
    u = Q.u
    if E.get("torso"):                                              # a centaur: a human torso, not a horse neck, so no crest
        pass                                                        # (traced from the withers it sprouted off the human head)
    elif not hasattr(Q, "neck_axis"):                               # an older build: the plain crest
        N0, N2 = Q.N0, Q.N2
        for i, t in enumerate(np.linspace(0.0, 1.0, 26)):
            q = N0 + (N2 - N0) * t
            top = Q.S.trace(q, (0, 0.2, 1.0), u) - np.array([0, 0, 0.01 * u])
            sg = 1 if i % 2 else -1
            L = (0.22 - 0.1 * t) * u * rng.uniform(0.8, 1.2)
            d = unit(np.array([sg * 0.6, 0.25, -1.0]))
            pts = [top, top + np.array([sg * 0.03 * u, 0, 0.02 * u]), top + d * L * 0.6 + np.array([sg * 0.04 * u, 0, 0]), top + d * L]
            bone = "neck_01" if t < 0.5 else "neck_02" if t < 0.9 else "head"
            V, Fs = K.tube(K.smooth_path(pts, 10), np.linspace(0.022, 0.003, 10) * u, 8, squash=0.45)
            p.add((V, Fs), mat, bone=bone if bone in Q.bone_names else "head")
    else:
        Pb, Pt = Q.neck_axis
        ax = unit(Pt - Pb); upn = unit(np.array([0.0, ax[2], -ax[1]]))
        X = np.array([1.0, 0, 0])
        side = -1.0                                                   # falls to the horse's right
        for i, t in enumerate(np.linspace(0.12, 1.0, 40)):
            c = Pb + (Pt - Pb) * t
            L = (0.24 - 0.08 * t) * u * rng.uniform(0.8, 1.2) * E.get("mane_len", 1.0)
            th1 = min(1.9, L / (0.085 * u))
            pts = []
            for j, a in enumerate(np.linspace(-0.25, th1, 7)):
                d = unit(upn * math.cos(a) + X * side * math.sin(a))
                o = c - ax * 0.05 * u * (j / 6) ** 1.5
                pts.append(Q.S.trace(o, d, u) + d * (0.012 + 0.006 * j / 6) * u)
            out = unit(upn * math.cos(th1 * 0.5) + X * side * math.sin(th1 * 0.5))
            bone = "neck_01" if t < 0.45 else "neck_02" if t < 0.93 else "head"
            V, Fs = K.tube(K.smooth_path(pts, 12), np.linspace(0.032, 0.006, 12) * u, 8, up=out, squash=0.35)
            p.add((V, Fs), mat, bone=bone if bone in Q.bone_names else "head")
        if Q.head_style == "equine" and "head" in Q.bone_names:          # the forelock, down the forehead between the eyes
            L_ = Q.head_len / Q.HS
            for k in range(6):
                x = (k - 2.5) / 2.5 * 0.012 * L_
                f1 = 0.3 + 0.1 * rng.uniform()
                pts = [Q.S.trace(Q.hp(f * L_, x * (1 + 2.0 * f / f1), 0.0), Q.HU, u) + Q.HU * 0.006 * u for f in np.linspace(0.02, f1, 6)]
                V, Fs = K.tube(K.smooth_path(pts, 10), np.linspace(0.012, 0.002, 10) * u, 8, up=Q.HU, squash=0.5)
                p.add((V, Fs), mat, bone="head")
    T = Q.TAIL
    nm = [b for b in Q.bone_names if b.startswith("tail_")]
    n_t = len(T) - 1
    for k in range(52):                                                 # the tail: locks from all along the dock
        s_ = rng.uniform(0.0, 0.9) ** 1.3
        i = min(int(s_ * n_t), n_t - 1); f = s_ * n_t - i
        c = T[i] + (T[i + 1] - T[i]) * f
        a = rng.uniform(-1.0, 1.0) * 2.2                               # round the dock: 0 is its top
        rd = 0.035 * u * Q.tail_r * (1 - 0.5 * s_)
        start = c + np.array([math.sin(a) * rd, 0.0, math.cos(a) * rd * 0.7])
        sw = math.sin(a) * rng.uniform(0.3, 0.6)                        # fan out to the side it leaves from
        z_end = max(0.05 * u, Q.height * rng.uniform(0.16, 0.3))
        yb = T[-1][1] + rng.uniform(0.02, 0.09) * u
        pts = [start, start + np.array([sw * 0.02 * u, 0.06 * u, 0.01 * u]),
               np.array([start[0] + sw * 0.06 * u, yb + 0.03 * u, start[2] - 0.3 * (start[2] - z_end)]),
               np.array([start[0] + sw * 0.09 * u, yb + 0.01 * u, start[2] - 0.7 * (start[2] - z_end)]),
               np.array([start[0] + sw * 0.07 * u, yb - 0.01 * u + rng.uniform(-0.02, 0.02) * u, z_end])]
        V, Fs = K.tube(K.smooth_path(pts, 16), np.linspace(0.034, 0.006, 16) * u, 8, squash=0.55)
        z = V[:, 2]
        wt = sstep(start[2] - 0.05 * u, start[2] - 0.3 * u, z)
        b0 = nm[min(len(nm) - 1, i)]; b1 = nm[min(len(nm) - 1, max(i, 2))]
        w = {b0: 1 - wt} if b0 != b1 else {b0: np.ones_like(wt)}
        if b0 != b1:
            w[b1] = wt
        p.add((V, Fs), mat, weights=w)
    p.object(arm, sharp=40)


def make(mid):
    E = BEASTS[mid]
    look = f"{mid.replace('-', ' ').capitalize()} (SRD 5.2.1), built in Blender: {E['look']}."

    def build(fast):
        pre = "".join(w[0].upper() for w in mid.split("-"))[:3]
        q = dict(E["q"])
        q.setdefault("fur_stretch", 2.8)
        Q = Quad(pre, fast=fast, **q)
        H_, hp, Rh = Q.HS, Q.hp, np.stack([np.array([1.0, 0, 0]), Q.HF, Q.HU], 1)

        def e(f, x, up, r, k=0.1, bone="head"):
            Q.S.add(ellipsoid(hp(f, x, up), np.array(r) * H_, Rh), k * H_, bone, 0.5 * H_)
        if E.get("proboscid"):
            _proboscid(Q, E)
        elif E.get("rhino"):
            _rhino(Q, E)
        elif E.get("hippo"):
            _hippo(Q, E)
        elif E.get("ceratops"):
            _ceratops(Q, E)
        elif E.get("ankylo"):
            _ankylo(Q, E)
        elif E.get("bulette"):
            _bulette(Q, E)
        elif E.get("skeleton"):
            _horse_skeleton(Q, E)
        if E.get("head"):
            pass                                                                      # the head comes from wings.py
        elif q.get("legs") == "unguligrade" and q.get("muzzle", 1.0) > 1.3 and not q.get("equine") and q.get("head_style") != "none":   # a horse's wedge head
            tip = 1.35 + 1.25 * q["muzzle"]
            e(0.85, 0, -0.35, (0.55, 0.75, 0.7), 0.3)                                 # the round jaw (cheek)
            e(0.75, 0, 0.15, (0.5, 0.6, 0.45), 0.3)                                   # broad forehead
            for f in np.linspace(1.5, tip - 0.4, 5):
                t = (f - 1.5) / max(1e-6, tip - 1.9)
                e(f, 0, -0.15, (0.4 - 0.08 * t, 0.45, 0.5 - 0.1 * t), 0.25)          # the long deep face
            e(tip - 0.35, 0, -0.22, (0.38, 0.4, 0.42), 0.2)                           # the soft muzzle
        elif q.get("ear_shape") == "round" and q.get("muzzle", 1.0) < 0.5 and q.get("head_style") != "felid":   # a cat's round face, whisker pads
            e(0.85, 0, 0.08, (0.68, 0.72, 0.62), 0.25)
            for sg in (1, -1):
                e(1.62, sg * 0.17, -0.2, (0.2, 0.18, 0.17), 0.1)
                e(1.0, sg * 0.5, -0.12, (0.3, 0.35, 0.32), 0.12)                      # cheek ruffs
        import wings as WG
        beak = face = None
        if E.get("head") == "eagle":
            beak = WG.eagle_head(Q, E.get("head_size", 1.0))
        elif E.get("head") == "human" and E.get("graft"):          # the humanoid kit's head on the neck, skin matched to the coat
            import torso as TS
            G = E["graft"]
            hsc = G.get("scale", 1.0) * 5.2 * Q.HS
            nt = Q.N2 + np.array([0.0, -0.03, 0.02]) * Q.u + np.array(G.get("at", (0.0, 0.0, 0.0))) * Q.u
            HI = TS.graft_head(Q.S, nt, hsc, female=G.get("female", False), face=G.get("face"))
            Q.EYES = []
            Q.NOSE = HI["head"] + np.array([0.0, -0.13 * hsc, -0.02 * hsc])
            Q.bare_regions.append((TS.head_region(HI), 1.0))
            Q.graft = HI
            box0 = Q.box

            def _box(pad=None, box0=box0, HI=HI, s_=hsc):
                lo, hi = box0(pad)
                c = HI["head"]
                lo = np.minimum(lo, c - np.array([0.3, 0.35, 0.45]) * s_); hi = np.maximum(hi, c + np.array([0.3, 0.3, 0.25]) * s_)
                lo[0] = -max(-lo[0], hi[0]); hi[0] = -lo[0]
                return lo, hi
            Q.box = _box
            if E.get("mane") == "lion":                               # a shaggy mane framing the face
                HF = Q.HF
                off = (HI["head"] - HF * 0.2 * hsc + Q.HU * 0.03 * hsc) - Q.hp(0.35, 0, 0.0)
                _lion_mane(Q, E, off=off, face=E.get("mane_face", 1.0), size=E.get("mane_size", 1.0))
        elif E.get("head") == "human":
            face = WG.human_head(Q, E.get("head_size", 1.0))
        W = WG.wing_points(Q, **E["wings"]["at"]) if E.get("wings") else None
        TB = TI = None
        if E.get("torso"):                                          # a centaur / lamia: a human torso where the neck would be
            import torso as TS
            Q.S.ops = [o for o in Q.S.ops if not (o[0] == "u" and (o[3] or "").startswith(("neck", "head")))]
            tw = E["torso"]
            base = np.array([0, Q.Ys - 0.04 * Q.u, Q.height - 0.06 * Q.u])
            TB, TI = TS.add_torso(Q.S, base, tw.get("scale", 1.0), parent="chest", female=tw.get("female", False), bulk=tw.get("bulk", 1.0))
            Q.bare_regions.append((TS.torso_region(TI), 1.0))
            Q.box = TS.grow_box(Q.box, TI)                          # or the head is clipped off at the top of the horse's box
        if E.get("heads") and E.get("head_styles"):                 # several heads, each its own (chimera: goat, lion, dragon)
            offs = [np.array([dx * Q.u, 0, 0]) for dx in E["heads"]]
            probe = np.array([Q.hp(f, x, z) for f in (0.0, 0.8, 1.6, 2.4) for x in (-0.5, 0, 0.5) for z in (-0.4, 0, 0.4)])

            def headish(o):
                return (o[0] == "u" and (o[3] or "").startswith(("neck", "head"))) or (o[0] == "c" and float(np.min(o[1](probe.astype(K.F)))) < 0.0)
            srcs = []
            for st, ek in E["head_styles"]:
                srcs.append(Q if st == q.get("head_style") else Quad(pre, fast=fast, **dict(q, head_style=st, ear_shape=ek)))
            n0 = len(Q.bare_regions)
            ops = [o for o in Q.S.ops if not headish(o)]
            bare, eyes = [], []
            for (st, _), src, d in zip(E["head_styles"], srcs, offs):
                ops += [(o[0], (lambda P, f=o[1], d=d: f(P - d.astype(P.dtype))), o[2], o[3], o[4]) for o in src.S.ops if headish(o)]
                eyes += [(c + d, look, er) for c, look, er in src.EYES]
                bare += [(lambda P, f=f, d=d: f(P - d), w) for f, w in src.bare_regions[-4:]]                 # the head's: nose, mouth, two eyes
                if st == "reptile":                                  # the dragon head: bare dark scales, not fur
                    Hs = src.HS
                    bare.append((lambda P, c=A(src.hp(1.1, 0, 0) + d), Hs=Hs: 1.0 - (np.linalg.norm(P - c, axis=1) - 1.0 * Hs) / (0.25 * Hs), 1.0))
                if st == "caprine":
                    Q.horn_off = d
            Q.S.ops = ops
            Q.EYES = eyes
            Q.bare_regions = Q.bare_regions[:n0 - 4] + bare
            Q.ear_inner = []
            box0 = Q.box
            Q.box = lambda pad=None, box0=box0, m=max(abs(x) for x in E["heads"]) * Q.u: (lambda lh: (lh[0] - np.array([m, 0, 0]), lh[1] + np.array([m, 0, 0])))(box0(pad))
        elif E.get("heads"):                                        # several heads: the neck and head shapes copied side by side
            offs = [np.array([dx * Q.u, 0, 0]) for dx in E["heads"]]
            probe = np.array([Q.hp(f, x, z) for f in (0.0, 0.8, 1.6, 2.4) for x in (-0.5, 0, 0.5) for z in (-0.4, 0, 0.4)])
            ops = []
            for o in Q.S.ops:
                headish = (o[0] == "u" and (o[3] or "").startswith(("neck", "head"))) or \
                          (o[0] == "c" and float(np.min(o[1](probe.astype(K.F)))) < 0.0)
                if headish:
                    for d in offs:
                        ops.append((o[0], (lambda P, f=o[1], d=d: f(P - d.astype(P.dtype))), o[2], o[3], o[4]))
                else:
                    ops.append(o)
            Q.S.ops = ops
            Q.EYES = [(c + d, look, er) for d in offs for c, look, er in Q.EYES]
            Q.bare_regions = Q.bare_regions + [(lambda P, f=f, d=d: f(P - d), w) for d in offs for f, w in Q.bare_regions]
            box0 = Q.box
            Q.box = lambda pad=None, box0=box0, m=max(abs(x) for x in E["heads"]) * Q.u: (lambda lh: (lh[0] - np.array([m, 0, 0]), lh[1] + np.array([m, 0, 0])))(box0(pad))
        if E.get("bare_face"):                                                       # a bare face in front of the brow (baboon)
            c0, hf, cm, H0 = A(Q.hp(E["bare_face"], 0, 0)), A(Q.HF), A(Q.hp(1.6, 0, -0.1)), Q.HS
            Q.bare_regions.append((lambda P, c0=c0, hf=hf, cm=cm, H0=H0: np.minimum(((P - c0) @ hf) / (0.15 * H0),
                                   (2.0 * H0 - np.linalg.norm(P - cm, axis=1)) / (0.3 * H0)), 1.0))
        if E.get("slender"):                                                         # (radius x u, width ratio): a long even tube of a trunk
            sl = E["slender"] if isinstance(E["slender"], tuple) else (E["slender"], 0.85)   # (weasel, rat, badger): the chest, barrel and
            r_ = sl[0] * Q.u                                                          # croup ellipsoids read as lumps on a thin sausage
            zt = Q.height - 0.03 * Q.u - r_
            ya, yb = Q.Ys - 0.02 * Q.u, Q.Yh + 0.06 * Q.u
            pts = [np.array([0.0, ya + (yb - ya) * t, zt + 0.02 * Q.u * math.sin(math.pi * t)]) for t in (0.0, 1 / 3, 2 / 3, 1.0)]
            for a, b, bone in zip(pts[:-1], pts[1:], ("chest", "spine_02", "spine_01")):
                Q.S.add(Quad._flat_cone(a, b, r_, r_, (1.0, 0, 0), sl[1]), 0.04 * Q.u, bone, 0.12 * Q.u)
        if E.get("mane") == "lion" and not E.get("graft"):
            _lion_mane(Q, E, face=E.get("mane_face", 1.0), size=E.get("mane_size", 1.0))
        if E.get("camel_neck"):                                      # a camel's neck: down and forward from the chest, curving up
            _camel_neck(Q, E)
        if E.get("mane") is True:                                                    # a lion's mane: volume for the fur
            Q.S.add(ellipsoid(Q.N1 + np.array([0, 0.06, 0.03]) * Q.u, (0.17 * Q.u, 0.15 * Q.u, 0.19 * Q.u)), 0.08 * Q.u, "neck_02", 0.15 * Q.u)
            Q.S.add(ellipsoid(Q.N0 + np.array([0, -0.06, -0.1]) * Q.u, (0.17 * Q.u, 0.16 * Q.u, 0.2 * Q.u)), 0.08 * Q.u, "neck_01", 0.15 * Q.u)
        for kind, kw in E.get("extras", []):
            if kind == "humps":
                for k in range(kw.get("n", 1)):
                    y = (Q.Ys + Q.Yh) / 2 + (0 if kw.get("n", 1) == 1 else (-0.17 + 0.34 * k) * Q.u)
                    Q.S.add(ellipsoid((0, y, Q.height + 0.02 * Q.u), (0.1 * Q.u, 0.14 * Q.u, 0.16 * Q.u * kw.get("size", 1.0))), 0.1 * Q.u, "spine_02", 0.15 * Q.u)
        if E.get("hump"):                                                             # True, or a height factor (mammoth 1.6)
            hz = 0.1 * Q.u * float(E["hump"])
            Q.S.add(ellipsoid((0, Q.Ys + 0.05 * Q.u, Q.height - 0.02 * Q.u), (0.12 * Q.u, 0.16 * Q.u, hz)), 0.08 * Q.u, "chest", 0.15 * Q.u)
        if E.get("hunch"):
            Q.S.add(ellipsoid((0, Q.Ys + 0.08 * Q.u, Q.height - 0.04 * Q.u), (0.1 * Q.u, 0.18 * Q.u, 0.09 * Q.u)), 0.08 * Q.u, "chest", 0.15 * Q.u)
        base, dark, pale, acc = E["coat"]
        tone, accent = _coat(Q, E)
        if E.get("skeleton"):                                      # bare yellowed bone (as the humanoid skeletons')
            skin = K.scales(f"{pre}_Bone", base, tuple(c * 0.35 for c in base), size=140.0, metal=0.0, rough=0.85)
        elif E.get("metal"):                                       # a gorgon's hide of overlapping iron plates
            skin = K.scales(f"{pre}_Plates", base, tuple(c * 0.3 for c in base), size=12.0 / Q.u, metal=0.85, rough=0.38)
        elif "scales" in E:                                        # reptiles (domed scales) and amphibians (slick, warty)
            from dragon import scale_mat
            skin = scale_mat(f"{pre}_Scales", base, dark, pale, accent=acc, size=1.0 if E["scales"] else 0.45, metal=0.0,
                             rough=0.5 if E["scales"] else 0.22, scale=Q.u)
        else:
            skin = K.fur_mat(f"{pre}_Fur", base=base, dark=dark, pale=pale, accent=acc,
                             bare=E.get("face_col", (0.2, 0.11, 0.07)) if E.get("head") == "human" or E.get("torso") else (0.02, 0.016, 0.015), scale=Q.u,
                             rough=E.get("rough", 0.8), spec=E.get("spec", 0.12))           # fur scatters: little specular, or it reads grey
        eye = K.eye(f"{pre}_Eye", E["eye"], white=tuple(c * 0.5 for c in E["eye"]), size=1.8)
        claw = K.flat(f"{pre}_Claw", E.get("claw", (0.035, 0.03, 0.027)), 0.35, coat=0.4)
        bones = Q.bones() + (WG.wing_bones(W) if W else [])
        if TB:
            gone = {"neck_01", "neck_02", "head"}
            keep = []
            for bb_ in bones:
                if bb_[0] in gone or bb_[1] in gone:
                    gone.add(bb_[0]); continue
                keep.append(bb_)
            bones = keep + TB
        Q.bone_names = [b[0] for b in bones]
        arm = K.armature(f"{pre}_Rig", bones)
        Q.skin_mat = skin
        fk = {}
        if E.get("feather_front"):                                   # a griffon's eagle half: feathers from the head to the chest and forelegs
            yf = Q.Ys + E["feather_front"] * (Q.Yh - Q.Ys)
            fk = dict(feathers=lambda P: sstep(yf + 0.08 * Q.u, yf - 0.08 * Q.u, P[:, 1]).astype(K.F), feather_cell=Q.fur_cell * 1.8)
        Q.build(arm, skin, eye, claw, tone=tone, accent=accent, **fk)
        if W:
            wd = E["wings"]
            if wd["kind"] == "feather":
                from bird import feather_mat
                WG.feather_wings(Q, arm, W, feather_mat(f"{pre}_Feather", *wd["col"], bars=wd.get("bars", 0.0)), arm_mat=skin)
            else:
                from dragon import membrane_mat
                WG.bat_wings(Q, arm, W, skin, membrane_mat(f"{pre}_Membrane", wd["col"][0], wd["col"][1], scale=Q.u))
        if beak:
            WG.beak_part(Q, arm, beak, K.flat(f"{pre}_Beak", E.get("beak_col", (0.6, 0.48, 0.1)), 0.3, coat=0.4), E.get("head_size", 1.0))
        if getattr(Q, "graft", None):
            import torso as TS
            G, HI = E["graft"], Q.graft
            TS.torso_eyes(arm, HI, K.eye(f"{pre}_HEye", E["eye"]), f"{pre}_HeadEyes", skin=skin, skin_attrs={"bare": 1.0, "tone": 0.5})
            if G.get("hair"):
                hm = K.hair(f"{pre}_Hair", G["hair"], sheen=0.08)
                if G.get("beard"):
                    TS.beard(arm, HI, hm, f"{pre}_Beard", length=G["beard"], style=G.get("beard_style"), fast=Q.fast)
                if G.get("hair_len"):
                    TS.hair(arm, HI, hm, f"{pre}_HeadHair", length=G["hair_len"], style=G.get("hair_style", "long"), fast=Q.fast,
                            rename={"chest": "neck_02"})
            if G.get("nemes"):                                         # a striped royal headcloth framing the face
                cl, st_ = G["nemes"]
                TS.headdress(arm, HI, K.cloth(f"{pre}_Nemes", cl), f"{pre}_Nemes", stripe=K.metal(f"{pre}_NemesGold", st_, 0.3) if st_ else None)
        if TI:
            import torso as TS
            tw = E["torso"]
            TS.torso_eyes(arm, TI, K.eye(f"{pre}_TEye", tw.get("eye", (0.25, 0.15, 0.06))), f"{pre}_TorsoEyes", skin=skin, skin_attrs={"bare": 1.0, "tone": 0.5})
            if tw.get("hair"):
                hm = K.hair(f"{pre}_Hair", tw["hair"], sheen=0.08)
                TS.hair(arm, TI, hm, f"{pre}_Hair", length=tw.get("hair_len", 1.0), fast=Q.fast)
                if tw.get("beard"):
                    TS.beard(arm, TI, hm, f"{pre}_Beard", length=tw["beard"], fast=Q.fast)
            if tw.get("armor"):                                      # (colour, rim colour): a scale cuirass over the human torso
                ac, rc = tw["armor"]
                TS.cuirass(arm, Q.S, TI, K.scales(f"{pre}_Cuirass", ac, tuple(c * 0.25 for c in ac), size=60.0, metal=0.6, rough=0.45),
                           f"{pre}_Cuirass", trim=K.leather(f"{pre}_CuirassRim", rc), fast=Q.fast)
            # no "held" items: hands stay empty, weapons are runtime props (docs/equipment.md)
        if E.get("tail_spikes"):                                     # a manticore's tail: a fan of iron-dark spikes at the tip
            p = K.Part(f"{pre}_Spikes")
            hm = K.flat(f"{pre}_SpikeMat", (0.05, 0.04, 0.035), 0.3, coat=0.5)
            T = Q.TAIL
            for k in range(18):
                i = len(T) - 2 + (k % 2)
                c = T[min(i, len(T) - 1)]
                a = 2 * np.pi * k / 18
                d = unit(np.array([math.cos(a), 0.4 * math.sin(a), 0.6 + 0.4 * math.sin(a)]) + unit(T[-1] - T[-2]))
                L_ = 0.18 * Q.u * E["tail_spikes"]
                _tube_part(p, hm, [c, c + d * L_ * 0.5, c + d * L_], 0.02 * Q.u, f"tail_{min(len(T) - 1, i + 1):02d}" if f"tail_{min(len(T) - 1, i + 1):02d}" in Q.bone_names else f"tail_{Q.tail_bones:02d}", 8, 8, 0.05)
            p.object(arm)
        if E.get("extras"):
            horn = _horn_mat(f"{pre}_Horn", mid)
            _extras(Q, arm, E, horn)
        if isinstance(E.get("mane"), tuple):
            m = K.hair(f"{pre}_Mane", E["mane"], rough=0.5, sheen=0.2)
            if E.get("mane_glow"):
                m = K.glow(f"{pre}_Mane", E["mane"], E["mane_glow"], base=(0.3, 0.05, 0.0))
            _mane(Q, arm, E, m)
        return arm
    return build, look


def _horn_mat(name, mid):
    if mid == "unicorn":
        return K.metal(name, (0.85, 0.65, 0.25), 0.25, scratches=0.1)
    if mid in ("boar", "giant-boar", "saber-toothed-tiger", "elephant", "mammoth", "warhorse-skeleton"):
        return _ramp(name, (0.75, 0.68, 0.52), (0.9, 0.86, 0.75))
    if mid == "triceratops":                                        # horn: dark root, pale worn tip
        return _ramp(name, (0.05, 0.042, 0.03), (0.42, 0.39, 0.33))
    if mid == "ankylosaurus":                                       # osteoderms: bone brown, paler crests
        return _ramp(name, (0.12, 0.09, 0.06), (0.45, 0.39, 0.29))
    if mid == "bulette":                                            # shell plates: blue-grey, paler edges
        return _ramp(name, (0.035, 0.05, 0.07), (0.15, 0.18, 0.21))
    if mid == "rhinoceros":                                         # keratin: dark grey-brown, paler worn tip
        return _ramp(name, (0.07, 0.06, 0.05), (0.32, 0.29, 0.25))
    return _ramp(name, (0.18, 0.12, 0.07), (0.62, 0.55, 0.42))


def _ramp(name, root, tip):
    from dragon import horn_mat
    return horn_mat(name, root, tip, rough=0.45)
