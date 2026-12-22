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
FELID = dict(head_style="feline", tail_r=0.7, tail_fur=1.0, waist=0.95, hips=1.05, depth=0.9, leg_r=1.3, paws=1.35, legs="digitigrade", ear_shape="round", muzzle=0.4, muzzle_w=1.15, cranium=1.12, ears=0.55, head=1.35, nose=0.5)
URSID = dict(waist=1.0, hips=1.05, belly=0.3, legs="plantigrade", ear_shape="round", muzzle=0.75, muzzle_w=1.15, cranium=1.15, ears=0.42, tail=0.08, tail_r=1.3, head=1.25)
EQUID = dict(head_style="equine", waist=1.02, hips=1.1, belly=0.2, depth=0.72, tail_lift=-15.0, legs="unguligrade", ear_shape="point", muzzle=1.35, muzzle_w=0.85, cranium=0.9, ears=0.5, neck_up=58.0, head_down=48.0, toes=0)
CERVID = dict(waist=0.95, hips=1.05, depth=0.7, legs="unguligrade", ear_shape="point", muzzle=1.2, muzzle_w=0.75, cranium=0.95, ears=0.62, neck_up=52.0, head_down=30.0, toes=0)
SUID = dict(waist=1.05, hips=1.0, belly=0.4, legs="unguligrade", ear_shape="point", muzzle=1.0, muzzle_w=1.05, cranium=1.05, ears=0.5, neck=0.1, neck_up=10.0, head_down=25.0, toes=0)
MUSTELID = dict(legs="plantigrade", ear_shape="round", muzzle=0.6, ears=0.35, neck_up=25.0)

BEASTS = {
    # ---------------------------------------------------------------- canids
    "jackal": dict(look="a small, lean golden-tan jackal with big pointed ears, a dark saddle and a black-tipped bushy tail",
                   q=dict(CANID, height=0.45, length=0.38, bulk=0.8, neck=0.14, head=1.5, muzzle=1.05, ears=0.95, tail=0.3, fur=0.012, fur_cell=0.022, tail_fur=2.0),
                   coat=((0.32, 0.2, 0.09), (0.05, 0.04, 0.035), (0.6, 0.52, 0.4), (0.4, 0.22, 0.08)), pattern="saddle", eye=(0.55, 0.32, 0.05)),
    "mastiff": dict(look="a heavy, short-coated fawn mastiff with a broad black-masked muzzle, drooping jowls and folded ears",
                    q=dict(CANID, height=0.78, length=0.62, bulk=1.45, chest=1.15, neck=0.18, head=1.55, muzzle=0.7, muzzle_w=1.35, jowl=1.6, nose=0.85, ears=0.45,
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
                        ruff=1.9, tail_fur=1.6),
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
                               ear_shape="round", ears=0.5, tail=0.45, fur=0.02, fur_cell=0.035, ruff=1.9),
                        coat=((0.36, 0.28, 0.16), (0.05, 0.04, 0.03), (0.52, 0.45, 0.33), None), pattern="spots", eye=(0.3, 0.15, 0.05), hunch=True),
    # ---------------------------------------------------------------- felids
    "cat": dict(look="a tabby house cat: grey-brown with dark stripes, white chest and paws, green eyes",
                q=dict(FELID, height=0.26, length=0.24, bulk=0.85, neck=0.07, tail=0.28, tail_droop=-20.0, tail_lift=30.0, fur=0.008, fur_cell=0.012),
                coat=((0.22, 0.18, 0.13), (0.04, 0.035, 0.03), (0.75, 0.72, 0.65), None), pattern="stripes", eye=(0.4, 0.7, 0.15)),
    "panther": dict(look="a sleek black panther, faint rosettes in the glossy coat, long tail, yellow-green eyes",
                    q=dict(FELID, height=0.7, length=0.6, bulk=1.25, neck=0.2, tail=0.8, tail_droop=40.0, fur=0.007, fur_cell=0.02),
                    coat=((0.025, 0.022, 0.022), (0.006, 0.006, 0.006), (0.06, 0.055, 0.05), None), pattern="spots", eye=(0.75, 0.8, 0.15)),
    "lion": dict(look="a male lion: tawny coat, a great dark-brown mane over the head, neck and chest, a tufted tail, amber eyes",
                 q=dict(FELID, height=1.15, length=0.8, bulk=1.6, chest=1.15, neck=0.28, head=2.0, tail=0.95, tail_droop=60.0, fur=0.008, fur_cell=0.025,
                        ruff=5.0, face_fur=0.25),
                 coat=((0.48, 0.32, 0.14), (0.12, 0.06, 0.03), (0.62, 0.5, 0.33), (0.18, 0.09, 0.04)), pattern="plain", eye=(0.75, 0.48, 0.08), mane=True),
    "tiger": dict(look="a tiger: vivid orange with bold black stripes, white belly, cheeks and eye spots",
                  q=dict(FELID, height=1.0, length=0.78, bulk=1.6, neck=0.26, head=1.55, tail=0.95, tail_droop=55.0, fur=0.01, fur_cell=0.025, ruff=1.6),
                  coat=((0.6, 0.22, 0.03), (0.012, 0.01, 0.008), (0.78, 0.74, 0.66), None), pattern="stripes", eye=(0.75, 0.55, 0.08)),
    "saber-toothed-tiger": dict(look="a massive ice-age cat: tawny coat with faint stripes, a short tail, and two long curved sabre teeth",
                                q=dict(FELID, height=1.2, length=0.82, bulk=1.75, chest=1.2, neck=0.3, head=1.55, tail=0.3, fur=0.018, fur_cell=0.03, ruff=1.6),
                                coat=((0.45, 0.3, 0.14), (0.08, 0.05, 0.03), (0.66, 0.58, 0.44), None), pattern="stripes", eye=(0.7, 0.5, 0.1),
                                extras=[("sabres", dict(length=1.0))]),
    # ---------------------------------------------------------------- ursids
    "black-bear": dict(look="an American black bear: glossy black shaggy coat, tan muzzle, round ears",
                       q=dict(URSID, height=0.9, length=0.75, bulk=1.6, neck=0.18, fur=0.03, fur_cell=0.04, ruff=1.2),
                       coat=((0.03, 0.025, 0.022), (0.01, 0.009, 0.008), (0.3, 0.22, 0.14), None), pattern="plain", eye=(0.15, 0.08, 0.03), muzzle_pale=True),
    "brown-bear": dict(look="a grizzly: massive shoulder hump, shaggy brown coat frosted with silver tips, long pale claws",
                       q=dict(URSID, height=1.35, length=1.05, bulk=1.85, neck=0.24, fur=0.045, fur_cell=0.05, ruff=1.4, paws=1.3),
                       coat=((0.16, 0.09, 0.045), (0.05, 0.03, 0.018), (0.45, 0.36, 0.26), (0.4, 0.35, 0.3)), pattern="saddle", eye=(0.15, 0.08, 0.03), hump=True),
    "polar-bear": dict(look="a polar bear: long-necked, cream-white thick fur, black nose and lips, broad paws",
                       q=dict(URSID, height=1.4, length=1.25, bulk=1.75, neck=0.4, neck_up=25.0, head=1.15, muzzle=1.0, fur=0.045, fur_cell=0.05, paws=1.4),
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
                 q=dict(EQUID, height=1.25, length=1.0, bulk=1.4, neck=0.52, head=1.05, tail=0.35, tail_droop=80.0, fur=0.012, fur_cell=0.03, ruff=1.2),
                 coat=((0.4, 0.3, 0.17), (0.05, 0.035, 0.025), (0.55, 0.46, 0.34), None), pattern="plain", eye=(0.08, 0.05, 0.03), mane=(0.04, 0.035, 0.03)),
    "mule": dict(look="a mule: brown short coat, long ears, short upright mane, pale muzzle and belly",
                 q=dict(EQUID, height=1.45, length=1.15, bulk=1.2, neck=0.62, head=1.05, ears=0.85, tail=0.35, tail_droop=80.0, fur=0.005, fur_cell=0.02),
                 coat=((0.2, 0.12, 0.07), (0.05, 0.035, 0.025), (0.5, 0.42, 0.33), None), pattern="plain", eye=(0.08, 0.05, 0.03), muzzle_pale=True,
                 mane=(0.05, 0.035, 0.025)),
    "riding-horse": dict(look="a chestnut riding horse: glossy short coat, flaxen mane and tail, white blaze",
                         q=dict(EQUID, height=1.6, length=1.25, bulk=1.15, neck=0.72, head=1.05, tail=0.35, tail_droop=80.0, fur=0.004, fur_cell=0.02),
                         coat=((0.32, 0.12, 0.04), (0.1, 0.04, 0.015), (0.55, 0.4, 0.25), None), pattern="plain", eye=(0.06, 0.04, 0.02), mane=(0.45, 0.35, 0.2)),
    "draft-horse": dict(look="a massive bay draft horse: dark brown coat, black mane and tail, heavy white feathering at the hooves",
                        q=dict(EQUID, height=1.8, length=1.4, bulk=1.6, chest=1.2, neck=0.78, head=1.05, tail=0.35, tail_droop=80.0, fur=0.005, fur_cell=0.02,
                               leg_fur=3.0),
                        coat=((0.16, 0.07, 0.03), (0.02, 0.015, 0.012), (0.6, 0.57, 0.52), None), pattern="socks", eye=(0.06, 0.04, 0.02), mane=(0.02, 0.016, 0.014)),
    "warhorse": dict(look="a powerful grey warhorse: dappled grey coat, dark legs, long dark-grey mane and tail",
                     q=dict(EQUID, height=1.7, length=1.32, bulk=1.35, chest=1.15, neck=0.76, head=1.05, tail=0.35, tail_droop=80.0, fur=0.004, fur_cell=0.02),
                     coat=((0.35, 0.35, 0.36), (0.08, 0.08, 0.085), (0.55, 0.55, 0.56), None), pattern="dapple", eye=(0.06, 0.04, 0.02), mane=(0.12, 0.12, 0.13)),
    "nightmare": dict(look="a demonic black horse with a mane and tail of flickering orange fire, glowing red eyes, smoking hooves",
                      q=dict(EQUID, height=1.7, length=1.32, bulk=1.25, neck=0.74, head=1.05, tail=0.35, tail_droop=70.0, fur=0.004, fur_cell=0.02),
                      coat=((0.02, 0.018, 0.018), (0.005, 0.005, 0.005), (0.05, 0.04, 0.04), (0.9, 0.3, 0.03)), pattern="embers", eye=(1.0, 0.25, 0.02),
                      mane=(1.0, 0.38, 0.05), mane_glow=6.0),
    "unicorn": dict(look="a pure white unicorn with a silver-white mane and tail, golden spiral horn, cloven gleaming hooves, deep blue eyes",
                    q=dict(EQUID, height=1.6, length=1.25, bulk=1.1, neck=0.74, head=1.05, tail=0.35, tail_droop=70.0, fur=0.004, fur_cell=0.02),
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
                 q=dict(CERVID, height=0.75, length=0.65, bulk=1.1, neck=0.3, head=1.1, muzzle=0.95, tail=0.1, fur=0.02, fur_cell=0.03),
                 coat=((0.62, 0.6, 0.55), (0.3, 0.28, 0.25), (0.75, 0.73, 0.68), None), pattern="plain", eye=(0.6, 0.45, 0.1), extras=[("goat_horns", dict(size=1.0))]),
    "giant-goat": dict(look="a goat as big as a horse: grey-brown shaggy coat, a long beard, massive spiralled ram horns",
                       q=dict(CERVID, height=1.5, length=1.25, bulk=1.3, neck=0.55, head=1.1, muzzle=0.95, tail=0.15, fur=0.035, fur_cell=0.04),
                       coat=((0.32, 0.27, 0.2), (0.1, 0.08, 0.06), (0.55, 0.5, 0.42), None), pattern="saddle", eye=(0.6, 0.45, 0.1), extras=[("ram_horns", dict(size=1.0))]),
    # ---------------------------------------------------------------- small mammals
    "rat": dict(look="a brown rat: sleek brown-grey fur, pink naked ears, paws and long scaly tail, beady black eyes",
                q=dict(MUSTELID, height=0.08, length=0.11, bulk=1.1, neck=0.03, head=1.6, muzzle=1.0, ears=0.5, tail=0.2, tail_droop=0.0, tail_lift=5.0,
                       fur=0.004, fur_cell=0.005, tail_fur=0.0),
                coat=((0.2, 0.16, 0.12), (0.06, 0.05, 0.04), (0.45, 0.4, 0.35), None), pattern="saddle", eye=(0.01, 0.01, 0.01)),
    "giant-rat": dict(look="a dog-sized rat: mangy grey-brown fur, pink naked ears, paws and long scaly tail, yellow teeth, red eyes",
                      q=dict(MUSTELID, height=0.35, length=0.42, bulk=1.15, neck=0.1, head=1.6, muzzle=1.0, ears=0.5, tail=0.65, tail_droop=0.0, tail_lift=5.0,
                             fur=0.01, fur_cell=0.016, tail_fur=0.0),
                      coat=((0.16, 0.13, 0.1), (0.05, 0.04, 0.03), (0.38, 0.33, 0.28), None), pattern="saddle", eye=(0.5, 0.05, 0.03)),
    "weasel": dict(look="a weasel: long slender body, rich brown back, cream belly, short legs, small round ears",
                   q=dict(MUSTELID, height=0.07, length=0.15, bulk=0.75, neck=0.04, head=1.3, tail=0.07, fur=0.003, fur_cell=0.005),
                   coat=((0.3, 0.16, 0.06), (0.12, 0.06, 0.02), (0.75, 0.68, 0.5), None), pattern="weasel", eye=(0.01, 0.01, 0.01)),
    "giant-weasel": dict(look="a weasel the size of a wolf: long sinuous body, chestnut back, cream belly and throat",
                         q=dict(MUSTELID, height=0.45, length=0.85, bulk=0.85, neck=0.2, head=1.35, tail=0.4, fur=0.012, fur_cell=0.02),
                         coat=((0.3, 0.15, 0.05), (0.1, 0.05, 0.02), (0.75, 0.68, 0.5), None), pattern="weasel", eye=(0.02, 0.01, 0.01)),
    "badger": dict(look="a badger: squat grey body, black legs, a black-and-white striped face, long digging claws",
                   q=dict(MUSTELID, height=0.22, length=0.36, bulk=1.6, neck=0.05, head=1.35, muzzle=0.8, tail=0.1, fur=0.014, fur_cell=0.016, paws=1.3),
                   coat=((0.35, 0.33, 0.3), (0.015, 0.014, 0.014), (0.8, 0.78, 0.74), None), pattern="badger", eye=(0.02, 0.01, 0.01)),
    "giant-badger": dict(look="a badger the size of a bear: grizzled grey back, black legs and belly, a bold black-and-white striped face, huge claws",
                         q=dict(MUSTELID, height=0.7, length=1.0, bulk=1.7, neck=0.14, head=1.35, muzzle=0.8, tail=0.25, fur=0.03, fur_cell=0.035, paws=1.4),
                         coat=((0.32, 0.3, 0.27), (0.015, 0.014, 0.014), (0.8, 0.78, 0.74), None), pattern="badger", eye=(0.03, 0.01, 0.01)),
}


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
        if pat == "saddle":
            t += 0.3 * back
        elif pat == "dorsal":
            t += 0.45 * back * sstep(0.12, 0.03, np.abs(x))
        elif pat == "stripes":
            w = np.sin(y * 70.0 + 3.0 * np.sin(z / u * 14.0) + 2.0 * np.sin(x * 17.0) + 1.5 * np.sin(y * 23.0 + z / u * 31.0))
            band = sstep(0.72, 0.9, w) * sstep(0.25, 0.6, np.abs(np.sin(z / u * 7.0 + y * 11.0)) + 0.3) * (1 - sstep(-0.1, -0.5, nz) * sstep(hs * 0.6, hs * 0.4, z))
            t = np.maximum(t, 0.5 + 0.5 * band)
            if Q.head_style == "feline":                                 # white muzzle, cheeks and brow spots; no stripes there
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
        elif pat == "weasel":
            t = 0.65 * sstep(hs * 0.45, hs * 0.6, z) + 0.05 * (1 - sstep(-0.2, 0.2, nz))
        elif pat == "badger":
            face = sstep(0.06, 0.02, np.abs(x) - 0.05 * u / u) * sstep(Q.Ys - 0.05 * u, Q.Ys - 0.25 * u, V[:, 1])
            stripe = sstep(0.05, 0.025, np.abs(np.abs(x) - 0.06)) * face
            low = sstep(hs * 0.45, hs * 0.3, z)
            t = 0.5 + 0.5 * np.clip(low + stripe, 0, 1) - 0.5 * face * (1 - stripe)
        elif pat == "embers":
            t = t + 0.3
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
        if E.get("mane") is True:                                       # a lion's mane: dark round the head and chest
            d = np.linalg.norm(V - A(Q.N1), axis=1) / u
            return sstep(0.5, 0.3, d)
        z = V[:, 2]
        return 0.6 * sstep(0.1, 0.6, np.abs(N[:, 0])) * sstep(Q.height * 0.3, Q.height * 0.5, z)
    return tone, accent


def _tube_part(p, mat, pts, r0, bone, n=22, ring=12, tip=0.06):
    path = K.smooth_path(pts, n)
    rr = r0 * np.linspace(1.0, tip, n) ** 0.8
    V, Fs = K.tube(path, rr, ring)
    along = np.concatenate([np.repeat(np.linspace(0, 1, n), ring), [0.0, 1.0]])
    p.add((V, Fs), mat, bone=bone, attrs={"along": along})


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
            elif kind == "goat_horns":
                base = Q.S.trace(hp(0.75, sg * 0.18, 0.3), Q.HU, Q.u) - Q.HU * 0.05 * H
                L = 1.2 * H * size
                _tube_part(p, horn, [base, base + (Q.HU * 0.9 - Q.HF * 0.3 + np.array([sg * 0.12, 0, 0])) * L * 0.5,
                                     base + (Q.HU * 0.9 - Q.HF * 1.0 + np.array([sg * 0.2, 0, 0])) * L], 0.14 * H * size, "head")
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
            elif kind == "unicorn_horn" and sg > 0:
                base = Q.S.trace(hp(1.05, 0, 0.3), unit(Q.HU + Q.HF * 0.6), Q.u) - unit(Q.HU + Q.HF * 0.6) * 0.04 * H
                d = unit(Q.HU * 0.9 + Q.HF * 0.75)
                L = 2.4 * H
                n = 40
                t = np.linspace(0, 1, n)
                side = unit(np.cross(d, (1.0, 0, 0)))
                side2 = np.cross(d, side)
                pts = base + d * (t * L)[:, None] + (np.cos(t * 22) [:, None] * side + np.sin(t * 22)[:, None] * side2) * (0.03 * H * (1 - t))[:, None]
                V, Fs = K.tube(pts, 0.12 * H * (1 - t) ** 0.9 + 0.003, 12)
                p.add((V, Fs), horn, bone="head", attrs={"along": np.concatenate([np.repeat(t, 12), [0.0, 1.0]])})
        p.object(arm, sharp=50)


def _mane(Q, arm, E, mat):
    """A horse's mane (a crest of locks along the top of the neck) and a long tail of locks."""
    rng = np.random.default_rng(4)
    p = K.Part(f"{Q.prefix}_Mane")
    N0, N2 = Q.N0, Q.N2
    for i, t in enumerate(np.linspace(0.0, 1.0, 26)):
        q = N0 + (N2 - N0) * t
        top = Q.S.trace(q, (0, 0.2, 1.0), Q.u) - np.array([0, 0, 0.01 * Q.u])
        sg = 1 if i % 2 else -1
        L = (0.22 - 0.1 * t) * Q.u * rng.uniform(0.8, 1.2)
        d = unit(np.array([sg * 0.6, 0.25, -1.0]))
        pts = [top, top + np.array([sg * 0.03 * Q.u, 0, 0.02 * Q.u]), top + d * L * 0.6 + np.array([sg * 0.04 * Q.u, 0, 0]), top + d * L]
        bone = "neck_01" if t < 0.5 else "neck_02" if t < 0.9 else "head"
        V, Fs = K.tube(K.smooth_path(pts, 10), np.linspace(0.022, 0.003, 10) * Q.u, 8, squash=0.45)
        p.add((V, Fs), mat, bone=bone if bone in Q.bone_names else "head")
    T = Q.TAIL
    for k in range(18):                                                 # the tail: locks from the dock hanging down
        a = rng.uniform(0, 2 * np.pi); rr = rng.uniform(0, 0.03) * Q.u
        start = T[1] + np.array([math.cos(a) * rr, 0, math.sin(a) * rr])
        L = 0.75 * Q.height * rng.uniform(0.85, 1.1)
        pts = [start, start + np.array([0, 0.08, -0.1]) * Q.u, start + np.array([math.cos(a) * 0.03, 0.12, -0.5 * L / Q.u]) * Q.u,
               np.array([start[0] + math.cos(a) * 0.04 * Q.u, start[1] + 0.1 * Q.u, max(0.05 * Q.u, start[2] - L)])]
        V, Fs = K.tube(K.smooth_path(pts, 14), np.linspace(0.028, 0.004, 14) * Q.u, 8)
        z = V[:, 2]
        wt = sstep(start[2] - 0.05 * Q.u, start[2] - 0.3 * Q.u, z)
        w = {"tail_01": 1 - wt}
        nm = [b for b in Q.bone_names if b.startswith("tail_")]
        w[nm[min(len(nm) - 1, 2)]] = wt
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
        if E.get("mane") is True:                                       # a lion's mane: dark round the head and chest
            d = np.linalg.norm(V - A(Q.N1), axis=1) / u
            return sstep(0.5, 0.3, d)
        z = V[:, 2]
        return 0.6 * sstep(0.1, 0.6, np.abs(N[:, 0])) * sstep(Q.height * 0.3, Q.height * 0.5, z)
    return tone, accent


def _tube_part(p, mat, pts, r0, bone, n=22, ring=12, tip=0.06):
    path = K.smooth_path(pts, n)
    rr = r0 * np.linspace(1.0, tip, n) ** 0.8
    V, Fs = K.tube(path, rr, ring)
    along = np.concatenate([np.repeat(np.linspace(0, 1, n), ring), [0.0, 1.0]])
    p.add((V, Fs), mat, bone=bone, attrs={"along": along})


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
            elif kind == "goat_horns":
                base = Q.S.trace(hp(0.75, sg * 0.18, 0.3), Q.HU, Q.u) - Q.HU * 0.05 * H
                L = 1.2 * H * size
                _tube_part(p, horn, [base, base + (Q.HU * 0.9 - Q.HF * 0.3 + np.array([sg * 0.12, 0, 0])) * L * 0.5,
                                     base + (Q.HU * 0.9 - Q.HF * 1.0 + np.array([sg * 0.2, 0, 0])) * L], 0.14 * H * size, "head")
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
            elif kind == "unicorn_horn" and sg > 0:
                base = Q.S.trace(hp(1.05, 0, 0.3), unit(Q.HU + Q.HF * 0.6), Q.u) - unit(Q.HU + Q.HF * 0.6) * 0.04 * H
                d = unit(Q.HU * 0.9 + Q.HF * 0.75)
                L = 2.4 * H
                n = 40
                t = np.linspace(0, 1, n)
                side = unit(np.cross(d, (1.0, 0, 0)))
                side2 = np.cross(d, side)
                pts = base + d * (t * L)[:, None] + (np.cos(t * 22) [:, None] * side + np.sin(t * 22)[:, None] * side2) * (0.03 * H * (1 - t))[:, None]
                V, Fs = K.tube(pts, 0.12 * H * (1 - t) ** 0.9 + 0.003, 12)
                p.add((V, Fs), horn, bone="head", attrs={"along": np.concatenate([np.repeat(t, 12), [0.0, 1.0]])})
        p.object(arm, sharp=50)


def _mane(Q, arm, E, mat):
    """A horse's mane (a crest of locks along the top of the neck) and a long tail of locks."""
    rng = np.random.default_rng(4)
    p = K.Part(f"{Q.prefix}_Mane")
    N0, N2 = Q.N0, Q.N2
    for i, t in enumerate(np.linspace(0.0, 1.0, 26)):
        q = N0 + (N2 - N0) * t
        top = Q.S.trace(q, (0, 0.2, 1.0), Q.u) - np.array([0, 0, 0.01 * Q.u])
        sg = 1 if i % 2 else -1
        L = (0.22 - 0.1 * t) * Q.u * rng.uniform(0.8, 1.2)
        d = unit(np.array([sg * 0.6, 0.25, -1.0]))
        pts = [top, top + np.array([sg * 0.03 * Q.u, 0, 0.02 * Q.u]), top + d * L * 0.6 + np.array([sg * 0.04 * Q.u, 0, 0]), top + d * L]
        bone = "neck_01" if t < 0.5 else "neck_02" if t < 0.9 else "head"
        V, Fs = K.tube(K.smooth_path(pts, 10), np.linspace(0.022, 0.003, 10) * Q.u, 8, squash=0.45)
        p.add((V, Fs), mat, bone=bone if bone in Q.bone_names else "head")
    T = Q.TAIL
    for k in range(18):                                                 # the tail: locks from the dock hanging down
        a = rng.uniform(0, 2 * np.pi); rr = rng.uniform(0, 0.03) * Q.u
        start = T[1] + np.array([math.cos(a) * rr, 0, math.sin(a) * rr])
        L = 0.75 * Q.height * rng.uniform(0.85, 1.1)
        pts = [start, start + np.array([0, 0.08, -0.1]) * Q.u, start + np.array([math.cos(a) * 0.03, 0.12, -0.5 * L / Q.u]) * Q.u,
               np.array([start[0] + math.cos(a) * 0.04 * Q.u, start[1] + 0.1 * Q.u, max(0.05 * Q.u, start[2] - L)])]
        V, Fs = K.tube(K.smooth_path(pts, 14), np.linspace(0.028, 0.004, 14) * Q.u, 8)
        z = V[:, 2]
        wt = sstep(start[2] - 0.05 * Q.u, start[2] - 0.3 * Q.u, z)
        w = {"tail_01": 1 - wt}
        nm = [b for b in Q.bone_names if b.startswith("tail_")]
        w[nm[min(len(nm) - 1, 2)]] = wt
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
        if q.get("legs") == "unguligrade" and q.get("muzzle", 1.0) > 1.3:           # a horse's deep wedge of a head
            tip = 1.35 + 1.25 * q["muzzle"]
            e(0.85, 0, -0.35, (0.55, 0.75, 0.7), 0.3)                                 # the round jaw (cheek)
            e(0.75, 0, 0.15, (0.5, 0.6, 0.45), 0.3)                                   # broad forehead
            for f in np.linspace(1.5, tip - 0.4, 5):
                t = (f - 1.5) / max(1e-6, tip - 1.9)
                e(f, 0, -0.15, (0.4 - 0.08 * t, 0.45, 0.5 - 0.1 * t), 0.25)          # the long deep face
            e(tip - 0.35, 0, -0.22, (0.38, 0.4, 0.42), 0.2)                           # the soft muzzle
        elif q.get("ear_shape") == "round" and q.get("muzzle", 1.0) < 0.5:          # a cat's round face and whisker pads
            e(0.85, 0, 0.08, (0.68, 0.72, 0.62), 0.25)
            for sg in (1, -1):
                e(1.62, sg * 0.17, -0.2, (0.2, 0.18, 0.17), 0.1)
                e(1.0, sg * 0.5, -0.12, (0.3, 0.35, 0.32), 0.12)                      # cheek ruffs
        if E.get("mane") is True:                                                    # a lion's mane: volume for the fur
            Q.S.add(ellipsoid(Q.N1 + np.array([0, 0.06, 0.03]) * Q.u, (0.17 * Q.u, 0.15 * Q.u, 0.19 * Q.u)), 0.08 * Q.u, "neck_02", 0.15 * Q.u)
            Q.S.add(ellipsoid(Q.N0 + np.array([0, -0.06, -0.1]) * Q.u, (0.17 * Q.u, 0.16 * Q.u, 0.2 * Q.u)), 0.08 * Q.u, "neck_01", 0.15 * Q.u)
        if E.get("hump"):
            Q.S.add(ellipsoid((0, Q.Ys + 0.05 * Q.u, Q.height - 0.02 * Q.u), (0.12 * Q.u, 0.16 * Q.u, 0.1 * Q.u)), 0.08 * Q.u, "chest", 0.15 * Q.u)
        if E.get("hunch"):
            Q.S.add(ellipsoid((0, Q.Ys + 0.08 * Q.u, Q.height - 0.04 * Q.u), (0.1 * Q.u, 0.18 * Q.u, 0.09 * Q.u)), 0.08 * Q.u, "chest", 0.15 * Q.u)
        base, dark, pale, acc = E["coat"]
        tone, accent = _coat(Q, E)
        skin = K.fur_mat(f"{pre}_Fur", base=base, dark=dark, pale=pale, accent=acc, bare=(0.02, 0.016, 0.015), scale=Q.u)
        eye = K.eye(f"{pre}_Eye", E["eye"], white=tuple(c * 0.5 for c in E["eye"]), size=1.8)
        claw = K.flat(f"{pre}_Claw", (0.035, 0.03, 0.027), 0.35, coat=0.4)
        bones = Q.bones()
        Q.bone_names = [b[0] for b in bones]
        arm = K.armature(f"{pre}_Rig", bones)
        Q.build(arm, skin, eye, claw, tone=tone, accent=accent)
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
    if mid in ("boar", "giant-boar", "saber-toothed-tiger"):
        return _ramp(name, (0.75, 0.68, 0.52), (0.9, 0.86, 0.75))
    return _ramp(name, (0.18, 0.12, 0.07), (0.62, 0.55, 0.42))


def _ramp(name, root, tip):
    from dragon import horn_mat
    return horn_mat(name, root, tip, rough=0.45)
