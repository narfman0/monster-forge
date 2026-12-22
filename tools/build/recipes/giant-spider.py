"""Giant Spider (SRD 5.2.1, large beast), built in Blender.

Look: a huge black hunting spider about 3 m across the legs. Glossy black-blue chitin on the carapace and the leg
joints, the legs and the bulbous abdomen thick with short dark hair and long spiky bristles, a faint grey chevron
pattern down the abdomen, eight eyes (two big ones in front) glowing dull red, curved black fangs under heavy
chelicerae, short pedipalps in front.
"""
import numpy as np
import kit as K
from kit import sstep, A
from arthropod import Arthropod

LOOK = __doc__


def build(fast):
    S = Arthropod("Spi", fast=fast, size=1.0, body_h=0.5, legs=4, leg_len=1.05, leg_r=1.0, knee_up=0.42, spread=1.0,
                  abdomen=1.05, abdomen_len=1.0, prosoma=1.0, hair=0.012, hair_cell=0.016, bristles=1.0)

    def tone(V, N):
        rel = V - A(S.ABD)
        top = sstep(0.2, 0.8, N[:, 2]) * sstep(-0.05, 0.1, rel[:, 2] / S.u)
        chevron = 0.5 + 0.5 * np.cos((rel[:, 1] / S.u + 1.6 * np.abs(rel[:, 0] / S.u)) * 22.0)
        band = sstep(0.6, 0.9, chevron) * sstep(0.22, 0.12, np.abs(rel[:, 0] / S.u)) * top * sstep(0.5, 0.2, np.linalg.norm(rel / S.u, axis=1))
        return 0.62 - 0.45 * band

    skin = K.fur_mat("Spi_Skin", base=(0.025, 0.026, 0.032), dark=(0.012, 0.012, 0.014), pale=(0.2, 0.2, 0.22),
                     bare=(0.03, 0.035, 0.05), rough=0.6, scale=1.0)
    eye = K.glow("Spi_Eye", (0.9, 0.05, 0.02), 2.5, base=(0.25, 0.0, 0.0))
    eye.node_tree.nodes["Principled BSDF"].inputs["Coat Weight"].default_value = 1.0
    fang = K.flat("Spi_Fang", (0.012, 0.01, 0.01), 0.22, coat=0.6)
    arm = K.armature("Spi_Rig", S.bones())
    S.build(arm, skin, eye, fang, tone=tone)
    return arm
