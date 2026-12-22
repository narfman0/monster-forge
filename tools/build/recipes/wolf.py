"""Wolf (SRD 5.2.1, medium beast), built in Blender.

Look: a grey wolf about 0.8 m at the shoulder and 1.5 m nose to tail tip. Clumped, shingled fur, long on the neck ruff
and the brush of the tail, short on the face and legs. Grey with a darker saddle along the back and a dark-tipped
tail, tawny on the flanks, the backs of the legs and behind the ears, cream-white underneath, on the lower legs,
the throat and a facial mask round the muzzle and over the eyes. Amber eyes with dark rims, black nose and lips,
dark claws. Ears tall and pointed.
"""
import numpy as np
import kit as K
from kit import sstep, ellipsoid, A
from quadruped import Quad

LOOK = __doc__


def build(fast):
    Q = Quad("Wol", fast=fast, height=0.8, length=0.62, bulk=1.15, chest=0.95, waist=0.66, neck=0.22, neck_up=44.0, neck_r=1.1,
             head=1.45, muzzle=0.95, muzzle_w=0.95, cranium=1.05, ears=0.72, legs="digitigrade", leg_r=0.95, paws=1.05,
             tail=0.5, tail_r=1.0, tail_droop=60.0, tail_lift=10.0,
             fur=0.017, fur_cell=0.03, fur_stretch=3.2, ruff=1.45, tail_fur=2.1, leg_fur=0.45, face_fur=0.5)
    u = Q.u
    # the cheek ruff that frames a wolf's face
    for sg in (1, -1):
        Q.S.add(ellipsoid(Q.hp(0.5, sg * 0.42, -0.25), np.array((0.26, 0.3, 0.4)) * Q.HS), 0.08 * Q.HS, "head", 0.5 * Q.HS)

    def tone(V, N):
        z = V[:, 2]; nz = N[:, 2]
        back = sstep(0.25, 0.85, nz) * sstep(Q.height * 0.62, Q.height * 0.85, z)                       # dark saddle
        under = sstep(-0.05, -0.6, nz) + sstep(Q.height * 0.3, Q.height * 0.15, z) * 0.85                  # belly, lower legs
        d_t = np.linalg.norm(V - A(Q.TAIL[-1]), axis=1)
        tail_tip = sstep(0.16, 0.06, d_t)
        throat = sstep(0.0, -0.5, nz) * sstep(0.18, 0.06, np.linalg.norm(V - A((Q.N0 + Q.N1) / 2 + np.array([0, -0.03, -0.08])), axis=1))
        mz = np.linalg.norm(V - A(Q.hp(2.1, 0, -0.25)), axis=1)
        muzzle_low = sstep(0.09, 0.05, mz) * sstep(0.1, -0.5, nz) + sstep(0.07, 0.03, mz) * 0.6
        brow = np.zeros(len(V))
        for sg in (1, -1):
            brow = np.maximum(brow, sstep(0.035, 0.015, np.linalg.norm(V - A(Q.hp(1.0, sg * 0.32, 0.45)), axis=1)))
        t = 0.5 + 0.48 * np.maximum(back, tail_tip) - 0.5 * np.clip(under + throat + muzzle_low + brow, 0, 1)
        return np.clip(t, 0, 1)

    def accent(V, N):                                                       # tawny on the flanks, legs and ears
        z = V[:, 2]
        flank = sstep(0.1, 0.6, np.abs(N[:, 0])) * sstep(Q.height * 0.25, Q.height * 0.45, z) * sstep(Q.height * 0.72, Q.height * 0.55, z)
        legs_back = sstep(0.2, 0.7, N[:, 1]) * sstep(Q.height * 0.5, Q.height * 0.3, z) * sstep(Q.height * 0.12, Q.height * 0.25, z)
        ear = np.zeros(len(V))
        for sg in (1, -1):
            ear = np.maximum(ear, sstep(0.09, 0.04, np.linalg.norm(V - A(Q.hp(0.6, sg * 0.6, 0.9)), axis=1)))
        return np.clip(0.75 * flank + 0.8 * legs_back + 0.7 * ear, 0, 1)

    skin = K.fur_mat("Wol_Fur", base=(0.16, 0.155, 0.145), dark=(0.035, 0.032, 0.03), pale=(0.62, 0.58, 0.5),
                     accent=(0.36, 0.2, 0.08), bare=(0.012, 0.011, 0.011))
    eye = K.eye("Wol_Eye", (0.62, 0.38, 0.05), white=(0.35, 0.22, 0.05), size=1.9)
    claw = K.flat("Wol_Claw", (0.03, 0.025, 0.022), 0.35, coat=0.4)
    arm = K.armature("Wol_Rig", Q.bones())
    Q.build(arm, skin, eye, claw, tone=tone, accent=accent)
    return arm
