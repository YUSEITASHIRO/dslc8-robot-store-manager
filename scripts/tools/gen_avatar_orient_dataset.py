#!/usr/bin/env python3
"""部長アバターの **向き 4 クラス**検出 YOLO 用の合成データ生成(simhost で実行)。

gen_avatar_dataset.py(1 クラス = guest)と同じ描画経路(公式 baseline の店舗シーン +
guest_human.xml、ego_view 512×512、JPEG q80、セグメンテーション描画から正解枠)で、
枠のクラスを部長の **顔の向き** で 4 つに分ける。

クラス(カメラから見た部長の頭の向き。head_yaw = 体の yaw + neck_yaw):
  0 front : 正面   — 顔(両目)がこちらを向いている      |θ| ≤ 45°
  1 back  : 後ろ   — 後頭部                             |θ| ≥ 135°
  2 left  : 左横顔 — 部長の**左頬**がこちら(部長は画面の左方向を向いている)  θ < 0
  3 right : 右横顔 — 部長の**右頬**がこちら(部長は画面の右方向を向いている)  θ > 0
θ = head_yaw − (部長→カメラ の方位)。手掛かりは目(黒球 2 個)の見え方と、膝・肘の
曲がる向き(前方へ曲がる)。胴体は対称なので遠距離の正面/後ろは弱くなる — 学習後の
per-class 精度を必ず見ること(train_avatar_orient_yolo.py が出す)。

gen_avatar_dataset.py との違い: 部長の体の向きを **一様乱数**にする(元は 6 割が
ロボットの方を向いていた)、neck_yaw をやや大きく振る、labels.json に cls / head_yaw /
theta_deg を残す。

使い方(simhost、baseline の venv):
  cd /tmp && PYTHONPATH=<repo>/scripts/compat/pystub MUJOCO_GL=egl \
    ~/organizer_package/.venv/bin/python \
    <repo>/scripts/tools/gen_avatar_orient_dataset.py 2400 /tmp/avatar_orient_ds
"""
import json
import math
import os
import random
import sys
import time

os.environ.setdefault("MUJOCO_GL", "egl")
import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

REPO = os.path.expanduser(os.environ.get("DSLC8_BASELINE", "~/organizer_package"))
SCENE = REPO + "/extern/unitree_rl_mjlab/src/assets/robots/unitree_g1/xmls/scene_g1_store.xml"
GUEST = REPO + "/src/user_avatar/guest_human.xml"
S = 512
GUEST_Z = 0.9413  # ego_camera.py と同じ
NAMES = ["front", "back", "left", "right"]


def orient_class(theta_deg: float) -> int:
    """θ[deg](head_yaw − 部長→カメラ方位、-180..180) → クラス id。"""
    a = abs(theta_deg)
    if a <= 45.0:
        return 0
    if a >= 135.0:
        return 1
    return 3 if theta_deg > 0 else 2


def build():
    spec = mujoco.MjSpec.from_file(SCENE)
    h = mujoco.MjSpec.from_file(GUEST)
    spec.worldbody.add_frame().attach_body(h.worldbody.first_body(), "guest_", "")
    m = spec.compile()
    d = mujoco.MjData(m)
    uid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "user")   # 旧 mocap 人形は透明化
    for gi in range(m.ngeom):
        if m.geom_bodyid[gi] == uid:
            m.geom_rgba[gi, 3] = 0
    if m.nkey > 0:
        mujoco.mj_resetDataKeyframe(m, d, 0)
    return m, d


def main() -> int:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2400
    out = sys.argv[2] if len(sys.argv) > 2 else "/tmp/avatar_orient_ds"
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    m, d = build()
    q0 = d.qpos.copy()
    gb = m.joint("guest_hroot").qposadr[0]
    gj = {}
    for k in ("neck", "neck_yaw", "hip_l", "knee_l", "hip_r", "knee_r", "sho_l", "sho_r", "elb_l", "elb_r"):
        try:
            gj[k] = int(m.joint(f"guest_{k}").qposadr[0])
        except Exception:  # noqa: BLE001
            pass
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "ego_view")
    guest_geoms = [gi for gi in range(m.ngeom) if m.body(m.geom_bodyid[gi]).name.startswith("guest_")]
    r = mujoco.Renderer(m, S, S)
    rs = mujoco.Renderer(m, S, S)
    rs.enable_segmentation_rendering()
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
    cam.fixedcamid = cid
    for sub in ("images", "labels"):
        os.makedirs(f"{out}/{sub}", exist_ok=True)
    random.seed(seed)
    np.random.seed(seed)
    labels = []
    counts = [0, 0, 0, 0]
    t0 = time.time()
    for i in range(n):
        d.qpos[:] = q0
        rx, ry, ryaw = random.uniform(0, 7), random.uniform(-2, 2), random.uniform(-math.pi, math.pi)
        while True:
            gx, gy = random.uniform(-0.3, 7.6), random.uniform(-2.2, 2.6)
            if math.hypot(gx - rx, gy - ry) > 0.6 and math.hypot(gx - 5, gy) > 0.7:
                break
        if random.random() < 0.8:   # 8 割はおおよそ部長の方を向く(写る枚数を稼ぐ)
            ryaw = math.atan2(gy - ry, gx - rx) + random.gauss(0, 0.4)
        gyaw = random.uniform(-math.pi, math.pi)          # 体の向きは一様(4 クラスを均等に)
        roll, pitch = random.gauss(0, 0.03), random.gauss(0, 0.04)   # 歩行中の揺れ
        cy, sy = math.cos(ryaw / 2), math.sin(ryaw / 2)
        cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
        cr, sr = math.cos(roll / 2), math.sin(roll / 2)
        d.qpos[0:2] = [rx, ry]
        d.qpos[3:7] = [cy * cp * cr + sy * sp * sr, cy * cp * sr - sy * sp * cr,
                       cy * sp * cr + sy * cp * sr, sy * cp * cr - cy * sp * sr]
        d.qpos[7:29] += np.random.normal(0, 0.15, 22)      # 自機の腕が写り込む場合
        d.qpos[gb:gb + 3] = [gx, gy, GUEST_Z]
        d.qpos[gb + 3:gb + 7] = [math.cos(gyaw / 2), 0, 0, math.sin(gyaw / 2)]
        for k, a in gj.items():
            if k == "neck_yaw":
                d.qpos[a] = random.gauss(0, 0.45)          # 首だけ体より左右に振る
            elif "knee" in k:
                d.qpos[a] = abs(random.gauss(0, 0.5))
            else:
                d.qpos[a] = random.gauss(0, 0.35)
        head_yaw = gyaw + (d.qpos[gj["neck_yaw"]] if "neck_yaw" in gj else 0.0)
        mujoco.mj_forward(m, d)
        r.update_scene(d, camera=cam)
        rgb = r.render()
        rs.update_scene(d, camera=cam)
        seg = rs.render()
        gm = np.isin(seg[:, :, 0], guest_geoms) & (seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
        fn = f"{out}/images/s_{i:04d}.jpg"
        cv2.imwrite(fn, rgb[:, :, ::-1].copy(), [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        ys, xs = np.where(gm)
        cpos = d.cam_xpos[cid]
        cmat = d.cam_xmat[cid].reshape(3, 3)
        vc = cmat.T @ (np.array([gx, gy, GUEST_Z + 0.3]) - cpos)
        bearing = math.degrees(math.atan2(vc[0], -vc[2]))
        # 部長→カメラ の方位(world)と頭の向きの差 θ
        to_cam = math.atan2(cpos[1] - gy, cpos[0] - gx)
        theta = math.degrees(math.atan2(math.sin(head_yaw - to_cam), math.cos(head_yaw - to_cam)))
        cls = orient_class(theta)
        lab = {"i": i, "rx": rx, "ry": ry, "ryaw": ryaw, "gx": gx, "gy": gy, "gyaw": gyaw,
               "head_yaw": head_yaw, "theta_deg": theta, "cls": cls,
               "dist": math.hypot(gx - rx, gy - ry), "bearing_deg": bearing,
               "n": int(gm.sum()), "bbox": None}
        with open(f"{out}/labels/s_{i:04d}.txt", "w") as f:
            if len(xs) >= 40:
                x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
                lab["bbox"] = [x1, y1, x2, y2]
                counts[cls] += 1
                f.write(f"{cls} {(x1 + x2) / 2 / S:.5f} {(y1 + y2) / 2 / S:.5f} "
                        f"{(x2 - x1 + 1) / S:.5f} {(y2 - y1 + 1) / S:.5f}\n")
        labels.append(lab)
        if (i + 1) % 400 == 0:
            print(f"  {i + 1}/{n} ({time.time() - t0:.0f}s)", flush=True)
    json.dump(labels, open(out + "/labels.json", "w"))
    vis = sum(1 for l in labels if l["bbox"])
    print(f"N={n} visible={vis} per_class={dict(zip(NAMES, counts))} "
          f"time={time.time() - t0:.0f}s → {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
