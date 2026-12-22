#!/usr/bin/env python3
"""部長アバター検出 YOLO 用の合成データ生成(simhost で実行)。

公式 baseline の店舗シーン(scene_g1_store.xml)に guest_human.xml を ego_camera.py と
同じ手順で attach し、ロボットと部長をランダムに配置して一人称(ego_view, 512×512,
JPEG q80 = 実配信と同じ経路)を描画する。正解枠は MuJoCo のセグメンテーション描画
(geom id)から取るので手作業ゼロ。YOLO 形式(class 0 = guest)のラベルと、方位の正解
(bearing_deg、右が正)を持つ labels.json を出す。

使い方(simhost、baseline の venv):
  cd /tmp && PYTHONPATH=<repo>/scripts/compat/pystub MUJOCO_GL=egl \
    ~/organizer_package/.venv/bin/python \
    <repo>/scripts/tools/gen_avatar_dataset.py 800 /tmp/avatar_ds
環境変数 DSLC8_BASELINE で baseline のルート(既定 ~/organizer_package)。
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
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 800
    out = sys.argv[2] if len(sys.argv) > 2 else "/tmp/avatar_ds"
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
    random.seed(1)
    np.random.seed(1)
    labels = []
    t0 = time.time()
    for i in range(n):
        d.qpos[:] = q0
        rx, ry, ryaw = random.uniform(0, 7), random.uniform(-2, 2), random.uniform(-math.pi, math.pi)
        while True:
            gx, gy = random.uniform(-0.3, 7.6), random.uniform(-2.2, 2.6)
            if math.hypot(gx - rx, gy - ry) > 0.6 and math.hypot(gx - 5, gy) > 0.7:
                break
        if random.random() < 0.7:   # 7 割はおおよそ部長の方を向く(写る枚数を稼ぐ)
            ryaw = math.atan2(gy - ry, gx - rx) + random.gauss(0, 0.45)
        gyaw = (random.uniform(-math.pi, math.pi) if random.random() < 0.4
                else math.atan2(ry - gy, rx - gx) + random.gauss(0, 0.3))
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
            d.qpos[a] = random.gauss(0, 0.35) if "knee" not in k else abs(random.gauss(0, 0.5))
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
        lab = {"i": i, "rx": rx, "ry": ry, "ryaw": ryaw, "gx": gx, "gy": gy,
               "dist": math.hypot(gx - rx, gy - ry), "bearing_deg": bearing,
               "n": int(gm.sum()), "bbox": None}
        with open(f"{out}/labels/s_{i:04d}.txt", "w") as f:
            if len(xs) >= 40:
                x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
                lab["bbox"] = [x1, y1, x2, y2]
                f.write(f"0 {(x1 + x2) / 2 / S:.5f} {(y1 + y2) / 2 / S:.5f} "
                        f"{(x2 - x1 + 1) / S:.5f} {(y2 - y1 + 1) / S:.5f}\n")
        labels.append(lab)
    json.dump(labels, open(out + "/labels.json", "w"))
    vis = sum(1 for l in labels if l["bbox"])
    print(f"N={n} visible={vis} time={time.time() - t0:.0f}s → {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
