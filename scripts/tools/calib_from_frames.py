#!/usr/bin/env python3
"""calib_from_frames.py — 実地回 に run_robot が保存した一人称画像から、実機カメラの値を出す。

  # 1) 校正: 巻き尺で決めた立ち位置ごとの時刻を spots.csv に書き、画像のフォルダと一緒に渡す
  python scripts/tools/calib_from_frames.py calib  data/eval/frames/<日時>  spots.csv  --eye-height 1.58
  # 2) 集計: 部長のロック・取り戻し・見失いの回数と、距離の出どころ・顔の大きさ (フォルダの frames.jsonl から)
  python scripts/tools/calib_from_frames.py summary data/eval/frames/<日時>  [--from 10:31:00 --to 10:36:00]

spots.csv (1 行 1 か所。時刻は PC の時計 = 画像のファイル名の時刻。ロボットの正面に立ち続けた区間):
  start,end,dist_m,lateral_m
  10:31:05,10:31:20,1.00,0.00
  10:31:40,10:31:55,2.00,0.50      ← lateral_m はロボットから見て右が +。0 でない位置が 1 つ以上要る (画角を出すため)
区間の画像に写っている人は 1 人だけにする (一番大きく写った人を使う)。

何を出すか (どれも画素は正方形、カメラは左右に傾いていないと置く):
  画角: 横にずらした位置で、顔の中心の画面の中心からのずれ u [px] = f × 横 / 前 → f の中央値 → 画角 = 2 atan(幅/2 / f)
  顔の幅: 顔の枠の幅 w [px] × 直線距離 / f の中央値
  高さ・傾き: 目 (YuNet の両目の点、高さ --eye-height) と足首 (姿勢モデル、高さ 0.08 m) の画面の縦の位置 v から、
             tan(傾き + atan((v − 中心)/f)) = (高さ − 点の高さ) / 床の上の距離 を最小二乗で解く。--cam-height を渡すと
             高さは巻き尺の値に固定して傾きだけ解く。
"""
import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def _hms(name: str) -> str:
    """'20261106_103105_123.jpg' → '10:31:05'"""
    t = name.split("_")[1]
    return f"{t[0:2]}:{t[2:4]}:{t[4:6]}"


def _frames(folder: Path):
    return sorted(p for p in folder.glob("*.jpg"))


def measure(path: Path):
    """1 枚から、一番大きく写った人の 顔の枠・両目の y・足首の y。人がいなければ None。"""
    import cv2  # noqa: PLC0415
    from robot_adapter import person_attrs as pa  # noqa: PLC0415
    if not pa._load():  # noqa: SLF001
        raise RuntimeError(pa._err)  # noqa: SLF001
    img = cv2.imread(str(path))
    if img is None:
        return None
    h, w = img.shape[:2]
    r = pa._pose.predict(img, verbose=False, conf=0.5)[0]  # noqa: SLF001
    if r.keypoints is None or len(r.boxes) == 0:
        return None
    xyxy = r.boxes.xyxy.cpu().numpy()
    j = int(np.argmax(xyxy[:, 3] - xyxy[:, 1]))
    kp = r.keypoints.data[j].cpu().numpy()
    row, face = pa._find_face(img, xyxy[j])  # noqa: SLF001
    ank = [p[1] for p in (pa._pt(kp, pa.L_ANK), pa._pt(kp, pa.R_ANK)) if p is not None]  # noqa: SLF001
    return {"w": w, "h": h, "n_people": len(xyxy),
            "face_cx": None if row is None else float(row[0] + row[2] / 2), "face_w": None if row is None else float(row[2]),
            "eye_y": None if row is None else float((row[5] + row[7]) / 2),
            "ankle_y": max(ank) if ank else None}


def fit_height_pitch(obs, f, cy, fixed_h=None):
    """obs: [(床の上の距離 d, 点の高さ z, 縦の画素 v)]。戻り値 (高さ, 傾き[deg, 下向き +], 残差の RMS [m])。"""
    best = None
    for p in np.arange(-30.0, 30.01, 0.05):
        hs = [z + d * math.tan(math.radians(p) + math.atan((v - cy) / f)) for d, z, v in obs]
        hh = fixed_h if fixed_h is not None else float(np.mean(hs))
        res = float(np.sqrt(np.mean([(x - hh) ** 2 for x in hs])))
        if best is None or res < best[2]:
            best = (hh, float(p), res)
    return best


def read_spots(path: Path):
    """spots.csv → ([(start, end, dist_m, lateral_m)], {"eye_height_m": .., "cam_height_m": ..})。
    「# eye_height_m=1.58」の形の行で目の高さ・カメラの高さを書ける (test.bat calib から使うとき)。"""
    meta, body = {}, []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        s = line.strip()
        if s.startswith("#"):
            k, _, v = s[1:].partition("=")
            if v.strip():
                meta[k.strip()] = float(v)
        elif s:
            body.append(s)
    spots = [(r["start"].strip(), r["end"].strip(), float(r["dist_m"]), float(r.get("lateral_m") or 0))
             for r in csv.DictReader(body)]
    return spots, meta


def _kind_paths(kind: str):
    """'robot' → (data/eval/frames, configs/camera_calib.local.env) (run_robot が読む)。
    'pc' / 'usb' → (data/eval/frames_yolo_<kind>, configs/camera_calib_yolo_<kind>.local.env) (yolo.bat が読む)。"""
    if kind == "robot":
        return ROOT / "data" / "eval" / "frames", ROOT / "configs" / "camera_calib.local.env"
    return ROOT / "data" / "eval" / f"frames_yolo_{kind}", ROOT / "configs" / f"camera_calib_yolo_{kind}.local.env"


def newest_folder(kind: str = "robot") -> Path:
    root = _kind_paths(kind)[0]
    # 画像のあるフォルダだけ
    ds = sorted((p for p in root.glob("*") if p.is_dir() and any(p.glob("*.jpg"))), key=lambda p: p.name)
    if not ds:
        raise SystemExit(f"画像の入ったフォルダがありません: {root}")
    return ds[-1]


def calib(a) -> int:
    folder = Path(a.folder)
    spots, meta = read_spots(Path(a.spots))
    a.eye_height = a.eye_height or meta.get("eye_height_m")
    a.cam_height = a.cam_height or meta.get("cam_height_m")
    if not spots:
        print(f"立ち位置の表 {a.spots} に行がありません — 校正はしません（集計だけ）")
        return 0
    files = _frames(folder)
    per = []
    for s, e, d, lat in spots:
        ms = [m for p in files if s <= _hms(p.name) <= e for m in [measure(p)] if m is not None]
        multi = sum(1 for m in ms if m["n_people"] > 1)
        per.append((s, e, d, lat, ms))
        print(f"  {s}〜{e}  前 {d:.2f} m 横 {lat:+.2f} m: 人が写った画像 {len(ms)} 枚"
              + (f"（うち 2 人以上 {multi} 枚 — 一番大きい人を使った）" if multi else ""))
    if not any(ms for *_, ms in per):
        print("NG: 区間の中に人の写った画像がありません（時刻と spots.csv を確かめる）")
        return 1
    w = next(m["w"] for *_, ms in per for m in ms)
    hgt = next(m["h"] for *_, ms in per for m in ms)
    cx, cy = w / 2.0, hgt / 2.0
    # 画角 (横にずらした位置だけ)
    fs = [abs((m["face_cx"] - cx) * d / lat) for _, _, d, lat, ms in per if abs(lat) >= 0.2
          for m in ms if m["face_cx"] is not None and abs(m["face_cx"] - cx) > 5]
    if fs:
        f = float(np.median(fs))
        fov = math.degrees(2 * math.atan(cx / f))
        print(f"\n画角: {fov:.1f}°  (焦点距離 {f:.0f} px、{len(fs)} 枚の中央値)")
    else:
        from robot_adapter.user_detector import EGO_FOV_DEG  # noqa: PLC0415
        fov = EGO_FOV_DEG
        f = cx / math.tan(math.radians(fov / 2))
        print(f"\n画角: 横にずらした位置で顔が取れず出せません。今の値 {fov:.1f}° のまま以下を計算")
    # 顔の幅
    ws = [m["face_w"] * math.hypot(d, lat) / f for _, _, d, lat, ms in per for m in ms if m["face_w"]]
    face_w = float(np.median(ws)) if ws else None
    print(f"顔の幅: {face_w:.3f} m  ({len(ws)} 枚の中央値)" if face_w else "顔の幅: 顔が取れた画像がありません")
    # 高さ・傾き
    obs = []
    for _, _, d, lat, ms in per:
        dg = math.hypot(d, lat)
        for m in ms:
            if m["eye_y"] is not None and a.eye_height:
                obs.append((dg, a.eye_height, m["eye_y"]))
            if m["ankle_y"] is not None:
                obs.append((dg, 0.08, m["ankle_y"]))
    n_dist = len({round(o[0], 1) for o in obs})
    if obs and (n_dist >= 2 or a.cam_height):
        hh, pitch, res = fit_height_pitch(obs, f, cy, a.cam_height)
        print(f"カメラの高さ: {hh:.2f} m{'（巻き尺の値で固定）' if a.cam_height else ''} / 傾き: {pitch:+.1f}°（下向き +） "
              f"/ 当てはまりの残差 {res:.3f} m（目・足首 {len(obs)} 点、距離 {n_dist} 種類）")
        if abs(pitch) >= 29.9 or not (0.3 <= hh <= 2.5):
            print("  ⚠ 当てはまっていません（傾きが探す範囲の端、または高さがありえない値）。高さ・傾きは書きません")
            hh = pitch = None
    elif obs:
        hh = pitch = None
        print("カメラの高さ・傾き: 立ち位置の距離が 1 種類だけなので出せません（距離を変えて立つか、cam_height_m を書く）")
    else:
        hh = pitch = None
        print("カメラの高さ・傾き: 目も足首も取れず出せません（--eye-height を渡したか、足首が写る遠さに立ったか）")
    # 立ち位置ごとの距離: 出した値で顔の幅から計算した距離 vs 巻き尺
    if face_w:
        print("\n立ち位置ごとの距離（出した画角・顔の幅で計算した直線距離の中央値 / 巻き尺）:")
        for s, _, d, lat, ms in per:
            ds = [face_w * f / m["face_w"] for m in ms if m["face_w"]]
            if ds:
                print(f"  {s}  {np.median(ds):.2f} m / {math.hypot(d, lat):.2f} m  ({len(ds)} 枚)")
    vals = {}
    if fs:
        vals["EGO_CAM_FOV_DEG"] = f"{fov:.1f}"
    if face_w:
        vals["ROBOT_FACE_W_M"] = f"{face_w:.3f}"
    if hh is not None:
        vals["ROBOT_CAM_HEIGHT_M"], vals["ROBOT_CAM_PITCH_DEG"] = f"{hh:.2f}", f"{pitch:.1f}"
    print("\nrun_robot に入れる値:" + ("" if vals else " なし（出せた値がない）"))
    for k, v in vals.items():
        print(f"  {k}={v}")
    if a.write and vals:
        out = _kind_paths(getattr(a, "kind", "robot"))[1]
        out.write_text(f"# calib_from_frames.py が {folder.name} の画像から書いた (spots: {Path(a.spots).name})\n"
                       + "".join(f'export {k}="${{{k}:-{v}}}"\n' for k, v in vals.items()), encoding="utf-8")
        who = "run_robot" if out.name == "camera_calib.local.env" else "yolo.bat"
        print(f"  → {out} に書きました。次の {who} から使います（消せば元の値に戻る）")
    return 0


def summary(a) -> int:
    rows = []
    with open(Path(a.folder) / "frames.jsonl", encoding="utf-8") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    rows = [r for r in rows if (not a.t_from or _hms(r["file"]) >= a.t_from) and (not a.t_to or _hms(r["file"]) <= a.t_to)]
    if not rows:
        print("画像の記録がありません")
        return 1
    n = len(rows)
    found = sum(1 for r in rows if r["result"].get("found"))
    lost = sum(1 for r in rows if r["result"].get("lost"))
    events: dict = {}
    switches, prev = 0, None
    n_lock, was_locked = 0, False      # ロックは「ロック前 → ロック済み」の変わり目で数える (保存は 1 秒ごとで、
    src: dict = {}
    face_px = []
    for r in rows:
        res = r["result"]
        lk = res.get("lock") or {}
        if lk.get("event"):
            events[lk["event"]] = events.get(lk["event"], 0) + 1
        if "locked" in lk:
            n_lock += bool(lk["locked"]) and not was_locked
            was_locked = bool(lk["locked"])
        b = lk.get("boss_id") if lk.get("locked") else None
        if b is not None and prev is not None and b != prev:
            switches += 1
        prev = b if b is not None else prev
        boss = next((p for p in res.get("people") or [] if p.get("boss")), None)
        if boss:
            src[boss.get("dist_src") or "-"] = src.get(boss.get("dist_src") or "-", 0) + 1
        if res.get("face"):
            face_px.append(res["face"]["size_px"])
    print(f"{_hms(rows[0]['file'])}〜{_hms(rows[-1]['file'])}  画像 {n} 枚")
    print(f"  部長が写った {found} 枚 / ロックした部長が写らない(見失い) {lost} 枚 / 部長なし・人なし {n - found - lost} 枚")
    print(f"  ロックした回数: {n_lock}（ロック前からロック済みへの変わり目）")
    print(f"  保存した画像に付いた出来事: {events or 'なし'}  (lock=ロック, reid_face=顔で取り戻し, reid=胴の色で取り戻し。"
          "推定 2 回に 1 回しか保存しないので、取りこぼしがある)")
    print(f"  部長の番号が変わった回数: {switches}（取り戻しで番号が変わるのも 1 回に数える。人が入れ替わったかは画像で見る）")
    print(f"  距離の出どころ: {src}")
    if face_px:
        print(f"  部長の顔の大きさ: 中央値 {int(np.median(face_px))} px（表情の判定は 48 px 以上）、取れた {len(face_px)}/{found} 枚")
    gaze_summary(Path(a.folder), rows)
    return 0


# ── test.bat lock: 当日に変える値 ──
LOCK_ENV = ROOT / "configs" / "boss_lock.local.env"     # run_realrobot.sh・run_yolo.sh が起動時に読む
# (環境変数, 何か, 既定, 入れてよい値 (None = 数なら何でも))
LOCK_KEYS = [
    ("ROBOT_LOCK_FRONT_DEG", "最初のロックの範囲 (画面の中心から ±度)", "10", None),
    ("ROBOT_LOCK_DWELL_S", "ロックまでの秒", "3.0", None),
    ("ROBOT_HEAD_SMOOTH_N", "顔の向きの揺れを抑えるか (1 = 抑えない、2 = 2 回分をならす。分からなければ Enter)", "1", ("1", "2")),
    ("ROBOT_SWITCH_WINDOW_S", "観客を部長と間違えた時、別の人へ移せるのはロックから何秒までか。単位は秒 (分からなければ Enter)", "30", None),
    ("ROBOT_SWITCH_CLOSER_M", "今の部長より何メートル近い人なら移すか。単位は m、普通は 0.5 (分からなければ Enter)", "0.5", None),
    ("ROBOT_SWITCH_RECENT_S", "移す前にその人を見る長さ。単位は秒 (分からなければ Enter)", "10", None),
    ("ROBOT_LOCK_NEED_FACE", "顔が見えない人を部長にしないか (1 = しない、0 = 顔が無くても部長にする。分からなければ Enter)", "0", ("0", "1")),
]


def read_lock_env() -> dict:
    cur = {}
    if LOCK_ENV.exists():
        for line in LOCK_ENV.read_text(encoding="utf-8").splitlines():
            k, eq, v = line.partition("=")
            if eq and not k.strip().startswith("#"):
                cur[k.strip()] = v.strip()
    return cur


def lock(_a, ask=input) -> int:
    cur = read_lock_env()
    print(f"当日の値（{LOCK_ENV}。次に起動する run_robot.bat・yolo.bat から使う）")
    print("Enter = 今の値のまま、d = 既定に戻す")
    new = {}
    for k, what, dflt, choices in LOCK_KEYS:
        now = cur.get(k, dflt)
        while True:
            s = ask(f"  {what} [{now}{'' if k in cur else '（既定）'}]: ").strip()
            v = now if s == "" else dflt if s.lower() == "d" else s
            try:
                float(v)
            except ValueError:
                print("    数で入れてください")
                continue
            if choices and v not in choices:
                print(f"    {' か '.join(choices)} で入れてください")
                continue
            break
        if v != dflt:
            new[k] = v
    if new:
        LOCK_ENV.write_text(f"# test.bat lock が書いた ({time.strftime('%Y-%m-%d %H:%M')})。消せば既定の値に戻る\n"
                            + "".join(f"{k}={v}\n" for k, v in new.items()), encoding="utf-8", newline="\n")
        print("書きました: " + ", ".join(f"{k}={v}" for k, v in new.items()))
    elif LOCK_ENV.exists():
        LOCK_ENV.unlink()
        print("どれも既定の値なので、ファイルを消しました（既定の値で動きます）")
    else:
        print("どれも既定の値のままです")
    return 0


SPOTS = [(1.0, 0.0), (1.5, 0.0), (2.0, 0.0), (2.5, 0.0), (3.0, 0.0), (3.5, 0.0), (2.0, 0.5), (2.0, -0.5)]
SPOT_HOLD_S = 15


def _height(ask, label: str) -> str:
    while True:
        s = ask(f"{label} [m] (分からなければ Enter) > ").strip()
        try:
            return f"{float(s):g}" if s else ""
        except ValueError:
            print("    数字で入れる (例 1.58)")


def spots(a, ask=input, wait=time.sleep) -> int:
    d = newest_folder(a.kind)
    out = d / "spots.csv"
    print(f"画像のフォルダ: {d}（yolo.bat か run_robot.bat を起動したまま使う）")
    eye, cam = _height(ask, "部長役の目の高さ"), _height(ask, "床からレンズまでの高さ")
    rows = []

    def save():
        out.write_text(f"# eye_height_m={eye}\n# cam_height_m={cam}\nstart,end,dist_m,lateral_m\n"
                       + "".join(r + "\n" for r in rows), encoding="utf-8", newline="\n")

    save()
    for dist, lat in SPOTS:
        where = f"正面 {dist:g} m" + (f"、右へ {lat:g} m" if lat > 0 else f"、左へ {-lat:g} m" if lat < 0 else "")
        s = ask(f"  {where} に立ったら Enter  (s = 飛ばす  q = 終わり) > ").strip().lower()
        if s == "q":
            break
        if s == "s":
            continue
        t0 = time.strftime("%H:%M:%S")
        print(f"    {SPOT_HOLD_S} 秒そのまま ...", flush=True)
        wait(SPOT_HOLD_S)
        t1 = time.strftime("%H:%M:%S")
        rows.append(f"{t0},{t1},{dist:g},{lat:g}")
        save()
        print(f"    記録: {t0}〜{t1}")
    print(f"→ {out}（{len(rows)} か所）。計算は test.bat calib {a.kind}")
    return 0


# ── test.bat gaze: 顔の向きの正解 ──
# 部長役に決まった向きを向いてもらい、その区間を gaze.csv (画像のフォルダの中) に書く。集計 (summary) で、
# その区間の部長の頭の向きの推定と正解を比べる。向きはロボット (PC) のカメラから見た向きで、右 + (head_yaw_deg と同じ)。
GAZE = [("0", "カメラ (ロボット) を見る", 0.0), ("1", "カメラから見て右へ 45°", 45.0), ("2", "カメラから見て右へ 90°", 90.0),
        ("3", "カメラから見て左へ 45°", -45.0), ("4", "カメラから見て左へ 90°", -90.0)]


def gaze(a, ask=input) -> int:
    d = newest_folder(a.kind)
    out = d / "gaze.csv"
    print(f"画像のフォルダ: {d}（run_robot.bat か yolo.bat を起動したまま使う）")
    print("部長役が向き終わってから番号を押す。向いている間は待ち、向きを変える前に Enter。q で終わり。")
    menu = "  " + "  ".join(f"{n} = {lab}" for n, lab, _ in GAZE) + "  q = 終わり\n> "
    first = not out.exists()
    with open(out, "a", encoding="utf-8", newline="\n") as f:
        if first:
            f.write("start,end,truth_deg,label\n")
        while True:
            s = ask(menu).strip().lower()
            if s == "q":
                break
            g = next((x for x in GAZE if x[0] == s), None)
            if g is None:
                print("    0〜4 か q")
                continue
            t0 = time.strftime("%H:%M:%S")
            ask(f"  {g[1]}: {t0} から。向きを変える前に Enter ")
            t1 = time.strftime("%H:%M:%S")
            f.write(f"{t0},{t1},{g[2]:g},{g[1]}\n")
            f.flush()
            print(f"  記録: {t0}〜{t1} {g[1]}")
    print(f"→ {out}。集計は test.bat calib（同じ画像の種類）で出ます")
    return 0


def gaze_summary(folder: Path, rows: list) -> None:
    p = folder / "gaze.csv"
    if not p.exists():
        return
    print("  顔の向きの正解との比較 (gaze.csv。誤差 = 推定 − 正解、頭の向き head_yaw_deg):")
    with open(p, encoding="utf-8") as f:
        for g in csv.DictReader(f):
            ys = [r["result"].get("head_yaw_deg") for r in rows
                  if g["start"] <= _hms(r["file"]) <= g["end"] and r["result"].get("found")]
            ys = [y for y in ys if y is not None]
            if not ys:
                print(f"    {g['start']}〜{g['end']} {g['label']}: 部長の頭の向きが取れた画像なし")
                continue
            err = np.array(ys, float) - float(g["truth_deg"])
            print(f"    {g['start']}〜{g['end']} {g['label']}: {len(ys)} 枚、誤差の中央値 {np.median(err):+.1f}°、"
                  f"|誤差| の中央値 {np.median(np.abs(err)):.1f}°・最大 {np.abs(err).max():.1f}°")


def main() -> int:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("calib")
    c.add_argument("folder")
    c.add_argument("spots")
    c.add_argument("--eye-height", type=float, default=None, help="立った人の目の高さ [m]（巻き尺で測る）")
    c.add_argument("--cam-height", type=float, default=None, help="カメラのレンズの高さ [m]（巻き尺で測れたら）")
    c.add_argument("--write", action="store_true", help="値を configs/camera_calib.local.env に書く（run_robot が読む）")
    s = sp.add_parser("summary")
    s.add_argument("folder")
    s.add_argument("--from", dest="t_from", default="")
    s.add_argument("--to", dest="t_to", default="")
    au = sp.add_parser("auto", help="一番新しい画像のフォルダで calib --write (その中の spots.csv) と summary (test.bat calib)")
    au.add_argument("kind", nargs="?", default="robot", choices=("robot", "pc", "usb"),
                    help="robot = 実機 run_robot の画像 (既定)、pc / usb = yolo.bat の画像")
    sp.add_parser("lock", help="当日に変える値を configs/boss_lock.local.env に書く (test.bat lock)")
    gz = sp.add_parser("gaze", help="顔の向きの正解の区間を、一番新しい画像のフォルダの gaze.csv に書く (test.bat gaze)")
    gz.add_argument("kind", nargs="?", default="robot", choices=("robot", "pc", "usb"))
    sg = sp.add_parser("spots", help="立ち位置の時刻を、一番新しい画像のフォルダの spots.csv に書く (test.bat spots)")
    sg.add_argument("kind", nargs="?", default="robot", choices=("robot", "pc", "usb"))
    a = ap.parse_args()
    if a.cmd == "lock":
        return lock(a)
    if a.cmd == "spots":
        return spots(a)
    if a.cmd == "gaze":
        return gaze(a)
    os.environ.setdefault("YOLO_AUTOINSTALL", "False")
    if a.cmd == "auto":
        d = newest_folder(a.kind)
        print(f"画像のフォルダ: {d}\n── 校正 ──")
        sp_csv = d / "spots.csv"
        rc = 0
        if sp_csv.exists():
            rc = calib(argparse.Namespace(folder=str(d), spots=str(sp_csv), eye_height=None, cam_height=None, write=True,
                                          kind=a.kind))
        else:
            print(f"{sp_csv} がありません — 校正はしません")
        print("\n── 集計 ──")
        return summary(argparse.Namespace(folder=str(d), t_from="", t_to="")) or rc
    return calib(a) if a.cmd == "calib" else summary(a)


if __name__ == "__main__":
    raise SystemExit(main())
