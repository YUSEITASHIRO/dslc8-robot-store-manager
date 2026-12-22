"""person_attrs — 一人称カメラの 1 枚から、部長の体と顔の向き・顔の大きさ・表情を推定する。

モデル (data/models/、git には入れない):
  yolo11n-pose.pt                     Ultralytics YOLO11 pose (COCO 17 点)。体の向き・顔の向きの元
  face_detection_yunet_2023mar.onnx   OpenCV Zoo YuNet。顔の枠と 5 点
  enet_b0_8_va_mtl.onnx               EmotiEffLib (AffectNet で学習)。224x224 の顔 → 8 表情と快・不快・覚醒
  face_recognition_sface_2021dec.onnx OpenCV Zoo SFace。部長の顔を覚えて、見失った後に同じ人か照合する
  取り方: python scripts/core/fetch_models.py (URL とハッシュはそこ)。SFace が無いときは顔の照合をせず胴の色で照合する。
向きは点の幾何から出す手計算で、学習した角度ではない:
  体: 両肩の見かけの幅 / 肩〜腰の高さ。真正面の比は、追跡の番号ごとに見た最大値(10 回見るまでは SHOULDER_RATIO 0.8)。
      横向きで 0、背中は左右が入れ替わる。その人が一度も正対しないと、一番正面に近かった向きを正対とみなす。
  顔: 部長は YuNet の 5 点から solvePnP(平均的な顔の 3D 形)。ほかの人と顔が取れないときは、
      両耳の中点に対する鼻の横ずれ(耳が片方だけなら ±70° と置く)。
  距離・体の向きは番号ごとに直近 5 回の中央値。頭の向きは直近 HEAD_SMOOTH_N 回。
  符号: カメラから見て、顔(胸)が画面の右を向くと +。
表情: 顔が FER_MIN_FACE_PX(48)画素より小さいときは reliable=False を付ける(48 は FER+ の入力 64 画素のときの値のまま)。
ponytail: 定数 0.8・±70°・48 px は実測で決めていない。合わせるときは環境変数で変える。
"""
from __future__ import annotations

import base64
import math
import os
import threading
import time
from collections import deque
from pathlib import Path

from . import venue
from typing import Optional

import cv2
import numpy as np

_MODELS = Path(__file__).resolve().parents[2] / "data" / "models"
POSE_MODEL = os.environ.get("ROBOT_POSE_MODEL") or str(_MODELS / "yolo11n-pose.pt")
FACE_MODEL = os.environ.get("ROBOT_FACE_MODEL") or str(_MODELS / "face_detection_yunet_2023mar.onnx")
FER_MODEL = os.environ.get("ROBOT_FER_MODEL") or str(_MODELS / "enet_b0_8_va_mtl.onnx")
SHOULDER_RATIO = float(os.environ.get("ROBOT_SHOULDER_RATIO") or 0.8)
ONE_EAR_DEG = float(os.environ.get("ROBOT_ONE_EAR_DEG") or 70.0)
FER_MIN_FACE_PX = int(os.environ.get("ROBOT_FER_MIN_FACE_PX") or 48)
KP_CONF = 0.5
# 2D 地図用の距離。枠の高さ = 身長 (user_estimator と同じ 1.70 m) と、両肩の点の間隔 = 肩幅から出し、
# 近い方を採る(枠が画面の上下で切れる・体が横を向くと、どちらも遠めに出るため)。
# ponytail: 肩幅 0.35 m は実測していない。合わせるときは ROBOT_SHOULDER_M。
USER_HEIGHT_M = float(os.environ.get("USER_HEIGHT_M") or 1.70)
SHOULDER_M = float(os.environ.get("ROBOT_SHOULDER_M") or 0.35)
# 顔の枠(YuNet)の幅。ponytail: 0.15 m は実測していない。PC カメラの画角(EGO_CAM_FOV_DEG)と合わせて、
# 巻き尺で測った距離に立った 1 枚から合わせる。
FACE_W_M = float(os.environ.get("ROBOT_FACE_W_M") or 0.15)
SMOOTH_N = 5        # 人ごとに直近 5 回(2 Hz で約 2.5 秒)の中央値を出す (距離・体の向き)
HEAD_SMOOTH_N = max(1, min(SMOOTH_N, int(os.environ.get("ROBOT_HEAD_SMOOTH_N") or 1)))
# ロックオン。
# 距離 2.5 m・3 秒は方針の案のまま。見失っても部長を他の人に移さない。別の番号で戻ってきたら胴の色で同じ人か見る。
# ponytail: 色の似ている度合いの基準 0.6 は実測していない。似た服の観客が来ると取り違えうる。
LOCK_MAX_DIST_M = float(os.environ.get("ROBOT_LOCK_MAX_DIST_M") or 2.5)
LOCK_DWELL_S = float(os.environ.get("ROBOT_LOCK_DWELL_S") or 3.0)
REID_MIN_SIM = float(os.environ.get("ROBOT_REID_MIN_SIM") or 0.6)
RATIO_MIN_N = 10    # 正対の肩幅比を、その人で 10 回以上見てから自分の値に切り替える
# 人ごみで部長を 1 人に決める。
# A 顔の照合: ロック中に写った部長の顔 (一番大きく写った回) の SFace の特徴量を覚え、部長の番号が消えた後は
#   顔が合う人だけを部長に戻す。顔を覚えている間は、顔の写らない人 (近すぎて顔が画面の上へ外れる・後ろ向き)
#   と顔の合わない人には移さず「部長なし」のまま待つ。一度も顔を覚えていなければ胴の色 で照合する。
#   ponytail: 0.363 は OpenCV の SFace の見本 (samples/dnn/face_detect.py 113 行) のコサイン類似度の基準。実在の人で測っていない。
SFACE_MODEL = os.environ.get("ROBOT_SFACE_MODEL") or str(_MODELS / "face_recognition_sface_2021dec.onnx")
REID_FACE_MIN = float(os.environ.get("ROBOT_REID_FACE_MIN") or 0.363)
REID_FACE_MIN_PX = int(os.environ.get("ROBOT_REID_FACE_MIN_PX") or 40)   # これより小さい顔は覚えない
# B 位置の連続性: 最後に部長を見た床の位置から「R0 + 歩く速さ × 見失ってからの秒」の円の中の人だけを部長に戻す。
#   ponytail: 0.7 m・1.0 m/s は決め打ち (人の歩く速さの目安)。
REID_R0_M = float(os.environ.get("ROBOT_REID_R0_M") or 0.7)
REID_SPEED_MPS = float(os.environ.get("ROBOT_REID_SPEED_MPS") or 1.0)
REID_MAX_R_M = float(os.environ.get("ROBOT_REID_MAX_R_M") or 5.0)
REID_MAX_DIST_M = float(os.environ.get("ROBOT_REID_MAX_DIST_M") or 5.0)
BOSS_TENTATIVE = os.environ.get("ROBOT_BOSS_TENTATIVE") == "1"
BOSS_TENTATIVE_R_M = float(os.environ.get("ROBOT_BOSS_TENTATIVE_R_M") or 1.5)
TENTATIVE_FACE_REJECT = float(os.environ.get("ROBOT_TENTATIVE_FACE_REJECT") or 0.2)
TENTATIVE_COLOR_REJECT = float(os.environ.get("ROBOT_TENTATIVE_COLOR_REJECT") or 0.3)
LOCK_FRONT_DEG = float(os.environ.get("ROBOT_LOCK_FRONT_DEG") or 10.0)
LOCK_FACING_DEG = float(os.environ.get("ROBOT_LOCK_FACING_DEG") or 45.0)
SWITCH_WINDOW_S = float(os.environ.get("ROBOT_SWITCH_WINDOW_S") or 30.0)
SWITCH_CLOSER_M = float(os.environ.get("ROBOT_SWITCH_CLOSER_M") or 0.5)
SWITCH_RECENT_S = float(os.environ.get("ROBOT_SWITCH_RECENT_S") or 10.0)
LOCK_NEED_FACE = (os.environ.get("ROBOT_LOCK_NEED_FACE") or "0").strip() == "1"
CAM_HEIGHT_M = float(os.environ.get("ROBOT_CAM_HEIGHT_M") or 0.0)
CAM_PITCH_DEG = float(os.environ.get("ROBOT_CAM_PITCH_DEG") or 0.0)
ANKLE_Z_M = 0.08        # 足首の点の床からの高さ (概数)
GROUND_MIN_DEG = 3.0    # 見下ろし角がこれより浅いと距離の誤差が大きいので使わない
FER_LABELS = ("anger", "contempt", "disgust", "fear", "happiness", "neutral", "sadness", "surprise")
FER_JA = {"neutral": "無表情", "happiness": "喜び", "surprise": "驚き", "sadness": "悲しみ",
          "anger": "怒り", "disgust": "嫌悪", "fear": "恐れ", "contempt": "軽蔑"}
# COCO 17 点の番号
NOSE, L_EYE, R_EYE, L_EAR, R_EAR, L_SH, R_SH, L_HIP, R_HIP = 0, 1, 2, 3, 4, 5, 6, 11, 12
L_ANK, R_ANK = 15, 16

_lock = threading.Lock()
_pose = _face = _fer = _rec = None
_err = ""
_rec_err = ""       # SFace を読めなかった理由 (顔の照合なしで続ける)
_track = False      # ByteTrack を使えるか (lap が入っているとき)。無いと ultralytics が実行中に pip install するので使わない
# 追跡の番号ごとの記憶。ponytail: 番号は増える一方で消さない(1 番号あたり数十個の数)。長時間回すなら古い番号を消す。
_ratios: dict = {}     # 番号 → 直近 60 回の |肩幅比|。最大を「この人の正対」とする
_hist: dict = {}       # 番号 → 直近 SMOOTH_N 回の (距離, 体の向き, 頭の向き)
_boss_id = None        # ロックした部長の番号
_boss_color = None     # ロックしたときの胴の色の分布
_dwell: dict = {}      # 番号 → LOCK_MAX_DIST_M 以内に写っていた合計秒
_last_t = None
_boss_face = None      # 覚えた部長の顔の特徴量 (SFace)
_boss_face_px = 0      # それを取ったときの顔の大きさ [px]
_boss_xy = None        # 最後に部長を見た床の位置 (x, y)
_boss_seen_t = 0.0     # 最後に部長を見た時刻
_lock_t = None         # ロックした時刻
_switched = False      # 近い人へ移したか (1 回だけ)
_recent: dict = {}     # 番号 → C の条件を満たして写った (時刻, 秒) の直近 SWITCH_RECENT_S 秒分


def reset_lock() -> None:
    """部長の決定を消す(画面の「部長を決め直す」、システムリセット)。"""
    global _boss_id, _boss_color, _last_t, _boss_face, _boss_face_px, _boss_xy, _boss_seen_t, _lock_t, _switched
    with _lock:
        _boss_id = _boss_color = _last_t = _boss_face = _boss_xy = _lock_t = None
        _boss_face_px, _boss_seen_t, _switched = 0, 0.0, False
        _dwell.clear()
        _recent.clear()


def remember_boss_face(feat, size_px: int) -> bool:
    """ロック中の部長の顔の特徴量を覚える。今までより大きく写った顔なら置き換える。覚えたら True。"""
    global _boss_face, _boss_face_px
    if feat is None or _boss_id is None or size_px < REID_FACE_MIN_PX or size_px < _boss_face_px:
        return False
    _boss_face, _boss_face_px = np.asarray(feat, np.float32).reshape(-1), int(size_px)
    return True


def face_similarity(a, b) -> float:
    """SFace の特徴量のコサイン類似度 (FaceRecognizerSF.match の FR_COSINE と同じ式)。"""
    a, b = np.asarray(a, np.float64).reshape(-1), np.asarray(b, np.float64).reshape(-1)
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9))


def torso_color(img, box) -> np.ndarray:
    """枠の上 20〜60%(胴)の HSV ヒストグラム(色相 16 × 彩度 8、正規化)。"""
    x1, y1, x2, y2 = [int(v) for v in box]
    hh = y2 - y1
    roi = img[max(0, y1 + int(hh * 0.2)):max(1, y1 + int(hh * 0.6)), max(0, x1):max(1, x2)]
    if roi.size == 0:
        return np.zeros((16, 8), np.float32)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    return cv2.normalize(hist, hist).astype(np.float32)


def choose_boss(img, boxes, ids, dists, now: float, bearings=None, facing=None, world=None,
                face_feat=None) -> tuple[Optional[int], dict]:
    global _boss_id, _boss_color, _last_t, _boss_xy, _boss_seen_t, _boss_face, _boss_face_px, _lock_t, _switched
    dt = 0.0 if _last_t is None else min(max(now - _last_t, 0.0), 1.0)
    _last_t = now
    tallest = int(np.argmax([b[3] - b[1] for b in boxes])) if boxes else None
    near = [j for j in range(len(boxes)) if ids[j] is not None and dists[j] is not None and dists[j] <= LOCK_MAX_DIST_M]

    def lockable(j: int) -> bool:          # C
        if bearings is not None and (bearings[j] is None or abs(bearings[j]) > LOCK_FRONT_DEG):
            return False
        return facing is None or bool(facing[j])

    def seen(j: int) -> None:
        global _boss_xy, _boss_seen_t
        _boss_seen_t = now
        if world is not None and world[j] is not None:
            _boss_xy = tuple(world[j])

    for j in near:
        if lockable(j):
            _dwell[ids[j]] = _dwell.get(ids[j], 0.0) + dt
            _recent.setdefault(ids[j], deque()).append((now, dt))
    for q in _recent.values():
        while q and q[0][0] < now - SWITCH_RECENT_S:
            q.popleft()
    state = {"locked": _boss_id is not None, "boss_id": _boss_id,
             "dwell": {str(ids[j]): round(_dwell.get(ids[j], 0.0), 1) for j in range(len(boxes)) if ids[j] is not None},
             "face_known": _boss_face is not None}
    if not _track:
        return tallest, state
    if _boss_id is None:
        ready = [j for j in near if lockable(j) and _dwell.get(ids[j], 0.0) >= LOCK_DWELL_S]
        if not ready:
            return tallest, state
        j = min(ready, key=lambda k: dists[k])
        _boss_id, _boss_color = ids[j], torso_color(img, boxes[j])
        _boss_face, _boss_face_px = None, 0      # 顔は estimate がロック後に覚える
        _lock_t, _switched = now, False
        seen(j)
        state.update(locked=True, boss_id=_boss_id, event="lock")
        return j, state
    bj = next((j for j in range(len(boxes)) if ids[j] == _boss_id), None)
    if (bj is not None and not _switched and _lock_t is not None and now - _lock_t <= SWITCH_WINDOW_S
            and dists[bj] is not None):
        alt = [j for j in near if ids[j] != _boss_id and lockable(j) and dists[j] <= dists[bj] - SWITCH_CLOSER_M
               and sum(s for _, s in _recent.get(ids[j], ())) >= LOCK_DWELL_S]
        if alt:
            j = min(alt, key=lambda k: dists[k])
            state["switched_from"] = _boss_id
            _boss_id, _boss_color, _switched = ids[j], torso_color(img, boxes[j]), True
            _boss_face, _boss_face_px = None, 0      # 前の人の顔は捨て、移った人の顔を estimate が覚え直す
            seen(j)
            state.update(boss_id=_boss_id, event="switch_closer")
            return j, state
    if bj is not None:
        seen(bj)
        return bj, state
    cands = [j for j in range(len(boxes)) if ids[j] is not None and dists[j] is not None and dists[j] <= REID_MAX_DIST_M]
    if world is not None and _boss_xy is not None:              # B
        r = min(REID_MAX_R_M, REID_R0_M + REID_SPEED_MPS * max(0.0, now - _boss_seen_t))
        cands = [j for j in cands if world[j] is not None       # 座標はラベル、r は実際のメートル
                 and math.hypot((world[j][0] - _boss_xy[0]) * venue.M_X, (world[j][1] - _boss_xy[1]) * venue.M_Y) <= r]
        state["reid_radius_m"] = round(r, 1)
        state["reid_in_radius"] = [ids[j] for j in cands]
    event = "reid"
    if _boss_face is not None and face_feat is not None:         # A
        scored, noface = [], []
        for j in cands:
            f = face_feat(j)
            if f is not None:
                scored.append((face_similarity(_boss_face, f), j))
            else:
                noface.append(j)
        if scored:
            s, j = max(scored)
            state["reid_face"] = round(s, 3)
            if s >= REID_FACE_MIN:
                _boss_id = ids[j]
                seen(j)
                state.update(boss_id=_boss_id, event="reid_face")
                return j, state
        cands = []
    sims = [(cv2.compareHist(_boss_color, torso_color(img, boxes[j]), cv2.HISTCMP_CORREL), j) for j in cands]
    if sims:
        s, j = max(sims)
        state["reid_best"] = round(float(s), 2)
        if s >= REID_MIN_SIM:
            _boss_id = ids[j]
            seen(j)
            state.update(boss_id=_boss_id, event=event)
            return j, state
    state["lost"] = True
    if BOSS_TENTATIVE and world is not None and _boss_xy is not None:
        def from_last(j: int) -> float:                          # 実際のメートル
            return math.hypot((world[j][0] - _boss_xy[0]) * venue.M_X, (world[j][1] - _boss_xy[1]) * venue.M_Y)
        seen_now = [j for j in range(len(boxes)) if world[j] is not None and from_last(j) <= BOSS_TENTATIVE_R_M]
        rejected = {}

        def clearly_other(j: int) -> Optional[str]:          # 明らかに部長でない理由 (無ければ None)
            if _boss_face is not None and face_feat is not None:
                f = face_feat(j)
                if f is not None:
                    s = face_similarity(_boss_face, f)
                    return f"face {s:.3f}" if s < TENTATIVE_FACE_REJECT else None
                d = dists[j]
                if d is not None and d > 0 and focal_px(img.shape[1]) * FACE_W_M / d < REID_FACE_MIN_PX:
                    return f"too_far {d:.1f}m"
                return None
            s = cv2.compareHist(_boss_color, torso_color(img, boxes[j]), cv2.HISTCMP_CORREL)
            return f"color {s:.2f}" if s < TENTATIVE_COLOR_REJECT else None
        for j in seen_now:
            why = clearly_other(j)
            if why:
                rejected[j] = why
        seen_now = [j for j in seen_now if j not in rejected]
        if rejected:      # 番号 (追跡が無い人は添字) → 外した理由
            state["tentative_rejected"] = {str(ids[j] if ids[j] is not None else f"#{j}"): w for j, w in rejected.items()}
        if seen_now:
            state["tentative"] = True
            return min(seen_now, key=from_last), state
    return None, state


def _lap_ok() -> bool:
    try:
        import lap  # noqa: F401, PLC0415
        return True
    except ImportError:
        return False


def _load() -> bool:
    global _pose, _face, _fer, _err, _track
    if _pose is not None:
        return True
    try:
        from ultralytics import YOLO  # noqa: PLC0415
        _pose = YOLO(POSE_MODEL)
        _track = _lap_ok()
        _face = cv2.FaceDetectorYN.create(FACE_MODEL, "", (320, 320), 0.6, 0.3, 5000)
    except Exception as e:  # noqa: BLE001
        _err = f"{type(e).__name__}: {e}"
        _pose = None
        return False
    try:
        _fer = cv2.dnn.readNetFromONNX(FER_MODEL)
    except Exception as e:  # noqa: BLE001
        _fer = None
        print(f"[表情] {Path(FER_MODEL).name} を読めないので表情は出しません: {type(e).__name__}: {e}", flush=True)
    _load_sface()
    return True


def _load_sface() -> None:
    """SFace は無くても続ける (顔の照合なしで胴の色の照合に落ちる)。理由は status() と print に出す。"""
    global _rec, _rec_err
    try:
        _rec = cv2.FaceRecognizerSF.create(SFACE_MODEL, "")
        _rec_err = ""
    except Exception as e:  # noqa: BLE001
        _rec, _rec_err = None, f"{type(e).__name__}: {e}"
        print(f"[person_attrs] ⚠ 顔の照合 (SFace) を読めません — 胴の色で照合します: {_rec_err}", flush=True)


def status() -> dict:
    return {"loaded": _pose is not None, "error": _err, "tracking": _track,
            "face_reid": _rec is not None, "face_reid_error": _rec_err,
            "models": [Path(POSE_MODEL).name, Path(FACE_MODEL).name, Path(FER_MODEL).name, Path(SFACE_MODEL).name]}


def _pt(kp, i):
    x, y, c = kp[i]
    return (float(x), float(y)) if c >= KP_CONF else None


def shoulder_ratio(kp) -> Optional[float]:
    """両肩の見かけの幅 / 肩〜腰の高さ(符号付き。正対で +、背中で -)。腰が見えなければ None。"""
    ls, rs = _pt(kp, L_SH), _pt(kp, R_SH)
    lh, rh = _pt(kp, L_HIP), _pt(kp, R_HIP)
    if ls is None or rs is None or lh is None or rh is None:
        return None                       # 腰が見えないと肩幅の基準が無い
    torso = abs((lh[1] + rh[1]) / 2 - (ls[1] + rs[1]) / 2)
    if torso < 5:
        return None
    # 正対なら本人の左肩(ls)は画面の右 → dx > 0。背中を見せると dx < 0。
    return (ls[0] - rs[0]) / torso


def body_yaw_deg(kp, ratio: float = SHOULDER_RATIO) -> Optional[float]:
    """両肩と腰から体の向き。0 = カメラに正対、180 = 背中、+ = 画面の右を向く。
    ratio = その人が正対したときの shoulder_ratio(estimate では人ごとに見た最大値を使う)。"""
    r = shoulder_ratio(kp)
    if r is None:
        return None
    ls, rs = _pt(kp, L_SH), _pt(kp, R_SH)
    c = max(-1.0, min(1.0, r / ratio))
    ang = math.degrees(math.acos(c))     # 0..180
    mid_x = (ls[0] + rs[0]) / 2
    nose = _pt(kp, NOSE)
    if nose is not None:
        side = nose[0] - mid_x
    else:
        le, re_ = _pt(kp, L_EAR), _pt(kp, R_EAR)
        side = (le[0] - mid_x) if le else ((re_[0] - mid_x) if re_ else 0.0)
        if ang > 90:
            side = -side                  # 背中側では耳の見え方が鼻と逆
    return round(ang if side >= 0 else -ang, 1)


def head_yaw_deg(kp) -> Optional[float]:
    """鼻と耳から顔の向き。0 = カメラを見ている、+ = 画面の右を向く。鼻が見えなければ None。"""
    nose = _pt(kp, NOSE)
    le, re_ = _pt(kp, L_EAR), _pt(kp, R_EAR)
    if nose is None:
        return None
    if le is not None and re_ is not None:
        half = abs(le[0] - re_[0]) / 2
        if half < 2:
            return None
        t = (nose[0] - (le[0] + re_[0]) / 2) / half
        return round(math.degrees(math.asin(max(-1.0, min(1.0, t)))), 1)
    if le is not None:                    # 本人の左耳だけ見える = 顔は画面の左を向く
        return -ONE_EAR_DEG
    if re_ is not None:
        return ONE_EAR_DEG
    return None


def focal_px(w: int) -> float:
    from robot_adapter.user_detector import EGO_FOV_DEG  # noqa: PLC0415
    return (w / 2.0) / math.tan(math.radians(EGO_FOV_DEG / 2.0))


def ground_distance_m(kp, w: int, h: int) -> Optional[float]:
    """足首の点の見下ろし角とカメラの高さから、床の上の距離 [m]。CAM_HEIGHT_M 未設定・足首が写らない・
    見下ろし角が GROUND_MIN_DEG より浅いときは None。画素は正方形とみなし、縦の焦点距離も focal_px(w)。
    """
    if CAM_HEIGHT_M <= 0:
        return None
    ys = [p[1] for p in (_pt(kp, L_ANK), _pt(kp, R_ANK)) if p is not None]
    if not ys:
        return None
    ang = CAM_PITCH_DEG + math.degrees(math.atan((max(ys) - h / 2.0) / focal_px(w)))
    if ang < GROUND_MIN_DEG:
        return None
    return (CAM_HEIGHT_M - ANKLE_Z_M) / math.tan(math.radians(ang))


def distance_m(box, kp, w: int, h: int, face_w_px: Optional[float] = None) -> tuple[Optional[float], str]:
    """距離[m]と出どころ。顔の幅 → 足首の見下ろし角 → 全身が写った枠の高さ
    → 肩幅 の順に使う。実機の推測値 (画角 43°・高さ 1.35 m・水平) では足首が写るのは
    約 3.2 m より遠いとき ((1.35 − 0.08) / tan 21.65°) なので、2.5 m 以内のロックオンの距離はほぼ顔の幅から、顔が写らない近さでは肩幅から出る。
    枠が画面の上か下で切れると高さは実際より小さく出て遠すぎる値になるので使わない
。肩幅は体が横を向くと遠めに出る。
    """
    f_px = focal_px(w)
    if face_w_px and face_w_px >= 12:
        return round(FACE_W_M * f_px / face_w_px, 2), "face"
    g = ground_distance_m(kp, w, h)
    if g is not None:
        return round(g, 2), "ground"
    bh = box[3] - box[1]
    # 全身の高さは足首が写っているときだけ
    full_body = _pt(kp, L_ANK) is not None or _pt(kp, R_ANK) is not None
    if bh > 5 and box[1] > 2 and box[3] < h - 2 and full_body:
        return round(USER_HEIGHT_M * f_px / bh, 2), "height"
    ls, rs = _pt(kp, L_SH), _pt(kp, R_SH)
    if ls is not None and rs is not None and abs(ls[0] - rs[0]) > 5:
        return round(SHOULDER_M * f_px / abs(ls[0] - rs[0]), 2), "shoulder"
    if bh > 5:      # 切れた・脚の隠れた枠の高さ。実際より遠めに出るが、地図から人を消さないために出す
        return round(USER_HEIGHT_M * f_px / bh, 2), "box"
    return None, ""


# 顔の 5 点(YuNet: 両目・鼻先・口の両端)の標準的な 3D 位置 [mm]。x = 画面の右、y = 下、z = 頭の奥。
# ponytail: 平均的な顔の概数で、個人差は合わせていない。
_FACE_3D = np.array([[-30, -35, 30], [30, -35, 30], [0, 0, 0], [-25, 30, 25], [25, 30, 25]], np.float64)


def head_yaw_pnp(lm5, w: int, h: int, bearing_deg: float = 0.0) -> Optional[float]:
    """顔の 5 点から頭の向き(solvePnP)。0 = ロボットの方を向く、+ = 画面の右を向く。
    耳の見え方の ±70° の決め打ちより連続した値が出る。目と口は画面の左右で並べ直してから対応させる。"""
    p = np.asarray(lm5, np.float64).reshape(5, 2)
    eyes, mouth = p[0:2][np.argsort(p[0:2, 0])], p[3:5][np.argsort(p[3:5, 0])]
    img = np.vstack([eyes, p[2:3], mouth])
    f = focal_px(w)
    cam = np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1]], np.float64)
    ok, rvec, _ = cv2.solvePnP(_FACE_3D, img, cam, None, flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        return None
    fwd = cv2.Rodrigues(rvec)[0] @ np.array([0.0, 0.0, -1.0])     # 顔の正面の向き(カメラ座標)
    yaw_axis = math.degrees(math.atan2(fwd[0], -fwd[2]))           # カメラの光軸に対して
    # ロボットの方を向くと yaw_axis = -方位。地図は「ロボットの方 = 0」なので方位を足す
    return round(((yaw_axis + bearing_deg + 180) % 360) - 180, 1)


_EMO_MEAN, _EMO_STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


def _emotion(bgr_face) -> dict:
    """EmotiEffLib enet_b0_8_va_mtl: 顔の切り出し (RGB 224×224、ImageNet の平均と分散で正規化。前処理は
    EmotiEffLib facial_analysis.py の Onnx._preprocess を写した) → 出力 10 個。前の 8 個が表情、9 個目が快・不快
    (valence)、10 個目が覚醒 (arousal)。
    """
    rgb = cv2.cvtColor(cv2.resize(bgr_face, (224, 224)), cv2.COLOR_BGR2RGB)
    x = ((rgb / 255.0 - _EMO_MEAN) / _EMO_STD).transpose(2, 0, 1).astype(np.float32)[None]
    _fer.setInput(x)
    s = _fer.forward().reshape(-1).astype(np.float64)
    p = np.exp(s[:8] - s[:8].max())
    p /= p.sum()
    i = int(p.argmax())
    return {"label": FER_LABELS[i], "label_ja": FER_JA[FER_LABELS[i]], "prob": round(float(p[i]), 3),
            "probs": {FER_LABELS[k]: round(float(p[k]), 3) for k in range(len(FER_LABELS))},
            "valence": round(float(s[8]), 3), "arousal": round(float(s[9]), 3), "model": Path(FER_MODEL).name}


def detect_people(jpeg_b64: str) -> list:
    """1 枚の全員(追跡・ロックなし)。実機の対話プロセスが、位置推定サービスの決めた部長の方位に
    一番近い人を選ぶのに使う。
    戻り値の各要素は user_detector.detect_user と同じ形 + dist_m。
    注意: 同じプロセスで estimate(track) と混ぜない(track が付けたコールバックが predict にも効く)。
    """
    from robot_adapter.user_detector import _offset_deg  # noqa: PLC0415
    with _lock:
        if not _load():
            raise RuntimeError(_err)
        img = cv2.imdecode(np.frombuffer(base64.b64decode(jpeg_b64), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return []
        h, w = img.shape[:2]
        r = _pose.predict(img, verbose=False, conf=0.5)[0]
        if r.keypoints is None:
            return []
        out = []
        for j, b in enumerate(r.boxes.xyxy.cpu().numpy()):
            kp = r.keypoints.data[j].cpu().numpy()
            bb = [round(float(v), 1) for v in b]
            nose, ls, rs = _pt(kp, NOSE), _pt(kp, L_SH), _pt(kp, R_SH)
            cx = nose[0] if nose else ((ls[0] + rs[0]) / 2 if ls and rs else (bb[0] + bb[2]) / 2)
            out.append({"offset_deg": _offset_deg(cx, w), "bbox": bb, "conf": round(float(r.boxes.conf[j]), 3),
                        "h_frac": round((bb[3] - bb[1]) / h, 3), "img_w": int(w), "img_h": int(h),
                        "orient": None, "orient_conf": 0.0, "backend": "pose",
                        "dist_m": distance_m(bb, kp, w, h)[0]})
        return out


def _find_face(img, box):
    """人の枠の上半分を切り出して YuNet。小さければ 2 倍に拡大して探す。
    戻り値 (SFace の alignCrop に渡せる全画面の座標の 15 個の値, 顔の dict) か (None, None)。"""
    x1, y1, x2, y2 = [int(v) for v in box]
    y_mid = y1 + (y2 - y1) // 2
    crop = img[max(0, y1):max(y1 + 1, y_mid), max(0, x1):max(x1 + 1, x2)]
    if crop.size == 0:
        return None, None
    scale = 2.0 if crop.shape[0] < 200 else 1.0
    if scale != 1.0:
        crop = cv2.resize(crop, None, fx=scale, fy=scale)
    _face.setInputSize((crop.shape[1], crop.shape[0]))
    _, faces = _face.detect(crop)
    if faces is None or len(faces) == 0:
        return None, None
    f = faces[int(np.argmax(faces[:, -1]))].astype(np.float64)
    row = f.copy()
    row[:14] = f[:14] / scale
    # YuNet の 15 個: 枠 x, y, 幅, 高さ / 5 点の x, y ×5 / 信頼度。幅・高さ (添字 2, 3) には原点を足さない
    ox, oy = max(0, x1), max(0, y1)
    row[0] += ox
    row[1] += oy
    row[4:14:2] += ox
    row[5:14:2] += oy
    fx, fy, fw, fh = row[:4]
    face = {"bbox": [round(fx, 1), round(fy, 1), round(fx + fw, 1), round(fy + fh, 1)],
            "size_px": int(round(min(fw, fh))), "w_px": round(fw, 1), "conf": round(float(f[-1]), 3)}
    return row, face


def _face_feature(img, row):
    """顔の 15 個の値から SFace の特徴量 (128 次元)。SFace が無ければ None。"""
    if _rec is None or row is None:
        return None
    return _rec.feature(_rec.alignCrop(img, row.astype(np.float32).reshape(1, -1))).reshape(-1)


def smooth(p: dict, tid) -> None:
    """人 (追跡の番号 tid) の今回の値 p を記録に足し、距離・体の向きは直近 SMOOTH_N 回の中央値、
    頭の向きは直近 HEAD_SMOOTH_N 回の中央値に置き換える (1 枚ごとのばらつきを抑える)。"""
    hh = _hist.setdefault(tid, deque(maxlen=SMOOTH_N))
    hh.append((p["dist_m"], p["body_yaw_deg"], p["head_yaw_deg"], p["dist_src"]))
    face_d = [v[0] for v in hh if v[3] == "face" and v[0] is not None]
    if face_d:
        p["dist_m"], p["dist_src"] = round(float(np.median(face_d)), 2), "face"
    for k, key in enumerate(("dist_m", "body_yaw_deg", "head_yaw_deg")):
        if k == 0 and face_d:
            continue
        # ponytail: 角度の中央値は ±180° の境目(背中向き)で崩れる。背中を追うなら円周の平均にする
        vals = [v[k] for v in (list(hh)[-HEAD_SMOOTH_N:] if k == 2 else hh) if v[k] is not None]
        p[key] = round(float(np.median(vals)), 2 if k == 0 else 1) if vals and p[key] is not None else p[key]


def estimate(jpeg_b64: str, robot_pose: Optional[tuple] = None) -> dict:
    """1 枚から推定。人が居なければ {"found": False}。例外は外へ出さず error に書く。
    robot_pose = (x, y, yaw_deg) は人の床の位置 (案 B の位置の連続性) に使う。無ければカメラを原点に置く (yolo.bat)。"""
    with _lock:
        if not _load():
            return {"found": False, "error": _err}
        try:
            img = cv2.imdecode(np.frombuffer(base64.b64decode(jpeg_b64), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                return {"found": False, "error": "画像を読めません"}
            h, w = img.shape[:2]
            if _track:
                r = _pose.track(img, persist=True, tracker="bytetrack.yaml", verbose=False, conf=0.5)[0]
            else:
                r = _pose.predict(img, verbose=False, conf=0.5)[0]
            if r.keypoints is None or len(r.boxes) == 0:
                return {"found": False, "img_w": w, "img_h": h, "tracking": _track, "people": []}
            from robot_adapter.user_detector import _offset_deg  # noqa: PLC0415
            xyxy = r.boxes.xyxy.cpu().numpy()
            ids = r.boxes.id.int().tolist() if r.boxes.id is not None else [None] * len(xyxy)
            # 部長の決定 (ロックオン)。距離は前回の中央値(顔からの値を含む)、無ければ顔なしで出す
            pre_d = []
            for j in range(len(xyxy)):
                hh = _hist.get(ids[j]) if ids[j] is not None else None
                pre_d.append(hh[-1][0] if hh and hh[-1][0] is not None
                             else distance_m(xyxy[j].tolist(), r.keypoints.data[j].cpu().numpy(), w, h)[0])
            rx, ry, ryaw = robot_pose if robot_pose is not None else (0.0, 0.0, 0.0)
            pre_b, pre_f, pre_w = [], [], []
            for j in range(len(xyxy)):
                kpj = r.keypoints.data[j].cpu().numpy()
                bj = xyxy[j]
                nose_j, ls_j, rs_j = _pt(kpj, NOSE), _pt(kpj, L_SH), _pt(kpj, R_SH)
                cx = nose_j[0] if nose_j is not None else (
                    (ls_j[0] + rs_j[0]) / 2 if ls_j is not None and rs_j is not None else (bj[0] + bj[2]) / 2)
                b = _offset_deg(cx, w)
                pre_b.append(b)
                rh = _ratios.get(ids[j]) if ids[j] is not None else None
                by = body_yaw_deg(kpj, max(rh) if rh and len(rh) >= RATIO_MIN_N else SHOULDER_RATIO)
                hy = head_yaw_deg(kpj)
                fj = ((by is not None and abs(by) <= LOCK_FACING_DEG)
                      or (hy is not None and abs(hy) <= LOCK_FACING_DEG))
                if fj and LOCK_NEED_FACE:
                    fj = _find_face(img, bj)[0] is not None
                pre_f.append(fj)
                d = pre_d[j]
                a = math.radians(ryaw - b)          # 右 + の方位 → world の反時計回り +
                pre_w.append(None if d is None else (rx + venue.offset(d, a)[0], ry + venue.offset(d, a)[1]))
            feats: dict = {}

            def face_feat(j: int):
                if j not in feats:
                    feats[j] = _face_feature(img, _find_face(img, xyxy[j])[0]) if _rec is not None else None
                return feats[j]

            i, lock = choose_boss(img, [b.tolist() for b in xyxy], ids, pre_d, time.time(),
                                  bearings=pre_b, facing=pre_f, world=pre_w,
                                  face_feat=face_feat if _rec is not None else None)
            if i is None:       # ロックした部長が写っていない: ほかの人は部長にしない
                people = []
                for j in range(len(xyxy)):
                    bj = [round(float(v), 1) for v in xyxy[j]]
                    nose_j = _pt(r.keypoints.data[j].cpu().numpy(), NOSE)
                    cx = nose_j[0] if nose_j is not None else (bj[0] + bj[2]) / 2
                    people.append({"id": ids[j], "boss": False, "bbox": bj, "bearing_deg": round(_offset_deg(cx, w), 1),
                                   "dist_m": pre_d[j], "dist_src": "", "body_yaw_deg": None, "head_yaw_deg": None})
                return {"found": False, "lost": True, "img_w": w, "img_h": h, "tracking": _track,
                        "lock": lock, "people": people}
            # 顔(部長だけ): 人の枠の上半分を切り出して YuNet。小さければ 2 倍に拡大して探す。
            row, face = _find_face(img, xyxy[i])
            if face is not None:
                fx, fy = row[0], row[1]
                fw, fh = row[2], row[3]
                lm5 = row[4:14].reshape(5, 2)
                # 案 A: ロック中の部長の顔を覚える (一番大きく写った回)
                if lock.get("locked") and not lock.get("tentative") and face["size_px"] >= max(REID_FACE_MIN_PX, _boss_face_px):
                    if remember_boss_face(face_feat(i) if i in feats else _face_feature(img, row), face["size_px"]):
                        lock["face_remembered_px"] = face["size_px"]
            people = []
            for j in range(len(xyxy)):
                kpj = r.keypoints.data[j].cpu().numpy()
                bj = [round(float(v), 1) for v in xyxy[j]]
                # 方位: 顔の中心 → 鼻 → 両肩の中点 → 枠の中心。枠は近いと画面の端で切れて中心が画面の真ん中に寄る
                #
                nose_j, ls_j, rs_j = _pt(kpj, NOSE), _pt(kpj, L_SH), _pt(kpj, R_SH)
                if j == i and face is not None:
                    cx = (face["bbox"][0] + face["bbox"][2]) / 2
                elif nose_j is not None:
                    cx = nose_j[0]
                elif ls_j is not None and rs_j is not None:
                    cx = (ls_j[0] + rs_j[0]) / 2
                else:
                    cx = (bj[0] + bj[2]) / 2
                bearing = round(_offset_deg(cx, w), 1)
                # 体の向き: 肩幅比の基準を人ごとに合わせる(正対で見た最大値)。カメラの高さや体格で基準が変わるため
                ratio = SHOULDER_RATIO
                sr = shoulder_ratio(kpj)
                if ids[j] is not None and sr is not None:
                    hist = _ratios.setdefault(ids[j], deque(maxlen=60))
                    hist.append(abs(sr))
                    if len(hist) >= RATIO_MIN_N:
                        ratio = max(hist)
                if j == i and face is not None:
                    dist, src = distance_m(bj, kpj, w, h, face["w_px"])
                    head, head_src = head_yaw_pnp(lm5, w, h, bearing), "face5"
                else:
                    dist, src = distance_m(bj, kpj, w, h)
                    head, head_src = head_yaw_deg(kpj), "pose"
                p = {"id": ids[j], "boss": j == i, "bbox": bj, "bearing_deg": bearing,
                     "dist_m": dist, "dist_src": src, "body_yaw_deg": body_yaw_deg(kpj, ratio),
                     "head_yaw_deg": head, "head_src": head_src,
                     "head_profile": (_pt(kpj, L_EAR) is None) != (_pt(kpj, R_EAR) is None)}
                if ids[j] is not None:
                    smooth(p, ids[j])
                people.append(p)
            kp = r.keypoints.data[i].cpu().numpy()          # (17, 3) x, y, conf
            out = {"found": True, "img_w": w, "img_h": h, "bbox": people[i]["bbox"], "id": ids[i],
                   "conf": round(float(r.boxes.conf[i]), 3), "tracking": _track, "people": people,
                   "body_yaw_deg": people[i]["body_yaw_deg"], "head_yaw_deg": people[i]["head_yaw_deg"],
                   "kp_visible": int((kp[:, 2] >= KP_CONF).sum()), "face": face, "lock": lock}
            if face is not None and _fer is not None:
                gx1, gy1 = max(0, int(fx)), max(0, int(fy))
                gx2, gy2 = min(w, int(fx + fw)), min(h, int(fy + fh))
                if gx2 - gx1 >= 8 and gy2 - gy1 >= 8:
                    em = _emotion(img[gy1:gy2, gx1:gx2])
                    em["reliable"] = face["size_px"] >= FER_MIN_FACE_PX
                    out["emotion"] = em
            if "emotion" not in out and face is not None and _fer is None:
                out["emotion"] = {"label": None, "label_ja": "表情のモデルなし", "prob": 0.0, "probs": {},
                                  "reliable": False, "no_model": True}
            if "emotion" not in out:
                out["emotion"] = {"label": None, "label_ja": "顔が写らない", "prob": 0.0, "probs": {},
                                  "reliable": False, "no_face": True}
            return out
        except Exception as e:  # noqa: BLE001
            return {"found": False, "error": f"{type(e).__name__}: {e}"}
