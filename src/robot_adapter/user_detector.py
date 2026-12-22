"""機械的画像検知 — 一人称カメラのフレームから部長の水平位置を検出する。

役割分担:
- VLM(user_estimator): 位置 (x, y) の推定 = 「どこへ向くか」の主担当。
- 本モジュール: 正対の**仕上げ**。向き直った後のフレームで人物の画面内
  水平位置を検出し、中心からのずれを角度に換算して微修正に使う。
  LLM/VLM を使わない決定的な処理なので、無課金・低遅延・再現可能。

バックエンド(ROBOT_DETECT_BACKEND=auto|yolo|hog|off、既定 auto):
1. **YOLO** (ultralytics)。既定モデルは専用 `avatar_yolov8n.pt`(無ければ
   COCO の yolov8n.pt)。`ROBOT_YOLO_MODEL` で上書き。
2. **HOG** (OpenCV 内蔵の人物検出器) — 追加依存なし。
3. どちらも使えない環境では None を返し、VLM のみに縮退する。

環境変数:
  ROBOT_DETECT_CONF   YOLO の信頼度しきい値(既定 0.5)
  ROBOT_DETECT_MIN_H  検出枠の最小高さ(画像高に対する割合。YOLO 0.10 / HOG 0.15)

限界(正直に): 検出できたときだけ補正に使い、できなければ何もしない
(誤検出で明後日を向くより、VLM 推定のままの方が安全)。判定に使うのは
横方向のみで、距離は扱わない(それは VLM の仕事)。
"""
from __future__ import annotations

import base64
import math
import os
import threading
import time
from pathlib import Path
from typing import Optional

try:
    import cv2
    import numpy as np
    _CV2 = True
except Exception:  # noqa: BLE001  cv2 が無い環境(クライアント venv 等)
    _CV2 = False

EGO_FOV_DEG = float(os.environ.get("EGO_CAM_FOV_DEG") or 75.0)

_REPO_ROOT = Path(__file__).resolve().parents[2]
#: 部長アバター専用に微調整した YOLO(scripts/tools/train_avatar_yolo.py の成果物)
AVATAR_MODEL = _REPO_ROOT / "data" / "models" / "avatar_yolov8n.pt"
ORIENT_MODEL = _REPO_ROOT / "data" / "models" / "avatar_orient_yolov8n.pt"
ORIENT_NAMES = ("front", "back", "left", "right")
ORIENT_JA = {"front": "正面", "back": "後ろ", "left": "左横顔", "right": "右横顔"}

_BACKEND_PREF = os.environ.get("ROBOT_DETECT_BACKEND", "auto").lower()
_YOLO_MODEL = os.environ.get("ROBOT_YOLO_MODEL") or (
    str(ORIENT_MODEL) if ORIENT_MODEL.exists() else
    str(AVATAR_MODEL) if AVATAR_MODEL.exists() else "yolov8n.pt")
_YOLO_CONF = float(os.environ.get("ROBOT_DETECT_CONF", "0.5"))
_MIN_H_ENV = os.environ.get("ROBOT_DETECT_MIN_H")
_MIN_H_DEFAULT = {"yolo": 0.10, "hog": 0.15, "pose": 0.10}
#: 連続してこの回数推論に失敗したら HOG へ自動縮退する
_FAIL_SWITCH = 3
#: 例外の全文をログに出すのは最初のこの回数まで(以後は件数のみ)
_LOG_ERRORS = 3

_lock = threading.Lock()
_backend: Optional[str] = None   # 実際に使えたもの: "yolo" / "hog" / "off"
_yolo = None
_hog = None
_status: dict = {
    "backend": "off", "model": None, "reason": None,
    "calls": 0, "hits": 0, "errors": 0, "consecutive_errors": 0,
    "last_error": None, "init_at": None, "avatar_model": False,
    "orient": False,   # 向き 4 クラスモデルか
}


def _log(msg: str) -> None:
    print(f"[検知] {msg}", flush=True)


def _try_yolo() -> bool:
    """YOLO を読み込み、**実推論**まで通す(import 時ではなく推論時に落ちる
    依存(torchvision 等)をここで顕在化させる)。"""
    global _yolo
    os.environ.setdefault("YOLO_AUTOINSTALL", "False")  # venv への勝手な pip を禁止
    try:
        from ultralytics import YOLO  # noqa: PLC0415
        model = YOLO(_YOLO_MODEL)
        names = getattr(model, "names", {}) or {}
        vals = [str(v) for v in (names.values() if isinstance(names, dict) else names)]
        orient = len(vals) == 4 and set(vals) == set(ORIENT_NAMES)
        dummy = np.zeros((64, 64, 3), dtype=np.uint8)
        # 向きモデルはクラスで絞らない(classes=[0] だと front しか残らない)
        model.predict(dummy, classes=(None if orient else [0]), conf=_YOLO_CONF,
                      verbose=False, imgsz=64)
        _yolo = model
        _status["model"] = _YOLO_MODEL
        _status["orient"] = orient
        _status["avatar_model"] = os.path.abspath(_YOLO_MODEL) in (str(AVATAR_MODEL), str(ORIENT_MODEL))
        return True
    except Exception as e:  # noqa: BLE001
        _status["reason"] = f"YOLO 初期化失敗: {type(e).__name__}: {str(e)[:200]}"
        return False


def _try_hog() -> bool:
    global _hog
    if not _CV2:
        return False
    try:
        h = cv2.HOGDescriptor()
        h.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        _hog = h
        return True
    except Exception as e:  # noqa: BLE001
        _status["reason"] = f"HOG 初期化失敗: {e}"
        return False


def _init_backend() -> Optional[str]:
    """使えるバックエンドを一度だけ確定する(スレッド安全)。"""
    global _backend
    with _lock:
        if _backend is not None:
            return None if _backend == "off" else _backend
        _status["init_at"] = time.time()
        if _BACKEND_PREF == "off":
            _backend = "off"
            _status["reason"] = "ROBOT_DETECT_BACKEND=off"
            _log("機械的画像検知: 無効(ROBOT_DETECT_BACKEND=off)")
            return None
        if not _CV2:
            _backend = "off"
            _status["reason"] = "cv2 なし"
            _log("機械的画像検知は使えません(cv2 なし) — VLM のみ")
            return None
        if _BACKEND_PREF == "pose":
            from . import person_attrs  # noqa: PLC0415
            with person_attrs._lock:
                ok = person_attrs._load()
            if ok:
                _backend = "pose"
                _status["model"] = person_attrs.POSE_MODEL
                _log(f"機械的画像検知: 姿勢モデル ({person_attrs.POSE_MODEL}、実際の人。部長はロックオン)")
            else:
                _backend = "off"
                _status["reason"] = f"姿勢モデルを読めません: {person_attrs._err}"
                _log(f"機械的画像検知は使えません({_status['reason']})")
            _status["backend"] = _backend
            return None if _backend == "off" else _backend
        if _BACKEND_PREF in ("auto", "yolo") and _try_yolo():
            _backend = "yolo"
            kind = (("部長アバター専用モデル・向き4クラス(正面/後ろ/左横顔/右横顔)" if _status["orient"]
                     else "部長アバター専用モデル") if _status["avatar_model"]
                    else "COCO 汎用モデル(CG アバターは検出できない)")
            _log(f"機械的画像検知: YOLO ({_YOLO_MODEL}, {kind}, conf≥{_YOLO_CONF}) — ウォームアップ推論 OK")
        else:
            if _BACKEND_PREF in ("auto", "yolo"):
                _log(f"{_status['reason']} — " + ("HOG へ縮退します" if _BACKEND_PREF == "auto" else "検知は無効"))
            if _BACKEND_PREF in ("auto", "hog") and _try_hog():
                _backend = "hog"
                _log("機械的画像検知: HOG (合成データで recall 0.82 / 誤検出 0.12。YOLO 専用モデルより弱い)")
            else:
                _backend = "off"
                _log(f"機械的画像検知は使えません({_status['reason']}) — VLM のみ")
        _status["backend"] = _backend
        return None if _backend == "off" else _backend


def _switch_to_hog(why: str) -> None:
    """推論が連続失敗したとき YOLO → HOG へ落とす。"""
    global _backend
    with _lock:
        if _backend != "yolo":
            return
        if _try_hog():
            _backend = "hog"
            _log(f"YOLO 推論が連続失敗({why}) — HOG へ縮退します")
        else:
            _backend = "off"
            _log(f"YOLO 推論が連続失敗({why}) — 検知を無効化します")
        _status["backend"] = _backend


def available() -> bool:
    return _init_backend() is not None


def backend() -> str:
    return _init_backend() or "off"


def status() -> dict:
    """起動ログ・セッションレポート用の現況(コピー)。"""
    _init_backend()
    return dict(_status)


def _offset_deg(cx: float, w_img: int) -> float:
    """画面中心からの水平ずれ[px] → 角度[度](ピンホール。右が正)。"""
    half_tan = math.tan(math.radians(EGO_FOV_DEG / 2.0))
    return math.degrees(math.atan((cx - w_img / 2.0) / (w_img / 2.0) * half_tan))


def detect_user(jpeg_b64: str, min_height_frac: Optional[float] = None) -> Optional[dict]:
    """フレーム内の部長を検出する。

    戻り値: {"offset_deg", "bbox": [x1,y1,x2,y2], "conf", "h_frac", "backend"}
    (検出できなければ None)。offset_deg は右が正。複数検出時は最も大きい
    (=近い)ものを採る。min_height_frac 未満の高さの枠は遠景ノイズとして捨てる。
    """
    b = _init_backend()
    if b is None:
        return None
    if min_height_frac is None:
        min_height_frac = float(_MIN_H_ENV) if _MIN_H_ENV else _MIN_H_DEFAULT[b]
    _status["calls"] += 1
    if b == "pose":     # 全員から枠が一番高い人。部長の選び直しは呼び出し側(対話の _detect_boss)
        try:
            from . import person_attrs  # noqa: PLC0415
            ppl = [p for p in person_attrs.detect_people(jpeg_b64) if p["h_frac"] >= min_height_frac]
        except Exception as e:  # noqa: BLE001
            _status["errors"] += 1
            _status["last_error"] = f"{type(e).__name__}: {str(e)[:200]}"
            if _status["errors"] <= _LOG_ERRORS:
                _log(f"推論失敗 #{_status['errors']} (pose): {_status['last_error']}")
            return None
        if not ppl:
            return None
        _status["hits"] += 1
        return max(ppl, key=lambda p: p["h_frac"])
    try:
        buf = np.frombuffer(base64.b64decode(jpeg_b64), dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            return None
        h_img, w_img = img.shape[:2]
        best = None  # (cx, h, bbox, conf)
        orient: Optional[str] = None
        orient_conf = 0.0
        if b == "yolo":
            is_orient = bool(_status.get("orient"))
            res = _yolo.predict(img, classes=(None if is_orient else [0]),
                                conf=_YOLO_CONF, verbose=False)
            for r in res:
                for box in r.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    h = y2 - y1
                    if h < h_img * min_height_frac:
                        continue
                    if best is None or h > best[1]:
                        best = ((x1 + x2) / 2.0, h, [x1, y1, x2, y2], float(box.conf[0]))
                        if is_orient:
                            orient = str(_yolo.names[int(box.cls[0])])
                            orient_conf = float(box.conf[0])
        else:  # hog
            rects, weights = _hog.detectMultiScale(
                img, winStride=(8, 8), padding=(8, 8), scale=1.05)
            for (x, y, w, h), wt in zip(rects, np.ravel(weights) if len(rects) else []):
                if h < h_img * min_height_frac:
                    continue
                if best is None or h > best[1]:
                    best = (x + w / 2.0, float(h), [float(x), float(y), float(x + w), float(y + h)], float(wt))
        _status["consecutive_errors"] = 0
        if best is None:
            return None
        _status["hits"] += 1
        return {"offset_deg": _offset_deg(best[0], w_img),
                "bbox": [round(v, 1) for v in best[2]],
                "conf": round(best[3], 3),
                "h_frac": round(best[1] / h_img, 3),
                "img_w": int(w_img), "img_h": int(h_img),   # WebUI の枠描画用
                # 向き 4 クラス(front/back/left/right)。1 クラスモデル・HOG では None
                "orient": orient, "orient_conf": round(orient_conf, 3),
                "backend": b}
    except Exception as e:  # noqa: BLE001  検知の失敗で対話を壊さない — が、黙らない
        _status["errors"] += 1
        _status["consecutive_errors"] += 1
        _status["last_error"] = f"{type(e).__name__}: {str(e)[:200]}"
        if _status["errors"] <= _LOG_ERRORS:
            _log(f"推論失敗 #{_status['errors']} ({b}): {_status['last_error']}")
        elif _status["errors"] == _LOG_ERRORS + 1:
            _log("推論失敗が続いています(以後は件数のみ記録。status() で確認)")
        if _status["consecutive_errors"] >= _FAIL_SWITCH:
            _switch_to_hog(_status["last_error"])
            _status["consecutive_errors"] = 0
        return None


def detect_user_offset_deg(jpeg_b64: str,
                           min_height_frac: Optional[float] = None) -> Optional[float]:
    """互換 API: 画面中心からの水平ずれ[度](右が正)。検出できなければ None。"""
    d = detect_user(jpeg_b64, min_height_frac)
    return None if d is None else d["offset_deg"]
