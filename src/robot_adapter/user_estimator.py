#!/usr/bin/env python3
"""user_estimator — 一人称カメラ(ego_view)の映像から **部長の位置** を推定する。

## なぜ要るか

公式配布物 `src/user_avatar/api.py` の `UserModel.pose()` は
`DSLC8_ORGANIZER=1` でなければ `RuntimeError` を投げる。門はシミュレータ側に
あり、参加者が手元の環境変数を立てても破れない(同ファイルのコメントに明記)。
店舗俯瞰 `store_view` も主催者環境でしか配信されない。**部長の絶対位置は API
では取れない、というのが競技設計**であって不具合ではない。

## 推定の流れ

    ego_view の JPEG ─┐
                      ├→ VLM(小さい JSON を返させる) → bearing_deg / distance_m / confidence
    r.position() ─────┘                                        │
                                                               ↓
        world:  ux = rx + d·cos(yaw + bearing) ,  uy = ry + d·sin(yaw + bearing)
        user_yaw = 部長→ロボット の方位(= 部長はロボットを見ている、という仮定)

`bearing_deg` は **画像中心からの左右のズレ**(左が正、右が負)で、ロボットの
正面が 0°。ego_view は fovy=80° の正方形画像なので画面端が ±40° にあたる。
この換算はプロンプトで VLM に教える。

## 精度について — 過大評価しないこと

これは測距ではない。VLM が「人の見かけの大きさ」から距離を当てているだけで、
誤差は数十cm 〜 1m 級になり得る。だから

* 結果には常に `confidence` と `age` が付き、`snapshot()` は自信が無ければ
  `None` を返す(既存の消費側はすべて None チェック済み)。
* `_spatial_summary()` が LLM に渡す文言では「カメラ映像からの推定」と明示し、
  位置センサー実測であるかのように書かない。
* WebUI へも `user_source="vision"` / `user_conf` / `user_age` を添えて出し、
  推定であることが画面に出せるようにする(pose_publisher.py)。

## 使い方

    est = UserPositionEstimator(camera, pose_fn=lambda: adapter.robot().position())
    est.start()
    ...
    snap = est.snapshot()      # None または {"x","y","yaw","confidence","age",...}

`camera` は `CameraFrameSubscriber` 互換(= `get_latest_b64()` を持つ)。
`pose_fn` は `{"x","y","yaw_deg"}` を返す callable。
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
import urllib.request
from typing import Callable, Optional

from . import mjlab_adapter as adapter
from . import venue

# ── 設定(定数。環境変数で上書きできる) ────────────────────────
#: 視覚推定に使うモデル。対話本体(Realtime)とは別枠の**安い・速い**モデルを使う。
#: 既存の _analyze_scene() と同じ chat/completions + image_url の口を叩く。
USER_VLM_MODEL = os.environ.get("USER_VLM_MODEL", "gpt-5.4-mini")
#: 推定周期[秒]。対話ループを塞がないよう専用スレッドで回す。
ESTIMATE_INTERVAL_S = float(os.environ.get("USER_VLM_INTERVAL", "2.0"))
#: 1 回の API 呼び出しのタイムアウト[秒]。
ESTIMATE_TIMEOUT_S = 8.0
#: これより古い推定は「無い」ものとして扱う(snapshot() が None を返す)。
ESTIMATE_STALE_S = 8.0
#: 体の向きはこの confidence 未満なら採用せず、従来の仮定に落とす。
MIN_BODY_YAW_CONFIDENCE = 0.45

#: この confidence 未満の回答は採用しない。
MIN_CONFIDENCE = 0.35
#: 推定の相手。"sim" = シミュレータの CG 人型 / "real" = 実機（実在の人間）。
#: **実機ではここを real にしないと検出できない**。見た目の記述も実寸も別物で、
#: sim 用の文面（青い胴・ベージュの球の頭）を実物の人間に当てると visible=false に
#: なり続ける。scripts/core/run_realrobot.sh が real を立てる。
USER_VLM_TARGET = (os.environ.get("USER_VLM_TARGET") or "sim").strip().lower()
_IS_REAL = USER_VLM_TARGET == "real"

EGO_CAMERA_FOV_DEG = float(os.environ.get("EGO_CAM_FOV_DEG") or 75.0)
#: 部長の全高[m]と頭の直径[m]。距離はこの 2 つからの逆算なので、間違えると距離も外れる。
#: sim: guest_human.xml を stand_h=0.8473 で描いたときの実測（全高 1.56m / 頭 0.2024m）。
#: real: 成人の標準値。実際の担当者の身長が分かっていれば USER_HEIGHT_M で上書きする。
#: ちなみにロボット(G1)は機体上端 1.22m / ego_view カメラ 1.19m なので、
#: **部長の方が高いのが正しい**（実物の G1 1.32m と成人 1.7m の比とほぼ同じ）。
USER_HEIGHT_M = float(os.environ.get("USER_HEIGHT_M") or (1.70 if _IS_REAL else 1.56))
USER_HEAD_DIAMETER_M = float(os.environ.get("USER_HEAD_DIAMETER_M")
                             or (0.23 if _IS_REAL else 0.2024))
#: ego_view の 1 辺のピクセル数(ego_camera.py の --size 既定)。方位の換算に使う。
EGO_IMAGE_PX = 512.0
#: 距離 1m にある高さ 1m の物体が何ピクセルに見えるか。
#: H[m] の物体は距離 d[m] で H * _PX_PER_M / d ピクセル。
_PX_PER_M = EGO_IMAGE_PX / (2.0 * math.tan(math.radians(EGO_CAMERA_FOV_DEG / 2.0)))
#: 部長の移動速度の上限[m/s]。これを超える飛びは誤検出として捨てる。
MAX_USER_SPEED_MPS = 2.0
USER_EST_BACKEND = (os.environ.get("ROBOT_USER_EST_BACKEND") or "auto").strip().lower()
#: yolo の推定周期[秒](VLM の 2.0 秒より細かく回せる)。
YOLO_ESTIMATE_INTERVAL_S = float(os.environ.get("ROBOT_USER_EST_INTERVAL", "0.5"))
#: yolo のとき、この秒数までは最後に見た位置を有効とみなす(VLM は 8 秒)。
#: 部長は瞬間移動しないので、旋回で画角から外れても位置の記憶は保つ。
#: 消費側(アイドル正対・_face_user)はこの値が None になると何もしなくなる。
YOLO_ESTIMATE_STALE_S = float(os.environ.get("ROBOT_USER_EST_STALE_S", "45"))
HOLD_LAST = (os.environ.get("ROBOT_USER_EST_HOLD") or "1").strip().lower() not in ("0", "false", "no")
#: YOLO 枠の高さ[px]から距離を出すときの部長の見かけ全高[m]。
#: simhost の合成データ(avatar_ds2, 433 枚, 距離 0.6〜7.9m)でマスク枠と真の距離から
#: 逆算した中央値 1.733(p10 1.58 / p90 1.97、腕脚の開きで変わる)。この値での
#: 距離の相対誤差は中央値 5.5% / p90 15%。USER_HEIGHT_M(1.56)は VLM 用のまま残す。
YOLO_APPARENT_HEIGHT_M = float(os.environ.get("ROBOT_USER_YOLO_HEIGHT_M", "1.733"))
#: 枠が画像の上下端に掛かる(=近すぎて全身が入らない)ときは幅から出す。
#: 同じデータで中央値 0.554(p10 0.41 / p90 0.78 — 高さよりずっと粗い)。
YOLO_APPARENT_WIDTH_M = float(os.environ.get("ROBOT_USER_YOLO_WIDTH_M", "0.554"))
#: 向き 4 クラス(avatar_orient_yolov8n.pt)→ 体の向き。部長→ロボットの方位 φ に足す角度。
#: front: 顔がこちら = φ / back: 後頭部 = φ+180 / left: 部長の左頬がこちら(部長の前方は
#: 画面左) = φ-90 / right: 右頬がこちら = φ+90。
ORIENT_YAW_OFFSET_DEG = {"front": 0.0, "back": 180.0, "left": -90.0, "right": 90.0}
ORIENT_JA = {"front": "正面", "back": "後ろ", "left": "左横顔", "right": "右横顔"}
#: 向きの多数決の窓[秒]と、採用する最低信頼度(未満なら従来の「ロボットを見ている」仮定)。
ORIENT_VOTE_WINDOW_S = float(os.environ.get("ROBOT_USER_ORIENT_WINDOW_S", "3.0"))
ORIENT_MIN_CONFIDENCE = float(os.environ.get("ROBOT_USER_ORIENT_MIN_CONF", "0.4"))
#: 見かけの距離の許容範囲[m]。店の長手は 10m 弱。
MIN_DISTANCE_M, MAX_DISTANCE_M = 0.4, 9.0
#: 台帳へ記帳する 1 回あたりの見積りトークン数(画像 low detail + 短い JSON)。
_EST_TOK_IN, _EST_TOK_OUT = 900, 60

_LOG_PREFIX = "[UserEst]"


def _log(msg: str) -> None:
    print(f"{_LOG_PREFIX} {msg}", flush=True)


# ── VLM へ渡す指示 ────────────────────────────────────────────
# 散文ではなく **小さな JSON** を返させる。response_format=json_object で縛る。
_INTRO_SIM = (
    "これは 3DCG の店内シーンを、店内を歩くロボットの目の高さから撮った画像です。\n"
    "**青い胴体と青い脚、ベージュ色の球形の頭を持つ人型オブジェクト**（店内に 1 体だけ）が"
    "写っているかを判定し、写っていれば位置を答えてください。以下これを「対象」と呼びます。"
    "人間かどうかの判断は要りません — その形のオブジェクトが見えれば visible=true です。\n"
)
_INTRO_REAL = (
    "これは店内を歩くロボットの一人称カメラ（目の高さ 約1.2m）で撮った実写画像です。\n"
    "画像に写っている**人**を探してください。これを「対象」と呼びます。複数写っている"
    "場合は、**最も大きく写っている（=最も近い）1 人**について答えてください。"
    "全身が写っていなくても、上半身や脚だけでも人と分かれば visible=true です。\n"
)

_PROMPT = (
    (_INTRO_REAL if _IS_REAL else _INTRO_SIM) +
    "水平画角は {fov:.0f}° で、画像の左端が +{half:.0f}°、中央が 0°、右端が -{half:.0f}° です"
    "(左が正)。対象の身長は約 {uh:.2f}m、頭の幅は約 {ud:.2f}m です。\n"
    "次の JSON だけを返してください。説明文は書かないでください。\n"
    '{{"visible": true/false, "center_x_px": 数値, "distance_m": 数値, "body_yaw_deg": 数値, "body_yaw_confidence": 0.0〜1.0, "confidence": 0.0〜1.0}}\n'
    "- visible: 対象が画像内に見えているか。見えていなければ false にして"
    "他のフィールドは 0 にしてください。\n"
    "- center_x_px: 対象の体の中心の**横位置をピクセルで**。画像の幅は {width:.0f}px で、"
    "**0 が左端、{half_px:.0f} が中央、{width:.0f} が右端**です。角度に直す必要はありません。\n"
    "- body_yaw_deg: 対象の**体が向いている方向**を、カメラ(あなた)から見た相対角[度]で。"
    "0=こちらに正対(顔と胸が見えている)、180=完全に背中を向けている、"
    "+90=部長から見て左を向いている(あなたには右向きの横顔が見える)、-90=その逆。"
    "肩の線と顔の向きから判断してください。\n"
    "- body_yaw_confidence: body_yaw_deg にどれだけ自信があるか。後ろ姿・逆光・"
    "小さくしか写っていないなど判別しづらい場合は低くしてください。\n"
    "- distance_m: カメラから対象までのおおよその距離[m]。**画面上の大きさから計算**して"
    "ください。距離 d[m] のとき、対象の全高は およそ {full_px:.0f}/d px、"
    "頭は およそ {head_px:.0f}/d px に見えます。つまり 頭の幅が {head_px:.0f}px なら約 1m、"
    "{head2:.0f}px なら約 2m、{head3:.0f}px なら約 3m、{head5:.0f}px なら約 5m です。"
    "足先が画面下で切れていても、頭の大きさからは距離を出せます。\n"
    "- confidence: 上の2つの数値にどれだけ自信があるか。対象が見切れている・"
    "ぼやけている・小さすぎる場合は低くしてください。"
).format(fov=EGO_CAMERA_FOV_DEG, half=EGO_CAMERA_FOV_DEG / 2.0,
           width=EGO_IMAGE_PX, half_px=EGO_IMAGE_PX / 2.0,
           uh=USER_HEIGHT_M, ud=USER_HEAD_DIAMETER_M,
           full_px=_PX_PER_M * USER_HEIGHT_M, head_px=_PX_PER_M * USER_HEAD_DIAMETER_M,
           head2=_PX_PER_M * USER_HEAD_DIAMETER_M / 2.0,
           head3=_PX_PER_M * USER_HEAD_DIAMETER_M / 3.0,
           head5=_PX_PER_M * USER_HEAD_DIAMETER_M / 5.0)


# ── 純関数: 方位+距離+ロボット姿勢 → world 座標 ────────────────

_frame_log_state = {"t": 0.0, "warned": False}


def log_frame(b64: str, r: dict, rx: float, ry: float, ryaw: float) -> None:
    d = os.environ.get("ROBOT_FRAME_LOG_DIR") or ""
    if not d:
        return
    now = time.time()
    if now - _frame_log_state["t"] < float(os.environ.get("ROBOT_FRAME_LOG_S") or 1.0):
        return
    _frame_log_state["t"] = now
    try:
        import base64  # noqa: PLC0415
        from . import person_attrs as pa  # noqa: PLC0415
        from . import user_detector  # noqa: PLC0415
        os.makedirs(d, exist_ok=True)
        name = time.strftime("%Y%m%d_%H%M%S", time.localtime(now)) + f"_{int(now * 1000) % 1000:03d}.jpg"
        with open(os.path.join(d, name), "wb") as f:
            f.write(base64.b64decode(b64))
        row = {"ts": round(now, 3), "file": name, "robot": {"x": rx, "y": ry, "yaw_deg": ryaw},
               "params": {"fov_deg": user_detector.EGO_FOV_DEG, "face_w_m": pa.FACE_W_M,
                          "cam_height_m": pa.CAM_HEIGHT_M, "cam_pitch_deg": pa.CAM_PITCH_DEG},
               "result": r}
        with open(os.path.join(d, "frames.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    except Exception as e:  # noqa: BLE001  保存に失敗しても推定は続ける
        if not _frame_log_state["warned"]:
            _frame_log_state["warned"] = True
            _log(f"⚠ 画像の保存に失敗しました(推定は続けます): {type(e).__name__}: {e}")


def body_yaw_to_world(robot_yaw_deg: float, bearing_deg: float,
                      body_yaw_deg: float) -> float:
    """VLM が答えた「カメラから見た相対的な体の向き」を world yaw [rad] へ直す。

    `body_yaw_deg` は 0=こちらに正対 / 180=背中 / +90=部長から見て左向き。
    正対(0) のとき部長は「部長→ロボット」の方位を向いているので、それを基準に
    `body_yaw_deg` だけ回した向きが world での体の向きになる。
    """
    to_robot_deg = robot_yaw_deg + bearing_deg + 180.0   # 部長→ロボット の world 方位
    return math.radians(to_robot_deg + body_yaw_deg)


def bearing_to_world(robot_x: float, robot_y: float, robot_yaw_deg: float,
                     bearing_deg: float, distance_m: float) -> tuple:
    """ロボット姿勢と、その正面基準の方位・距離から部長の world 座標を求める。

    world の向きは 0°=+x(店奥方向) / 90°=+y(陳列棚側)。`bearing_deg` は画像
    中心からの左右のズレで、**左(=反時計回り, +yaw 方向)が正**。

    戻り値は ``(user_x, user_y, user_yaw_rad)``。`user_yaw` は「部長は
    ロボットの方を見ている」という仮定で、部長→ロボットの方位を入れる
    (真の体の向きは映像だけからは決められない — ここは推定の一番弱いところ)。
    """
    world_deg = robot_yaw_deg + bearing_deg
    rad = math.radians(world_deg)
    ux = robot_x + venue.offset(distance_m, rad)[0]
    uy = robot_y + venue.offset(distance_m, rad)[1]
    # 部長→ロボット の方位 = いま求めた方位の裏返し (実際の向きなのでラベルの差からは求めない)
    user_yaw = math.atan2(-math.sin(rad), -math.cos(rad))
    return ux, uy, user_yaw


def is_plausible_step(prev: Optional[tuple], new_xy: tuple, dt: float) -> bool:
    """前回の推定 `prev=(x, y)` から `dt` 秒で `new_xy` へ動けるか(飛び検出)。

    人の歩行は速くても 2m/s 程度。VLM が別の物体を人と誤認したときは数 m 単位で
    飛ぶので、そこで弾く。`prev` が無い(初回)なら常に True。"""
    if prev is None:
        return True
    if dt <= 0.0:
        return True
    moved = math.hypot(new_xy[0] - prev[0], new_xy[1] - prev[1])
    # 待ち時間が長いほど許容も広がる。最低 1.0m は認める(推定自体の揺れの分)。
    return moved <= max(1.0, MAX_USER_SPEED_MPS * dt)


def clamp_to_store(x: float, y: float) -> tuple:
    """推定点を店内の歩ける領域へ寄せる(適配層の判定をそのまま使う)。

    部長は玄関にも立てるが、そこまで場合分けすると「什器の中に部長がいる」
    推定を通してしまう。ここでは適配層の `is_legal()` / `snap_to_legal()` に
    一本化し、外れたら最寄りの合法点へ寄せる(寄せたことは adapter がログに出す)。
    """
    if adapter.is_legal(x, y):
        return float(x), float(y)
    return adapter.snap_to_legal(x, y)


# ── 推定器本体 ────────────────────────────────────────────────

class UserPositionEstimator:
    """ego_view + `Robot.position()` から部長の world 座標を推定し続けるスレッド。

    * `ESTIMATE_INTERVAL_S` 周期の専用スレッドで動く。asyncio ループには一切
      触れないので Realtime セッションを塞がない。
    * `snapshot()` は自信のある最新推定か `None`。`None` のとき既存の消費側は
      すべて縮退動作する(元から user_x is None を見ている)。
    """

    def __init__(self, camera, pose_fn: Callable[[], dict],
                 interval_s: float = ESTIMATE_INTERVAL_S,
                 api_key: Optional[str] = None):
        self._camera = camera
        self._pose_fn = pose_fn
        self._interval = float(interval_s)
        self._api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._last: Optional[dict] = None     # 直近の「採用した」推定
        self._calls = 0                       # API 呼び出し回数(台帳用)
        self._fail_streak = 0
        self._last_error: str = ""
        # 「今なぜ推定が出ていないのか」を外から見えるようにする。
        # 静かに return するだけだと、死んでいるのか見えていないだけなのか
        # 区別が付かない。
        self._state = "starting"
        self._state_detail = "起動直後"
        self._backend = "vlm"
        self._stale_s = ESTIMATE_STALE_S
        self._orient_votes: list = []     # [(ts, orient, conf)] 向きの多数決用

    def _resolve_backend(self) -> str:
        """auto なら user_detector(YOLO)が使えるか実際に確かめて決める。"""
        if USER_EST_BACKEND == "vlm":
            return "vlm"
        try:
            from . import user_detector  # noqa: PLC0415
            if user_detector.available() and user_detector.backend() in ("yolo", "pose"):
                return "yolo"       # pose(実機の姿勢モデル)も枠からの推定なので同じ道。_tick_yolo で分ける
            reason = user_detector.status().get("reason") or user_detector.backend()
        except Exception as e:  # noqa: BLE001
            reason = str(e)
        if USER_EST_BACKEND == "yolo":
            _log(f"⚠ ROBOT_USER_EST_BACKEND=yolo だが YOLO が使えない({reason}) — 推定は行いません")
            return "off"
        if (os.environ.get("ROBOT_USER_EST_ALLOW_VLM") or "").strip().lower() in ("1", "true", "yes"):
            _log(f"YOLO が使えない({reason}) — ROBOT_USER_EST_ALLOW_VLM=1 なので VLM 推定に縮退します")
            return "vlm"
        _log(f"⚠ YOLO が使えない({reason}) — VLM には縮退しません(位置は None のまま)。"
             f" 検知環境(torchvision / _bz2 スタブ / avatar_yolov8n.pt)を直してください")
        return "off"

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def model_name(self) -> str:
        if self._backend == "yolo":
            try:
                from . import user_detector  # noqa: PLC0415
                return "yolo:" + os.path.basename(str(user_detector.status().get("model") or "?"))
            except Exception:  # noqa: BLE001
                return "yolo"
        return USER_VLM_MODEL

    def _set_state(self, state: str, detail: str) -> None:
        with self._lock:
            self._state, self._state_detail = state, detail

    def status(self) -> dict:
        """推定器の生死と、直近に推定が出なかった理由。"""
        with self._lock:
            return {"state": self._state, "detail": self._state_detail,
                    "calls": self._calls, "fail_streak": self._fail_streak,
                    "last_error": self._last_error}

    # ── 起動/停止 ─────────────────────────────────────────
    def start(self):
        if self._camera is None:
            _log("カメラが無いので部長の位置推定は行いません(位置は None のままです)")
            return
        self._backend = self._resolve_backend()
        if self._backend == "off":
            self._set_state("error", "YOLO が使えず ROBOT_USER_EST_BACKEND=yolo 指定のため停止")
            return
        if self._backend == "yolo":
            # 引数で VLM 周期(2.0)を渡されていても、yolo は自分の周期で回す
            if abs(self._interval - ESTIMATE_INTERVAL_S) < 1e-9:
                self._interval = YOLO_ESTIMATE_INTERVAL_S
            self._stale_s = YOLO_ESTIMATE_STALE_S
        elif not self._api_key:
            _log("OPENAI_API_KEY が無いので部長の位置推定は行いません")
            return
        self._thread = threading.Thread(target=self._run, daemon=True, name="user-est")
        self._thread.start()
        if self._backend == "yolo":
            _log(f"部長の位置推定を開始しました "
                 f"(YOLO {self.model_name}, {self._interval:.1f}秒ごと, ego_view, "
                 f"画角={EGO_CAMERA_FOV_DEG:.0f}°, 見かけ全高={YOLO_APPARENT_HEIGHT_M:.2f}m, "
                 f"記憶={self._stale_s:.0f}秒。VLM は呼びません)")
        else:
            _log(f"部長の位置推定を開始しました "
                 f"(model={USER_VLM_MODEL}, {self._interval:.1f}秒ごと, ego_view, "
                 f"対象={'実機の人' if _IS_REAL else 'sim の CG 人型'}, "
                 f"画角={EGO_CAMERA_FOV_DEG:.0f}°, 身長={USER_HEIGHT_M:.2f}m)")

    def stop(self):
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._log_usage()

    # ── 読み出し ──────────────────────────────────────────
    def snapshot(self) -> Optional[dict]:
        """自信のある最新推定 or None。

        返す dict: ``{"x","y","yaw","confidence","age","distance_m","bearing_deg"}``
        (`yaw` は rad、`age` は推定してからの経過秒)。"""
        with self._lock:
            last = dict(self._last) if self._last else None
        if last is None:
            return None
        age = time.time() - last["ts"]
        if age > self._stale_s and not HOLD_LAST:
            return None
        last["age"] = age
        return last

    def rejected_yaws(self, max_age: float = 1.5) -> list:
        """直近の枚で仮の部長の候補から外した人の world 方位 [deg]。古ければ空。"""
        with self._lock:
            t, yaws = getattr(self, "_rejected", (0.0, []))
        return list(yaws) if time.time() - t <= max_age else []

    @property
    def last_error(self) -> str:
        return self._last_error

    # ── ループ ────────────────────────────────────────────
    def _run(self):
        while not self._stop.is_set():
            try:
                self._tick()
            except Exception as e:  # noqa: BLE001  推定が落ちても対話は続ける
                self._last_error = str(e)
                self._set_state("error", f"推定ループのエラー: {e}")
                _log(f"推定ループのエラー(継続します): {e}")
            self._stop.wait(self._interval)

    def _tick(self):
        b64 = self._camera.get_latest_b64()
        if b64 is None:
            # 映像未受信(起動直後は 8〜10 秒来ない)
            self._set_state("no_frame", "一人称カメラの映像がまだ届いていません")
            return
        try:
            pose = self._pose_fn() or {}
            rx, ry = float(pose["x"]), float(pose["y"])
            ryaw = float(pose["yaw_deg"])
        except Exception as e:          # noqa: BLE001  テレメトリ瞬断
            self._last_error = f"ロボット姿勢が取れません: {e}"
            self._set_state("no_pose", f"ロボットの位置が取れません: {e}")
            return

        if self._backend == "yolo":
            self._tick_yolo(b64, rx, ry, ryaw)
            return

        ans = self._ask_vlm(b64)
        if ans is None:
            self._set_state("api_error",
                            f"VLM の呼び出しに失敗 ({self._fail_streak}回連続): {self._last_error}")
            return
        if not ans.get("visible"):
            # 見えない = 更新しない。既存推定は age で古くなる
            self._set_state("not_visible", "部長が一人称カメラに写っていません")
            return
        conf = float(ans.get("confidence") or 0.0)
        if conf < MIN_CONFIDENCE:
            self._set_state("low_conf",
                            f"自信が足りません (conf={conf:.2f} < {MIN_CONFIDENCE})")
            return
        try:
            # 方位は「画面上の横位置(px)」から自分で作る。左が正なので、
            # 中央より左(= px が小さい)ほど正になる。VLM に符号を判断させると
            # 一貫して逆を返してくるので、この換算は渡さない。
            if ans.get("center_x_px") is not None:
                cx = float(ans["center_x_px"])
                bearing = (EGO_IMAGE_PX / 2.0 - cx) / (EGO_IMAGE_PX / 2.0) \
                    * (EGO_CAMERA_FOV_DEG / 2.0)
            else:                       # 古い形式への保険
                bearing = float(ans.get("bearing_deg") or 0.0)
            dist = float(ans.get("distance_m") or 0.0)
        except (TypeError, ValueError):
            self._set_state("rejected", "VLM の答えが数値になっていません")
            return
        if abs(bearing) > EGO_CAMERA_FOV_DEG:      # 画角の外を答えたら壊れている
            self._set_state("rejected", f"方位が画角の外です ({bearing:+.0f}°)")
            return
        if not (MIN_DISTANCE_M <= dist <= MAX_DISTANCE_M):
            self._set_state("rejected", f"距離が範囲外です ({dist:.1f}m)")
            return

        ux, uy, uyaw = bearing_to_world(rx, ry, ryaw, bearing, dist)

        # 体の向き。VLM が答えられたときだけ採用し、駄目なら従来どおり
        # 「部長はロボットを見ている」という仮定 (bearing_to_world の戻り値) に落とす。
        yaw_source = "assumed"
        yaw_conf = 0.0
        try:
            byaw = float(ans.get("body_yaw_deg"))
            yaw_conf = float(ans.get("body_yaw_confidence") or 0.0)
        except (TypeError, ValueError):
            byaw = None
        if byaw is not None and yaw_conf >= MIN_BODY_YAW_CONFIDENCE and abs(byaw) <= 180.0:
            uyaw = body_yaw_to_world(ryaw, bearing, byaw)
            yaw_source = "vlm"

        ux, uy = clamp_to_store(ux, uy)

        now = time.time()
        with self._lock:
            prev = (self._last["x"], self._last["y"]) if self._last else None
            dt = (now - self._last["ts"]) if self._last else 0.0
        if not is_plausible_step(prev, (ux, uy), dt):
            _log(f"({ux:+.1f},{uy:+.1f}) は {dt:.1f}秒で飛びすぎです — 誤検出として捨てます")
            self._set_state("rejected", f"({ux:+.1f},{uy:+.1f}) は {dt:.1f}秒で飛びすぎです")
            return

        with self._lock:
            self._last = {
                "x": ux, "y": uy, "yaw": uyaw,
                "confidence": conf, "ts": now,
                "distance_m": dist, "bearing_deg": bearing,
                "yaw_source": yaw_source, "yaw_confidence": yaw_conf,
            }
            self._state, self._state_detail = "ok", (
                f"({ux:+.2f}, {uy:+.2f}) conf={conf:.2f} 向き={yaw_source}")

    # ── YOLO 推定 ──
    def _tick_yolo(self, b64: str, rx: float, ry: float, ryaw: float) -> None:
        """user_detector(部長アバター専用 YOLO)の枠から位置を出す。

        方位: 枠中心の横位置(ピンホール、user_detector.offset_deg は右が正なので
              符号を反転して左正の bearing にする)。
        距離: 枠の高さ h[px] と見かけ全高 YOLO_APPARENT_HEIGHT_M から
              d = H * _PX_PER_M / h。枠が上下端に掛かる(全身が入らない)ときは幅から
              出し、その分 confidence を半分にする。
        向き: 映像だけでは決められないので「ロボットを見ている」仮定(assumed)。
        """
        from . import user_detector  # noqa: PLC0415
        self._calls += 1
        if user_detector.backend() == "pose":
            self._tick_pose(b64, rx, ry, ryaw)
            return
        d = user_detector.detect_user(b64)
        if d is None:
            st = user_detector.status()
            if st.get("last_error") and st.get("consecutive_errors", 0) > 0:
                self._set_state("api_error", f"YOLO 推論失敗: {st['last_error']}")
            else:
                self._set_state("not_visible", "部長が一人称カメラに写っていません(YOLO)")
            return
        x1, y1, x2, y2 = d["bbox"]
        img_h = float(d.get("img_h") or EGO_IMAGE_PX)
        h_px = max(1.0, y2 - y1)
        w_px = max(1.0, x2 - x1)
        conf = float(d["conf"])
        truncated = y1 <= 2.0 or y2 >= img_h - 2.0
        if truncated:
            dist = YOLO_APPARENT_WIDTH_M * _PX_PER_M / w_px
            conf *= 0.5
            how = f"幅{w_px:.0f}px(上下端に掛かる)"
        else:
            dist = YOLO_APPARENT_HEIGHT_M * _PX_PER_M / h_px
            how = f"高さ{h_px:.0f}px"
        bearing = -float(d["offset_deg"])          # 右正 → 左正
        if not (MIN_DISTANCE_M <= dist <= MAX_DISTANCE_M):
            self._set_state("rejected", f"距離が範囲外です ({dist:.1f}m, {how})")
            return

        ux, uy, uyaw = bearing_to_world(rx, ry, ryaw, bearing, dist)
        ux, uy = clamp_to_store(ux, uy)

        now = time.time()
        with self._lock:
            prev = (self._last["x"], self._last["y"]) if self._last else None
            dt = (now - self._last["ts"]) if self._last else 0.0
        if not is_plausible_step(prev, (ux, uy), dt):
            self._set_state("rejected", f"({ux:+.1f},{uy:+.1f}) は {dt:.1f}秒で飛びすぎです")
            return

        # 向き 4 クラス(front/back/left/right)があれば、そこから体(頭)の向きを出す。
        # 1 フレームのクラスはちらつくので、直近 ORIENT_VOTE_WINDOW_S 秒の多数決。
        yaw_source, yaw_conf, orient = "assumed", 0.0, None
        if d.get("orient") in ORIENT_YAW_OFFSET_DEG:
            self._orient_votes.append((now, d["orient"], float(d.get("orient_conf") or 0.0)))
            self._orient_votes = [v for v in self._orient_votes if now - v[0] <= ORIENT_VOTE_WINDOW_S]
            score: dict = {}
            for _, o, c in self._orient_votes:
                score[o] = score.get(o, 0.0) + c
            orient = max(score, key=score.get)
            n_votes = len(self._orient_votes)
            n_win = sum(1 for v in self._orient_votes if v[1] == orient)
            yaw_conf = round((score[orient] / max(1, n_win)) * (n_win / max(1, n_votes)), 3)
            if yaw_conf >= ORIENT_MIN_CONFIDENCE:
                # 部長→ロボット の方位 φ を基準に、正面=φ / 後ろ=φ+180 / 左横顔=φ-90 / 右横顔=φ+90
                phi = venue.heading(ry - uy, rx - ux)
                uyaw = phi + math.radians(ORIENT_YAW_OFFSET_DEG[orient])
                uyaw = math.atan2(math.sin(uyaw), math.cos(uyaw))
                yaw_source = "yolo_orient"
            else:
                orient = None

        with self._lock:
            self._last = {
                "x": ux, "y": uy, "yaw": uyaw,
                "confidence": conf, "ts": now,
                "distance_m": dist, "bearing_deg": bearing,
                "yaw_source": yaw_source, "yaw_confidence": yaw_conf,
                "orient": orient,
                "bbox": d["bbox"], "backend": "yolo",
            }
            self._state, self._state_detail = "ok", (
                f"({ux:+.2f}, {uy:+.2f}) YOLO conf={conf:.2f} 距離={dist:.1f}m({how}) "
                f"方位={bearing:+.0f}° 向き={ORIENT_JA.get(orient, '仮定(ロボットを見ている)')}"
                + (f"({yaw_conf:.2f})" if orient else ""))

    def _tick_pose(self, b64: str, rx: float, ry: float, ryaw: float) -> None:
        from . import pose_remote
        r = pose_remote.estimate(b64, robot_pose=(rx, ry, ryaw))
        self._log_frame(b64, r, rx, ry, ryaw)
        if r.get("error"):
            self._set_state("api_error", f"姿勢モデルの推論失敗: {r['error']}")
            return
        lock = r.get("lock") or {}
        rej = lock.get("tentative_rejected") or {}
        yaws = [round(ryaw - float(p["bearing_deg"]), 1) for j, p in enumerate(r.get("people") or [])
                if (str(p["id"]) if p.get("id") is not None else f"#{j}") in rej and p.get("bearing_deg") is not None]
        with self._lock:
            self._rejected = (time.time(), yaws)
        if not r.get("found"):
            self._set_state("not_visible", "ロックした部長が写っていません(最後の位置を保持・他の人には移しません)"
                            if r.get("lost") else "部長が一人称カメラに写っていません(姿勢モデル)")
            return
        boss = next(p for p in r["people"] if p["boss"])
        dist = boss.get("dist_m")
        if dist is None:
            self._set_state("rejected", "部長の距離を出せません(顔・全身・肩が写っていない)")
            return
        bearing = -float(boss["bearing_deg"])      # 右正 → 左正
        if not (MIN_DISTANCE_M <= dist <= MAX_DISTANCE_M):
            self._set_state("rejected", f"距離が範囲外です ({dist:.1f}m, {boss.get('dist_src')})")
            return
        ux, uy, uyaw = bearing_to_world(rx, ry, ryaw, bearing, dist)
        ux, uy = clamp_to_store(ux, uy)
        now = time.time()
        # ロックした同じ人なので、一歩の大きさの検査(is_plausible_step)はしない: 見失いのあと
        # 離れた所で見つけ直したときに捨てると、最後の位置に留まり続けるため
        # 部長→ロボット の方位 φ が正対(0)。+ = 映像の右 = ロボットから見て右 = world で φ から反時計回り
        # (yolo_orient の「右横顔 = φ+90」と同じ向き)
        phi = venue.heading(ry - uy, rx - ux)

        def to_world(deg):
            return None if deg is None else math.atan2(math.sin(phi + math.radians(deg)), math.cos(phi + math.radians(deg)))
        body_w, head_w = to_world(boss.get("body_yaw_deg")), to_world(boss.get("head_yaw_deg"))
        yaw_deg = boss.get("body_yaw_deg")
        yaw_source = "pose_body"
        if yaw_deg is None:
            yaw_deg, yaw_source = boss.get("head_yaw_deg"), "pose_head"
        if yaw_deg is not None:
            uyaw = to_world(yaw_deg)
        else:
            yaw_source = "assumed"
        conf = float(r.get("conf") or 0.0) * (1.0 if lock.get("locked") else 0.5)
        with self._lock:
            self._last = {
                "x": ux, "y": uy, "yaw": uyaw,
                "confidence": conf, "ts": now,
                "distance_m": dist, "bearing_deg": bearing,
                "yaw_source": yaw_source, "yaw_confidence": 0.5 if yaw_deg is not None else 0.0,
                "orient": None, "bbox": boss["bbox"], "backend": "pose",
                "boss_id": boss.get("id"), "locked": bool(lock.get("locked")),
                "emotion": r.get("emotion"),
                "body_yaw": body_w, "head_yaw": head_w, "head_src": boss.get("head_src"),
                "head_profile": bool(boss.get("head_profile")), "dist_src": boss.get("dist_src"),
            }
            self._state, self._state_detail = "ok", (
                f"({ux:+.2f}, {uy:+.2f}) 姿勢 #{boss.get('id')} {'ロック' if lock.get('locked') else '仮'} "
                f"距離={dist:.1f}m({boss.get('dist_src')}) 方位={bearing:+.0f}° 向き={yaw_source}"
                + (f"({yaw_deg:+.0f}°)" if yaw_deg is not None else "")
                + (f" 推定={r.get('infer')}" + (f"({r['rtt_s']:.2f}s)" if r.get("rtt_s") is not None else "")
                   if r.get("infer") else ""))

    def _log_frame(self, b64: str, r: dict, rx: float, ry: float, ryaw: float) -> None:
        log_frame(b64, r, rx, ry, ryaw)

    # ── VLM 呼び出し(既存 _analyze_scene と同じ口・同じ書き方) ──
    def _ask_vlm(self, b64: str) -> Optional[dict]:
        payload = {
            "model": USER_VLM_MODEL,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "low"}},
                    {"type": "text", "text": _PROMPT},
                ],
            }],
            "max_completion_tokens": 120,
            "response_format": {"type": "json_object"},
        }
        req = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Authorization": f"Bearer {self._api_key}",
                     "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=ESTIMATE_TIMEOUT_S) as resp:
                result = json.loads(resp.read())
            self._calls += 1
            self._fail_streak = 0
            txt = result["choices"][0]["message"]["content"]
            # 最初の 3 回だけ生の答えを出す。プロンプトと実物がずれていると
            # visible=false を返し続けるが、状態表示だけでは気付きにくい
            #。
            if self._calls <= 3:
                _log(f"VLM の回答({self._calls}回目): {txt.strip()[:200]}")
            return json.loads(txt)
        except Exception as e:  # noqa: BLE001
            self._fail_streak += 1
            self._last_error = str(e)
            # 毎周期ログを吐くと対話ログが埋まるので、間隔を空けて出す
            if self._fail_streak in (1, 5) or self._fail_streak % 20 == 0:
                _log(f"視覚推定に失敗しました({self._fail_streak}回連続): {e}")
            return None

    # ── API 消費の記帳(公式 openai_ledger にそのまま乗る) ────
    def _log_usage(self):
        """配布物の `mjlab_ctrl/openai_ledger.py` へ推定消費を追記する。

        本数が読めるのは呼び出し回数だけなので、1 回あたりの見積りトークン
        (_EST_TOK_IN / _EST_TOK_OUT)を掛けた概算を入れる。台帳には回数も
        残すので、価格が変われば後から再計算できる。"""
        if self._backend == "yolo":      # API を呼んでいないので記帳しない
            return
        if self._calls <= 0:
            return
        try:
            adapter._ensure_path()
            from mjlab_ctrl import openai_ledger  # noqa: PLC0415
            cost = openai_ledger.est_mini_cost(self._calls * _EST_TOK_IN,
                                               self._calls * _EST_TOK_OUT)
            openai_ledger.append({
                "task": f"部長位置の視覚推定 ({self._calls}回, {USER_VLM_MODEL})",
                "est_cost_usd": round(cost, 4),
                "measured": {"vlm_calls": self._calls,
                             "interval_s": self._interval},
            })
            _log(f"OpenAI 消費(視覚推定): ~${cost:.3f} / 累計 ${openai_ledger.total():.2f}")
        except Exception as e:  # noqa: BLE001
            _log(f"台帳への記帳に失敗しました(推定自体には影響しません): {e}")
