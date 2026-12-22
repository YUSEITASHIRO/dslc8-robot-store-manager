#!/usr/bin/env python3
"""user_estimator_service — 部長の位置推定を **対話とは別プロセス** で回す。

## なぜ別プロセスなのか

推定は対話の都合（発話中・移動中）と無関係に、店内の状況を常に把握し続けたい。
対話プロセスの中のスレッドで回していると、対話が落ちれば推定も落ち、対話ログの
中に埋もれて生きているのか死んでいるのかも分からない。
そこで **独立したプロセス**にして、状態を必ず外へ出す。

## どこから何を取るか

推定には「ロボットの一人称映像」と「ロボット自身の位置」の 2 つが要る。

* 映像 … **ZMQ 5555**（`ego_camera.py` の PUB）を自分で購読する。PUB/SUB なので
  対話プロセスと同時に何人でも受けられる。
* ロボット位置 … `Robot.position()` は **使えない**。テレメトリ UDP 5571 は排他で、
  `Robot` を持つプログラムが 2 つ走ると片方が無言で固まる。
  代わりに、対話プロセスが既に出している **ZMQ 5557**（`pose_publisher.py`）を購読する。
  つまり本サービスは対話プロセスが動いている間だけ推定できる。これは制約ではなく、
  ロボットの位置を知り得るプロセスが 1 つしかない以上の必然。

## 何を出すか

**ZMQ PUB 5569** に JSON を 1 行。推定できたかどうかに関わらず `interval` ごとに
必ず 1 通出す（＝生きていることが外から分かる）。

```json
{
  "type": "user_estimate",
  "ts": 1756000000.0,
  "state": "ok" | "no_frame" | "no_pose" | "not_visible" | "low_conf" | "api_error" | "rejected",
  "detail": "人間向けの一言",
  "calls": 42,                  // VLM を呼んだ回数
  "model": "gpt-5.4-mini",
  "interval_s": 2.0,
  // state=="ok" のときだけ、以下が付く（pose_publisher と同じ呼び名）
  "user_x": 1.80, "user_y": 0.20, "user_yaw": -2.98,
  "user_conf": 0.72, "user_age": 0.3,
  "user_yaw_source": "vlm", "user_yaw_conf": 0.6
}
```

## 使う側

* `webui/bridge.py` … 購読して MAP に部長を描き、推定器の生死をパネルに出す。
* `src/dialogue_system/g1_realtime_dialogue.py` … `EstimateSubscriber` を
  `RobotPoseSubscriber.set_user_estimator()` に渡す。`snapshot()` の形は
  `UserPositionEstimator.snapshot()` と同じなので、消費側は 1 行も変わらない。

## 起動

    python -m robot_adapter.user_estimator_service          # 既定 (5555/5557 → 5569)
    ROBOT_USER_EST_PORT=5569 USER_VLM_INTERVAL=2.0 ...

**開発・本番どちらでも動いてよい。** 使っているのは ego_view と自分の位置だけで、
どちらも競技で取得を認められている情報。
"""
from __future__ import annotations

import base64  # noqa: F401  (将来の保存用。現状は b64 のまま渡す)
import json
import math
import os
import socket
import sys
import threading
import time
from collections import deque
from typing import Optional

if __package__ in (None, ""):        # `python user_estimator_service.py` でも動くように
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    __package__ = "robot_adapter"

import msgpack
import zmq

from . import user_estimator

CAMERA_PORT = int(os.environ.get("CAMERA_ZMQ_PORT", 5555))
#: カメラは sim が動く PC にある。運営 PC へ別 PC から接続する構成では
#: localhost 固定だと 1 枚も届かず、部長位置が出ない → 経路が部長を避けない。
CAMERA_HOST = os.environ.get("MJLAB_HOST") or "localhost"
CAMERA_KEY = os.environ.get("ROBOT_EGO_CAM_KEY") or "ego_view"
POSE_URL = os.environ.get("SIM_POSE_ZMQ_URL", "tcp://localhost:5557")
PUB_PORT = int(os.environ.get("ROBOT_USER_EST_PORT", 5569))
#: システムリセットで部長のロックを消す UDP の口
RELOCK_PORT = int(os.environ.get("ROBOT_USER_RELOCK_PORT", 5582))
#: ロボット姿勢がこれより古ければ「位置不明」とみなす[秒]
POSE_STALE_S = 5.0

_LOG = "[UserEstSvc]"


def _log(msg: str) -> None:
    print(f"{_LOG} {msg}", flush=True)


class EgoFrameSubscriber:
    """ZMQ 5555 の ego_view を購読して最新 1 枚だけ持つ（`get_latest_b64()`）。"""

    def __init__(self, port: int = CAMERA_PORT, key: str = CAMERA_KEY):
        self._port, self._key = port, key
        self._b64: Optional[str] = None
        self._ts = 0.0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._n = 0

    def start(self):
        threading.Thread(target=self._run, daemon=True, name="ego-sub").start()

    def _run(self):
        ctx = zmq.Context.instance()
        sock = ctx.socket(zmq.SUB)
        sock.setsockopt(zmq.SUBSCRIBE, b"")
        sock.setsockopt(zmq.CONFLATE, 1)          # 最新だけ。溜めない
        sock.setsockopt(zmq.RCVTIMEO, 1000)
        sock.connect(f"tcp://{CAMERA_HOST}:{self._port}")
        _log(f"一人称カメラを購読: tcp://{CAMERA_HOST}:{self._port} (key={self._key})")
        while not self._stop.is_set():
            try:
                payload = msgpack.unpackb(sock.recv(), raw=False)
            except zmq.Again:
                continue
            except Exception as e:                # noqa: BLE001
                _log(f"カメラ購読のエラー(継続します): {e}")
                time.sleep(0.5)
                continue
            img = (payload.get("images") or {}).get(self._key)
            if isinstance(img, str):
                with self._lock:
                    self._b64, self._ts = img, time.time()
                    self._n += 1
                    if self._n == 1:
                        _log("1 枚目を受信しました")

    def get_latest_b64(self) -> Optional[str]:
        with self._lock:
            return self._b64


class RobotPoseSubscriber:
    """ZMQ 5557（対話プロセスの姿勢再配信）を購読して最新姿勢を持つ。

    `Robot.position()` と同じ形（`{"x","y","yaw_deg"}`）で返すので、
    `UserPositionEstimator` の `pose_fn` にそのまま渡せる。"""

    def __init__(self, url: str = POSE_URL):
        self._url = url
        self._pose: Optional[dict] = None
        self._ts = 0.0
        self._lock = threading.Lock()
        self._stop = threading.Event()

    def start(self):
        threading.Thread(target=self._run, daemon=True, name="pose-sub").start()

    def _run(self):
        ctx = zmq.Context.instance()
        sock = ctx.socket(zmq.SUB)
        sock.setsockopt(zmq.SUBSCRIBE, b"")
        sock.setsockopt(zmq.CONFLATE, 1)
        sock.setsockopt(zmq.RCVTIMEO, 1000)
        sock.connect(self._url)
        _log(f"ロボット姿勢を購読: {self._url}")
        while not self._stop.is_set():
            try:
                d = json.loads(sock.recv_string())
            except zmq.Again:
                continue
            except Exception:                     # noqa: BLE001
                time.sleep(0.2)
                continue
            try:
                pose = {"x": float(d["x"]), "y": float(d["y"]),
                        "yaw_deg": math.degrees(float(d["yaw"]))}
            except (KeyError, TypeError, ValueError):
                continue
            with self._lock:
                self._pose, self._ts = pose, time.time()

    def position(self) -> dict:
        """最新姿勢。古い/未受信なら RuntimeError（推定器が拾って skip する）。"""
        with self._lock:
            pose, ts = (dict(self._pose) if self._pose else None), self._ts
        if pose is None:
            raise RuntimeError("ロボット姿勢が未受信です（対話プロセスは動いていますか）")
        age = time.time() - ts
        if age > POSE_STALE_S:
            raise RuntimeError(f"ロボット姿勢が古すぎます ({age:.1f}秒)")
        return pose


class EstimateSubscriber:
    """5569 を購読して `snapshot()` を提供する。**推定を使う側**が持つ。

    `UserPositionEstimator.snapshot()` と同じ形を返すので、
    `RobotPoseSubscriber.set_user_estimator()` にそのまま渡せる
    （`mjlab_adapter.py` の消費側は 1 行も変わらない）。"""

    def __init__(self, port: int = PUB_PORT, stale_s: float = user_estimator.ESTIMATE_STALE_S):
        self._port = port
        self._stale = float(stale_s)
        self._last: Optional[dict] = None
        self._forget_before: float = 0.0        # これより前に検出した位置は使わない(forget)
        self._emotions: deque = deque(maxlen=600)   # (検出時刻, 表情) 2 Hz で約 5 分
        self._status: dict = {"state": "starting", "detail": "推定サービスの受信待ち"}
        self._lock = threading.Lock()
        self._stop = threading.Event()

    def start(self):
        threading.Thread(target=self._run, daemon=True, name="user-est-sub").start()
        print(f"[UserEst] 推定サービス (ZMQ {self._port}) を購読します", flush=True)

    def stop(self):
        self._stop.set()

    def forget(self) -> None:
        """システムリセット: 推定サービスは最後に見た位置を持ち続ける
        (HOLD_LAST)ので、リセット前に検出した位置は捨て、リセット後に検出し直した位置だけを使う。
        """
        with self._lock:
            self._last = None
            self._forget_before = time.time()
            self._emotions.clear()              # 前の対話の部長の表情を次の内省に混ぜない
        # 推定サービス側の部長のロックも消す。届かなくても対話は止めない
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.sendto(b'{"cmd":"relock"}', ("127.0.0.1", RELOCK_PORT))
            s.close()
        except OSError as e:
            print(f"[UserEst] ⚠ ロック解除を送れません: {e}", flush=True)

    def drop(self) -> None:
        """今持っている部長の位置を捨て、この時刻より後に検出した位置だけを受ける。
        forget と違い、部長のロックと表情の履歴は残す。カメラに写る部長と推定の方向が食い違った時に使う。
        """
        with self._lock:
            self._last = None
            self._forget_before = time.time()

    def _run(self):
        ctx = zmq.Context.instance()
        sock = ctx.socket(zmq.SUB)
        sock.setsockopt(zmq.SUBSCRIBE, b"")
        sock.setsockopt(zmq.CONFLATE, 1)
        sock.setsockopt(zmq.RCVTIMEO, 1000)
        sock.connect(f"tcp://localhost:{self._port}")
        while not self._stop.is_set():
            try:
                msg = json.loads(sock.recv_string())
            except zmq.Again:
                continue
            except Exception:                     # noqa: BLE001
                time.sleep(0.2)
                continue
            with self._lock:
                self._status = {"state": msg.get("state"), "detail": msg.get("detail")}
                self._rejected = (float(msg.get("ts") or time.time()), list(msg.get("rejected_yaws") or []))
                detected_at = float(msg.get("ts") or time.time()) - float(msg.get("user_age") or 0.0)
                if (msg.get("state") == "ok" and "user_x" in msg
                        and detected_at >= self._forget_before):
                    self._last = {
                        "x": float(msg["user_x"]), "y": float(msg["user_y"]),
                        "yaw": float(msg.get("user_yaw") or 0.0),
                        "confidence": float(msg.get("user_conf") or 0.0),
                        "ts": float(msg.get("ts") or time.time()),
                        "yaw_source": msg.get("user_yaw_source", "assumed"),
                        "yaw_confidence": float(msg.get("user_yaw_conf") or 0.0),
                        "distance_m": msg.get("user_distance_m"),
                        "bearing_deg": msg.get("user_bearing_deg"),
                        # 推定器側の鮮度(最後に検出してからの秒数)。ts は配信時刻
                        # なので、これを足さないと「45 秒前の検出」が 0 秒に見える。
                        "src_age": float(msg.get("user_age") or 0.0),
                        "body_yaw": msg.get("user_body_yaw"), "head_yaw": msg.get("user_head_yaw"),
                        "head_src": msg.get("user_head_src"), "head_profile": bool(msg.get("user_head_profile")),
                        "dist_src": msg.get("user_dist_src"),
                    }
                    em = msg.get("user_emotion")
                    if em and (not self._emotions or self._emotions[-1][0] < detected_at - 0.05):
                        self._emotions.append((detected_at, em))

    def rejected_yaws(self, max_age: float = 1.5) -> list:
        """推定器が直近に仮の部長の候補から外した人の world 方位 [deg]。古ければ空。"""
        with self._lock:
            t, yaws = getattr(self, "_rejected", (0.0, []))
        return list(yaws) if time.time() - t <= max_age else []

    def emotions_since(self, t: float) -> list:
        """時刻 t (time.time) 以降に検出した部長の表情 [(検出時刻, {label, label_ja, prob, reliable, …})]。"""
        with self._lock:
            return [e for e in self._emotions if e[0] >= t]

    def snapshot(self) -> Optional[dict]:
        with self._lock:
            last = dict(self._last) if self._last else None
        if last is None:
            return None
        age = time.time() - last["ts"]
        if age > self._stale and not user_estimator.HOLD_LAST:
            return None
        last["age"] = age + last.pop("src_age", 0.0)
        return last

    @property
    def status(self) -> dict:
        with self._lock:
            return dict(self._status)


def main() -> int:
    cam = EgoFrameSubscriber()
    cam.start()
    pose = RobotPoseSubscriber()
    pose.start()

    est = user_estimator.UserPositionEstimator(cam, pose_fn=pose.position)
    est.start()
    if est.backend == "vlm" and not est._api_key:  # noqa: SLF001
        _log("OPENAI_API_KEY がありません — VLM 推定できません(YOLO も使えない環境)")
        return 1
    if est.backend == "off":
        _log("推定バックエンドがありません — 終了します")
        return 1

    def relock_loop() -> None:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.bind(("127.0.0.1", RELOCK_PORT))
        except OSError as e:
            _log(f"⚠ ロック解除の口 UDP {RELOCK_PORT} を開けません({e}) — リセットで部長を決め直せません")
            return
        while True:
            s.recvfrom(256)
            try:
                from . import pose_remote
                pose_remote.reset_lock()
                _log("システムリセット: 部長のロックを消しました(次に 2.5 m 以内に 3 秒写った人を部長にします)")
            except Exception as e:  # noqa: BLE001
                _log(f"⚠ 部長のロックを消せません(次のリセットでもう一度試します): {type(e).__name__}: {e}")

    threading.Thread(target=relock_loop, daemon=True).start()

    ctx = zmq.Context.instance()
    pub = ctx.socket(zmq.PUB)
    pub.setsockopt(zmq.SNDHWM, 10)
    pub.setsockopt(zmq.LINGER, 0)
    pub.bind(f"tcp://*:{PUB_PORT}")
    _log(f"推定を配信: tcp://*:{PUB_PORT} "
         f"(backend={est.backend}, model={est.model_name}, {est._interval:.1f}秒ごと)")   # noqa: SLF001
    last_state = None
    trace_last = (None, None, 0.0)
    try:
        while True:
            time.sleep(est._interval)            # noqa: SLF001
            snap = est.snapshot()
            st = est.status()
            msg = {
                "type": "user_estimate",
                "ts": time.time(),
                "state": st["state"],
                "detail": st["detail"],
                "calls": st["calls"],
                "model": est.model_name,
                "backend": est.backend,
                "interval_s": est._interval,     # noqa: SLF001
                "rejected_yaws": est.rejected_yaws(),
            }
            if snap is not None:
                msg.update({
                    "state": "ok",
                    "user_x": snap["x"], "user_y": snap["y"], "user_yaw": snap["yaw"],
                    "user_conf": snap["confidence"], "user_age": snap["age"],
                    "user_yaw_source": snap.get("yaw_source", "assumed"),
                    "user_yaw_conf": snap.get("yaw_confidence", 0.0),
                    "user_orient": snap.get("orient"),   # front/back/left/right or None
                    "user_distance_m": snap.get("distance_m"),
                    "user_bearing_deg": snap.get("bearing_deg"),
                    "user_emotion": snap.get("emotion"),
                    "user_body_yaw": snap.get("body_yaw"), "user_head_yaw": snap.get("head_yaw"),
                    "user_head_src": snap.get("head_src"), "user_head_profile": snap.get("head_profile"),
                    "user_dist_src": snap.get("dist_src"),
                })
            pub.send_string(json.dumps(msg, ensure_ascii=False))
            if snap is not None:
                lx, ly, lt = trace_last
                if lx is None or math.hypot(snap["x"] - lx, snap["y"] - ly) >= 0.3 or msg["ts"] - lt >= 5.0:
                    trace_last = (snap["x"], snap["y"], msg["ts"])
                    d_, b_ = snap.get("distance_m"), snap.get("bearing_deg")
                    _log(f"推定の記録 ({snap['x']:+.2f}, {snap['y']:+.2f}) 検出から {snap['age']:.1f} 秒 "
                         f"距離={'-' if d_ is None else f'{d_:.1f}m'} 方位={'-' if b_ is None else f'{b_:+.0f}°'} "
                         f"出どころ={snap.get('dist_src')} 推定器={st['state']} {str(st['detail'] or '')[:60]}")
            # 状態が変わったときだけログを出す（2秒ごとに出すとログが埋まる）
            if msg["state"] != last_state:
                last_state = msg["state"]
                if msg["state"] == "ok":
                    _log(f"推定 ({msg['user_x']:+.2f}, {msg['user_y']:+.2f}) "
                         f"conf={msg['user_conf']:.2f} 向き={msg['user_yaw_source']}")
                else:
                    _log(f"推定なし [{msg['state']}] {msg['detail']}")
    except KeyboardInterrupt:
        pass
    finally:
        est.stop()
        pub.close(linger=0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
