#!/usr/bin/env python3
"""pose_publisher — 対話プロセスの中から **ZMQ 5557 に姿勢を再配信** する。

## なぜ対話プロセスの中なのか

WebUI の `webui/bridge.py`(L689 付近)は今も `tcp://localhost:5557` を SUB して
`map_state` を作っている。旧 gear-sonic 版ではシミュレータ本体
(`patches/gr00t/.../base_sim.py` の init_publisher / 制御ループ)がここへ PUB して
いたが、新スタック(unitree_rl_mjlab)にこの配信は無い。

かといって **bridge が自分で `Robot` を持つことはできない**。テレメトリ(UDP 5571)は
排他で、`Robot` を使うプログラムが同時に 2 つ走ると片方がデータを 1 件も受け取れず
**エラーも出さずに固まる**(実測 3 秒で 150 件 vs 0 件)。つまり中継するなら
**すでに `Robot` を持っている対話プロセスから出すしかない**。それがこのモジュール。

## メッセージ形式(旧シミュレータと同一。bridge の解析を変えずに済ませるため)

ZMQ PUB / `tcp://*:5557` / `send_string(json.dumps(msg))` の 1 フレーム。
トピック無し(bridge は `SUBSCRIBE b""` + `CONFLATE 1`)。

```json
{
  "x": 3.12,            // ロボットの world x [m] (0=入口, +x=店奥)   ← 必須
  "y": -0.44,           // ロボットの world y [m] (+y=陳列棚側)       ← 必須
  "z": 0.79,            // ロボットの高さ [m]。取れないときは 0.79 固定
  "yaw": 1.5708,        // ロボットの向き [rad] (0=+x, +π/2=+y)       ← 必須

  // ── ここから下は「部長」。視覚推定が自信を持てないときは **キーごと出ない**。
  //    旧版も部長が居ないときは user_* を入れなかったので、bridge の
  //    `if "user_x" in d:` はそのまま動く。
  "user_x": 1.80,       // 部長の world x [m] (推定)
  "user_y": 0.20,       // 部長の world y [m] (推定)
  "user_yaw": -2.98,    // 部長の体の向き [rad] (推定)
  "user_yaw_source": "vlm",  // "vlm"=映像から直接推定 / "assumed"=ロボットを見ている仮定
  "user_yaw_conf": 0.6,      // 体の向きだけの自信度

  // ── 新規追加。旧版には無い。bridge は未知キーを読み飛ばすので後方互換。
  //    WebUI 側はこれを見て「実測ではなく推定」と分かる表示にできる。
  "user_source": "vision",   // 由来。現在は常に "vision"(ego_view + VLM)
  "user_conf": 0.72,         // 0.0〜1.0 の自信度。低いほど当てにならない
  "user_age": 1.4            // その推定を得てからの経過秒。大きいほど古い
}
```

**注意**: `user_*` は `UserModel.pose()` の実測ではなく、一人称カメラの映像から
VLM が推定した値(`user_estimator.py`)。誤差は数十cm 〜 1m 級になり得る。
WebUI で実測と同じ見た目にしないこと。

## 使い方

    pub = PosePublisher(pose_fn=lambda: adapter.robot().position(),
                        user_fn=estimator.snapshot)
    pub.start()
    ...
    pub.stop()

`pose_fn` は `{"x","y","yaw_deg"}`(= `Robot.position()`)を返す callable。
`user_fn` は `user_estimator.UserPositionEstimator.snapshot()` 互換
(`{"x","y","yaw","confidence","age"}` または None)。どちらもここでは
呼ぶだけで、失敗しても配信スレッドは落とさない。
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
from typing import Callable, Optional

# ── 定数 ──────────────────────────────────────────────────────
#: 旧シミュレータと同じポート。bridge の SIM_POSE_ZMQ_URL の既定と対。
POSE_PUB_PORT = int(os.environ.get("ROBOT_POSE_ZMQ_PORT", "5557"))
#: 配信周期[秒]。旧 base_sim.py の ROBOT_POSE_PUB_DT と同じ既定値。
POSE_PUB_DT_S = float(os.environ.get("ROBOT_POSE_PUB_DT", "0.1"))
#: 高さが取れないときの既定値[m](旧版は qpos[2] を送っていた)。
_DEFAULT_Z = 0.79

_LOG_PREFIX = "[PosePub]"


def _log(msg: str) -> None:
    print(f"{_LOG_PREFIX} {msg}", flush=True)


def build_message(pose: dict, user: Optional[dict] = None,
                  z: float = _DEFAULT_Z) -> dict:
    """`Robot.position()` の結果と部長の推定から、5557 へ流す dict を組み立てる。

    純関数。単体で試せるようにクラスから切り出してある。
    `pose` は `{"x","y","yaw_deg"}`、`user` は `snapshot()` の結果 or None。"""
    msg = {
        "x": float(pose["x"]),
        "y": float(pose["y"]),
        "z": float(pose.get("z", z)),
        "yaw": math.radians(float(pose["yaw_deg"])),
    }
    if user:
        msg["user_x"] = float(user["x"])
        msg["user_y"] = float(user["y"])
        msg["user_yaw"] = float(user.get("yaw", 0.0))
        msg["user_source"] = str(user.get("source", "vision"))
        msg["user_conf"] = round(float(user.get("confidence", 0.0)), 3)
        msg["user_age"] = round(float(user.get("age", 0.0)), 2)
        # 体の向きの出所。"vlm" は映像から直接推定できたもの、"assumed" は
        # 「部長はロボットを見ている」という仮定による代替値。WebUI で区別して描く。
        msg["user_yaw_source"] = str(user.get("yaw_source", "assumed"))
        msg["user_yaw_conf"] = round(float(user.get("yaw_confidence", 0.0)), 3)
    return msg


class PosePublisher:
    """ロボット姿勢(+部長の視覚推定)を ZMQ PUB で 5557 へ流し続けるスレッド。

    WebUI が繋がっていなくても PUB は成立する(購読者が居なければ捨てられる)。
    失敗しても対話には一切影響させない — 旧 base_sim.py の init_publisher と
    同じ方針で、初期化に失敗したら黙って無効になる。"""

    def __init__(self, pose_fn: Callable[[], dict],
                 user_fn: Optional[Callable[[], Optional[dict]]] = None,
                 port: int = POSE_PUB_PORT, dt_s: float = POSE_PUB_DT_S):
        self._pose_fn = pose_fn
        self._user_fn = user_fn
        self._port = int(port)
        self._dt = float(dt_s)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._ctx = None
        self._sock = None
        self._sent = 0

    def start(self):
        try:
            import zmq  # noqa: PLC0415
            self._ctx = zmq.Context()
            self._sock = self._ctx.socket(zmq.PUB)
            self._sock.setsockopt(zmq.SNDHWM, 1)
            self._sock.setsockopt(zmq.LINGER, 0)
            self._sock.bind(f"tcp://*:{self._port}")
        except Exception as e:  # noqa: BLE001
            self._sock = None
            _log(f"配信の初期化をスキップします(WebUI の地図が出ないだけです): {e}")
            return
        self._thread = threading.Thread(target=self._run, daemon=True, name="pose-pub")
        self._thread.start()
        _log(f"ZMQ tcp://*:{self._port}  dt={self._dt}s — WebUI(bridge.py)へ姿勢を再配信します")

    def stop(self):
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        try:
            if self._sock is not None:
                self._sock.close(linger=0)
            if self._ctx is not None:
                self._ctx.destroy(linger=0)
        except Exception:  # noqa: BLE001
            pass

    def _run(self):
        import zmq  # noqa: PLC0415
        warned = False
        while not self._stop.is_set():
            try:
                pose = self._pose_fn() or {}
                if "x" in pose and "y" in pose and "yaw_deg" in pose:
                    user = None
                    if self._user_fn is not None:
                        try:
                            user = self._user_fn()
                        except Exception:  # noqa: BLE001  推定側の事故は配信を止めない
                            user = None
                    msg = build_message(pose, user)
                    self._sock.send_string(json.dumps(msg), flags=zmq.NOBLOCK)
                    self._sent += 1
                    warned = False
            except Exception as e:  # noqa: BLE001
                # テレメトリ瞬断・購読者不在などは次の周期で拾う。連呼はしない。
                if not warned:
                    warned = True
                    _log(f"姿勢の配信を 1 回見送りました: {e}")
            self._stop.wait(self._dt)
