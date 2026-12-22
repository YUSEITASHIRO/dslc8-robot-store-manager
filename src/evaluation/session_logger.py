"""セッションロガー — 対話中の出来事を JSONL に追記する。

自己評価（self_evaluator.py）の入力を作るためのモジュール。対話ロジックには
一切干渉しない: すべてのメソッドは例外を握りつぶし、失敗しても対話は続く。

- 出力先: data/eval/sessions/session_YYYYmmdd_HHMMSS.jsonl（リポジトリ相対）
- 1 行 = 1 イベント: {"t": unix秒, "type": ..., ...}
- ROBOT_SESSION_LOG=0 で無効化（既定は有効。ローカル追記のみで API 課金なし）

イベント型:
  session_start / session_end   メタ情報（モデル名、モード等）
  user_utterance                部長（ユーザー）の音声認識テキスト
  robot_utterance               店長（G1）の発話テキスト
  motion                        select_motion(選んだ時点) / 文ごとの身振り / point_at(再生時、desc="point_at …")
  motion_skipped                見送った身振り（reason: walking / superseded / reacquiring 等。Q11 のずれ検出に使う）
  listen_nod / stance / stance_gesture  聞いている間の相づち / 立場の判定 / その動作（motion とは別の型）
  walk                          walk_command（direction, steps）
  navigate                      navigate_to（location, facing）
  nav_result                    到着 / 失敗
  phase                         会話フェーズ遷移
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Optional

_REPO_ROOT = Path(__file__).resolve().parents[2]
SESSIONS_DIR = _REPO_ROOT / "data" / "eval" / "sessions"


class SessionLogger:
    """失敗しても対話を止めない追記専用ロガー。"""

    def __init__(self, enabled: Optional[bool] = None):
        if enabled is None:
            enabled = os.environ.get("ROBOT_SESSION_LOG", "1") != "0"
        self.enabled = enabled
        self.path: Optional[Path] = None
        if not self.enabled:
            return
        try:
            SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            self.path = SESSIONS_DIR / f"session_{stamp}.jsonl"
        except Exception:
            self.enabled = False

    def log(self, type_: str, **fields) -> None:
        if not self.enabled or self.path is None:
            return
        try:
            rec = {"t": round(time.time(), 3), "type": type_}
            rec.update(fields)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:
            pass  # ログ失敗で対話を壊さない

    # 可読性用の薄いラッパー
    def user(self, text: str) -> None:
        self.log("user_utterance", text=text)

    def robot(self, text: str) -> None:
        self.log("robot_utterance", text=text)

    def motion(self, name: str, desc: str = "") -> None:
        self.log("motion", name=name, desc=desc)

    def motion_skipped(self, name: str, reason: str = "walking") -> None:
        self.log("motion_skipped", name=name, reason=reason)

    def walk(self, direction: str, steps: int) -> None:
        self.log("walk", direction=direction, steps=steps)

    def navigate(self, location: str, facing: Optional[str] = None) -> None:
        self.log("navigate", location=location, facing=facing)

    def nav_result(self, ok: bool, detail: str = "") -> None:
        self.log("nav_result", ok=ok, detail=detail)

    def phase(self, name: str) -> None:
        self.log("phase", name=name)


def latest_session() -> Optional[Path]:
    """最新のセッションログを返す（self_evaluator の既定入力）。"""
    try:
        files = sorted(SESSIONS_DIR.glob("session_*.jsonl"))
        return files[-1] if files else None
    except Exception:
        return None
