"""pose_remote — 部長の推定 (person_attrs.estimate) を simhost で動かし、切れたら手元の CPU へ移す。"""
from __future__ import annotations

import io
import json
import os
import queue
import shlex
import statistics
import subprocess
import sys
import tarfile
import threading
import time
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np

from . import person_attrs as pa

ROOT = Path(__file__).resolve().parents[2]
HOST = os.environ.get("ROBOT_POSE_REMOTE_HOST") or "simhost"
TIMEOUT_S = float(os.environ.get("ROBOT_POSE_REMOTE_TIMEOUT_S") or 1.0)
START_TIMEOUT_S = float(os.environ.get("ROBOT_POSE_REMOTE_START_S") or 90.0)   # simhost で torch とモデルを読む時間
RDIR = "robot_pose_remote"
# venv と lap の置き場は絶対パスで指定する。
# コードとモデルは入ったアカウントの ~/robot_pose_remote へ送る。
RPY = os.environ.get("ROBOT_POSE_REMOTE_PY") or "/path/to/organizer_package/.venv/bin/python"
RLIB = os.environ.get("ROBOT_POSE_REMOTE_LIB") or "/path/to/robot_pose_remote/pylib"
_WIN_SSH = r"C:\Windows\System32\OpenSSH\ssh.exe"
SSH = os.environ.get("ROBOT_POSE_SSH") or (_WIN_SSH if os.name == "nt" and os.path.exists(_WIN_SSH) else "ssh")
SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=2"]
# simhost で動かす命令 (ROBOT_POSE_REMOTE_CMD=local は自己検査用で、手元の python で同じ通り道を確かめる)
# RLIB = 追跡用の lap 0.5.13 だけを入れた置き場
REMOTE_CMD = f"cd ~/{RDIR} && PYTHONPATH=src:pystub:{RLIB} YOLO_AUTOINSTALL=False exec {RPY} -u scripts/tools/pose_serve.py"
_ENV_PASS = ("EGO_CAM_FOV_DEG", "ROBOT_FACE_W_M", "ROBOT_CAM_HEIGHT_M", "ROBOT_CAM_PITCH_DEG", "ROBOT_LOCK_FRONT_DEG",
             "ROBOT_LOCK_DWELL_S", "ROBOT_LOCK_MAX_DIST_M", "ROBOT_LOCK_FACING_DEG", "ROBOT_REID_FACE_MIN",
             "ROBOT_REID_MIN_SIM", "ROBOT_REID_R0_M", "ROBOT_REID_SPEED_MPS", "ROBOT_HEAD_SMOOTH_N", "USER_HEIGHT_M",
             "ROBOT_SWITCH_WINDOW_S", "ROBOT_SWITCH_CLOSER_M", "ROBOT_SWITCH_RECENT_S", "ROBOT_LOCK_NEED_FACE",
             "ROBOT_VENUE_M_PER_X", "ROBOT_VENUE_M_PER_Y",
             "ROBOT_REID_MAX_R_M", "ROBOT_REID_MAX_DIST_M", "ROBOT_BOSS_TENTATIVE", "ROBOT_BOSS_TENTATIVE_R_M",
             "ROBOT_TENTATIVE_FACE_REJECT", "ROBOT_TENTATIVE_COLOR_REJECT")


def _dec(b: bytes) -> str:
    """simhost の返事は UTF-8、Windows の ssh 自身のエラーは cp932。"""
    try:
        return b.decode("utf-8")
    except UnicodeDecodeError:
        return b.decode("cp932", "replace")


def _np(o):
    return o.tolist() if hasattr(o, "tolist") else str(o)


# ── ロックの記憶 (simhost → 手元) ─────────────────────────────────────────────
def export_lock() -> dict:
    """今のロックの記憶。simhost の pose_serve.py が毎回の返事に付ける。"""
    now = time.time()
    return {"locked": pa._boss_id is not None,
            "color": None if pa._boss_color is None else np.round(pa._boss_color, 5).tolist(),
            "face": None if pa._boss_face is None else np.round(pa._boss_face, 5).tolist(),
            "face_px": int(pa._boss_face_px),
            "xy": None if pa._boss_xy is None else [round(float(v), 3) for v in pa._boss_xy],
            "seen_age_s": round(now - pa._boss_seen_t, 2) if pa._boss_seen_t else None,
            "lock_age_s": None if pa._lock_t is None else round(now - pa._lock_t, 2),
            "switched": bool(pa._switched)}


def import_lock(m: dict, recv_t: float) -> None:
    """simhost で最後に受けた記憶を手元の person_attrs に入れる。部長の番号は「見失い中」(-1) にして取り戻しに任せる。"""
    with pa._lock:
        pa._dwell.clear()
        pa._last_t = None
        if not m.get("locked"):
            pa._boss_id = pa._boss_color = pa._boss_face = pa._boss_xy = None
            pa._boss_face_px, pa._boss_seen_t = 0, 0.0
            pa._lock_t, pa._switched = None, False
            return
        pa._boss_id = -1
        pa._boss_color = None if m.get("color") is None else np.asarray(m["color"], np.float32).reshape(16, 8)
        pa._boss_face = None if m.get("face") is None else np.asarray(m["face"], np.float32).reshape(-1)
        pa._boss_face_px = int(m.get("face_px") or 0)
        pa._boss_xy = None if m.get("xy") is None else tuple(m["xy"])
        age = m.get("seen_age_s")
        pa._boss_seen_t = 0.0 if age is None else recv_t - float(age)
        la = m.get("lock_age_s")
        pa._lock_t = None if la is None else recv_t - float(la)
        pa._switched = bool(m.get("switched"))
        if pa._boss_color is None:      # 色が無いと取り戻しの照合ができない (ロック直後に切れた場合など)
            pa._boss_color = np.zeros((16, 8), np.float32)


# ── simhost との 1 本の ssh ──────────────────────────────────────────────────
class _Remote:
    def __init__(self, argv: list):
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  creationflags=flags)
        self.q: queue.Queue = queue.Queue()
        self.err: deque = deque(maxlen=20)
        threading.Thread(target=self._read, args=(self.p.stdout, self.q.put, True), daemon=True).start()
        threading.Thread(target=self._read, args=(self.p.stderr, self.err.append, False), daemon=True).start()

    @staticmethod
    def _read(f, put, mark_end: bool) -> None:
        for line in iter(f.readline, b""):
            put(_dec(line).rstrip())
        if mark_end:
            put(None)       # ssh が終わった

    def recv(self, timeout: float) -> dict:
        end = time.monotonic() + timeout
        while True:
            try:
                line = self.q.get(timeout=max(0.0, end - time.monotonic()))
            except queue.Empty:
                raise TimeoutError(f"{timeout:.1f} 秒返事なし") from None
            if line is None:
                raise ConnectionError("ssh が終わりました: " + " / ".join(list(self.err)[-3:]))
            if line.startswith("{"):
                return json.loads(line)
            self.err.append("(標準出力) " + line[:200])
            _log(f"simhost から JSON でない行を読み飛ばしました: {line[:200]!r}")

    def call(self, obj: dict, timeout: float) -> dict:
        try:
            self.p.stdin.write((json.dumps(obj, default=_np) + "\n").encode())
            self.p.stdin.flush()
        except OSError as e:
            raise ConnectionError(f"送れません: {e}") from None
        return self.recv(timeout)

    def close(self) -> None:
        try:
            self.p.stdin.close()
        except OSError:
            pass
        try:
            self.p.kill()
        except OSError:
            pass


def _argv() -> list:
    if os.environ.get("ROBOT_POSE_REMOTE_CMD") == "local":     # 自己検査: 手元の python で同じ通り道 (ssh なし)
        return [sys.executable, "-u", str(ROOT / "scripts/tools/pose_serve.py")]
    # カメラ・ロックの値は手元の起動 bat が決めたものを、simhost の python にそのまま渡す (cd の後に置く)
    envs = " ".join(f"{k}={shlex.quote(os.environ[k])}" for k in _ENV_PASS if os.environ.get(k))
    return [SSH, *SSH_OPTS, HOST, REMOTE_CMD.replace("PYTHONPATH=", f"{envs} PYTHONPATH=", 1)]


def open_remote(timeout: float = START_TIMEOUT_S) -> tuple:
    """simhost で pose_serve.py を起こし、準備の返事を待つ。(_Remote or None, 理由)。"""
    try:
        r = _Remote(_argv())
    except OSError as e:
        return None, f"ssh を起動できません ({e})"
    try:
        ready = r.recv(timeout)
    except (TimeoutError, ConnectionError, ValueError) as e:
        r.close()
        return None, f"simhost で推定を起動できません ({e})"
    if not ready.get("ready"):
        r.close()
        return None, f"simhost で推定を使えません ({ready.get('reason') or ready.get('status')})"
    return r, ""


# ── 推定の入口 (user_estimator._tick_pose と yolo_view が呼ぶ) ─────────────
_remote: Optional[_Remote] = None
_tried = False
_mem: Optional[tuple] = None        # (記憶, 受けた時刻)
_rtt: deque = deque(maxlen=20)
state = {"mode": "local", "reason": "ROBOT_POSE_REMOTE が simhost でない", "switched_at": None}


def _log(msg: str) -> None:
    print(f"[推定] {msg}", flush=True)


def _fallback(reason: str) -> None:
    global _remote
    if _remote is not None:
        _remote.close()
    _remote = None
    carried = "なし (ロック前)"
    if _mem is not None:
        import_lock(*_mem)
        if _mem[0].get("locked"):
            carried = "ロック中・" + ("顔あり" if _mem[0].get("face") else "顔なし") + "・" + (
                "位置あり" if _mem[0].get("xy") else "位置なし")
    state.update(mode="local", reason=reason, switched_at=time.time())
    _log(f"simhost → 手元 CPU へ移しました ({reason})。部長の記憶の引き継ぎ: {carried}")


_call_lock = threading.Lock()       # 推定の糸とリセットの糸が同じ ssh に同時に書かないように


def estimate(jpeg_b64: str, robot_pose: Optional[tuple] = None) -> dict:
    with _call_lock:
        r = _estimate_remote(jpeg_b64, robot_pose)
    if r is not None:
        return r
    r = pa.estimate(jpeg_b64, robot_pose=robot_pose)
    r["infer"] = "local"
    r["infer_reason"] = state.get("reason")
    return r


def _estimate_remote(jpeg_b64: str, robot_pose: Optional[tuple]) -> Optional[dict]:
    """simhost で推定できたら結果、手元で推定すべきなら None。"""
    global _remote, _tried, _mem
    if not _tried:
        _tried = True
        if (os.environ.get("ROBOT_POSE_REMOTE") or "").strip() == "simhost":
            _remote, why = open_remote()
            if _remote is None:
                state.update(mode="local", reason=why)
                _log(f"手元 CPU で推定します ({why})")
            else:
                state.update(mode="simhost", reason="")
                _log("simhost で推定します")
    if _remote is not None:
        t0 = time.perf_counter()
        try:
            r = _remote.call({"b64": jpeg_b64, "pose": list(robot_pose) if robot_pose else None}, TIMEOUT_S)
        except (TimeoutError, ConnectionError, ValueError) as e:
            _fallback(f"{type(e).__name__}: {e}")
        else:
            _rtt.append(time.perf_counter() - t0)
            m = r.pop("lockmem", None)
            if m is not None:
                _mem = (m, time.time())
            r["infer"] = "simhost"
            r["rtt_s"] = round(_rtt[-1], 3)
            return r
    return None


def reset_lock() -> None:
    """システムリセット・「部長を決め直す」。手元と simhost の両方のロックを消す。"""
    global _mem
    with _call_lock:
        pa.reset_lock()
        _mem = None
        if _remote is not None:
            try:
                _remote.call({"cmd": "reset"}, TIMEOUT_S)
            except (TimeoutError, ConnectionError, ValueError) as e:
                _fallback(f"リセットを送れません: {type(e).__name__}: {e}")


def summary() -> str:
    if state["mode"] == "simhost" and _rtt:
        return f"simhost (往復 中央値 {statistics.median(_rtt):.2f} 秒)"
    return f"手元 CPU ({state['reason']})"


# ── 起動時の確認 (run_realrobot.sh・run_yolo.sh) ───────────────────────────
def _tar(paths: list) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        for src, arc in paths:
            t.add(str(src), arcname=arc, filter=lambda ti: None if "__pycache__" in ti.name else ti)
    return buf.getvalue()


def _ssh(cmd: str, data: bytes = b"", timeout: float = 120) -> subprocess.CompletedProcess:
    return subprocess.run([SSH, *SSH_OPTS, HOST, cmd], input=data, capture_output=True, timeout=timeout)


def sync() -> str:
    """コード (src/robot_adapter・pose_serve.py・pystub) を毎回、モデルは simhost に同じ大きさのものが無いときだけ送る。"""
    code = _tar([(ROOT / "src/robot_adapter", "src/robot_adapter"), (ROOT / "scripts/tools/pose_serve.py",
                 "scripts/tools/pose_serve.py"), (ROOT / "scripts/compat/pystub", "pystub")])
    p = _ssh(f"mkdir -p ~/{RDIR} && tar -xf - -C ~/{RDIR}", code)
    if p.returncode != 0:
        return f"コードを送れません (rc={p.returncode}: {_dec(p.stderr).strip()[-200:]})"
    models = [Path(m) for m in (pa.POSE_MODEL, pa.FACE_MODEL, pa.FER_MODEL, pa.SFACE_MODEL)]
    p = _ssh(f"mkdir -p ~/{RDIR}/data/models && cd ~/{RDIR}/data/models && stat -c '%n %s' *")
    have = dict(line.rsplit(" ", 1) for line in p.stdout.decode().splitlines() if " " in line)
    need = [m for m in models if m.exists() and have.get(m.name) != str(m.stat().st_size)]
    if need:
        p = _ssh(f"tar -xf - -C ~/{RDIR}/data/models", _tar([(m, m.name) for m in need]), timeout=600)
        if p.returncode != 0:
            return f"モデルを送れません (rc={p.returncode}: {_dec(p.stderr).strip()[-200:]})"
    return ""


def check(n: int = 5) -> int:
    """起動 bat から。simhost へ送り、試しの画像を n 回推定させて往復を出す。使えれば 0、使えなければ 1。"""
    import base64  # noqa: PLC0415
    why = sync() if not os.environ.get("ROBOT_POSE_REMOTE_CMD") else ""
    if why:
        print(f"  推定   : 手元 CPU（{why}）", flush=True)
        return 1
    r, why = open_remote()
    if r is None:
        print(f"  推定   : 手元 CPU（{why}）", flush=True)
        return 1
    import ultralytics  # noqa: PLC0415
    img = Path(ultralytics.__file__).parent / "assets" / "zidane.jpg"
    b64 = base64.b64encode(img.read_bytes()).decode()
    ts = []
    try:
        for _ in range(n):
            t0 = time.perf_counter()
            res = r.call({"b64": b64, "pose": None}, 10.0)
            ts.append(time.perf_counter() - t0)
            if res.get("error"):
                raise ValueError(res["error"])
        r.call({"cmd": "reset"}, 10.0)
    except (TimeoutError, ConnectionError, ValueError) as e:
        print(f"  推定   : 手元 CPU（simhost で試しの推定に失敗: {type(e).__name__}: {e}）", flush=True)
        return 1
    finally:
        r.close()
    print(f"  推定   : simhost（往復 中央値 {statistics.median(ts[1:] or ts):.2f} 秒、試しの {n} 回。"
          f"切れたら手元 CPU へ移ります）", flush=True)
    return 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["check"]:
        sys.exit(check())
    print("使い方: python -m robot_adapter.pose_remote check")
    sys.exit(2)
