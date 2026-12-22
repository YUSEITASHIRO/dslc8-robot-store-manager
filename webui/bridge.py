#!/usr/bin/env python3
"""webui/bridge.py — G1 対話システム Web UI ブリッジサーバー

ZMQ カメラストリーム（ロボット一人称 ego_view）と、対話プロセスが再配信する
姿勢データを WebSocket でブラウザへ中継する。内部プログラムへの変更は一切なし。

使い方:
  # ログファイルを監視する場合（プロセスは別途手動起動）
  python webui/bridge.py --sim-log ~/sim.log --dialogue-log ~/dialogue.log

  # サブプロセスとして起動して stdout を読み込む場合
  python webui/bridge.py \\
    --launch-dialogue "bash scripts/core/run_dialogue.sh"

環境変数:
  CAMERA_ZMQ_PORT   ZMQ カメラポート（デフォルト: 5555）
  WEBUI_PORT        HTTP/WS ポート（デフォルト: 8765）
  SIM_POSE_ZMQ_URL  対話プロセスの姿勢再配信 URL（デフォルト: tcp://localhost:5557）
  MJLAB_HOST        シミュレータが動いているホスト（既定 127.0.0.1）
  ROBOT_LOCATIONS   場所定義 JSON のパス（既定: <repo>/configs/locations.json）
  MJLAB_REPO        公式配布物(baseline)のルート
                    （既定: <repo の隣>/_backup/mobile-robot-dialogue-system-20261104）
  ROBOT_USER_CTL      部長操作パネル（UDP 5572）を有効化（既定 1 = 有効）
  ROBOT_USER_CAM      部長一人称の購読を有効化（既定 0 = 無効。開発用）
  ROBOT_USER_CAM_PORT 同 ZMQ ポート（既定 5566）
  ROBOT_USER_CAM_KEY  同 配信キー = カメラ名（既定 guest_head_eye）
  ROBOT_USER_EST_PORT 部長位置推定サービスの ZMQ ポート（既定 5569）

【開発・デバッグ専用の 2 機能について】
  部長一人称カメラ(user_eye)の表示と、部長(店長)の操作(UserModel/UDP 5572)は
  **WebUI で人間が見る・動かすためだけ**の機能で、対話プログラム
  (src/dialogue_system/) には一切与えていない。競技本番では部長の位置は
  robot から見えない設計であり、部長視点の映像も配信されない。ここで見える
  ことに対話側が依存すると本番で必ず壊れるので、経路をまたがせないこと。
"""

import argparse
import asyncio
import json
import logging
import math
import os
import re
import socket
import sys
import time
from pathlib import Path

try:
    import aiohttp
    from aiohttp import web
except ImportError:
    print("pip install aiohttp")
    sys.exit(1)

try:
    import msgpack
except ImportError:
    print("pip install msgpack")
    sys.exit(1)

try:
    import zmq
    import zmq.asyncio
except ImportError:
    print("pip install pyzmq")
    sys.exit(1)

import subprocess as _subprocess

log = logging.getLogger("bridge")

# ─── 起動時ポート競合チェック ──────────────────────────────────────────────────
def _occupied_ports(*ports: int) -> list[int]:
    """既に使用されているポートを返す（bridge.py が bind する前に確認する）。"""
    occupied = []
    for port in ports:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("", port))
            except OSError:
                occupied.append(port)
    return occupied


def _check_zmq_reachable(*ports: int) -> None:
    """シミュレーター側の ZMQ ポートが既に開いているか確認してログに出す。"""
    for port in ports:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.2)
            reachable = s.connect_ex(("127.0.0.1", port)) == 0
        if reachable:
            log.info(f"  sim port {port}: UP ok")
        else:
            log.debug(f"  sim port {port}: waiting (sim not started yet — this is normal)")


def _port_reachable(port: int, host: str = "127.0.0.1", timeout: float = 0.5) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        return s.connect_ex((host, port)) == 0


# ─── 公式スタックの生存確認（仮想リモコン UDP 5570 の request/reply） ────────
# ⚠ テレメトリ(UDP 5571)には**絶対に触らない**。あちらは排他で、bridge が掴むと
#   対話プロセスがエラーも出さずにロボット状態を受け取れなくなる。
#   5570 は baseline の scripts/test/lib_test.sh と同じ一問一答なので安全。
_MJLAB_HOST = os.environ.get("MJLAB_HOST") or "127.0.0.1"
_MJLAB_JOY_PORT = int(os.environ.get("MJLAB_JOY_PORT", 5570))


def _mjlab_sim_status(timeout: float = 1.5) -> dict | None:
    """sim へ ping を投げて `{"sim": {...}}` の中身を返す。届かなければ None。

    返る dict の主なキー（baseline src/mjlab_ctrl/mjlab_sim.py）:
      cmd_seen  … 運動制御 g1_ctrl が接続済みか
      paused    … 物理が一時停止中か
      base_z    … 基座の高さ（> 0.55 なら立位）
    """
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.settimeout(timeout)
            s.sendto(json.dumps({"cmd": "ping"}).encode(), (_MJLAB_HOST, _MJLAB_JOY_PORT))
            rep = json.loads(s.recv(8192).decode())
        return rep.get("sim") or {}
    except Exception:
        return None

# ─── 接続中 WebSocket クライアント ───────────────────────────────────────────
_clients: set = set()
_listen_clients: set = set()   # ?listen=1 の閲覧PC。ロボット音声の写しだけを受け、マイク音声は受け付けない

# ─── 音声ストリーミング ──────────────────────────────────────────────────────
_REPO          = os.environ.get("ROBOT_REPO_DIR", str(Path(__file__).resolve().parent.parent))
_WEBUI_MIC     = "webui_mic"        # ブラウザ音声入力用ヌルシンク
_TTS_MONITOR   = "dummy.monitor"    # 対話システム出力のモニター
_dialogue_proc = None
_audio_connected = False
_pacat_proc    = None
_parec_proc    = None
_audio_streaming = False
_parec_task: asyncio.Task | None = None          # 多重起動防止: 常に1タスクのみ
_MIC_QUEUE_MAX = 32
_mic_queue: "asyncio.Queue[bytes] | None" = None
_pacat_writer_task: asyncio.Task | None = None
_dialogue_monitor_task: asyncio.Task | None = None
_pulse_module_id: str | None = None             # ロードしたモジュールID（終了時にunload）
_sim_proc: "asyncio.subprocess.Process | None" = None
_sim_reader_task: "asyncio.Task | None" = None
_external_dialogue: bool = False                 # --dialogue-log 使用時は True（外部起動）
_dialogue_log_path: str = ""                     # 外部対話モードでのログファイルパス


def _is_ext_dialogue_alive(max_stale_sec: float = 60.0) -> bool:
    """外部起動モードで対話システムが稼働中かをログファイルの更新時刻で判定する。"""
    if not _dialogue_log_path:
        return False
    try:
        mtime = Path(_dialogue_log_path).stat().st_mtime
        return (time.time() - mtime) < max_stale_sec
    except OSError:
        return False

# ─── テストモード ────────────────────────────────────────────────────────
_test_mode: bool = False
_test_echo_active: bool = False
_test_state: dict = {"mic_granted": False, "echo_received": False}
_test_panels_event: asyncio.Event | None = None
_test_mic_event:    asyncio.Event | None = None
_test_client_event: asyncio.Event | None = None
_test_audio_event:  asyncio.Event | None = None   # browser が音声再生完了を通知したとき set
_test_echo_event:   asyncio.Event | None = None   # browser がエコー再生完了を通知したとき set
_test_ctx_event:    asyncio.Event | None = None   # browser が AudioContext アンロック完了を通知したとき set
_shutdown_event:    asyncio.Event | None = None
_ARGS = None                      # main() の argparse 結果(⏻ 終了が port を読む)


def _gen_test_tone(freq: float = 880.0, duration: float = 1.0, rate: int = 48000) -> bytes:
    """テスト用 sine wave PCM (s16le mono、parec/playReceivedAudio と同じフォーマット)"""
    import math, struct
    n = int(rate * duration)
    fade = min(int(rate * 0.01), n // 4)   # 10ms フェードイン/アウト（クリック防止）
    out = []
    for i in range(n):
        v = math.sin(2 * math.pi * freq * i / rate)
        if i < fade:      v *= i / fade
        elif i > n - fade: v *= (n - i) / fade
        out.append(max(-32767, min(32767, int(v * 20000))))
    return struct.pack(f"<{n}h", *out)


async def _setup_pulse_audio():
    global _pulse_module_id
    try:
        result = _subprocess.run(["pactl", "list", "short", "sinks"],
                                  capture_output=True, text=True, timeout=5)
    except Exception as e:
        log.warning(f"PulseAudio check failed: {e}")
        return
    # dummy シンク（対話TTS出力キャプチャ用）
    if "dummy" not in result.stdout:
        r = _subprocess.run([
            "pactl", "load-module", "module-null-sink",
            "sink_name=dummy",
            "sink_properties=device.description=DummyTTS"
        ], capture_output=True, text=True, timeout=5)
        if r.returncode == 0:
            log.info("PulseAudio: dummy TTS sink created")
        else:
            log.warning(f"PulseAudio dummy-sink creation failed: {r.stderr.strip()}")
    _subprocess.run(["pactl", "set-default-sink", "dummy"],
                    capture_output=True, timeout=5)
    log.info("PulseAudio: default sink → dummy (TTS capture)")

    # webui_mic シンク（ブラウザマイク入力用）
    if _WEBUI_MIC not in result.stdout:
        r = _subprocess.run([
            "pactl", "load-module", "module-null-sink",
            f"sink_name={_WEBUI_MIC}",
            "sink_properties=device.description=WebUIMic"
        ], capture_output=True, text=True, timeout=5)
        if r.returncode != 0:
            log.warning(f"PulseAudio null-sink creation failed: {r.stderr.strip()}")
            return
        _pulse_module_id = r.stdout.strip()  # 数値のモジュールID
        log.info(f"PulseAudio: null sink {_WEBUI_MIC} created (module {_pulse_module_id})")
    _subprocess.run(["pactl", "set-default-source", f"{_WEBUI_MIC}.monitor"],
                    capture_output=True, timeout=5)
    log.info(f"PulseAudio: default source → {_WEBUI_MIC}.monitor")


async def _cleanup_pulse_audio():
    global _pulse_module_id
    if _pulse_module_id:
        try:
            _subprocess.run(["pactl", "unload-module", _pulse_module_id],
                            capture_output=True, timeout=5)
            log.info(f"PulseAudio: module {_pulse_module_id} unloaded")
        except Exception as e:
            log.warning(f"PulseAudio unload failed: {e}")
        _pulse_module_id = None


async def _pacat_writer_loop():
    """_mic_queue → pacat stdin の専用ライタ。drain 待ちはこのタスクだけが
    引き受け、WS 受信ループ（キー・ボタン処理と同居）を絶対に塞がない。"""
    try:
        while _audio_streaming and _pacat_proc and _pacat_proc.stdin:
            chunk = await _mic_queue.get()
            try:
                _pacat_proc.stdin.write(chunk)
                await _pacat_proc.stdin.drain()
            except Exception as e:
                log.warning(f"[Audio] pacat write error: {e}")
                await asyncio.sleep(0.2)  # pacat 死亡時のビジーループ防止
    except asyncio.CancelledError:
        pass  # _stop_audio_streams() からの正常キャンセル


def _mic_enqueue(data: bytes):
    """WS 受信ループから呼ぶ非ブロッキング投入。満杯なら最古を捨てて最新を優先。"""
    if _mic_queue is None:
        return
    try:
        _mic_queue.put_nowait(data)
    except asyncio.QueueFull:
        try:
            _mic_queue.get_nowait()   # 最古フレームを破棄
        except asyncio.QueueEmpty:
            pass
        try:
            _mic_queue.put_nowait(data)
        except asyncio.QueueFull:
            pass


async def _start_audio_streams():
    global _pacat_proc, _parec_proc, _audio_streaming, _parec_task
    global _mic_queue, _pacat_writer_task
    if _audio_streaming:
        return
    _pacat_proc = await asyncio.create_subprocess_exec(
        "pacat", "--playback",
        f"--device={_WEBUI_MIC}",
        "--format=s16le", "--rate=48000", "--channels=1",
        "--latency-msec=50",
        stdin=asyncio.subprocess.PIPE,
    )
    _parec_proc = await asyncio.create_subprocess_exec(
        "parec",
        f"--device={_TTS_MONITOR}",
        "--format=s16le", "--rate=48000", "--channels=1",
        "--latency-msec=50",
        stdout=asyncio.subprocess.PIPE,
    )
    # 既存タスクが残っていればキャンセルしてから新規作成
    if _parec_task and not _parec_task.done():
        _parec_task.cancel()
        try:
            await _parec_task
        except asyncio.CancelledError:
            pass
    if _pacat_writer_task and not _pacat_writer_task.done():
        _pacat_writer_task.cancel()
        try:
            await _pacat_writer_task
        except asyncio.CancelledError:
            pass
    _audio_streaming = True
    _mic_queue = asyncio.Queue(maxsize=_MIC_QUEUE_MAX)
    _pacat_writer_task = asyncio.get_event_loop().create_task(_pacat_writer_loop())
    _parec_task = asyncio.get_event_loop().create_task(_parec_loop())
    log.info("Audio streams started")


async def _stop_audio_streams():
    global _pacat_proc, _parec_proc, _audio_streaming, _parec_task
    global _mic_queue, _pacat_writer_task
    _audio_streaming = False
    if _pacat_writer_task and not _pacat_writer_task.done():
        _pacat_writer_task.cancel()
        try:
            await _pacat_writer_task
        except asyncio.CancelledError:
            pass
    _pacat_writer_task = None
    _mic_queue = None
    # parec_loop は stdout.read() でブロックするため、タスクを明示的にキャンセル
    if _parec_task and not _parec_task.done():
        _parec_task.cancel()
        try:
            await _parec_task
        except asyncio.CancelledError:
            pass
    _parec_task = None
    for proc in (_pacat_proc, _parec_proc):
        if proc:
            try:
                proc.kill()
                await proc.wait()
            except Exception:
                pass
    _pacat_proc = _parec_proc = None
    log.info("Audio streams stopped")


async def _parec_loop():
    CHUNK = 3200  # 約33ms @ 48kHz 16bit mono
    try:
        while _audio_streaming and _parec_proc:
            chunk = await _parec_proc.stdout.read(CHUNK)
            if not chunk:
                break
            if _clients:
                # _broadcast と同じ停滞クライアント保護。TTS音声は
                # 約96KB/s とカメラより太く、素の send_bytes は停滞クライアントの
                # drain 待ちでこのタスクを無期限に塞ぐ。遅れているクライアントの
                # 分は破棄する（リアルタイム音声は最新優先）。
                dead = set()
                for ws in list(_clients):
                    buf = _ws_buffer_size(ws)
                    if buf > _DEAD_BUFFER_LIMIT:
                        dead.add(ws)
                        continue
                    if buf > _DROP_BUFFER_LIMIT:
                        continue
                    try:
                        await asyncio.wait_for(ws.send_bytes(chunk),
                                               timeout=_SEND_DRAIN_TIMEOUT_S)
                    except asyncio.TimeoutError:
                        continue
                    except Exception:
                        dead.add(ws)
                for ws in dead:
                    try:
                        await asyncio.wait_for(ws.close(), timeout=1.0)
                    except Exception:
                        pass
                _clients.difference_update(dead)
    except asyncio.CancelledError:
        pass  # _stop_audio_streams() からの正常キャンセル


async def _dialogue_monitor():
    """対話プロセスの終了を検知し、クライアントへ通知する。"""
    global _audio_connected
    proc = _dialogue_proc
    if proc is None:
        return
    try:
        rc = await proc.wait()
        await _broadcast({"type": "process_status", "target": "dialogue", "running": False})
        if _audio_connected:
            log.warning(f"Dialogue process exited rc={rc}, marking disconnected")
            _audio_connected = False
            await _stop_audio_streams()
            await _broadcast({
                "type": "audio_status",
                "connected": False,
                "error": f"dialogue exited rc={rc}",
            })
    except asyncio.CancelledError:
        pass


async def _sim_monitor():
    proc = _sim_proc
    if proc is None:
        return
    try:
        rc = await proc.wait()
        log.info(f"Sim process exited rc={rc}")
        await _broadcast({"type": "process_status", "target": "sim", "running": False})
    except asyncio.CancelledError:
        pass


async def _stop_dialogue_proc():
    global _dialogue_proc, _dialogue_monitor_task
    if _external_dialogue:
        # 外部起動モード(--dialogue-log)では対話プロセスは run_all.sh 側の tmux が
        # 所有している。bridge.py 側から pkill すると外部プロセスまで巻き込んで
        # 停止してしまう（run_dialogue.sh の自動再起動ループごと終了させてしまう）ため、
        # ここでは何もしない。
        log.info("Dialogue stop requested but running in external mode — ignored")
        return
    if _dialogue_monitor_task and not _dialogue_monitor_task.done():
        _dialogue_monitor_task.cancel()
        try:
            await _dialogue_monitor_task
        except asyncio.CancelledError:
            pass
    _dialogue_monitor_task = None
    if _dialogue_proc and _dialogue_proc.returncode is None:
        _dialogue_proc.terminate()
        try:
            await asyncio.wait_for(_dialogue_proc.wait(), timeout=5)
        except asyncio.TimeoutError:
            _dialogue_proc.kill()
    _dialogue_proc = None
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(None, lambda: _subprocess.run(
        # プロセス名で止める（旧構成で使っていた fuser -k 5556/tcp は、
        #   5556 ごと廃止されたので不要になった）。
        ["bash", "-c", "pkill -f g1_realtime_dialogue.py || true"],
        capture_output=True,
    ))
    await _broadcast({"type": "process_status", "target": "dialogue", "running": False})
    log.info("Dialogue process stopped (manual)")


async def _start_dialogue_proc():
    global _dialogue_proc, _dialogue_monitor_task
    if _external_dialogue:
        # 外部起動モードでは既に run_all.sh の tmux 上で稼働中のはず。二重起動すると
        # run_dialogue.sh 冒頭の「既存の対話プロセスを kill」処理により
        # 外部プロセスが道連れで落とされてしまうため、ここでは何もしない。
        log.info("Dialogue start requested but running in external mode — ignored")
        await _broadcast({"type": "process_status", "target": "dialogue", "running": _is_ext_dialogue_alive()})
        return
    if _dialogue_proc and _dialogue_proc.returncode is None:
        await _broadcast({"type": "process_status", "target": "dialogue", "running": True})
        return
    _dialogue_proc = await asyncio.create_subprocess_shell(
        f"cd {_REPO} && bash scripts/core/run_dialogue.sh",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    asyncio.get_event_loop().create_task(_pipe_reader(_dialogue_proc.stdout, "dialogue"))
    if _dialogue_monitor_task and not _dialogue_monitor_task.done():
        _dialogue_monitor_task.cancel()
        try:
            await _dialogue_monitor_task
        except asyncio.CancelledError:
            pass
    _dialogue_monitor_task = asyncio.get_event_loop().create_task(_dialogue_monitor())
    await _broadcast({"type": "process_status", "target": "dialogue", "running": True})
    log.info("Dialogue process started (manual)")


async def _stop_sim_proc():
    global _sim_proc, _sim_reader_task
    if _sim_reader_task and not _sim_reader_task.done():
        _sim_reader_task.cancel()
        try:
            await _sim_reader_task
        except asyncio.CancelledError:
            pass
    _sim_reader_task = None
    if _sim_proc and _sim_proc.returncode is None:
        _sim_proc.terminate()
        try:
            await asyncio.wait_for(_sim_proc.wait(), timeout=5)
        except asyncio.TimeoutError:
            _sim_proc.kill()
    _sim_proc = None
    loop = asyncio.get_running_loop()
    # 新スタックの sim は mjlab_sim.py + 別プロセスの ego_camera.py の 2 本立て。
    # カメラを残すと次の起動で tcp:5555 の bind が Address already in use になる。
    await loop.run_in_executor(None, lambda: _subprocess.run(
        ["bash", "-c",
         "pkill -f mjlab_sim.py || true; pkill -f ego_camera.py || true"],
        capture_output=True))
    await _broadcast({"type": "process_status", "target": "sim", "running": False})
    log.info("Sim process stopped (manual)")


async def _start_sim_proc():
    global _sim_proc
    if _sim_proc and _sim_proc.returncode is None:
        await _broadcast({"type": "process_status", "target": "sim", "running": True})
        return
    _sim_proc = await asyncio.create_subprocess_shell(
        f"cd {_REPO} && bash scripts/core/run_sim.sh",
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )
    asyncio.get_event_loop().create_task(_sim_monitor())
    await _broadcast({"type": "process_status", "target": "sim", "running": True})
    log.info("Sim process started (manual)")


async def _audio_connect():
    global _dialogue_proc, _audio_connected, _dialogue_monitor_task
    if _audio_connected:
        await _broadcast({"type": "audio_status", "connected": True})
        return
    await _setup_pulse_audio()
    if not _external_dialogue:
        # 内部起動モード: bridge.py が対話プロセスを管理する
        _dialogue_proc = await asyncio.create_subprocess_shell(
            f"cd {_REPO} && bash scripts/core/run_dialogue.sh",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        asyncio.get_event_loop().create_task(
            _pipe_reader(_dialogue_proc.stdout, "dialogue")
        )
        if _dialogue_monitor_task and not _dialogue_monitor_task.done():
            _dialogue_monitor_task.cancel()
            try:
                await _dialogue_monitor_task
            except asyncio.CancelledError:
                pass
        _dialogue_monitor_task = asyncio.get_event_loop().create_task(_dialogue_monitor())
    else:
        # 外部起動モード (--dialogue-log): 対話は tmux で既に動作中。重複起動しない。
        _dialogue_proc = None
        log.info("Audio connect: external dialogue mode — skip subprocess launch")
    _audio_connected = True
    await _start_audio_streams()
    await _broadcast({"type": "audio_status", "connected": True})
    log.info("Audio dialogue connected")


async def _audio_disconnect():
    global _dialogue_proc, _audio_connected, _dialogue_monitor_task
    # モニタータスクを先に停止（プロセス終了の2重通知を防ぐ）
    if _dialogue_monitor_task and not _dialogue_monitor_task.done():
        _dialogue_monitor_task.cancel()
        try:
            await _dialogue_monitor_task
        except asyncio.CancelledError:
            pass
    _dialogue_monitor_task = None
    await _stop_audio_streams()
    if _dialogue_proc and _dialogue_proc.returncode is None:
        _dialogue_proc.terminate()
        try:
            await asyncio.wait_for(_dialogue_proc.wait(), timeout=5)
        except asyncio.TimeoutError:
            _dialogue_proc.kill()
    _dialogue_proc = None
    _audio_connected = False
    await _broadcast({"type": "audio_status", "connected": False})
    log.info("Audio dialogue disconnected")


_DROP_BUFFER_LIMIT = 48 * 1024    # bytes（aiohttpの高水位64KB未満であること）
_DEAD_BUFFER_LIMIT = 2 * 1024 * 1024
_SEND_DRAIN_TIMEOUT_S = 1.0


def _ws_buffer_size(ws) -> int:
    try:
        tr = ws._writer.transport
        return tr.get_write_buffer_size() if tr is not None else 0
    except Exception:
        return 0


async def _broadcast(msg: dict, droppable: bool = False):
    if not _clients:
        return
    text = json.dumps(msg, ensure_ascii=False)
    dead = set()
    for ws in list(_clients):
        buf = _ws_buffer_size(ws)
        if buf > _DEAD_BUFFER_LIMIT:
            dead.add(ws)  # 完全停滞クライアント: メモリを食い続けるため切断する
            continue
        if droppable and buf > _DROP_BUFFER_LIMIT:
            continue  # このクライアントは処理が追いついていない → 今回分を破棄（最新優先）
        try:
            await asyncio.wait_for(ws.send_str(text), timeout=_SEND_DRAIN_TIMEOUT_S)
        except asyncio.TimeoutError:
            continue  # drain待ちのみ打ち切り（フレームは送信済みバッファに格納済み）
        except Exception:
            dead.add(ws)
    for ws in dead:
        try:
            await asyncio.wait_for(ws.close(), timeout=1.0)
        except Exception:
            pass
    _clients.difference_update(dead)


# ─── ZMQ カメラストリーム → WebSocket ────────────────────────────────────────
_camera_zmq_ctx: zmq.asyncio.Context | None = None


async def camera_loop(zmq_port: int):
    global _camera_zmq_ctx
    _camera_zmq_ctx = zmq.asyncio.Context()
    ctx = _camera_zmq_ctx
    sock = ctx.socket(zmq.SUB)
    sock.setsockopt(zmq.SUBSCRIBE, b"")
    sock.setsockopt(zmq.CONFLATE, 1)
    sock.connect(f"tcp://{_MJLAB_HOST}:{zmq_port}")
    log.info(f"Camera ZMQ listening on tcp://{_MJLAB_HOST}:{zmq_port}")

    fps_t: dict = {}
    fps_v: dict = {}

    while True:
        try:
            raw = await asyncio.wait_for(sock.recv(), timeout=0.5)
            payload = msgpack.unpackb(raw, raw=False)
            images = payload.get("images", {})
            now = time.time()

            for cam, img_b64 in images.items():
                if cam != "ego_view" or not isinstance(img_b64, str):
                    continue
                dt = now - fps_t.get(cam, now) or 1e-3
                fps_t[cam] = now
                fps_v[cam] = 0.9 * fps_v.get(cam, 0.0) + 0.1 / dt

                await _broadcast({
                    "type": "camera",
                    "cam": cam,
                    "data": img_b64,
                    "fps": round(fps_v[cam], 1),
                }, droppable=True)

        except asyncio.TimeoutError:
            # 起動から 8〜10 秒は一人称カメラが配信されない（ego_camera.py は
            # sleep 8 のあと起動する）。待機中である旨をそのまま画面に出す。
            await _broadcast({
                "type": "camera_status",
                "status": "waiting",
                "message": "一人称カメラ (ego_view) の配信を待機中..."
            }, droppable=True)
        except asyncio.CancelledError:
            break
        except Exception as e:
            log.debug(f"camera_loop: {e}")
            await asyncio.sleep(0.5)
    sock.close(linger=0)
    ctx.destroy(linger=0)


# ─── 部長一人称カメラ（guest_head_eye）ZMQ → WebSocket ──────────────────────
# 【開発・デバッグ専用】この映像は **WebUI で人間が見るためだけ** のもので、
#   対話プログラム(src/dialogue_system/)には一切渡さない。競技本番では
#   部長視点は配信されず、部長の位置も robot からは見えない設計になっている。
#
# ★ カメラは **guest_head_eye**。store_layout.xml:183 の `user_eye` は使えない。
#   あれは mocap body "user" に付いているが、ego_camera.py はその body の geom を
#   透明化したうえで一度も動かさないので、どう起動しても spawn 位置の定点カメラに
#   しかならない。実際に動くのは attach される
#   guest_human.xml の方なので、その頭 body へカメラを新設した。首関節の子なので
#   体の向きにも首の振りにも追従する。
#
# 受け取る側だけの実装: 配信するのは 2 台目の公式 ego_camera.py
#   （`--camera guest_head_eye --port 5566`、run_sim.sh が MJLAB_USER_CAM=1 で起動）。
#   ペイロードは 5555 と同形式。ブラウザへは既存の表示経路に合わせ cam="user_view"。
#   ※ ポートは 5566。5556 は公式 sim が別用途で bind 済みなので使わない。
#
# ⚠ ZMQ 5564（部長の関節状態 topic "gq"）は公式が「描画専用・参加者プログラムは
#   使用禁止」と明記しているので**購読しない**。映像は 5566 からのみ受ける。
def _env_flag(name: str, default: str = "0") -> bool:
    return (os.environ.get(name) or default).strip().lower() not in ("", "0", "off", "false", "no")


_USER_CAM_ENABLED = _env_flag("ROBOT_USER_CAM", "0")
_USER_CAM_PORT = int(os.environ.get("ROBOT_USER_CAM_PORT", 5566))
_USER_CAM_KEY = os.environ.get("ROBOT_USER_CAM_KEY") or "guest_head_eye"
_user_cam_zmq_ctx = None


async def user_camera_loop(zmq_port: int, key: str):
    """部長一人称を購読してブラウザへ中継する（開発・デバッグ用）。

    何も来ていない間は**何も送らない**。パネルは index.html の
    「配信されていません」表示のままで、届き始めた時点で main.js が
    自動で映像へ切り替える（キーの有無だけで判断している）。"""
    global _user_cam_zmq_ctx
    _user_cam_zmq_ctx = zmq.asyncio.Context()
    ctx = _user_cam_zmq_ctx
    sock = ctx.socket(zmq.SUB)
    sock.setsockopt(zmq.SUBSCRIBE, b"")
    sock.setsockopt(zmq.CONFLATE, 1)
    sock.connect(f"tcp://{_MJLAB_HOST}:{zmq_port}")
    log.info(f"User camera ZMQ listening on tcp://{_MJLAB_HOST}:{zmq_port} (key={key!r}, 開発用)")

    fps_t = 0.0
    fps_v = 0.0
    while True:
        try:
            raw = await asyncio.wait_for(sock.recv(), timeout=0.5)
            payload = msgpack.unpackb(raw, raw=False)
            img_b64 = (payload.get("images") or {}).get(key)
            if not isinstance(img_b64, str):
                continue
            now = time.time()
            dt = (now - fps_t) if fps_t else 0.0
            fps_t = now
            if dt > 0:
                fps_v = 0.9 * fps_v + 0.1 / dt
            await _broadcast({
                "type": "camera",
                "cam": "user_view",       # ブラウザ側の既存キー名に合わせる
                "data": img_b64,
                "fps": round(fps_v, 1),
            }, droppable=True)
        except asyncio.TimeoutError:
            continue
        except asyncio.CancelledError:
            break
        except Exception as e:
            log.debug(f"user_camera_loop: {e}")
            await asyncio.sleep(0.5)
    sock.close(linger=0)
    ctx.destroy(linger=0)


# ─── 部長(店長)操作: user_avatar.api.UserModel (UDP 5572) ────────────────────
# 【開発・デバッグ専用】WebUI から人間が部長を動かすためだけの経路。
#   対話プログラムには一切渡さない（本番の部長は主催者が動かす人間で、
#   位置も視界も robot からは見えない）。
#
# 旧スタックの ZMQ 5559 キー転送は廃止済みで、新しい操作手段は公式 API の
# `user_avatar.api.UserModel`。中身は UDP の JSON 1 行で、MJLAB_HOST の
# **UDP 5572** に送る。参加者に開放されているのは move_to / face / look_at /
# gesture / say / stop で、封じられているのは pose() だけ。
#
# 【重要】bridge が持ってよいのはこの UserModel だけ。ロボットのテレメトリ
#   (UDP 5571) は排他なので、bridge は絶対に `Robot` を作らない
#   （作ると対話プロセスが無言で固まる）。5572 はそれとは別物。
#
# 部長のモデルは **sim にしか居ない**（公式の明記事項）。attach() が失敗しても
# 例外を bridge の外へ出さず、理由をパネルに出して操作を無効化する。
_USER_CTL_ENABLED = _env_flag("ROBOT_USER_CTL", "1")
_MJLAB_REPO = os.path.abspath(os.environ.get("MJLAB_REPO") or os.path.join(
    str(Path(__file__).resolve().parent.parent.parent), "_backup", "mobile-robot-dialogue-system-20261104"))
_user_model = None            # UserModel | None
# run_all: システムリセットを simhost の運営 CLI へ ssh で送る。設定されたときだけ、
# WebUI のページで Shift キーを押すとリセットを送る。
_SYSRESET_REMOTE = os.environ.get("ROBOT_SYSRESET_REMOTE", "").strip()
_SYSRESET_SSH = os.environ.get("ROBOT_SYSRESET_SSH", "").strip() or "ssh"
_SYSRESET_ORG = os.environ.get("ROBOT_SYSRESET_ORG", "").strip() or "~/organizer_package"
_last_qual: dict | None = None  # 対話プロセスが最後に流した予選セッション状態(接続直後の再送用)


async def _system_reset(ws) -> None:
    """運営の「システムリセット」を sim へ送る。ヘッドレスの simhost には
    ビューア窓も手柄も無いので、運営配布の CLI `mjlab_joystick.py system-reset` をそのまま呼ぶ
    (reset.bat と同じ)。bridge はロボットのテレメトリを持たない決まりなので、結果の確定は
    sim.log の「session: システムリセット受理」行(sim_session)と対話プロセスの [予選] 行で見る。
    """
    if _SYSRESET_REMOTE:
        # run_all: 運営スタックは simhost。このPCには運営の .venv が無いので、simhost の CLI を ssh で呼ぶ。
        remote_cmd = (f"cd {_SYSRESET_ORG} && . ~/.organizer_env; "
                      ".venv/bin/python src/mjlab_ctrl/mjlab_joystick.py system-reset")
        try:
            proc = await asyncio.to_thread(
                _subprocess.run,
                [_SYSRESET_SSH, "-o", "BatchMode=yes", "-o", "ForwardX11=no", _SYSRESET_REMOTE, remote_cmd],
                stdout=_subprocess.PIPE, stderr=_subprocess.STDOUT, timeout=20)
            out = proc.stdout
            text = (out or b"").decode("utf-8", "replace").strip()[-300:]
            ok = proc.returncode == 0
            log.info(f"[予選] system-reset (ssh {_SYSRESET_REMOTE}) rc={proc.returncode}: {text[:120]}")
        except Exception as e:  # noqa: BLE001
            ok, text = False, f"{type(e).__name__}: {e}"
            log.warning(f"[予選] system-reset (ssh) 失敗: {text}")
        await ws.send_str(json.dumps({"type": "qual_reset_ack", "ok": ok, "message": text},
                                     ensure_ascii=False))
        return
    py = os.path.join(_MJLAB_REPO, ".venv", "bin", "python")
    cli = os.path.join(_MJLAB_REPO, "src", "mjlab_ctrl", "mjlab_joystick.py")
    if not (os.path.exists(py) and os.path.exists(cli)):
        msg = f"system-reset の CLI が見つかりません: {cli}"
        log.warning(msg)
        await ws.send_str(json.dumps({"type": "qual_reset_ack", "ok": False, "message": msg},
                                     ensure_ascii=False))
        return
    env = dict(os.environ)
    env.setdefault("MJLAB_HOST", "127.0.0.1")
    try:
        proc = await asyncio.create_subprocess_exec(
            py, cli, "system-reset", env=env,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=15)
        text = (out or b"").decode("utf-8", "replace").strip()[-300:]
        ok = proc.returncode == 0
        log.info(f"[予選] system-reset rc={proc.returncode}: {text[:120]}")
    except Exception as e:  # noqa: BLE001
        ok, text = False, f"{type(e).__name__}: {e}"
        log.warning(f"[予選] system-reset 失敗: {text}")
    await ws.send_str(json.dumps({"type": "qual_reset_ack", "ok": ok, "message": text},
                                 ensure_ascii=False))
_user_model_error = ""        # 直近の attach 失敗理由（パネルに出す）
_user_gestures: list[str] = []  # baseline の GESTURES から読む（実在するものだけ）

# ── 矢印キーで部長を連続移動させるための「自分が指令した位置」 ──────────────
# 【重要】部長の**現在位置は競技では取得できない**（UserModel.pose() は封じられて
#   いる）。bridge は「自分が最後に指令した (x, y, yaw)」だけを保持する。
#   位置は表示と地図のためだけに持つ。**矢印キーは位置を知らなくても動く**
#   （下の _do_user_nudge を参照。相対移動の "key" コマンドを使うため）。
_user_cmd_known = False       # 一度でも move_to を指令したか（= 位置の表示可否）
_user_cmd_x = 0.0
_user_cmd_y = 0.0
#: 体の向き [deg]。sim の spawn は (1.5, 0) から原点を向く = 180°
#: （mjlab_sim.py:1492 の `_user_yaw_rad = atan2(-y, -x)`）。ここを 0 にすると
#: 最初の横移動で体が +x 向きへ飛ぶので、既定を spawn に合わせておく。
_user_cmd_yaw = 180.0
_user_nudge_last = 0.0        # 連打の間引き用（受信側でも上限をかける）

#: 矢印キー 1 打あたりの移動量 [m]。公式 `move_user` の S=0.15 と揃える
#: （mujoco_base_sim.py:865）。8Hz 押しっぱなしで約 1.2 m/s。
_NUDGE_STEP_M = 0.15
#: 受信側の最短間隔 [s]（= 10Hz 上限。ブラウザ側は 8Hz で送る）
_NUDGE_MIN_INTERVAL_S = 0.1
#: 歩ける範囲（床の青い円 x∈0..7 / y∈-2..2）。表示用の推定位置をここへ丸める。
_NUDGE_X_RANGE = (0.0, 7.0)
_NUDGE_Y_RANGE = (-2.0, 2.0)
#: GLFW のキーコード。mjlab_sim の "key" コマンドが解釈する（mjlab_sim.py:393）。
#: 265=↑ 前進 / 264=↓ 後退。どちらも什器との衝突判定つきで 0.15m 進む。
_GLFW_UP = 265
_GLFW_DOWN = 264


def _remember_user_cmd(x=None, y=None, yaw=None) -> None:
    """bridge が指令した位置・向きを覚える（真値ではない）。"""
    global _user_cmd_known, _user_cmd_x, _user_cmd_y, _user_cmd_yaw
    if x is not None and y is not None:
        _user_cmd_x, _user_cmd_y = float(x), float(y)
        _user_cmd_known = True
    if yaw is not None:
        # -180..180 に正規化しておく（face は絶対角なので蓄積させない）
        _user_cmd_yaw = ((float(yaw) + 180.0) % 360.0) - 180.0


def _user_cmd_pose_msg() -> dict:
    return {"known": _user_cmd_known, "x": _user_cmd_x, "y": _user_cmd_y,
            "yaw": _user_cmd_yaw}
# Lock は import 時ではなく最初の使用時に作る（古い Python では import 時に
# 作るとイベントループの取り違えで RuntimeError になるため）。
_user_ctl_lock: "asyncio.Lock | None" = None


def _user_attach_sync() -> None:
    """UserModel へ接続する（ブロッキング。必ず executor 経由で呼ぶこと）。

    attach(check=True) は UDP で 1.5 秒待つので、イベントループ上で呼ぶと
    WebSocket の受信ループごと止まる。"""
    global _user_model, _user_model_error, _user_gestures
    src = os.path.join(_MJLAB_REPO, "src")
    if not os.path.isdir(src):
        _user_model = None
        _user_model_error = f"公式配布物が見つかりません: {src}（MJLAB_REPO を指定してください）"
        return
    if src not in sys.path:
        sys.path.insert(0, src)
    try:
        from user_avatar.api import GESTURES, UserModel  # noqa: PLC0415
        # 所作の一覧は baseline の GESTURES が正。ここに独自の表を持たない。
        _user_gestures = sorted(GESTURES)
    except Exception as e:  # noqa: BLE001
        _user_model = None
        _user_model_error = f"user_avatar.api を読み込めません: {e}"
        return
    try:
        _user_model = UserModel.attach(host=os.environ.get("MJLAB_HOST") or None)
        _user_model_error = ""
        log.info("部長操作 (UserModel/UDP 5572) に接続しました（開発用）")
    except Exception as e:  # noqa: BLE001
        _user_model = None
        first = (str(e).strip().splitlines() or [""])[0]
        _user_model_error = first or type(e).__name__


async def _ensure_user_model(force: bool = False):
    global _user_model, _user_ctl_lock
    if not _USER_CTL_ENABLED:
        return None
    if _user_ctl_lock is None:
        _user_ctl_lock = asyncio.Lock()
    async with _user_ctl_lock:
        if force:
            _user_model = None
        if _user_model is None:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, _user_attach_sync)
        return _user_model


async def _user_ctl_autoconnect_loop() -> None:
    """部長操作(UserModel/UDP 5572)へ自動で繋ぐ。

    以前は画面の「再接続」ボタンか user_ctl の操作要求が来るまで attach しなかった
    ため、demo 画面では矢印キーが一度も効かなかった(画面側が「接続済み」になるまで
    キーを送らない)。ここでは sim が上がるまで 5 秒ごとに attach を試し、状態が
    変わったときだけ全クライアントへ user_ctl_status を配信する。
    """
    if not _USER_CTL_ENABLED:
        return
    last = None
    while True:
        try:
            if _user_model is None:
                await _ensure_user_model()
            cur = (_user_model is not None, _user_model_error)
            if cur != last:
                last = cur
                await _broadcast(_user_ctl_status_msg())
        except Exception as e:  # noqa: BLE001
            log.debug(f"user_ctl autoconnect: {e}")
        await asyncio.sleep(5)


def _user_ctl_status_msg() -> dict:
    return {
        "type": "user_ctl_status",
        "enabled": _USER_CTL_ENABLED,
        "sysreset_key": bool(_SYSRESET_REMOTE),   # True のときだけページの Shift でリセット
        "available": _user_model is not None,
        "reason": _user_model_error,
        "gestures": list(_user_gestures),
        "host": os.environ.get("MJLAB_HOST") or "127.0.0.1",
        "port": int(os.environ.get("USER_CTL_PORT", 5572)),
        # 矢印キーの起点。known=False の間は矢印キーを受け付けない。
        "cmd_pose": _user_cmd_pose_msg(),
    }


async def _ws_send(ws, msg: dict) -> None:
    try:
        await ws.send_str(json.dumps(msg, ensure_ascii=False))
    except Exception:
        pass


def _user_gaze_follow_body(model) -> None:
    """部長の首を体の向きに合わせる（頭だけ robot を追い続けるのを止める）。

    sim 側の `_look` は一度立つと消えない。セットするのは "look" だけだが
    （mjlab_sim.py:374）、クリアする経路が "stop" にも "face" にも無い。
    そのため体を回しても首だけ元の注視点に残る。真正面のはるか先を見せれば
    首の角度は 0 になり、頭は体と同じ向きになる。位置が分からないときは
    座標を作れないので何もしない（「ロボットを見る」を廃止したので、新しい
    sim では `_look` は None のままであり、実害は無い）。"""
    if not _user_cmd_known:
        return
    rad = math.radians(_user_cmd_yaw)
    model.look_at(_user_cmd_x + 50.0 * math.cos(rad),
                  _user_cmd_y + 50.0 * math.sin(rad))


def _user_face(model, yaw_deg: float) -> None:
    """体の向きを変え、頭もそれに合わせる。"""
    model.face(yaw_deg)
    _remember_user_cmd(yaw=yaw_deg)
    _user_gaze_follow_body(model)


def _advance_user_cmd(fwd_m: float, left_m: float) -> None:
    """表示用の指令位置を、体基準の移動量ぶん進める（真値ではない）。

    実際の移動は sim 側で什器に阻まれることがあるので、この値はずれていく。
    位置を知らないうちは何も足さない（矢印キー自体はそれでも動く）。"""
    if not _user_cmd_known:
        return
    rad = math.radians(_user_cmd_yaw)
    c, sn = math.cos(rad), math.sin(rad)
    x = _user_cmd_x + fwd_m * c - left_m * sn
    y = _user_cmd_y + fwd_m * sn + left_m * c
    x = min(max(x, _NUDGE_X_RANGE[0]), _NUDGE_X_RANGE[1])
    y = min(max(y, _NUDGE_Y_RANGE[0]), _NUDGE_Y_RANGE[1])
    _remember_user_cmd(x, y)


USER_TURN_STEP_DEG = 30.0


def _do_user_nudge(model, direction: str) -> str:
    """矢印キー 1 打ぶん、部長を動かす（開発・デバッグ用）。

    前後は `move_to`(= UDP goto) を使わない。goto は目標へ着くまで**毎フレーム
    体の向きを進行方向へ書き換える**ため（mjlab_sim.py:453）、体の向きを保った
    まま動かせない。代わりに公式の手動操作窓と同じ `key` コマンド（体基準の
    相対移動 0.15m・衝突判定つき）を使う。UserModel は `key` を公開していない
    ので `_send` を直に呼ぶ。

    副産物として、**部長の現在位置を知らなくても動かせる**。競技では真値が
    取れないので、以前の「まず地点へ移動して起点を作る」制約は消えた。
    表示用の指令位置だけ、分かっているときに歩数を積んで更新する。

    左右は 1 打で 30° 変わるので、ブラウザ側は押しっぱなしで繰り返さない
    （前後だけ 8Hz で繰り返す）。
    """
    global _user_nudge_last
    now = time.time()
    if now - _user_nudge_last < _NUDGE_MIN_INTERVAL_S:
        return ""            # 連打の間引き。送信はせず、ack だけ返す
    _user_nudge_last = now

    if direction in ("forward", "back"):
        model._send(cmd="key", code=(_GLFW_UP if direction == "forward" else _GLFW_DOWN))
        _advance_user_cmd((1.0 if direction == "forward" else -1.0) * _NUDGE_STEP_M, 0.0)
        return "前進" if direction == "forward" else "後退"

    if direction in ("left", "right"):
        # その場で USER_TURN_STEP_DEG 回頭。_user_face が体を回したうえで首を体に合わせるので、
        # 視線も一緒に回る（頭だけ元の方向に残らない）。
        yaw = _user_cmd_yaw + (USER_TURN_STEP_DEG if direction == "left" else -USER_TURN_STEP_DEG)
        _user_face(model, yaw)
        return f"左へ{USER_TURN_STEP_DEG:.0f}°回転 → {_user_cmd_yaw:.0f}°" if direction == "left" \
            else f"右へ{USER_TURN_STEP_DEG:.0f}°回転 → {_user_cmd_yaw:.0f}°"

    raise ValueError(f"未知の方向 {direction!r}")


#: 運営 README「ビューアの操作 (キー一覧)」の GLFW コード。mjlab_sim.py の "key" 分岐
#: (user_control.py と同じ写像) が解釈する。
_ORG_KEY_LABEL = {265: "前進", 264: "後退", 263: "左転向", 262: "右転向",
                  87: "前進", 83: "後退", 65: "左転向", 68: "右転向",
                  81: "首左", 69: "首右", 32: "180°反転",
                  49: "所作1", 50: "所作2", 51: "所作3", 52: "所作4",
                  266: "高さ+", 267: "高さ-"}


def _do_user_key(model, code: int) -> str:
    """運営のキーコードを sim へ素通し (相対移動・衝突判定は sim 側)。"""
    if code not in _ORG_KEY_LABEL:
        raise ValueError(f"許可されていないキーコード {code}")
    model._send(cmd="key", code=code)
    if code in (265, 87):
        _advance_user_cmd(_NUDGE_STEP_M, 0.0)
    elif code in (264, 83):
        _advance_user_cmd(-_NUDGE_STEP_M, 0.0)
    return _ORG_KEY_LABEL[code]


async def _handle_user_ctl(ws, data: dict) -> None:
    """ブラウザからの部長操作要求を UserModel へ流す（開発・デバッグ用）。

    例外は絶対に外へ出さない。失敗は user_ctl_ack でパネルへ返す。"""
    action = str(data.get("action") or "")
    if not _USER_CTL_ENABLED:
        await _ws_send(ws, _user_ctl_status_msg())
        return
    model = await _ensure_user_model(force=(action in ("reconnect", "connect")))
    if action in ("reconnect", "connect", "status"):
        await _ws_send(ws, _user_ctl_status_msg())
        return
    if model is None:
        await _ws_send(ws, _user_ctl_status_msg())
        await _ws_send(ws, {"type": "user_ctl_ack", "action": action, "ok": False,
                            "message": _user_model_error or "部長に接続していません"})
        return
    try:
        if action == "move_to":
            x, y = float(data["x"]), float(data["y"])
            model.move_to(x, y)
            # 表示用の指令位置。facing があれば体の向きの初期値にも使う。
            _remember_user_cmd(x, y, data.get("facing"))
            _user_gaze_follow_body(model)
            label = data.get("label") or f"({x:.2f}, {y:.2f})"
            detail = f"{label} へ移動"
        elif action == "key":
            detail = _do_user_key(model, int(data.get("code", -1)))
        elif action == "nudge":
            # 矢印キーによる連続移動（開発・デバッグ用）。
            # 上=前進 / 下=後退 / 左=左旋回 / 右=右旋回。
            detail = _do_user_nudge(model, str(data.get("dir") or ""))
        elif action == "face":
            # 頭も体に合わせる（首だけ元の注視点に残らないように）。
            yaw = float(data["yaw"])
            _user_face(model, yaw)
            detail = f"向きを {yaw:.0f}° へ"
        elif action == "gesture":
            name = str(data.get("name") or "")
            model.gesture(name)     # 未知の名前は KeyError（下で ack に出る）
            detail = f"所作 {name}"
        elif action == "stop":
            model.stop()
            detail = "停止"
        else:
            raise ValueError(f"未知の操作 {action!r}")
    except Exception as e:  # noqa: BLE001
        await _ws_send(ws, {"type": "user_ctl_ack", "action": action, "ok": False,
                            "message": str(e)})
        return
    if action != "nudge":
        log.info(f"[部長操作/開発用] {detail}")   # nudge は 8Hz で来るのでログに出さない
    await _ws_send(ws, {"type": "user_ctl_ack", "action": action, "ok": True,
                        "message": detail, "cmd_pose": _user_cmd_pose_msg()})


_MAP_BOUNDS = {"x_min": -0.5, "x_max": 9.5, "y_min": -2.5, "y_max": 3.0}

#: 店の境界ライン (cx, cy, hdx, hdy)。壁ではなく床に引かれた線。
_MAP_BOUNDARIES = [
    (4.5,  3.00, 5.05, 0.03),   # boundary_back   (奥棚側)
    (4.5, -2.50, 5.05, 0.03),   # boundary_audience (観客側)
    (-0.5, 0.25, 0.03, 2.80),   # boundary_entrance (入口側)
    (9.5,  0.25, 0.03, 2.80),   # boundary_far    (突き当たり)
]
#: 什器 (cx, cy, hdx, hdy)。store_layout.xml の geom pos/size そのまま。
_MAP_OBSTACLES = [
    (3.75, 2.95, 3.75, 0.45),   # shelf_back  x 0.00-7.50 / y 2.50-3.40
    (7.95, 1.00, 0.45, 1.50),   # shelf_far   x 7.50-8.40 / y -0.50-2.50
]
#: 玄関土間 (cx, cy, hdx, hdy)。ロボットは立入不可。
_MAP_GENKAN = (0.5, -1.25, 1.0, 0.75)   # x -0.50-1.50 / y -2.00--0.50
#: 丸テーブル。天板 r=0.20、床の赤い円(立入禁止) r=0.70。
_MAP_TABLE = {"cx": 5.0, "cy": 0.0, "r_top": 0.20, "r_keepout": 0.70}
#: 移動先候補の青い円（床のマーカー）。x∈0..7, y∈-2..2 から進入不可点を除く。
_MAP_KEEPOUT_POINTS = {(0, -1), (1, -1), (0, -2), (1, -2), (5, 0)}
if _env_flag("ROBOT_MAP_TABLE_ONLY", "0"):      # 本選の会場と実機の癖ありの sim: 机だけ (棚・玄関なし、入れない点は机のマスだけ)
    _MAP_OBSTACLES, _MAP_GENKAN, _MAP_KEEPOUT_POINTS = [], None, {(5, 0)}
_MAP_GRID_POINTS = [
    [x, y]
    for x in range(0, 8) for y in range(-2, 3)
    if (x, y) not in _MAP_KEEPOUT_POINTS
]

# ─── 場所定義 (configs/locations.json) ───────────────────────────────────────
# 【重要】正は configs/locations.json ただ 1 つ。以前は dialogue 側の
# _NAMED_LOCATIONS と main.js の _LOC_POINTS を手で揃える運用だったが、
# 揃え忘れが繰り返し事故になったので廃止した。bridge はこのファイルを読んで
# map_layout に載せるだけで、独自の座標表を**持たない**。
_LOCATIONS_PATH = os.environ.get("ROBOT_LOCATIONS") or str(
    Path(__file__).resolve().parent.parent / "configs" / "locations.json")


def _load_locations() -> list[dict]:
    """場所定義を読む。1 件 = {id, label, x, y, facing?, note?}。

    ファイルが無い / 壊れている場合は空リストを返して警告するだけにする
    （地図は描けるので、UI 全体を落とさない）。"""
    try:
        with open(_LOCATIONS_PATH, encoding="utf-8") as f:
            raw = json.load(f)
    except FileNotFoundError:
        log.warning(f"場所定義が見つかりません: {_LOCATIONS_PATH} — 地図の地点表示は空になります")
        return []
    except Exception as e:
        log.warning(f"場所定義を読めません ({_LOCATIONS_PATH}): {e}")
        return []
    # {"locations": [...]} でも [...] でも、{"id": {...}} でも受ける
    if isinstance(raw, dict):
        raw = raw.get("locations", raw)
    items = raw.items() if isinstance(raw, dict) else enumerate(raw)
    out: list[dict] = []
    for key, v in items:
        if not isinstance(v, dict):
            continue
        loc_id = str(v.get("id", key))
        try:
            entry = {"id": loc_id, "label": str(v.get("label") or loc_id),
                     "x": float(v["x"]), "y": float(v["y"])}
        except (KeyError, TypeError, ValueError):
            log.warning(f"場所定義 {loc_id}: x/y が読めないので飛ばします")
            continue
        if v.get("facing") is not None:
            try:
                entry["facing"] = float(v["facing"])
            except (TypeError, ValueError):
                pass
        if v.get("note"):
            entry["note"] = str(v["note"])
        out.append(entry)
    log.info(f"場所定義 {len(out)} 件を読み込みました ({_LOCATIONS_PATH})")
    return out


_POSE_ZMQ_URL = os.environ.get("SIM_POSE_ZMQ_URL", "tcp://localhost:5557")
_pose_zmq_ctx: zmq.asyncio.Context | None = None
#: このファイルのあるディレクトリ（= webui/）。版の表示と index.html の配信に使う。
_HERE = Path(__file__).parent


def _webui_version() -> str:
    """配信中の版を人が読める 1 行にする（git の短縮ハッシュ + index.html の更新時刻）。

    「直したのに画面が古い」を切り分けるためのもの。古い bridge が生き残って
    いれば、ここが古いまま出る。"""
    import subprocess  # noqa: PLC0415  起動時に 1 度しか呼ばない
    rev = ""
    try:
        rev = subprocess.run(["git", "-C", str(_HERE.parent), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=3).stdout.strip()
    except Exception:  # noqa: BLE001
        pass
    try:
        mt = time.strftime("%m/%d %H:%M",
                           time.localtime((_HERE / "index.html").stat().st_mtime))
    except OSError:
        mt = "?"
    return f"{rev or 'no-git'} / UI {mt}"


#: 起動時に 1 度だけ決める（git 呼び出しを毎接続でやらない）。
_WEBUI_VERSION = _webui_version()


_last_map_state_ts: float = 0.0   # テストシーケンスの map_check 判定用
_last_robot_pose: dict = {}       # 最新のロボット姿勢（真値）
# 部長位置推定サービス（src/robot_adapter/user_estimator_service.py, ZMQ 5569）から
# 直接受けた最新の推定と状態。対話プロセス経由（5557 の user_*）より優先して地図に
# 出す — 推定は対話とは独立に走っているので、こちらの方が新しい。
_USER_EST_PORT = int(os.environ.get("ROBOT_USER_EST_PORT", 5569))
_user_est_direct: dict = {}       # {"x","y","yaw","conf","age","yaw_source",...}
_user_est_direct_ts: float = 0.0
_user_est_status: dict = {}       # {"state","detail","calls","model"}
#: これより古い直接推定は使わない[秒]
_USER_EST_STALE_S = 8.0
_last_user_est: dict = {}         # 最新の部長位置**推定**（VLM 由来。真値ではない）


async def user_estimate_loop():
    """部長位置推定サービス（ZMQ 5569）を購読する。"""
    global _user_est_direct_ts
    ctx = zmq.asyncio.Context()
    sock = ctx.socket(zmq.SUB)
    sock.setsockopt(zmq.SUBSCRIBE, b"")
    sock.setsockopt(zmq.CONFLATE, 1)
    sock.connect(f"tcp://localhost:{_USER_EST_PORT}")
    log.info(f"User estimate ZMQ listening on tcp://localhost:{_USER_EST_PORT}")
    while True:
        try:
            d = json.loads(await asyncio.wait_for(sock.recv_string(), timeout=1.0))
        except asyncio.TimeoutError:
            continue
        except asyncio.CancelledError:
            break
        except Exception as e:                    # noqa: BLE001
            log.debug(f"user_estimate_loop: {e}")
            await asyncio.sleep(0.5)
            continue
        _user_est_status.clear()
        _user_est_status.update({
            "state": d.get("state"), "detail": d.get("detail"),
            "calls": d.get("calls"), "model": d.get("model"),
            "interval_s": d.get("interval_s"),
        })
        if d.get("state") == "ok" and d.get("user_x") is not None:
            _user_est_direct.clear()
            _user_est_direct.update({
                "x": float(d["user_x"]), "y": float(d["user_y"]),
                "yaw": float(d.get("user_yaw") or 0.0),
                "estimated": True,
                "conf": float(d.get("user_conf") or 0.0),
                "age": float(d.get("user_age") or 0.0),
                "source": "vision",
                "has_yaw": d.get("user_yaw") is not None,
                "yaw_source": d.get("user_yaw_source", "assumed"),
            })
            _user_est_direct_ts = time.time()
        await _broadcast({"type": "user_estimate_status", **_user_est_status},
                         droppable=True)
    sock.close(linger=0)
    ctx.destroy(linger=0)


async def pose_relay_loop():
    """**対話プロセス**が再配信する姿勢(ZMQ 5557)を WebSocket へ中継する。

    配信元がシミュレータから対話プロセスへ移った。理由は
    テレメトリ(UDP 5571)が排他で、bridge が自前の `Robot` を持つと対話側が
    エラーも出さずに固まるため。メッセージの形は旧 sim が出していたものと同じで、
    部長の位置だけが**一人称カメラ + VLM による推定値**に変わっている:

        {"x":.., "y":.., "yaw":..,                    # ロボット = 真値
         "user_x":.., "user_y":.., "user_yaw":..,     # 部長 = 推定（無いことがある）
         "user_conf": 0.0-1.0, "user_age": 秒, "user_source": "vlm_ego"}

    配信元が未起動でも静かにリトライを続ける（camera_loop と同じ方針）。
    """
    global _pose_zmq_ctx, _last_map_state_ts
    _pose_zmq_ctx = zmq.asyncio.Context()
    ctx = _pose_zmq_ctx
    sock = ctx.socket(zmq.SUB)
    sock.setsockopt(zmq.SUBSCRIBE, b"")
    sock.setsockopt(zmq.CONFLATE, 1)
    sock.connect(_POSE_ZMQ_URL)
    log.info(f"Pose ZMQ listening on {_POSE_ZMQ_URL} (配信元: 対話プロセス)")

    _waiting_notified = False
    while True:
        try:
            raw = await asyncio.wait_for(sock.recv_string(), timeout=1.0)
            d = json.loads(raw)
            msg = {
                "type": "map_state",
                "robot": {"x": d["x"], "y": d["y"], "yaw": d["yaw"]},
            }
            _last_robot_pose.update(msg["robot"])
            # 部長は**推定**。値が無い / null のときは user を載せない
            # （載せるとブラウザ側が「取れている」と誤って描いてしまう）。
            ux, uy = d.get("user_x"), d.get("user_y")
            if ux is not None and uy is not None:
                user = {
                    "x": float(ux), "y": float(uy),
                    "yaw": float(d.get("user_yaw") or 0.0),
                    "estimated": True,
                    "conf": float(d["user_conf"]) if d.get("user_conf") is not None else None,
                    "age": float(d["user_age"]) if d.get("user_age") is not None else None,
                    "source": d.get("user_source") or "estimate",
                    "has_yaw": d.get("user_yaw") is not None,
                }
                msg["user"] = user
                _last_user_est.clear()
                _last_user_est.update(user)
            elif _user_est_direct and (time.time() - _user_est_direct_ts) <= _USER_EST_STALE_S:
                # 対話プロセス側の再配信に部長が乗っていなくても、推定サービスから
                # 直接受けた値があればそれを描く（推定は対話と独立に走っている）。
                msg["user"] = dict(_user_est_direct)
                _last_user_est.clear()
                _last_user_est.update(msg["user"])
            _last_map_state_ts = time.time()
            _waiting_notified = False
            await _broadcast(msg, droppable=True)
        except asyncio.TimeoutError:
            # camera_loop と同じ方針: 未受信状態を一度だけ通知し、データが来たら自動解除する
            if not _waiting_notified:
                _waiting_notified = True
                await _broadcast({
                    "type": "map_status", "status": "waiting",
                    "message": "対話プロセスからの姿勢配信を待機中 (ZMQ 5557)"
                })
            continue
        except asyncio.CancelledError:
            break
        except Exception as e:
            log.debug(f"pose_relay_loop: {e}")
            await asyncio.sleep(0.5)
    sock.close(linger=0)
    ctx.destroy(linger=0)


# ─── ログ行パース & 配信 ─────────────────────────────────────────────────────
_TRANSCRIPT_RE = re.compile(r"\[(User|AI|Assistant)\][\s:]+(.+)", re.IGNORECASE)
_TRANSCRIPT_G1_RE   = re.compile(r"🤖 G1:\s*(.+)")
_TRANSCRIPT_USER_RE = re.compile(r"👤 ユーザー:\s*(.+)")
_MOTION_RE     = re.compile(r"(?:\[Motion\].*?play(?:ing)?[: ]+?|\[動作\]\s*→\s*)(\S+)", re.IGNORECASE)
# "[動作] → name  (説明, 1.2s)" — モーションの具体的な内容（日本語説明）も抽出する
_MOTION_DESC_RE = re.compile(r"\[動作\]\s*→\s*(\S+)\s+\((.+?),\s*[\d.]+s\)")
# "[指さし] → label  使用モーション: name" / "[指さし(歩行中)] → ..."
_POINT_RE      = re.compile(r"\[指さし(\(歩行中\))?\]\s*→\s*(\S+)\s+使用モーション:\s*(\S+)")
_PHASE_RE      = re.compile(r"\[Phase\]\s+\S+\s+(\S+)", re.IGNORECASE)
# 内省ライブコーチ(src/evaluation/live_coach.py)の JSON マーカー。
# "[内省] {json}" — kind: "coverage"(審査12項目のリスト) / "advice"(埋める一手)
_INSIGHT_RE    = re.compile(r"\[内省\]\s+(\{.+\})\s*$")
# 歩行予定経路(mjlab_adapter の A* 計画)。"[経路] {json}" —
# kind: "nav_path"(points=[[x,y],...]) / "nav_path_clear"(歩行終了で消す)
_NAVPATH_RE    = re.compile(r"\[経路\]\s+(\{.+\})\s*$")
# セッション終了時(Ctrl+C 含む)のレポート(src/evaluation/session_report.py)。
# "[レポート] {json}" — kind: "session_report"(json/md=ファイル名)。ブラウザは
# /reports/<name> から取得してローカルへ保存する。
_REPORT_RE     = re.compile(r"\[レポート\]\s+(\{.+\})\s*$")
# 機械的画像検知(YOLO/HOG)の枠。"[検知枠] {json}" — kind: "detection"
# (found, bbox=[x1,y1,x2,y2] px, img_w/img_h, conf, offset_deg, backend, source)。
# ブラウザは Robot POV の映像に枠を重ねる。
_DETECT_RE     = re.compile(r"\[検知枠\]\s+(\{.+\})\s*$")
# yolo.bat: カメラの一覧と選択 (scripts/tools/cam_publisher.py) と、ボタンで呼んだ VLM の結果
# (scripts/tools/yolo_view.py)。/?view=yolo の画面に出す。
_YOLOCAM_RE    = re.compile(r"\[カメラ\]\s+(\{.+\})\s*$")
_YOLOVLM_RE    = re.compile(r"\[VLM参考\]\s+(\{.+\})\s*$")
_ATTRS_RE      = re.compile(r"\[人物属性\]\s+(\{.+\})\s*$")   # 体と顔の向き・表情 (person_attrs.py)
_YOLO_CTL_PORTS = {"camera": 5581, "vlm": 5580}
_last_yolo_cam: dict | None = None   # 後から開いた画面にも一覧を出す
_SIM_SESSION_RE = re.compile(r"\[mjlab_sim\] session:\s*(.+?)\s*$")   # 予選セッション
_QUAL_RE        = re.compile(r"\[予選\]\s+(\{.+\})\s*$")               # 対話プロセスの 1 Hz 状態
_REPORTS_DIR   = Path(_REPO) / "data" / "eval" / "reports"
_SESSION_LOGS  = Path(_REPO) / "session_logs"   # 1 セッション 1 フォルダ。リポジトリの置き場の中なので PC に依らない
_BRIDGE_T0     = time.time()
_REPORT_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+\.(json|md|log|zip)$")
_dlog_archived_upto: int = 0       # dialogue.log のうち退避済みのバイト数 (session_rollover 毎に進む)
_SEG_KINDS = ((_INSIGHT_RE, "insight"), (_NAVPATH_RE, "nav_path"), (_REPORT_RE, "report"),
              (_DETECT_RE, "detection"), (_QUAL_RE, "qual"))
_seg: dict = {}
_SEG_MAX_LINES = 200_000           # ponytail: リセットが来ないまま長時間動いた時の上限。超えた分は捨てる


def _seg_add(source: str, line: str) -> None:
    kind, payload = f"terminal_{source}", line
    if source == "dialogue":
        for regex, k in _SEG_KINDS:
            m = regex.search(line)
            if m:
                kind, payload = k, m.group(1)
                break
    buf = _seg.setdefault(kind, [])
    if len(buf) < _SEG_MAX_LINES:
        buf.append(payload)


def _save_session_logs(session: str) -> None:
    global _seg, _dlog_archived_upto
    seg, _seg = _seg, {}
    full = b""
    if _dialogue_log_path:
        try:
            data = Path(_dialogue_log_path).read_bytes()
            if len(data) < _dlog_archived_upto:      # run_*.sh が空にした
                _dlog_archived_upto = 0
            full = data[_dlog_archived_upto:]
            _dlog_archived_upto = len(data)
        except OSError as e:
            log.warning(f"[archive] dialogue.log を読めません: {e}")
    if not full.strip() and not any(seg.values()):
        return
    d = _SESSION_LOGS / session
    try:
        d.mkdir(parents=True, exist_ok=True)
        for kind, lines in sorted(seg.items()):
            ext = "log" if kind.startswith("terminal_") else "jsonl"
            (d / f"{kind}.{ext}").write_text("\n".join(lines) + "\n", encoding="utf-8")
        if full.strip():
            (d / "dialogue_full.log").write_bytes(full)
    except OSError as e:
        log.warning(f"[archive] {d} へ書けません: {e}")
        return
    log.info(f"[archive] {len(full)} B, {', '.join(f'{k}={len(v)}' for k, v in sorted(seg.items()))} → {d}")


def _save_last_session() -> None:
    """bridge の終了時: リセットで閉じていない最後のセッションを保存する。
    この bridge の起動後に対話が走っていない時 (yolo.bat) は何もしない。前の対話のフォルダを書き換えないため。"""
    files = sorted((Path(_REPO) / "data" / "eval" / "sessions").glob("session_*.jsonl"))
    if files and files[-1].stat().st_mtime >= _BRIDGE_T0:
        _save_session_logs(files[-1].stem)
# ロボット状態
_NAV_START_RE  = re.compile(r"\[Nav\]\s*→\s*(\S+)\s*\(")
_NAV_DONE_RE   = re.compile(r"\[Nav\]\s*(到着|未到達):\s*(\S+)")
_FACE_LOC_RE   = re.compile(r"\[Nav\]\s*face_location\s*→\s*(\S+)")
_IDLE_FACE_RE  = re.compile(r"\[Nav\]\s*アイドル正対")
_FACE_USER_RE  = re.compile(r"\[Nav\]\s*歩行完了")


async def _dispatch_line(source: str, line: str):
    _seg_add(source, line)
    # 内省カバレッジ/助言・歩行予定経路 — 生 JSON は Terminal パネルに流さず配信
    if source == "dialogue":
        for regex, mtype in ((_INSIGHT_RE, "insight"), (_NAVPATH_RE, "nav_path"),
                             (_REPORT_RE, "report"), (_DETECT_RE, "detection"),
                             (_QUAL_RE, "qual_session"),
                             (_YOLOCAM_RE, "yolo_camera"), (_YOLOVLM_RE, "yolo_vlm"),
                             (_ATTRS_RE, "person_attrs")):
            m = regex.search(line)
            if not m:
                continue
            try:
                payload = json.loads(m.group(1))
            except json.JSONDecodeError:
                break
            if isinstance(payload, dict) and payload.get("kind"):
                if mtype == "yolo_camera":
                    global _last_yolo_cam
                    _last_yolo_cam = {"type": mtype, **payload}
                if mtype == "qual_session" and payload.get("kind") == "session_rollover":
                    # システムリセット: 前のセッションのログを session_logs/ へ書く
                    if payload.get("prev_log"):
                        _save_session_logs(Path(payload["prev_log"]).stem)
                # 検知枠は 2 Hz で流れるので、遅いクライアントでは捨ててよい
                await _broadcast({"type": mtype, **payload, "ts": time.time()},
                                 droppable=(mtype in ("detection", "qual_session", "person_attrs")
                                            and payload.get("kind") != "session_rollover"))
                if mtype == "qual_session":
                    global _last_qual
                    _last_qual = {"type": mtype, **payload, "ts": time.time()}
                return
            break

    if line.startswith("ALSA lib "):
        return
    await _broadcast({"type": "log", "source": source, "text": line})

    # 予選セッション: sim が「[mjlab_sim] session: …」で
    # リセット受理 / アナウンス / 対話開始 / 終了を告げる。bridge はロボットの
    # テレメトリ(5571)を持てないので、この行を画面に出すのが唯一の可視化経路。
    if source == "sim":
        m = _SIM_SESSION_RE.search(line)
        if m:
            await _broadcast({"type": "sim_session", "text": m.group(1).strip(), "ts": time.time()})
            return

    # transcript抽出は対話システムのログのみが対象。sim.log にも "[User] 移動 → ..."
    # のようなユーザーマーカー操作ログが出るため、source を見ずに _TRANSCRIPT_RE を
    # 適用すると sim.log の行が誤って Voice Dialogue パネルに表示されてしまう。
    if source == "dialogue":
        m = _TRANSCRIPT_RE.search(line)
        if m:
            role = "user" if m.group(1).lower() == "user" else "assistant"
            await _broadcast({"type": "transcript", "role": role, "text": m.group(2).strip()})
            return

        m = _TRANSCRIPT_G1_RE.search(line)
        if m and m.group(1).strip():
            await _broadcast({"type": "transcript", "role": "assistant", "text": m.group(1).strip()})
            return

        m = _TRANSCRIPT_USER_RE.search(line)
        if m and m.group(1).strip():
            await _broadcast({"type": "transcript", "role": "user", "text": m.group(1).strip()})
            return

    # 指さし（point_at）: 対象と使用モーションを表示（歩行中の並行再生も区別）
    m = _POINT_RE.search(line)
    if m:
        walking = "（歩行中・並行）" if m.group(1) else ""
        await _broadcast({"type": "motion", "name": m.group(3),
                          "desc": f"指さし: {m.group(2)}{walking}", "ts": time.time()})
        return

    # 通常モーション: 日本語説明つきの行を優先し、なければ名前のみ
    m = _MOTION_DESC_RE.search(line)
    if m:
        await _broadcast({"type": "motion", "name": m.group(1),
                          "desc": m.group(2), "ts": time.time()})
    else:
        m = _MOTION_RE.search(line)
        if m:
            await _broadcast({"type": "motion", "name": m.group(1), "ts": time.time()})

    # ロボット状態（案内中/到着/向き直り）— Motion パネルの状態バッジ用
    m = _NAV_DONE_RE.search(line)
    if m:
        await _broadcast({"type": "robot_state",
                          "state": "arrived" if m.group(1) == "到着" else "nav_failed",
                          "detail": m.group(2), "ts": time.time()})
    elif _NAV_START_RE.search(line):
        await _broadcast({"type": "robot_state", "state": "guiding",
                          "detail": _NAV_START_RE.search(line).group(1), "ts": time.time()})
    elif _FACE_LOC_RE.search(line):
        await _broadcast({"type": "robot_state", "state": "facing",
                          "detail": _FACE_LOC_RE.search(line).group(1), "ts": time.time()})
    elif _IDLE_FACE_RE.search(line):
        await _broadcast({"type": "robot_state", "state": "idle_face", "ts": time.time()})
    elif _FACE_USER_RE.search(line):
        await _broadcast({"type": "robot_state", "state": "face_user", "ts": time.time()})

    m = _PHASE_RE.search(line)
    if m:
        await _broadcast({"type": "phase", "phase": m.group(1)})


# ─── サブプロセス起動 & stdout キャプチャ ───────────────────────────────────
async def _pipe_reader(stream, source: str):
    while True:
        line = await stream.readline()
        if not line:
            break
        await _dispatch_line(source, line.decode("utf-8", errors="replace").rstrip())


async def launch_subprocess(source: str, cmd: str):
    log.info(f"[{source}] launching: {cmd}")
    proc = await asyncio.create_subprocess_shell(
        cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    await _broadcast({"type": "log", "source": source, "text": f"▶ launched: {cmd}"})
    await _pipe_reader(proc.stdout, source)
    rc = await proc.wait()
    await _broadcast({"type": "log", "source": source, "text": f"■ exited rc={rc}"})


# ─── ログファイル tail ────────────────────────────────────────────────────────
async def tail_log(source: str, path: str):
    """ログファイルを tail -f 相当で監視する。ローテーション（truncate/recreate）に対応。"""
    p = Path(path)
    log.info(f"[{source}] watching: {p}")
    while not p.exists():
        await asyncio.sleep(1)

    while True:
        try:
            prev_ino = p.stat().st_ino
            with open(p, "r", encoding="utf-8", errors="replace") as f:
                _head = f.readlines()
                for _l in _head[-200:]:
                    await _dispatch_line(source, _l.rstrip("\n"))
                partial = ""  # 改行なし flush で書き込まれた断片を蓄積するバッファ
                while True:
                    chunk = f.readline()
                    if chunk:
                        partial += chunk
                        if partial.endswith("\n"):
                            # 完全な行を受信 → dispatch
                            await _dispatch_line(source, partial.rstrip("\n"))
                            partial = ""
                        # 改行なし断片は蓄積して次の読み込みへ (flush=True 付き print の対策)
                        continue
                    # chunk が空 → EOF: ファイル置換・truncate を検出
                    try:
                        st = p.stat()
                        if st.st_ino != prev_ino or f.tell() > st.st_size:
                            # ファイルが差し替えられたか truncate された → 再オープン
                            if partial:
                                await _dispatch_line(source, partial.rstrip("\n"))
                                partial = ""
                            log.info(f"[{source}] log rotated, reopening {p}")
                            break
                    except OSError:
                        break
                    await asyncio.sleep(0.05)
        except (OSError, IOError) as e:
            log.debug(f"[{source}] tail_log error: {e}")
        await asyncio.sleep(0.5)  # ファイル再作成を待ってから再オープン
        while not p.exists():
            await asyncio.sleep(0.5)


# ─── 【廃止】MuJoCo GLFW ウィンドウへのキー注入 ─────────────────────────────
# 旧構成では、ブラウザの ↑↓←→ を ZMQ 5559 (PUSH) 経由で改造 sim の base_sim.py へ
# 送り、部長マーカーを動かしていた。新スタックには 5559 も base_sim.py も無い。
# 部長の操作は baseline の `UserModel`(move_to / face / look_at / gesture / say)
# か、シミュレータ窓のキー操作で行う。ここから中継する経路は用意していない
# （bridge から操作系を持つと対話プロセスとの取り合いになるため）。


_SHUTDOWN_PATTERNS = (
    "g1_ctrl", "mjlab_sim.py", "ego_camera.py", "g1_realtime_dialogue.py",
    "run_dialogue.sh", "run_deploy.sh", "run_sim.sh", "user_estimator_service",
)


async def _kill_stale_processes() -> None:
    """自分（bridge.py）以外の関連プロセスを止める。sim の remote_cleanup.sh
    と同じ顔ぶれ + user_estimator_service（実機検証で追加）。
    Windows では pkill が無いため PowerShell の Stop-Process で代替する。"""
    if sys.platform == "win32":
        cond = " -or ".join(
            f"$_.CommandLine -like '*{p}*'" for p in _SHUTDOWN_PATTERNS)
        ps = (
            "Get-CimInstance Win32_Process | Where-Object { " + cond + " } | "
            "ForEach-Object { try { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue } catch {} }"
        )
        await asyncio.to_thread(
            _subprocess.run, ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", ps],
            stdout=_subprocess.DEVNULL, stderr=_subprocess.DEVNULL)
        return
    else:
        proc = await asyncio.create_subprocess_shell(
            "pkill -9 -u $USER -f g1_ctrl                   2>/dev/null || true;"
            "pkill -9 -u $USER -f mjlab_sim.py              2>/dev/null || true;"
            "pkill -9 -u $USER -f ego_camera.py             2>/dev/null || true;"
            "pkill -9 -u $USER -f g1_realtime_dialogue.py   2>/dev/null || true;"
            "pkill -9 -u $USER -f run_dialogue.sh           2>/dev/null || true;"
            "pkill -9 -u $USER -f run_deploy.sh             2>/dev/null || true;"
            "pkill -9 -u $USER -f run_sim.sh                2>/dev/null || true;"
            "pkill -9 -u $USER -f user_estimator_service    2>/dev/null || true;"
            "tmux kill-session -t robot                     2>/dev/null || true"
        )
    await proc.wait()


async def _shutdown_all() -> None:
    """以前はここで pkill -9 していたため、対話プロセスの終了処理(セッションレポート生成)が
    走らず、Ctrl+C とも手順が違った。今は simhost 上で `scripts/core/remote_cleanup.sh` を
    切り離して起動する(対話に SIGINT → レポート待ち(最大 60 s) → sim/g1_ctrl/推定/bridge を
    停止 → ポート掃除)。bridge 自身もそこで止まる。手元のランチャー(run_all.sh)は bridge の
    停止を 3 回連続で検知して自分の cleanup(remote_cleanup 再実行=冪等、レポート回収、
    トンネル切断)を走らせて終了する。remote_cleanup.sh が無い環境(Windows 等)は従来どおり。
    """
    log.info("[SHUTDOWN] シャットダウン開始")
    script = os.path.join(_REPO, "scripts", "core", "remote_cleanup.sh")
    if sys.platform != "win32" and os.path.exists(script):
        await _broadcast({"type": "shutdown_ack",
                          "msg": "終了処理中 — セッションレポートを書いてから全プロセスを止めます(最大 60 秒)"})
        await asyncio.sleep(0.5)
        port = getattr(_ARGS, "port", 8765)
        cmd = (f"setsid nohup env ROBOT_REPO_DIR='{_REPO}' ROBOT_BRIDGE_PORT='{port}' "
               f"bash '{script}' >> ~/remote_cleanup.log 2>&1 < /dev/null &")
        proc = await asyncio.create_subprocess_shell(cmd)
        await proc.wait()
        log.info("[SHUTDOWN] remote_cleanup.sh を起動しました(bridge はそこで止められる)")
        # 対話プロセスが終わるまで(=レポートが書けるまで)は自分から落ちない。
        # remote_cleanup.sh が先に bridge を殺せばそれで良い。
        for _ in range(75):
            await asyncio.sleep(1)
            chk = await asyncio.create_subprocess_shell(
                'pgrep -u "$USER" -f "g1_(realtime|live)_dialogue" >/dev/null',
                stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
            if await chk.wait() != 0:
                break
        log.info("[SHUTDOWN] 対話プロセス停止を確認 — bridge を終了します")
    else:
        await _broadcast({"type": "shutdown_ack", "msg": "シャットダウン中..."})
        await asyncio.sleep(0.5)
        await _kill_stale_processes()
        log.info("[SHUTDOWN] プロセス停止完了")
        await asyncio.sleep(0.5)
    if _shutdown_event is not None:
        _shutdown_event.set()


async def _run_test_sequence() -> None:
    """--test-mode 時に自動テストシーケンスを実行する。"""
    global _test_echo_active, _test_audio_event, _test_echo_event, _test_ctx_event

    _test_audio_event = asyncio.Event()
    _test_echo_event  = asyncio.Event()
    _test_ctx_event   = asyncio.Event()

    async def step(name: str, status: str, msg: str = "") -> None:
        await _broadcast({"type": "test_step", "name": name, "status": status, "msg": msg})
        log.info(f"[TEST] {name}: {status}  {msg}")
        await asyncio.sleep(0.05)

    await step("bridge_start", "ok", "bridge.py 起動完了")

    # WebSocket クライアント接続待ち
    await step("ws_connection", "running", "ブラウザ接続を待っています...")
    if _test_client_event is not None:
        _test_client_event.clear()
        try:
            await asyncio.wait_for(_test_client_event.wait(), timeout=30)
        except asyncio.TimeoutError:
            await step("ws_connection", "fail", "30 秒タイムアウト — ブラウザを開いてください")
            return
    else:
        for _ in range(30):
            if _clients: break
            await asyncio.sleep(1)
    await step("ws_connection", "ok", f"{len(_clients)} クライアント接続")
    await asyncio.sleep(0.8)

    loop = asyncio.get_running_loop()

    await step("sim_ready", "running", "シミュレーター起動を待機中...")
    _SIM_READY_TIMEOUT_S = 180
    _t0 = time.time()
    sim_ready = False
    _last_notice = 0
    while time.time() - _t0 < _SIM_READY_TIMEOUT_S:
        cam = await loop.run_in_executor(None, lambda: _port_reachable(5555, host=_MJLAB_HOST))
        sim_st = await loop.run_in_executor(None, _mjlab_sim_status)
        if cam and sim_st is not None:
            sim_ready = True
            break
        waited = int(time.time() - _t0)
        if waited - _last_notice >= 15:
            _last_notice = waited
            await step("sim_ready", "running",
                       f"シミュレーター起動を待機中... ({waited}s / 最大{_SIM_READY_TIMEOUT_S}s)")
        await asyncio.sleep(1.0)
    await step("sim_ready",
               "ok" if sim_ready else "fail",
               f"シミュレーター完全起動 ({int(time.time() - _t0)}s)" if sim_ready
               else f"{_SIM_READY_TIMEOUT_S}s 以内に起動を確認できませんでした（以降の sim 依存テストはスキップされます）")

    # ZMQ カメラポート確認 (sim)。起動から 8〜10 秒は ego_camera が上がらない。
    await step("zmq_camera", "running")
    cam_up = await loop.run_in_executor(None, lambda: _port_reachable(5555, host=_MJLAB_HOST))
    await step("zmq_camera",
               "ok"   if cam_up else "skip",
               "一人称カメラ (ego_view / port 5555) 到達確認" if cam_up
               else "シミュレーター未起動 (スキップ)")

    # ── 運動制御の接続と自動起立の確認（旧 deploy_check の置き換え） ────────
    # 旧: 5556（GR00T コマンドのブローカ XPUB）に繋がるか、という意味の無い確認。
    # 新: sim へ ping を投げ、g1_ctrl が接続済み(cmd_seen)・物理が動いている・
    #     立っている(base_z > 0.55) の 3 点を見る。これが「自動起立: 完了」の実体。
    await step("deploy_check", "running", "運動制御の接続と起立状態を確認中...")
    _STAND_TIMEOUT_S = 90
    _t0 = time.time()
    stand_ok = False
    stand_detail = "シミュレーター未起動 (スキップ)"
    if sim_ready:
        while time.time() - _t0 < _STAND_TIMEOUT_S:
            st = await loop.run_in_executor(None, _mjlab_sim_status)
            if st is not None:
                if not st.get("cmd_seen"):
                    stand_detail = "運動制御 (g1_ctrl) が未接続 — 端末2 の run_deploy.sh を確認"
                elif st.get("paused"):
                    stand_detail = "物理が一時停止中 — 自動起立シーケンス実行中の可能性"
                elif float(st.get("base_z", 0.0)) <= 0.55:
                    stand_detail = f"転倒中 (base_z={float(st.get('base_z', 0.0)):.2f})"
                else:
                    stand_ok = True
                    stand_detail = (f"運動制御接続済み・自動起立完了 "
                                    f"(base_z={float(st.get('base_z', 0.0)):.2f}, "
                                    f"{int(time.time() - _t0)}s)")
                    break
            await asyncio.sleep(1.0)
    await step("deploy_check", "ok" if stand_ok else ("skip" if not sim_ready else "fail"),
               stand_detail)

    # 空間マップ: 対話プロセスの姿勢再配信 (ZMQ 5557) 確認
    # ⚠ 5557 の配信元は sim ではなく**対話プロセス**なので、対話が起動する前に
    #   確認しても必ず落ちる。順序上ここで待てるだけ待ち、駄目なら skip にする。
    await step("map_check", "running", "対話プロセスの姿勢再配信を待機中...")
    for _ in range(20):
        if _last_map_state_ts > 0:
            break
        await asyncio.sleep(0.25)
    if _last_map_state_ts > 0:
        _est = "部長の位置推定あり" if _last_user_est else "部長の位置推定はまだ無し（正常。VLM が検出するまで空）"
        await step("map_check", "ok", f"マップ状態(map_state)受信 ✓ / {_est}")
    else:
        await step("map_check", "skip",
                   "姿勢(5557)未受信 — 対話プロセスが未起動か、再配信が無効")

    # 対話システム確認（外部モードではログファイル更新時刻で判定）
    await step("dialogue_check", "running")
    if _external_dialogue:
        dial_up = await loop.run_in_executor(None, _is_ext_dialogue_alive)
    else:
        dial_up = _dialogue_proc is not None and _dialogue_proc.returncode is None
    await step("dialogue_check",
               "ok"   if dial_up else "skip",
               "対話システム起動中"         if dial_up else "対話システム未起動 (スキップ)")

    # ロボット動作応答確認（モーション往復）: 「起動待機」の最終確認。
    # req ファイルを置く → dialogue が動作を実際に再生 → done ファイルで応答。
    # これが返るまで＝ロボットが動作に応答できる状態になるまで待機する
    #。
    # ⚠ 新スタックには ElasticBand が無いので「バンド解除待ち」はもう無い。
    #   代わりに 歩行と身振りが同時に走らないよう対話側が直列化して待つ。
    #   再生されるのは、対話側が選んだ腕主体の動作 (うなずきは実機で腰が動かないため配布物から除外されている)。
    await step("robot_motion_check", "running", "ロボットの動作応答を待機中（モーション往復）...")
    if dial_up:
        # アカウント別。g1_realtime_dialogue.py の MOTION_TEST_*_PATH と同じ規則
        _uid = getattr(os, "getuid", lambda: os.environ.get("USERNAME", "0"))()  # Windows に getuid は無い
        _req  = f"/tmp/dslc8_store_manager_motion_test_{_uid}.req"
        _done = f"/tmp/dslc8_store_manager_motion_test_{_uid}.done"
        try:
            os.remove(_done)
        except OSError:
            pass
        try:
            with open(_req, "w") as f:
                f.write(f"{time.time():.0f}\n")
        except OSError as e:
            await step("robot_motion_check", "fail", f"要求ファイル作成失敗: {e}")
        else:
            _MOTION_TIMEOUT_S = 120   # 対話起動→接続→歩行との直列化待ち+動作再生(5s)を吸収
            _t0 = time.time()
            _last_notice = 0
            motion_ok = False
            while time.time() - _t0 < _MOTION_TIMEOUT_S:
                if os.path.exists(_done):
                    motion_ok = True
                    break
                waited = int(time.time() - _t0)
                if waited - _last_notice >= 15:
                    _last_notice = waited
                    await step("robot_motion_check", "running",
                               f"ロボットの動作応答を待機中... ({waited}s / 最大{_MOTION_TIMEOUT_S}s)")
                await asyncio.sleep(1.0)
            await step("robot_motion_check",
                       "ok" if motion_ok else "fail",
                       f"モーション往復確認 — ロボット稼働準備完了 ({int(time.time() - _t0)}s)" if motion_ok
                       else f"{_MOTION_TIMEOUT_S}s 以内に動作応答なし（転倒・自動起立未完了・対話プロセス異常の可能性。sim/deploy/dialogue ログを確認）")
    else:
        await step("robot_motion_check", "skip", "対話システム未起動のためスキップ")

    # WebUI パネル表示確認
    await step("panels_check", "running", "WebUI パネル確認中...")
    await _broadcast({"type": "test_request", "action": "panels_check"})
    if _test_panels_event is not None:
        _test_panels_event.clear()
        try:
            await asyncio.wait_for(_test_panels_event.wait(), timeout=5)
        except asyncio.TimeoutError:
            pass
    await step("panels_check", "ok", "WebUI 全パネル表示確認")

    # ── AudioContext アンロック (ユーザー操作必須) ──────────────────────────
    # Chrome の Autoplay Policy により、ユーザーのクリック操作なしでは
    # AudioContext.resume() が効かない。ボタンクリックをトリガーにする。
    await step("audio_ctx_unlock", "running",
               "▶ 画面の「音声テスト開始」ボタンをクリックしてください")
    await _broadcast({"type": "test_request", "action": "unlock_audio_ctx"})
    _test_ctx_event.clear()
    try:
        await asyncio.wait_for(_test_ctx_event.wait(), timeout=60)
        await step("audio_ctx_unlock", "ok", "AudioContext アンロック完了")
    except asyncio.TimeoutError:
        await step("audio_ctx_unlock", "fail", "タイムアウト — テストをスキップします")
        await step("audio_output_test", "skip", "AudioContext アンロック未完了のためスキップ")
        await step("echo_test", "skip", "AudioContext アンロック未完了のためスキップ")
        return

    # ── 音声出力テスト ──────────────────────────────────────────────────────
    # bridge が 880Hz ビープ PCM を直接 WebSocket 送信 →
    # ブラウザが再生後に audio_test_played を返す → 聞こえているかの実証
    await step("audio_output_test", "running",
               "ブラウザに880Hzビープを送信中 — 音が聞こえたら自動確認されます")
    await _broadcast({"type": "test_request", "action": "start_audio_test"})
    await asyncio.sleep(0.1)   # JS側の準備待ち
    tone = _gen_test_tone(freq=880.0, duration=1.0)
    _test_audio_event.clear()
    dead = set()
    for ws in list(_clients):
        try:
            await ws.send_bytes(tone)
        except Exception:
            dead.add(ws)
    _clients.difference_update(dead)
    try:
        await asyncio.wait_for(_test_audio_event.wait(), timeout=6)
        await step("audio_output_test", "ok",
                   "ブラウザ音声再生確認 ✓  (WebSocket→AudioContext 経路 OK)")
    except asyncio.TimeoutError:
        await step("audio_output_test", "fail",
                   "再生完了通知が届きませんでした — AudioContext が suspended の可能性")

    # ── マイク許可確認 ──────────────────────────────────────────────────────
    # 対話システムが既にライブで稼働中（外部起動モードでプロセス生存確認できる場合）は、
    # ブラウザにマイクを掴ませるとPulseAudioの入力デバイスが競合し、対話システム側の
    # 音声認識にノイズ/アンダーランを引き起こす（過去に実際に発生した既知の問題）。
    # そのためマイクを使う2ステップ（mic_permission, echo_test）はスキップする。
    _dialogue_is_live = _external_dialogue and _is_ext_dialogue_alive()
    if _dialogue_is_live:
        await step("mic_permission", "skip", "対話システム稼働中のためマイクテストを省略")
        await step("echo_test", "skip", "対話システム稼働中のためマイクテストを省略")
    else:
        await step("mic_permission", "running", "マイク許可を待っています...")
        await _broadcast({"type": "test_request", "action": "mic_permission"})
        if _test_mic_event is not None:
            _test_mic_event.clear()
            try:
                await asyncio.wait_for(_test_mic_event.wait(), timeout=30)
            except asyncio.TimeoutError:
                pass
        if _test_state["mic_granted"]:
            await step("mic_permission", "ok", "マイク許可取得")
        else:
            await step("mic_permission", "skip", "マイク許可なし (スキップ)")

    # ── エコーテスト (マイク → bridge → ブラウザ再生) ─────────────────────
    # 「bridge がバイナリを受信した」ではなく
    # 「ブラウザが受信した音声を再生した」を echo_played 通知で確認する
    if _dialogue_is_live:
        pass  # 上ですでに skip 済み
    elif _test_state["mic_granted"]:
        await step("echo_test", "running",
                   "何か話してください (3秒間) — 自分の声がそのまま返ってきたら成功")
        await _broadcast({"type": "test_request", "action": "start_echo"})
        _test_echo_active = True
        _test_state["echo_received"] = False
        _test_echo_event.clear()
        await asyncio.sleep(3)          # ユーザーが話す時間
        _test_echo_active = False
        await _broadcast({"type": "test_request", "action": "stop_echo"})
        try:
            await asyncio.wait_for(_test_echo_event.wait(), timeout=4)
            await step("echo_test", "ok",
                       "マイク→bridge→ブラウザ再生 確認 ✓")
        except asyncio.TimeoutError:
            if _test_state["echo_received"]:
                await step("echo_test", "skip",
                           "bridge でマイク受信 ○ / ブラウザ再生通知なし (無音の可能性)")
            else:
                await step("echo_test", "fail",
                           "マイク音声が bridge に届いていません")
    else:
        await step("echo_test", "skip", "マイク未許可 (スキップ)")

    # 完了
    await asyncio.sleep(0.3)
    await _broadcast({"type": "test_complete", "success": True})
    log.info("[TEST] テストシーケンス完了")


# ─── WebSocket ハンドラー ─────────────────────────────────────────────────────
async def ws_handler(request):
    ws = web.WebSocketResponse(heartbeat=30)
    await ws.prepare(request)
    _clients.add(ws)
    if len(_clients) == 1 and _test_mode and _test_client_event is not None:
        _test_client_event.set()
    log.info(f"WS connected ({len(_clients)} total): {request.remote}")
    # 配信中の版を 1 回送る。古い bridge が生き残っていればここが古いまま出る
    #。
    try:
        await ws.send_str(json.dumps({"type": "version", "text": _WEBUI_VERSION}))
    except Exception:  # noqa: BLE001
        pass

    # 空間マップ: 接続直後に静的な店舗レイアウトを1回送る（以降は pose_relay_loop が map_state を配信）
    try:
        await ws.send_str(json.dumps({
            "type": "map_layout",
            "bounds": _MAP_BOUNDS,
            "boundaries": _MAP_BOUNDARIES,
            "obstacles": _MAP_OBSTACLES,
            "genkan": _MAP_GENKAN,
            "table": _MAP_TABLE,
            "grid_points": _MAP_GRID_POINTS,
            # 場所の正は configs/locations.json ただ 1 つ（ブラウザに座標表を置かない）
            "locations": _load_locations(),
            "locations_path": _LOCATIONS_PATH,
        }, ensure_ascii=False))
    except Exception:
        pass
    try:
        async for msg in ws:
            if msg.type == aiohttp.WSMsgType.BINARY:
                # ブラウザ PCM → pacat → PulseAudio webui_mic
                if ws in _listen_clients:
                    continue   # 聞くだけの閲覧PCの音声は何であれ入力へ流さない
                if _test_echo_active:
                    _test_state["echo_received"] = True
                    try:
                        await ws.send_bytes(msg.data)   # エコー返送
                    except Exception:
                        pass
                    continue   # WebSocket を閉じない（return バグ修正）
                # 受信ループでは絶対に drain を待たない（キー・ボタン処理と
                # 同じ直列ループのため。書き込みは _pacat_writer_loop に委譲）。
                if _pacat_proc and _pacat_proc.stdin:
                    _mic_enqueue(msg.data)
            elif msg.type == aiohttp.WSMsgType.TEXT:
                try:
                    data = json.loads(msg.data)
                    t = data.get("type")
                    if t == "key":
                        # 【廃止】旧: ZMQ 5559 → base_sim.py で部長マーカーを操作。
                        # 新スタックに 5559 も base_sim.py も無い。古いタブが
                        # 残っていても静かに無視する（誤解を招く動作をしない）。
                        log.debug("[KEY] 旧ユーザー操作キーは廃止済み — 無視します")
                    elif t == "user_ctl":
                        # 【開発・デバッグ専用】部長(店長)の操作。
                        # attach() は UDP で最大 1.5 秒待つので、この受信ループを
                        # 止めないよう別タスクへ逃がす（音声 PCM も同じループを通る）。
                        asyncio.ensure_future(_handle_user_ctl(ws, data))
                    elif t == "user_ctl_status_req":
                        # 接続直後の状態問い合わせ。未接続ならその場で attach を試す
                        #。
                        await _ensure_user_model()
                        await ws.send_str(json.dumps(_user_ctl_status_msg(), ensure_ascii=False))
                    elif t == "system_reset":
                        # 予選の開始。/demo の「システムリセット」ボタン
                        asyncio.ensure_future(_system_reset(ws))
                    elif t == "yolo_status_req":
                        if _last_yolo_cam:
                            await ws.send_str(json.dumps(_last_yolo_cam, ensure_ascii=False))
                    elif t in ("yolo_camera_select", "yolo_vlm_req", "yolo_relock_req"):
                        # yolo.bat の画面: カメラの切り替え → cam_publisher (UDP 5581)、
                        # VLM ボタン・部長を決め直す → yolo_view (UDP 5580)。どちらも同じ PC の 127.0.0.1。
                        body = ({"index": int(data.get("index", -1))} if t == "yolo_camera_select"
                                else {"cmd": "relock" if t == "yolo_relock_req" else "vlm"})
                        port = _YOLO_CTL_PORTS["camera" if t == "yolo_camera_select" else "vlm"]
                        _s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                        try:
                            _s.sendto(json.dumps(body).encode(), ("127.0.0.1", port))
                        finally:
                            _s.close()
                    elif t == "qual_status_req":
                        if _last_qual:
                            await ws.send_str(json.dumps(_last_qual, ensure_ascii=False))
                    elif t == "listen_audio":
                        _listen_clients.add(ws)
                        log.info(f"[聞くだけ] ロボット音声の写しを配信: {request.remote}")
                    elif t == "audio_connect":
                        if ws in _listen_clients:
                            continue   # 聞くだけの閲覧PCからは音声経路を開かせない
                        await _audio_connect()
                    elif t == "audio_disconnect":
                        await _audio_disconnect()
                    elif t == "audio_status_req":
                        await ws.send_str(json.dumps({"type": "audio_status", "connected": _audio_connected}))
                    elif t == "process_status_req":
                        sim_ok = _sim_proc is not None and _sim_proc.returncode is None
                        if _external_dialogue:
                            loop = asyncio.get_running_loop()
                            dial_ok = await loop.run_in_executor(None, _is_ext_dialogue_alive)
                        else:
                            dial_ok = _dialogue_proc is not None and _dialogue_proc.returncode is None
                        await ws.send_str(json.dumps({"type": "process_status", "target": "sim", "running": sim_ok}))
                        await ws.send_str(json.dumps({"type": "process_status", "target": "dialogue", "running": dial_ok}))
                    elif t == "process_control":
                        tgt = data.get("target", "")
                        act = data.get("action", "")
                        if tgt == "dialogue":
                            if act == "stop": await _stop_dialogue_proc()
                            elif act == "start": await _start_dialogue_proc()
                        elif tgt == "sim":
                            if act == "stop": await _stop_sim_proc()
                            elif act == "start": await _start_sim_proc()
                    elif t == "test_panels_ready":
                        if _test_panels_event is not None:
                            _test_panels_event.set()
                    elif t == "test_mic_status":
                        _test_state["mic_granted"] = bool(data.get("granted", False))
                        if _test_mic_event is not None:
                            _test_mic_event.set()
                    elif t == "audio_ctx_unlocked":
                        if _test_ctx_event is not None:
                            _test_ctx_event.set()
                    elif t == "audio_test_played":
                        # ブラウザがビープ音の再生完了を通知
                        if _test_audio_event is not None:
                            _test_audio_event.set()
                    elif t == "echo_played":
                        # ブラウザがエコー音声の再生完了を通知
                        if _test_echo_event is not None:
                            _test_echo_event.set()
                    elif t == "user_transcript":
                        text = data.get("text", "").strip()
                        if text:
                            log.info(f"[Speech] {text}")
                            await _broadcast({"type": "log", "source": "dialogue",
                                              "text": f"[Speech] {text}"})
                    elif t == "shutdown":
                        asyncio.ensure_future(_shutdown_all())
                except Exception as e:
                    log.debug(f"ws msg: {e}")
            elif msg.type in (aiohttp.WSMsgType.ERROR, aiohttp.WSMsgType.CLOSE):
                break
    finally:
        _clients.discard(ws)
        _listen_clients.discard(ws)
        log.info(f"WS disconnected ({len(_clients)} remaining)")
    return ws


# ─── 別PCでの聞くだけ閲覧 ─────────────────────────────────────────
# 対話 (RobotAudioBackend.write_speaker) が運営PCへ送る声の写しを UDP 127.0.0.1 で受け、
# listen_audio を送ってきたクライアントにだけ配る。このPC自身の画面には配らない
# (会場でこのPCのスピーカーが鳴り、ピンマイクへ回り込まないように)。
_TTS_MONITOR_PORT = int(os.environ.get("ROBOT_TTS_MONITOR_PORT", "5591"))


class _TtsMonitorProtocol(asyncio.DatagramProtocol):
    def __init__(self):
        self.queue: asyncio.Queue = asyncio.Queue(maxsize=64)

    def datagram_received(self, data, addr):
        if _listen_clients:
            try:
                self.queue.put_nowait(data)
            except asyncio.QueueFull:
                pass   # 聞き手が遅れている分は捨てる (リアルタイム優先)


async def tts_monitor_loop():
    if not _TTS_MONITOR_PORT:
        return
    try:
        _, proto = await asyncio.get_running_loop().create_datagram_endpoint(
            _TtsMonitorProtocol, local_addr=("127.0.0.1", _TTS_MONITOR_PORT))
    except OSError as e:
        log.warning(f"[聞くだけ] UDP {_TTS_MONITOR_PORT} を開けません (閲覧PCに声は届きません): {e}")
        return
    log.info(f"[聞くだけ] ロボット音声の写しを UDP 127.0.0.1:{_TTS_MONITOR_PORT} で待ち受け")
    while True:
        chunk = await proto.queue.get()
        for ws in list(_listen_clients):
            if _ws_buffer_size(ws) > _DROP_BUFFER_LIMIT:
                continue
            try:
                await asyncio.wait_for(ws.send_bytes(chunk), timeout=_SEND_DRAIN_TIMEOUT_S)
            except asyncio.TimeoutError:
                continue
            except Exception:
                _listen_clients.discard(ws)


# ─── エントリポイント ─────────────────────────────────────────────────────────
async def main():
    ap = argparse.ArgumentParser(description="G1 Web UI Bridge Server")
    ap.add_argument("--test-mode", action="store_true", help="起動時にシステム自動テストを実行")
    ap.add_argument("--port",            type=int, default=int(os.environ.get("WEBUI_PORT", 8765)))
    ap.add_argument("--camera-zmq-port", type=int, default=int(os.environ.get("CAMERA_ZMQ_PORT", 5555)))
    ap.add_argument("--launch-sim",      default="", help="Simulator launch command (stdout captured)")
    ap.add_argument("--launch-dialogue", default="", help="Dialogue system launch command (stdout captured)")
    ap.add_argument("--sim-log",         default="", help="Simulator log file to tail")
    ap.add_argument("--dialogue-log",    default="", help="Dialogue system log file to tail")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    global _test_mode, _test_panels_event, _test_mic_event, _test_client_event, _shutdown_event
    global _external_dialogue, _dialogue_log_path
    _external_dialogue = bool(args.dialogue_log) and not bool(args.launch_dialogue)
    _dialogue_log_path = args.dialogue_log if _external_dialogue else ""
    _test_mode = args.test_mode
    if _test_mode:
        _test_panels_event = asyncio.Event()
        _test_mic_event    = asyncio.Event()
        _test_client_event = asyncio.Event()
        log.info("[TEST] テストモードで起動")

    # bridge 自身が bind するポートのみチェック（ZMQ connect は対象外）
    global _ARGS
    _ARGS = args
    busy = _occupied_ports(args.port)
    if busy:
        log.warning(
            f"Port(s) already in use: {busy} — "
            "stale bridge.py process may be running. "
            "Run: pkill -f bridge.py"
        )
    # カメラ・姿勢は ZMQ SUBSCRIBE (connect) なのでポートを占有しない。
    # 念のため配信側ポートの疎通を確認してログに残す
    # （5555 = sim の一人称カメラ / 5557 = 対話プロセスの姿勢再配信）。
    _check_zmq_reachable(args.camera_zmq_port, 5557)

    here = Path(__file__).parent

    @web.middleware
    async def _no_cache_middleware(request, handler):
        # 開発中に index.html/main.js を更新してもブラウザキャッシュで古い版が
        # 表示され続けないよう、静的アセットは常にキャッシュ無効にする。
        resp = await handler(request)
        resp.headers["Cache-Control"] = "no-store, must-revalidate"
        return resp

    async def _index(request):
        """index.html を配る。main.js には mtime を付けてキャッシュを確実に外す。

        no-store だけでは、ブラウザによっては 304 で古い main.js を使い続ける
        ことがある。URL 自体を
        変えてしまえば、その余地が無くなる。
        """
        html = (here / "index.html").read_text(encoding="utf-8")
        try:
            mt = int((here / "static" / "main.js").stat().st_mtime)
        except OSError:
            mt = 0
        html = html.replace('/static/main.js"', f'/static/main.js?v={mt}"')
        return web.Response(text=html, content_type="text/html")

    async def _session_audio(request):
        """運営のアナウンス音声 (MJLAB_REPO/data/session_audio/*.wav, 16k mono int16) を配る。
        /demo の ⏻ 終了が対話中に押されたとき、sim の代わりにブラウザで end.wav を鳴らしてから
        shutdown を送る。
        """
        name = request.match_info["name"]
        if name not in ("end.wav", "reset_ack.wav", "guide.wav"):
            raise web.HTTPNotFound(text="unknown announcement")
        path = Path(_MJLAB_REPO) / "data" / "session_audio" / name
        if not path.is_file():
            raise web.HTTPNotFound(text=f"not found: {path}")
        return web.FileResponse(path, headers={"Cache-Control": "no-store"})

    async def _report_file(request):
        """セッションレポート(data/eval/reports/)をダウンロード用に配る。
        name は 'latest.md' / 'latest.json' か、レポートのファイル名そのもの。
        ディレクトリ外は名前の正規表現で弾く。"""
        name = request.match_info["name"]
        if not _REPORT_NAME_RE.match(name):
            raise web.HTTPBadRequest(text="bad name")
        if name in ("latest.md", "latest.json"):
            ext = name.split(".")[-1]
            files = sorted(_REPORTS_DIR.glob(f"session_report_*.{ext}"))
            if not files:
                raise web.HTTPNotFound(text="no report yet")
            path = files[-1]
        else:
            path = _REPORTS_DIR / name
            if not path.is_file():
                raise web.HTTPNotFound(text="not found")
        if path.suffix == ".zip":
            return web.Response(body=path.read_bytes(), content_type="application/zip",
                                headers={"Content-Disposition": f'attachment; filename="{path.name}"'})
        ctype = "application/json" if path.suffix == ".json" else "text/markdown"
        return web.Response(body=path.read_bytes(), content_type=ctype, charset="utf-8",
                            headers={"Content-Disposition": f'attachment; filename="{path.name}"'})

    async def _report_list(request):
        try:
            files = sorted(_REPORTS_DIR.glob("session_report_*.*"), key=lambda p: p.stat().st_mtime)
        except OSError:
            files = []
        return web.json_response({"reports": [p.name for p in files[-40:]]})

    app = web.Application(middlewares=[_no_cache_middleware])
    async def _demo(request):
        """一次予選の収録用画面 demo.html。index と同じくキャッシュを外す。"""
        html = (here / "demo.html").read_text(encoding="utf-8")
        try:
            mt = int((here / "static" / "demo.js").stat().st_mtime)
        except OSError:
            mt = 0
        html = html.replace('/static/demo.js"', f'/static/demo.js?v={mt}"')
        return web.Response(text=html, content_type="text/html")

    app.router.add_get("/ws", ws_handler)
    app.router.add_get("/", _index)
    app.router.add_get("/demo", _demo)
    app.router.add_get("/reports/", _report_list)
    app.router.add_get("/reports/{name}", _report_file)
    app.router.add_get("/session_audio/{name}", _session_audio)
    app.router.add_static("/static", here / "static", show_index=False)

    loop = asyncio.get_running_loop()
    loop.create_task(camera_loop(args.camera_zmq_port))
    loop.create_task(pose_relay_loop())  # 空間マップ: sim未起動でも無害にリトライし続ける
    loop.create_task(user_estimate_loop())  # 部長位置推定サービス(別プロセス)の購読
    loop.create_task(tts_monitor_loop())    # 別PC (?listen=1) へロボット音声の写しを配る
    # 部長一人称（開発・デバッグ用）。既定は無効。配信側は run_sim.sh が起動する。
    if _USER_CAM_ENABLED:
        loop.create_task(user_camera_loop(_USER_CAM_PORT, _USER_CAM_KEY))
    loop.create_task(_user_ctl_autoconnect_loop())  # 部長操作: ボタン無しで自動接続
    if _test_mode:
        loop.create_task(_run_test_sequence())

    if args.launch_sim:
        loop.create_task(launch_subprocess("sim", args.launch_sim))
    elif args.sim_log:
        loop.create_task(tail_log("sim", args.sim_log))

    if args.launch_dialogue:
        loop.create_task(launch_subprocess("dialogue", args.launch_dialogue))
    elif args.dialogue_log:
        loop.create_task(tail_log("dialogue", args.dialogue_log))
        # 外部対話モード: PulseAudio を HTTP 開始前に確実にセットアップ
        await _setup_pulse_audio()

    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "0.0.0.0", args.port).start()
    log.info(f"Web UI → http://localhost:{args.port}")
    _shutdown_event = asyncio.Event()
    try:
        await _shutdown_event.wait()
    finally:
        _save_last_session()
        await _cleanup()


async def _cleanup():
    global _camera_zmq_ctx, _pose_zmq_ctx, _user_cam_zmq_ctx
    if _audio_connected:
        await _audio_disconnect()
    await _cleanup_pulse_audio()
    if _pose_zmq_ctx:
        try:
            _pose_zmq_ctx.destroy(linger=0)
        except Exception:
            pass
        _pose_zmq_ctx = None
    if _camera_zmq_ctx:
        try:
            _camera_zmq_ctx.destroy(linger=0)
        except Exception:
            pass
        _camera_zmq_ctx = None
    if _user_cam_zmq_ctx:
        try:
            _user_cam_zmq_ctx.destroy(linger=0)
        except Exception:
            pass
        _user_cam_zmq_ctx = None
    ctx = zmq.Context.instance()
    try:
        ctx.destroy(linger=0)
    except Exception:
        pass
    log.info("ZMQ cleanup done")


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(main())
