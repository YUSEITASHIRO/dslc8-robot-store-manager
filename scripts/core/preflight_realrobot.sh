#!/bin/bash
# preflight_realrobot.sh — 実機検証の接続前チェック
#
# 運営PC と有線 LAN でつないだ状態で、**ロボットを一切動かさずに**
# 「今すぐ対話を始められるか」を上から順に確かめる。落ちた項目には
# その場で何をすればよいかを書く。
#
#   bash scripts/core/preflight_realrobot.sh <organizer-pc-ip>
#   MJLAB_HOST=<organizer-pc-ip> bash scripts/core/preflight_realrobot.sh
#
# ★ ロボットは動かさない。使うのは Robot.attach(startup=False)（FSM を回さない）と
#   読み取りだけ。動かすのは run_realrobot.sh を実行してから。
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/lib_mjlab.sh"
REPO="${KOBAS_REPO_ROOT:-$(cd "$HERE/../.." && pwd)}"
CONFIG="$REPO/configs/config.local.yaml"

HOST="${1:-${MJLAB_HOST:-}}"
PC_AUDIO="${PREFLIGHT_PC_AUDIO:-1}"
NG=0
WARN=0

# 埋め込み python の出力を UTF-8 に固定する。Windows では既定が cp932 になり、
# 日本語が化けるだけでなく、例外メッセージに em dash が混ざると
# UnicodeEncodeError で落ちる。
export PYTHONIOENCODING=utf-8
export PYTHONUTF8=1

_ok()   { printf '  \033[32m[ OK ]\033[0m %s\n' "$1"; }
_ng()   { printf '  \033[31m[ NG ]\033[0m %s\n' "$1"; NG=$((NG+1)); }
_warn() { printf '  \033[33m[ ?? ]\033[0m %s\n' "$1"; WARN=$((WARN+1)); }
_hint() { printf '         → %s\n' "$1"; }

echo "══════════════════════════════════════════════"
echo "  実機検証 事前チェック"
echo "  接続先 (運営PC): ${HOST:-（未指定）}"
echo "══════════════════════════════════════════════"
echo ""

# ── 1. 接続先 ────────────────────────────────────────────────────────────
echo "[1/7] 接続先"
if [ -z "$HOST" ]; then
    _ng "運営PC の IP が指定されていません"
    _hint "bash scripts/core/preflight_realrobot.sh <運営PCのIP>"
    echo ""
elif [ "$HOST" = "127.0.0.1" ] || [ "$HOST" = "localhost" ]; then
    _warn "接続先が localhost です（手元の sim を相手にする練習モード）"
else
    _ok "接続先 $HOST"
fi

# ── 2. ネットワーク ──────────────────────────────────────────────────────
echo "[2/7] ネットワーク"
if [ -n "$HOST" ] && [ "$HOST" != "127.0.0.1" ]; then
    # ★ 終了コードで判定してはいけない。Windows の ping は
    #   「宛先ネットワークに到達できません」という ICMP 応答も**受信に数え**、
    #   終了コードも 0 になる。
    #   本物のエコー応答にだけ付く TTL の有無で見る。
    _p="$( { ping -c 2 -W 2 "$HOST" 2>&1 || ping -n 2 -w 2000 "$HOST" 2>&1; } | tr -d '\0' )"
    if printf '%s' "$_p" | grep -qiE 'ttl=[0-9]+'; then
        _ok "ping が通る ($HOST)"
    else
        _warn "ping が返らない ($HOST) — 運営 PC が ICMP を受けていないだけなら問題なし"
        _hint "[6/7] のテレメトリ受信が OK なら届いている。NG なら LAN ケーブル / IP（同じサブネットか）を確認する"
    fi
fi
# インターネット: 対話は OpenAI Realtime に繋ぐので必須。有線を運営PCに使うため
# インターネットは Wi-Fi 側から出ることになる。両方同時に生きているかを見る。
if curl -sS -m 6 -o /dev/null https://api.openai.com/v1/models 2>/dev/null \
   || curl -sS -m 6 -o /dev/null -w '' https://api.openai.com 2>/dev/null; then
    _ok "インターネットに出られる (api.openai.com)"
else
    _ng "api.openai.com に届かない"
    _hint "有線を運営PCに使うので、インターネットは Wi-Fi 側から出る必要がある"
fi

# ── 3. Python と依存 ─────────────────────────────────────────────────────
echo "[3/7] Python と依存"
_can_run() {
    [ -x "$1" ] || command -v "$1" >/dev/null 2>&1 || return 1
    "$1" -c "import zmq, numpy" >/dev/null 2>&1
}
# クライアント venv を最優先で見る。setup_client_venv.sh が作る場所。
# Windows の venv は bin ではなく Scripts/python.exe なので両方を候補にする。
CLIENT_VENV="${CLIENT_VENV:-$HOME/dslc8_client_venv}"
PYTHON=""
for _c in "${ROBOT_DIALOGUE_PY:-}" \
          "$CLIENT_VENV/Scripts/python.exe" "$CLIENT_VENV/bin/python" \
          "${MJLAB_REPO:-}/.venv/bin/python" \
          "/tmp/dslc8_store_manager_venv/bin/python" "$HOME/miniconda3/envs/g1_deploy/bin/python" \
          "$(command -v python3 || true)" "$(command -v python || true)"; do
    [ -n "$_c" ] || continue
    if [ -n "${ROBOT_DIALOGUE_PY:-}" ] && [ "$_c" = "$ROBOT_DIALOGUE_PY" ] && [ -x "$_c" ]; then PYTHON="$_c"; break; fi
    if _can_run "$_c"; then PYTHON="$_c"; break; fi
done
if [ -z "$PYTHON" ]; then
    _ng "zmq と numpy が入った python が見つからない"
    _hint "bash scripts/core/setup_client_venv.sh で作る"
else
    _ok "python: $PYTHON"
    _mods="numpy zmq msgpack websockets pyaudio aiohttp ultralytics cv2 torch lap"
    [ "$PC_AUDIO" = 0 ] && _mods="numpy zmq msgpack websockets aiohttp ultralytics cv2 torch lap"
    _imp="$(MODS="$_mods" "$PYTHON" - <<'PY' 2>/dev/null
import importlib, os
for m in os.environ["MODS"].split():
    try:
        importlib.import_module(m)
        print("OK", m, flush=True)
    except BaseException:  # noqa: BLE001
        print("NG", m, flush=True)
PY
)"
    for m in $_mods; do
        if printf '%s\n' "$_imp" | grep -qx "OK $m"; then
            _ok "  import $m"
        elif [ "$m" = aiohttp ]; then
            # aiohttp は WebUI(bridge.py) だけが使う。無くても対話は動くので警告どまり。
            _warn "  import aiohttp ができない — WebUI だけ起動しません（対話は動きます）"
            _hint "$PYTHON -m pip install aiohttp"
        else
            case "$m" in
                ultralytics|cv2|torch|lap) _ng "  import $m ができない（実機の部長の検出に必須）" ;;
                *)                         _ng "  import $m ができない（対話に必須）" ;;
            esac
            _hint "bash scripts/core/setup_client_venv.sh"
        fi
    done
    if [ "${PREFLIGHT_MODELS_OK:-0}" = 1 ]; then
        _ok "  モデルファイル (data/models/) が揃っている（起動の直前に確認済み）"
    elif "$PYTHON" "$HERE/fetch_models.py" --check; then
        _ok "  モデルファイル (data/models/) が揃っている"
    else
        _ng "  モデルファイルが足りない（上の NG）"
        _hint "$PYTHON scripts/core/fetch_models.py で取ってくる（インターネットが要る）"
    fi
    if [ -z "${MJLAB_REPO:-}" ]; then
        _ng "  mjlab_ctrl.api.Robot を import できない"
        _hint "MJLAB_REPO が公式配布物を指しているか / unitree_sdk2py が入っているか"
        _hint "現在の MJLAB_REPO=（未設定）"
    fi
fi

# ── 4. API キー ──────────────────────────────────────────────────────────
echo "[4/7] OpenAI API キー"
if [ -f "$CONFIG" ]; then
    _ok "$CONFIG がある"
else
    _ng "$CONFIG が無い"
    _hint "configs/config.yaml をコピーして API キーを書く"
fi

# ── 5. 音声 ──────────────────────────────────────────────────────────────
echo "[5/7] 音声"
if [ "$PC_AUDIO" = 0 ]; then
    echo "  このPCのマイクは使わないので確かめません（実機はロボットのマイクとスピーカー）"
elif [ -n "$PYTHON" ] && "$PYTHON" -c "import pyaudio" >/dev/null 2>&1; then
    _n=$("$PYTHON" - <<'PY' 2>/dev/null
import pyaudio
p = pyaudio.PyAudio()
n = sum(1 for i in range(p.get_device_count())
        if p.get_device_info_by_index(i).get("maxInputChannels", 0) > 0)
print(n)
PY
)
    if [ "${_n:-0}" -gt 0 ]; then
        _ok "マイク入力デバイス ${_n} 個"
    else
        _ng "マイク入力デバイスが 0 個"
        _hint "Linux なら PulseAudio が動いているか / マイクが挿さっているか"
    fi
fi

# ── 6. ロボットとの疎通（動かさない）─────────────────────────────────────
echo "[6/7] ロボットとの疎通（動かしません）"

# Windows のときだけ: 受信 UDP がファイアウォールで塞がれていないかを先に見る。
# テレメトリ (UDP 5571) は「指令をくれた相手へ送り返す」方式なので、手元の受信が
# 止まっていると必ずタイムアウトする。しかも Windows は **Block が Allow より優先**
# なので、ポートを開けていても python.exe 宛の Block 規則が 1 つあると通らない。
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*)
    if [ -n "$PYTHON" ] && command -v powershell >/dev/null 2>&1; then
        _pywin="$(cygpath -w "$PYTHON" 2>/dev/null || echo "$PYTHON")"
        _fw="$(PYWIN="$_pywin" powershell -NoProfile -NonInteractive -Command "
[Console]::OutputEncoding = [Text.Encoding]::UTF8
\$py = \$env:PYWIN
try {
  \$allow = Get-NetFirewallRule -DisplayName 'DSLC8 client' -ErrorAction Stop |
            Where-Object { \$_.Enabled -eq 'True' -and \$_.Direction -eq 'Inbound' -and \$_.Action -eq 'Allow' }
  if (\$allow) { 'ALLOW_OK' } else { 'ALLOW_MISSING' }
} catch { if (\$_.CategoryInfo.Category -eq 'ObjectNotFound') { 'ALLOW_MISSING' } else { 'ALLOW_UNKNOWN ' + \$_.Exception.Message } }
try {
  \$blocked = Get-NetFirewallApplicationFilter -ErrorAction Stop | Where-Object { \$_.Program -and (\$_.Program -ieq \$py) } |
    Get-NetFirewallRule | Where-Object { \$_.Direction -eq 'Inbound' -and \$_.Action -eq 'Block' -and \$_.Enabled -eq 'True' } |
    Where-Object {
      \$pf = \$_ | Get-NetFirewallPortFilter
      (\$pf.Protocol -eq 'UDP' -or \$pf.Protocol -eq 'Any')
    }
  if (\$blocked) { 'BLOCK_YES' } else { 'BLOCK_NO' }
} catch { 'BLOCK_UNKNOWN ' + \$_.Exception.Message }
" 2>&1 | tr -d '\r')"
        case "$_fw" in
            *ALLOW_OK*)      _ok "受信 UDP の許可規則 'DSLC8 client' がある" ;;
            *ALLOW_UNKNOWN*) _warn "受信 UDP の許可規則を確認できない(権限不足など): $(printf '%s' "$_fw" | sed -n 's/.*ALLOW_UNKNOWN //p' | head -1)"
                             _hint "テレメトリ受信の項目が OK なら受信は通っている" ;;
            *ALLOW_MISSING*) _warn "受信 UDP の許可規則が見つからない"
                             _hint "管理者の PowerShell で:"
                             _hint "  New-NetFirewallRule -DisplayName 'DSLC8 client' -Direction Inbound -Protocol UDP -LocalPort 5571,5573 -Action Allow" ;;
        esac
        case "$_fw" in
            *BLOCK_YES*)
                _ng "この python を対象にした**受信 UDP の Block 規則**がある"
                _hint "Windows は Block が Allow より優先します。規則を無効にしてください:"
                _hint "  Get-NetFirewallRule -Direction Inbound -Action Block | Where-Object DisplayName -like '*python*'" ;;
            *BLOCK_NO*) _ok "この python を塞ぐ Block 規則は無い" ;;
            *BLOCK_UNKNOWN*) _warn "Block 規則を確認できない(権限不足など): $(printf '%s' "$_fw" | sed -n 's/.*BLOCK_UNKNOWN //p' | head -1)" ;;
        esac
    fi
    ;;
esac
if [ -n "$PYTHON" ] && [ -n "$HOST" ] && [ "$HOST" != "127.0.0.1" ] && [ "$HOST" != "localhost" ]; then
    MJLAB_HOST="$HOST" "$PYTHON" - <<'PY'
import json, os, socket, sys
host = os.environ["MJLAB_HOST"]
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.settimeout(1.0)
for _ in range(3):
    try:
        s.sendto(b'{"cmd":"ping"}', (host, 5570))
        d = json.loads(s.recv(65536))
        if d.get("pong"):
            print(f"  [ OK ] {host} の bridge が返事をした (real={d.get('real')})")
            sys.exit(0)
    except (OSError, ValueError):
        pass
print(f"  [ NG ] {host}:5570 から返事がない")
print("         → 運営PCの IP、このPCの有線の IP (192.0.2.101/24)、運営の bridge の起動を確かめる")
sys.exit(1)
PY
    [ $? -ne 0 ] && NG=$((NG+1))
fi
if [ -n "$PYTHON" ] && [ -n "$HOST" ] && [ -n "${MJLAB_REPO:-}" ]; then
    MJLAB_HOST="$HOST" "$PYTHON" - <<'PY'
import os, sys
sys.path.insert(0, os.path.join(os.environ["MJLAB_REPO"], "src"))
host = os.environ["MJLAB_HOST"]
try:
    from mjlab_ctrl.api import Robot
    print("  [ OK ]   公式 API (mjlab_ctrl.api.Robot) を import できる")
except Exception as e:
    print(f"  [ NG ]   mjlab_ctrl.api.Robot を import できない ({type(e).__name__}: {e})")
    print("         → MJLAB_REPO が公式配布物を指しているか / unitree_sdk2py が入っているか")
    print(f"         → 現在の MJLAB_REPO={os.environ.get('MJLAB_REPO', '（未設定）')}")
    sys.exit(1)
try:
    # startup=False: FSM を回さない = ロボットは動かない
    r = Robot.attach(host=host, startup=False)
    p = r.position()
    print(f"  [ OK ] テレメトリ受信 — 位置 x={p['x']:+.2f} y={p['y']:+.2f} yaw={p['yaw_deg']:+.0f}°")
    print(f"  [ OK ] 実機ブリッジ: {'あり（実機）' if getattr(r, '_real', False) else 'なし（sim）'}")
    try:
        ms = r.list_motions()
        print(f"  [ OK ] 動作 {len(ms)} 個: {', '.join(ms[:8])}{' …' if len(ms) > 8 else ''}")
    except Exception as e:
        print(f"  [ ?? ] list_motions() に失敗: {e}")
except Exception as e:
    print(f"  [ NG ] 接続できない: {e}")
    print("         → 運営側のスタックが起動しているか / IP が正しいか")
    print("         → テレメトリ(UDP 5571)は『指令をくれた相手へ送り返す』方式なので、")
    print("            **手元の受信** が止められていると必ずここで失敗する。")
    print("            Windows: 管理者の PowerShell で受信を許可する ——")
    print("              New-NetFirewallRule -DisplayName 'DSLC8 client' -Direction Inbound "
          "-Protocol UDP -LocalPort 5571,5573 -Action Allow")
    sys.exit(1)
PY
    [ $? -ne 0 ] && NG=$((NG+1))
else
    _warn "python か IP か MJLAB_REPO が揃っていないので疎通確認を飛ばした"
fi

# ── 7. カメラ（あれば使う。無くても対話は動く）───────────────────────────
echo "[7/7] 一人称カメラ (ZMQ 5555)"
if [ -n "$PYTHON" ] && [ -n "$HOST" ]; then
    MJLAB_HOST="$HOST" "$PYTHON" - <<'PY'
import os, time
import zmq
try:
    import msgpack
except ImportError:
    msgpack = None
host = os.environ["MJLAB_HOST"]
ctx = zmq.Context.instance()
s = ctx.socket(zmq.SUB)
s.setsockopt(zmq.SUBSCRIBE, b"")
s.setsockopt(zmq.CONFLATE, 1)
s.setsockopt(zmq.RCVTIMEO, 1000)
s.connect(f"tcp://{host}:5555")
n, keys, t0 = 0, set(), time.time()
while time.time() - t0 < 4.0 and n < 5:
    try:
        raw = s.recv()
    except zmq.Again:
        continue
    n += 1
    if msgpack is not None and n == 1:
        try:
            keys = set((msgpack.unpackb(raw, raw=False).get("images") or {}).keys())
        except Exception:
            pass
if n:
    print(f"  [ OK ] {time.time() - t0:.1f} 秒で {n} フレーム受信  キー: {', '.join(sorted(keys)) or '不明'}")
else:
    print("  [ ?? ] 映像が届かない（対話自体は動く。VLM 推定と画像入力だけ無効になる）")
PY
fi

echo ""
echo "══════════════════════════════════════════════"
if [ "$NG" -eq 0 ]; then
    echo "  NG なし（要確認 ${WARN} 件）— run_realrobot.sh を実行できます"
else
    echo "  NG ${NG} 件 — 上の → の指示を先に解消してください"
fi
echo "══════════════════════════════════════════════"
exit $([ "$NG" -eq 0 ] && echo 0 || echo 1)
