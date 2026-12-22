#!/usr/bin/env bash
# run_yolo.sh — yolo.bat の中身。実機が無くても、run_robot.bat と同じ部品で
# 「カメラ → 検出器 → 部長の位置推定 → WebUI の枠」を確かめる。違うのはカメラの出どころだけ。
#   カメラ  : scripts/tools/cam_publisher.py (PC か USB のカメラ → ZMQ 5555、運営と同じ形式)
#   検出    : scripts/tools/yolo_view.py (固定の姿勢 5557、検出 → [検知枠]、VLM はボタンのときだけ)
#   位置推定: run_user_estimator.sh (run_robot と同じもの、実機モード USER_VLM_TARGET=real)
#   WebUI   : webui/bridge.py → http://localhost:8765/?view=yolo (視線の情報だけの画面)
# 使い方: bash scripts/core/run_yolo.sh pc|usb|robot [運営PCのIP]    止め方: Ctrl+C
# robot: 運営PC経由の機体のカメラ (ZMQ 5555) をそのまま読む。cam_publisher は起動せず、読むだけでロボットは動かさない。
# 検出器の切り替えは run_robot と同じ環境変数 (ROBOT_YOLO_MODEL など)。
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/lib_mjlab.sh"
REPO="$KOBAS_REPO_ROOT"
WHICH="${1:-}"
case "$WHICH" in pc|usb|robot) ;; *) echo "使い方: run_yolo.sh pc|usb|robot [運営PCのIP]"; exit 1 ;; esac

CLIENT_VENV="${CLIENT_VENV:-$HOME/dslc8_client_venv}"
PY="${ROBOT_DIALOGUE_PY:-}"
for _c in "$CLIENT_VENV/Scripts/python.exe" "$CLIENT_VENV/bin/python"; do
    [ -z "$PY" ] && [ -x "$_c" ] && PY="$_c"
done
[ -n "$PY" ] || { echo "エラー: クライアント venv がありません ($CLIENT_VENV)。run_robot.bat --setup"; exit 1; }
export ROBOT_DIALOGUE_PY="$PY"
echo "  python : $PY"
"$PY" "$REPO/scripts/core/fetch_models.py" || echo "  ⚠ モデルファイルが揃っていません（上の NG。インターネットが要る）"

MJLAB_REPO="$MJLAB_REPO" "$PY" "$REPO/scripts/tools/check_launch.py" || exit 1

export MJLAB_HOST=127.0.0.1
[ "$WHICH" = robot ] && export MJLAB_HOST="${2:-192.0.2.222}"
export MJLAB_REPO
export USER_VLM_TARGET=real            # run_robot と同じ実機モード
export ROBOT_USER_CTL=0
export ROBOT_USER_CAM=0
export YOLO_AUTOINSTALL=False
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8
CALIB_ENV="$REPO/configs/camera_calib_yolo_${WHICH}.local.env"
FRAME_BASE="$REPO/data/eval/frames_yolo_${WHICH}"
# robot は run_robot と同じカメラなので、校正の値も画像の置き場も run_robot と同じにする (test.bat calib が読む)
if [ "$WHICH" = robot ]; then
    CALIB_ENV="$REPO/configs/camera_calib.local.env"
    FRAME_BASE="$REPO/data/eval/frames"
fi
if [ -f "$CALIB_ENV" ]; then
    source "$CALIB_ENV"
    echo "  カメラの値: $(basename "$CALIB_ENV")（test.bat calib ${WHICH} の実測）を使います"
fi
if [ -f "$REPO/configs/boss_lock.local.env" ]; then
    set -a; source "$REPO/configs/boss_lock.local.env"; set +a
    echo "  ロックの値: configs/boss_lock.local.env を使います"
fi
export ROBOT_BOSS_TENTATIVE="${ROBOT_BOSS_TENTATIVE:-1}"
echo "  最初のロック: 画面の中心から ±${ROBOT_LOCK_FRONT_DEG:-10}° の人が ${ROBOT_LOCK_DWELL_S:-3.0} 秒（顔が必要: ${ROBOT_LOCK_NEED_FACE:-0}、頭の向き: 直近 ${ROBOT_HEAD_SMOOTH_N:-1} 回。test.bat lock で変える）"
if [ "$WHICH" = pc ]; then
    export EGO_CAM_FOV_DEG="${EGO_CAM_FOV_DEG:-60}"
    export ROBOT_FACE_W_M="${ROBOT_FACE_W_M:-0.21}"
fi
if [ "$WHICH" = robot ]; then
    # run_realrobot.sh と同じ既定 (根拠はそちらのコメント)
    export EGO_CAM_FOV_DEG="${EGO_CAM_FOV_DEG:-43.9}"
    export ROBOT_FACE_W_M="${ROBOT_FACE_W_M:-0.176}"
    export ROBOT_CAM_HEIGHT_M="${ROBOT_CAM_HEIGHT_M:-1.22}"
    export ROBOT_CAM_PITCH_DEG="${ROBOT_CAM_PITCH_DEG:--7.6}"
    if [ -f "$REPO/configs/venue.env" ]; then
        set -a; source "$REPO/configs/venue.env"; set +a
        echo "  会場の 1 マス: 横 ${ROBOT_VENUE_M_PER_X:-1.0} m / 縦 ${ROBOT_VENUE_M_PER_Y:-1.0} m (configs/venue.env)"
    fi
fi
if command -v cygpath >/dev/null; then
    export PYTHONPATH="$(cygpath -w "$REPO/src")"
else
    export PYTHONPATH="$REPO/src"
fi
CONFIG="$REPO/configs/config.local.yaml"
CONFIG_ARG="$CONFIG"
command -v cygpath >/dev/null && CONFIG_ARG="$(cygpath -w "$CONFIG")"
if [ -f "$CONFIG" ]; then
    OPENAI_API_KEY="$("$PY" -c "
import sys, yaml
with open(sys.argv[1], encoding='utf-8') as f:
    print((yaml.safe_load(f) or {}).get('openai', {}).get('api_key', ''))
" "$CONFIG_ARG")"
    export OPENAI_API_KEY
fi
[ -n "${OPENAI_API_KEY:-}" ] || echo "  ⚠ OPENAI_API_KEY が読めません ($CONFIG)。VLM ボタンだけ使えません"

PIDS=()
stop_old() {
    if command -v powershell.exe >/dev/null; then
        powershell.exe -NoProfile -NonInteractive -Command "
            Get-CimInstance Win32_Process | Where-Object {
                \$_.ProcessId -ne \$PID -and (
                    \$_.CommandLine -like '*cam_publisher.py*' -or
                    \$_.CommandLine -like '*yolo_view.py*' -or
                    \$_.CommandLine -like '*user_estimator_service*' -or
                    \$_.CommandLine -like '*bridge.py*--dialogue-log*'
                )
            } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }
        "
    fi
}
cleanup() {
    echo ""
    echo "━━━ 終了処理 ━━━"
    touch "$HOME/.robot_estimator_stop"
    for p in "${PIDS[@]:-}"; do [ -n "$p" ] && kill "$p" 2>&1 | grep -v "No such process"; done
    stop_old
    echo "  停止しました"
}
trap cleanup EXIT INT TERM HUP

echo "[0/4] 前回の yolo.bat の残りを止めます"
stop_old

: > "$HOME/dialogue.log"
BRIDGE_PORT="${ROBOT_BRIDGE_PORT:-8765}"

if [ "$WHICH" = robot ]; then
    echo "[1/4] 機体のカメラ (tcp://$MJLAB_HOST:5555) を確かめます ..."
    if ! "$PY" -c "
import os, zmq
s = zmq.Context().socket(zmq.SUB)
s.setsockopt(zmq.SUBSCRIBE, b''); s.setsockopt(zmq.RCVTIMEO, 5000)
s.connect('tcp://' + os.environ['MJLAB_HOST'] + ':5555')
try:
    print('  映像を受信', len(s.recv()), 'バイト', flush=True); os._exit(0)
except zmq.Again:
    os._exit(1)
"; then
        echo "運営PCから映像が届かないので止めます。有線の IP、運営の bridge、機体のカメラを確かめてください。"
        exit 2
    fi
else
echo "[1/4] カメラ ($WHICH) → ZMQ 5555 ..."
"$PY" -u "$REPO/scripts/tools/cam_publisher.py" --which "$WHICH" >> "$HOME/dialogue.log" 2>&1 &
CAM_PID=$!
PIDS+=($CAM_PID)
for _ in $(seq 1 30); do
    grep -aqE "\[cam\] (停止|open #)" "$HOME/dialogue.log" && break
    kill -0 "$CAM_PID" >/dev/null 2>&1 || break
    sleep 0.5
done
if ! kill -0 "$CAM_PID" >/dev/null 2>&1 || grep -aq "\[cam\] 停止" "$HOME/dialogue.log"; then
    echo ""
    grep -a "\[cam\]" "$HOME/dialogue.log" | tail -n 5
    echo "カメラを開けなかったので止めます (上の [cam] 行が理由)。"
    exit 2
fi
grep -a "\[cam\]" "$HOME/dialogue.log" | tail -n 4
fi

echo "  カメラ : 画角 ${EGO_CAM_FOV_DEG:-75}° / 顔の幅 ${ROBOT_FACE_W_M:-0.15} m / 高さ ${ROBOT_CAM_HEIGHT_M:-未設定} m / 傾き ${ROBOT_CAM_PITCH_DEG:-0}°"
echo "  検出器 : ${ROBOT_DETECT_BACKEND:-auto} ${ROBOT_YOLO_MODEL:-}"
FRAME_DIR="${ROBOT_FRAME_LOG_DIR-$FRAME_BASE/$(date +%Y%m%d_%H%M%S)}"
unset ROBOT_FRAME_LOG_DIR
if [ -n "$FRAME_DIR" ]; then
    mkdir -p "$FRAME_DIR"
    [ -f "$FRAME_DIR/spots.csv" ] || printf '%s\n' \
        '# eye_height_m=' '# cam_height_m=' 'start,end,dist_m,lateral_m' > "$FRAME_DIR/spots.csv"
    echo "  画像保存: $FRAME_DIR（1 秒ごと。立ち位置の表 spots.csv もここ。test.bat calib ${WHICH} が読む）"
fi

if [ "${ROBOT_POSE_REMOTE:-}" = off ]; then
    echo "  推定   : 手元 CPU（ROBOT_POSE_REMOTE=off）"; export ROBOT_POSE_REMOTE=
elif ( cd "$REPO/src" && "$PY" -m robot_adapter.pose_remote check ) 2>&1 | tee "$HOME/pose_check.log"; then
    export ROBOT_POSE_REMOTE=simhost
else
    export ROBOT_POSE_REMOTE=
fi

echo "[2/4] 検出 (yolo_view.py、固定の姿勢 5557) ..."
# ROBOT_FRAME_LOG_DIR は yolo_view だけに渡す (位置推定サービスも pose のときは同じ推定をするので、二重に保存しない)
ROBOT_FRAME_LOG_DIR="$FRAME_DIR" "$PY" -u "$REPO/scripts/tools/yolo_view.py" >> "$HOME/dialogue.log" 2>&1 &
PIDS+=($!)

echo "[3/4] 部長の位置推定 (run_robot と同じ run_user_estimator.sh) ..."
rm -f "$HOME/.robot_estimator_stop"
( cd "$REPO" && bash "$HERE/run_user_estimator.sh" >> "$HOME/vlm.log" 2>&1 ) &
PIDS+=($!)

echo "[4/4] WebUI (bridge.py) ..."
( cd "$REPO/webui" && WEBUI_PORT="$BRIDGE_PORT" ROBOT_REPO_DIR="$REPO" \
    "$PY" bridge.py --dialogue-log "$HOME/dialogue.log" >> "$HOME/bridge.log" 2>&1 ) &
PIDS+=($!)
sleep 3
URL="http://localhost:${BRIDGE_PORT}/?view=yolo"
powershell.exe -NoProfile -NonInteractive -Command "Start-Process '${URL}'"
echo ""
echo "  画面: $URL   ログ: ~/dialogue.log (検出・カメラ) ~/vlm.log (位置推定) ~/bridge.log"
echo "  Ctrl+C で全部止まります"
tail -f "$HOME/dialogue.log" | grep -a --line-buffered -v "^\[検知枠\]"
