#!/bin/bash
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/lib_mjlab.sh"
REPO="$KOBAS_REPO_ROOT"

HOST=""
START_WEBUI=1
START_VLM=1
SKIP_PREFLIGHT=0
ALLOW_LOCAL=0
POSE_CHECK_PID=""
for a in "$@"; do
    case "$a" in
        --no-webui)       START_WEBUI=0 ;;
        --no-vlm)         START_VLM=0 ;;
        --skip-preflight) SKIP_PREFLIGHT=1 ;;
        --allow-local)    ALLOW_LOCAL=1 ;;
        -h|--help)
            sed -n '2,20p' "$0"; exit 0 ;;
        -*) echo "不明なオプション: $a"; exit 1 ;;
        *)  HOST="$a" ;;
    esac
done
HOST="${HOST:-${MJLAB_HOST:-}}"

if [ -z "$HOST" ]; then
    echo "エラー: 運営PC の IP を指定してください"
    echo "  bash scripts/core/run_realrobot.sh <運営PCのIP>"
    exit 1
fi
if { [ "$HOST" = "127.0.0.1" ] || [ "$HOST" = "localhost" ]; } && [ "$ALLOW_LOCAL" -eq 0 ]; then
    echo "エラー: 接続先が localhost です。実機は別 PC なので IP を指定してください。"
    echo "  手元の sim を相手に練習したい場合だけ --allow-local を付けてください。"
    exit 1
fi

# 使う python を決める。setup_client_venv.sh が作った venv を最優先。
# Windows (Git Bash) の venv は Scripts/python.exe。
CLIENT_VENV="${CLIENT_VENV:-$HOME/dslc8_client_venv}"
if [ -z "${ROBOT_DIALOGUE_PY:-}" ]; then
    for _c in "$CLIENT_VENV/Scripts/python.exe" "$CLIENT_VENV/bin/python"; do
        [ -x "$_c" ] && { export ROBOT_DIALOGUE_PY="$_c"; break; }
    done
fi
[ -n "${ROBOT_DIALOGUE_PY:-}" ] && echo "  python : $ROBOT_DIALOGUE_PY"
if "${ROBOT_DIALOGUE_PY:-python3}" "$REPO/scripts/core/fetch_models.py"; then
    export PREFLIGHT_MODELS_OK=1
else
    echo "  ⚠ モデルファイルが揃っていません（上の NG。インターネットが要る）"
fi

MJLAB_REPO="$MJLAB_REPO" "${ROBOT_DIALOGUE_PY:-python3}" "$REPO/scripts/tools/check_launch.py" || exit 1

export MJLAB_HOST="$HOST"
export MJLAB_SPEED="${MJLAB_SPEED:-L3}"
export MJLAB_REPO
# 実機では使わない開発用機能を明示的に切る（既定に頼らない）
export ROBOT_USER_CTL=0                       # 部長操作パネル (UDP 5572)
[ "$ALLOW_LOCAL" -eq 1 ] && export ROBOT_USER_CTL=1
if [ "$ALLOW_LOCAL" -eq 0 ]; then
    if [ -f "$REPO/configs/camera_calib.local.env" ]; then
        source "$REPO/configs/camera_calib.local.env"
        echo "  カメラの値: configs/camera_calib.local.env（実測）を使います"
    fi
    if [ -f "$REPO/configs/boss_lock.local.env" ]; then
        set -a; source "$REPO/configs/boss_lock.local.env"; set +a
        echo "  ロックの値: configs/boss_lock.local.env を使います"
    fi
    if [ -f "$REPO/configs/venue.env" ]; then
        set -a; source "$REPO/configs/venue.env"; set +a
        echo "  会場の 1 マス: 横 ${ROBOT_VENUE_M_PER_X:-1.0} m / 縦 ${ROBOT_VENUE_M_PER_Y:-1.0} m (configs/venue.env)"
    fi
    echo "  最初のロック: 画面の中心から ±${ROBOT_LOCK_FRONT_DEG:-10}° の人が ${ROBOT_LOCK_DWELL_S:-3.0} 秒（顔が必要: ${ROBOT_LOCK_NEED_FACE:-0}、頭の向き: 直近 ${ROBOT_HEAD_SMOOTH_N:-1} 回。test.bat lock で変える）"
    export ROBOT_DETECT_BACKEND="${ROBOT_DETECT_BACKEND:-pose}"
    export ROBOT_REACQUIRE_LOST_S="${ROBOT_REACQUIRE_LOST_S:-8}"
    export ROBOT_FACE_USER_TOLERANCE_DEG="${ROBOT_FACE_USER_TOLERANCE_DEG:-15}"
    export ROBOT_USER_PATH_CLEAR_M="${ROBOT_USER_PATH_CLEAR_M:-0.7}"
    export ROBOT_VENUE_RECOVER="${ROBOT_VENUE_RECOVER:-1}"                        # 範囲の外へ出たら近い航点へ戻る
    export ROBOT_TURN_STEP_DEG="${ROBOT_TURN_STEP_DEG:-45}"
    export ROBOT_TURN_DRIFT="${ROBOT_TURN_DRIFT:-1}"                              # configs/turn_drift.json で回った後の位置を予測する
    export ROBOT_BOSS_TENTATIVE="${ROBOT_BOSS_TENTATIVE:-1}"                      # 見失っている間は最後の位置の近くの人をその瞬間だけ部長として扱う
    export ROBOT_BRIDGE_VEL=0
    export YOLO_AUTOINSTALL=False      # lap などを実行中に pip install させない
    export EGO_CAM_FOV_DEG="${EGO_CAM_FOV_DEG:-43.9}"
    export ROBOT_FACE_W_M="${ROBOT_FACE_W_M:-0.176}"
    export ROBOT_CAM_HEIGHT_M="${ROBOT_CAM_HEIGHT_M:-1.22}"
    export ROBOT_CAM_PITCH_DEG="${ROBOT_CAM_PITCH_DEG:--7.6}"
    export ROBOT_FRAME_LOG_DIR="${ROBOT_FRAME_LOG_DIR-$REPO/data/eval/frames/$(date +%Y%m%d_%H%M%S)}"
    if [ "${ROBOT_DETECT_BACKEND:-pose}" = pose ]; then
        if [ "${ROBOT_POSE_REMOTE:-}" = off ]; then
            echo "  推定   : 手元 CPU（ROBOT_POSE_REMOTE=off）"; export ROBOT_POSE_REMOTE=
        else
            echo "  推定   : simhost を使えるかを裏で確かめています（結果は事前チェックの後に出ます）"
            rm -f "$HOME/.pose_check_rc"
            ( cd "$REPO/src" && "${ROBOT_DIALOGUE_PY:-python3}" -m robot_adapter.pose_remote check > "$HOME/pose_check.log" 2>&1
              echo $? > "$HOME/.pose_check_rc" ) &
            POSE_CHECK_PID=$!
        fi
    fi
fi
echo "  カメラ : 画角 ${EGO_CAM_FOV_DEG:-75}° / 顔の幅 ${ROBOT_FACE_W_M:-0.15} m / 高さ ${ROBOT_CAM_HEIGHT_M:-未設定} m / 傾き ${ROBOT_CAM_PITCH_DEG:-0}°（下向き +）"
[ -n "${ROBOT_FRAME_LOG_DIR:-}" ] && echo "  画像保存: ${ROBOT_FRAME_LOG_DIR}（1 秒ごと。立ち位置の表 spots.csv もここ）"
echo "  検出器 : ${ROBOT_DETECT_BACKEND:-auto}$([ "${ROBOT_DETECT_BACKEND:-}" = pose ] && echo ' (実際の人・部長ロックオン)')"
export ROBOT_USER_CAM=0                       # 部長一人称 (ZMQ 5566)。実機には部長モデルが無い
[ "$ALLOW_LOCAL" -eq 1 ] && export ROBOT_USER_CAM=1
if [ "$ALLOW_LOCAL" -eq 0 ]; then
    export ROBOT_WEBUI_PATH="${ROBOT_WEBUI_PATH:-/?real=1}"
    export ROBOT_MAP_TABLE_ONLY="${ROBOT_MAP_TABLE_ONLY:-1}"
fi
export MJLAB_USER_CAM=0
# 部長の位置推定は実機モード
export USER_VLM_TARGET=real
[ -n "${ROBOT_VENUE_X_MAX:-}" ] && export ROBOT_VENUE_X_MAX
export ROBOT_AUDIO_BACKEND="${ROBOT_AUDIO_BACKEND:-robot}"
BRIDGE_PORT="${ROBOT_BRIDGE_PORT:-${WEBUI_PORT:-8765}}"

echo "══════════════════════════════════════════════"
echo "  G1 実機検証 — 手元 PC から運営 PC へ接続"
echo "  接続先 (運営PC) : $MJLAB_HOST"
echo "  速度段          : $MJLAB_SPEED  (運営 10-03 版の既定 L3)"
echo "  WebUI           : $([ "$START_WEBUI" -eq 1 ] && echo "http://localhost:${BRIDGE_PORT}" || echo なし)"
echo "  部長位置の推定  : $([ "$START_VLM" -eq 1 ] && echo "あり (実機モード)" || echo なし)"
echo "  部長操作        : $([ "$ROBOT_USER_CTL" = 1 ] && echo "矢印キー (run_all、simhost の sim)" || echo "無効（実機には無い機能）")"
echo "══════════════════════════════════════════════"
echo ""

_kill_stale_local() {
    if command -v pkill >/dev/null 2>&1; then
        pkill -u "$USER" -f g1_realtime_dialogue.py 2>/dev/null || true
        pkill -u "$USER" -f g1_live_dialogue.py 2>/dev/null || true
        pkill -u "$USER" -f user_estimator_service 2>/dev/null || true
        pkill -u "$USER" -f run_dialogue.sh 2>/dev/null || true
        pkill -u "$USER" -f 'webui/bridge.py' 2>/dev/null || true
    elif command -v powershell.exe >/dev/null 2>&1; then
        powershell.exe -NoProfile -NonInteractive -Command "
            Get-CimInstance Win32_Process | Where-Object {
                \$_.ProcessId -ne \$PID -and (
                    \$_.CommandLine -like '*g1_realtime_dialogue.py*' -or
                    \$_.CommandLine -like '*g1_live_dialogue.py*' -or
                    \$_.CommandLine -like '*user_estimator_service*' -or
                    \$_.CommandLine -like '*run_dialogue.sh*' -or
                    \$_.CommandLine -like '*bridge.py*--dialogue-log*'
                )
            } | ForEach-Object { try { Stop-Process -Id \$_.ProcessId -Force -ErrorAction SilentlyContinue } catch {} }
        " >/dev/null 2>&1 || true
    fi
}

PIDS=()
[ -n "$POSE_CHECK_PID" ] && PIDS+=("$POSE_CHECK_PID")
cleanup() {
    echo ""
    echo "━━━ 終了処理 ━━━"
    touch "$HOME/.robot_estimator_stop"
    for p in "${PIDS[@]:-}"; do
        [ -n "$p" ] && kill "$p" 2>/dev/null
    done
    # 対話は自分の再起動ループを持つので、プロセス名でも落とす
    _kill_stale_local
    wait 2>/dev/null
    echo "  停止しました"
}
trap cleanup EXIT INT TERM

# 起動前にも同じ処理をかける — 前回の実行が確実に落ちきっていない状態
# （Windows は pkill が無く Ctrl+C 後も残ることがある）で新しく起動すると、
# 新旧のプロセスが同時にテレメトリ(排他)を取り合い、位置がずれたり
# 発話/動作が二重に出たりする。
echo "[0/3] 前回の残留プロセスを確認・停止中..."
_kill_stale_local
sleep 1

if [ "$SKIP_PREFLIGHT" -eq 0 ]; then
    if ! PREFLIGHT_PC_AUDIO="$ALLOW_LOCAL" bash "$HERE/preflight_realrobot.sh" "$HOST" 2>&1 | tee "$HOME/preflight.log"; then
        echo ""
        echo "事前チェックで NG が出ました。直してから実行してください。"
        echo "（承知のうえで進めるなら --skip-preflight）"
        exit 1
    fi
    echo ""
fi

if [ -n "$POSE_CHECK_PID" ]; then
    wait "$POSE_CHECK_PID"
    cat "$HOME/pose_check.log"
    if [ "$(cat "$HOME/.pose_check_rc" 2>/dev/null)" = 0 ]; then
        export ROBOT_POSE_REMOTE=simhost
    else
        export ROBOT_POSE_REMOTE=
    fi
fi

if [ -n "${ROBOT_FRAME_LOG_DIR:-}" ]; then
    mkdir -p "$ROBOT_FRAME_LOG_DIR"
    # 校正の立ち位置を書く表のひな形 (calib_from_frames.py auto が読む)
    [ -f "$ROBOT_FRAME_LOG_DIR/spots.csv" ] || printf '%s\n' \
        '# eye_height_m=' '# cam_height_m=' 'start,end,dist_m,lateral_m' > "$ROBOT_FRAME_LOG_DIR/spots.csv"
fi

# ── ログは毎回リセット（WebUI の画面に前回の実行が残らないように）──────────
: > "$HOME/dialogue.log"
: > "$HOME/sim.log"

# ── WebUI ────────────────────────────────────────────────────────────────
# 実機では sim のログは出ないので --sim-log は渡さない。
WEBUI_PY="${ROBOT_DIALOGUE_PY:-python3}"
if [ "$START_WEBUI" -eq 1 ] && ! "$WEBUI_PY" -c "import aiohttp" >/dev/null 2>&1; then
    # WebUI だけ諦める。対話は aiohttp を使わないので、ここで止める必要はない。
    echo "[1/3] ⚠ $WEBUI_PY に aiohttp が無いので WebUI は起動しません（対話は動きます）"
    echo "      入れる場合: $WEBUI_PY -m pip install aiohttp"
    START_WEBUI=0
fi
if [ "$START_WEBUI" -eq 1 ]; then
    echo "[1/3] WebUI (bridge.py) 起動中 ..."
    ( cd "$REPO/webui" && WEBUI_PORT="$BRIDGE_PORT" ROBOT_REPO_DIR="$REPO" PYTHONUTF8=1 PYTHONIOENCODING=utf-8 \
        "$WEBUI_PY" bridge.py --dialogue-log "$HOME/dialogue.log" \
        >> "$HOME/bridge.log" 2>&1 ) &
    PIDS+=($!)
    sleep 2
    echo "      → http://localhost:${BRIDGE_PORT}   (ログ: ~/bridge.log)"
    # ブラウザを自動起動（run_all.sh と同じ方式。Git Bash(MSYS)経由だと "/c" のような
    # スラッシュ始まり引数が Unix パスと誤認される問題があるため PowerShell を優先)。
    ROBOT_WEBUI_URL="http://localhost:${BRIDGE_PORT}${ROBOT_WEBUI_PATH:-}"
    if command -v powershell.exe &>/dev/null; then
        powershell.exe -NoProfile -NonInteractive -Command "Start-Process '${ROBOT_WEBUI_URL}'" >/dev/null 2>&1 || true
    elif command -v cmd.exe &>/dev/null; then
        cmd.exe //c start "" "$ROBOT_WEBUI_URL"
    elif command -v open &>/dev/null; then
        open "$ROBOT_WEBUI_URL"
    elif command -v xdg-open &>/dev/null; then
        xdg-open "$ROBOT_WEBUI_URL"
    fi
fi

# ── 部長の位置推定（対話とは別プロセス）──────────────────────────────────
# 入力は ZMQ 5555(カメラ) と 5557(対話が出すロボット姿勢)。対話より後でよいが、
# 5557 を待つだけなので先に上げておいて構わない。
if [ "$START_VLM" -eq 1 ]; then
    echo "[2/3] 部長の位置推定 (VLM・実機モード) 起動中 ..."
    rm -f "$HOME/.robot_estimator_stop"
    ( cd "$REPO" && bash "$HERE/run_user_estimator.sh" >> "$HOME/vlm.log" 2>&1 ) &
    PIDS+=($!)
    echo "      → ログ: ~/vlm.log"
fi

# ── 対話（前面。Ctrl+C で全部止まる）─────────────────────────────────────
echo "[3/3] 対話システム起動中 ..."
echo ""
# ~/dialogue.log へは run_dialogue.sh 自身が tee する。ここでも tee すると全行が 2 回入り、
# WebUI の Voice Dialogue が二重表示になる。
cd "$REPO" && bash "$HERE/run_dialogue.sh"
