#!/bin/bash
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/lib_mjlab.sh"

REPO="$KOBAS_REPO_ROOT"
CONFIG="$REPO/configs/config.local.yaml"

if pgrep -u "$USER" -f user_estimator_service &>/dev/null; then
    echo "[run_user_estimator] 既存の推定サービスを停止します"
    pkill -u "$USER" -f user_estimator_service 2>/dev/null || true
    sleep 1
fi

# ── Python の決定 ───────────────────────────────────────────────────────
# 要るのは zmq / msgpack だけ（VLM は urllib で叩くので openai パッケージは不要）。
# 対話と同じ python が使えるならそれが確実なので、同じ順で探す。
_can_run() {
    [ -x "$1" ] || return 1
    "$1" -c "import zmq, msgpack" >/dev/null 2>&1
}

PYTHON=""
for _cand in \
    "${ROBOT_DIALOGUE_PY:-}" \
    "$MJLAB_REPO/.venv/bin/python" \
    "/tmp/dslc8_store_manager_venv/bin/python" \
    "$HOME/miniconda3/envs/g1_deploy/bin/python" \
    "$(command -v python3 || true)"
do
    [ -n "$_cand" ] || continue
    if _can_run "$_cand"; then PYTHON="$_cand"; break; fi
done

if [ -z "$PYTHON" ]; then
    echo "エラー: zmq と msgpack が入った python がありません"
    exit 1
fi
echo "[run_user_estimator] python : $PYTHON"

# ── API キー（対話と同じ config.local.yaml から読む）────────────────────
YAML_PY="$PYTHON"
"$YAML_PY" -c "import yaml" >/dev/null 2>&1 || YAML_PY="$(command -v python3 || true)"
if [ -f "$CONFIG" ] && "$YAML_PY" -c "import yaml" >/dev/null 2>&1; then
    export OPENAI_API_KEY=$("$YAML_PY" -c "
import sys, yaml
with open(sys.argv[1], encoding='utf-8') as f:
    c = yaml.safe_load(f)
print(c.get('openai', {}).get('api_key', ''))
" "$CONFIG")
fi
if [ -z "${OPENAI_API_KEY:-}" ] || [ "${OPENAI_API_KEY}" = "your-api-key-here" ]; then
    echo "[run_user_estimator] ⚠ OPENAI_API_KEY が無い ($CONFIG) — YOLO が使えない場合は推定できません"
fi
export YOLO_AUTOINSTALL=False
if ! "$PYTHON" -c "import _bz2, _lzma" >/dev/null 2>&1; then
    export PYTHONPATH="$REPO/scripts/compat/pystub${PYTHONPATH:+:$PYTHONPATH}"
    echo "[run_user_estimator] Python に _bz2/_lzma が無い — scripts/compat/pystub を PYTHONPATH に追加"
fi
if "$PYTHON" -c "import torchvision" >/dev/null 2>&1; then
    echo "[run_user_estimator] torchvision import OK — YOLO 推定可 (PYTHONPATH=${PYTHONPATH:-<未設定>})"
else
    echo "[run_user_estimator] ⚠ torchvision を import できない — YOLO は動かず VLM に縮退します"
fi

export MJLAB_REPO
if command -v cygpath >/dev/null 2>&1; then
    export PYTHONPATH="$(cygpath -w "$REPO/src")${PYTHONPATH:+;$PYTHONPATH}"
else
    export PYTHONPATH="$REPO/src:${PYTHONPATH:-}"
fi
echo "[run_user_estimator] 方式=${ROBOT_USER_EST_BACKEND:-auto} 周期=YOLO ${ROBOT_USER_EST_INTERVAL:-0.5}秒 (VLM のとき ${USER_VLM_INTERVAL:-2.0}秒、model=${USER_VLM_MODEL:-gpt-4o-mini})"
echo "[run_user_estimator] 入力 ZMQ 5555(カメラ) + 5557(ロボット姿勢) → 出力 ZMQ ${ROBOT_USER_EST_PORT:-5569}"

while [ ! -e "$HOME/.robot_estimator_stop" ]; do
    PYTHONUTF8=1 PYTHONIOENCODING=utf-8 "$PYTHON" -u -m robot_adapter.user_estimator_service
    echo "[run_user_estimator] 終了しました。5 秒後に再起動します (Ctrl-C で中止)"
    sleep 5
done
