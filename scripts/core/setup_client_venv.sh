#!/bin/bash
# setup_client_venv.sh — 実機検証で使う「手元 PC 側」の python 環境を作る
#
# 当日は持参 PC から運営 PC のロボットへ API 通信する。手元で要るのは
# **クライアント側だけ**で、シミュレータ (mujoco) も運動制御 (g1_ctrl) も要らない。
#
# ★ Windows でも動く。
#   公式 API は入口の `_require_venv()` で `unitree_sdk2py` の有無を
#   `importlib.util.find_spec` で見ているだけで、**中身は import しない**。
#   そして実機経路 (`_real=True`) は goto も play_motion も UDP を投げるだけで、
#   DDS を一切使わない。よって `--no-deps` で unitree_sdk2py を入れれば、
#   Windows でビルドできない cyclonedds を入れずにゲートを通せる。
#   （cyclonedds は Windows では CYCLONEDDS_HOME が要りビルドに失敗する。実測済み）
#
# 使い方:
#   bash scripts/core/setup_client_venv.sh              # 既定 ~/dslc8_client_venv
#   CLIENT_VENV=~/myenv bash scripts/core/setup_client_venv.sh
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/lib_mjlab.sh"
REPO="${KOBAS_REPO_ROOT:-$(cd "$HERE/../.." && pwd)}"
VENV="${CLIENT_VENV:-$HOME/dslc8_client_venv}"
# python の出力を UTF-8 に固定
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8

# venv の python の場所は OS で違う（Windows は Scripts/python.exe）
case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*) IS_WIN=1; VPY="$VENV/Scripts/python.exe" ;;
    *)                    IS_WIN=0; VPY="$VENV/bin/python" ;;
esac

# ── python を選ぶ ────────────────────────────────────────────────────────
PY=""
for c in python3.10 python3.11 python3 python; do
    command -v "$c" >/dev/null 2>&1 && { PY="$(command -v "$c")"; break; }
done
[ -z "$PY" ] && { echo "エラー: python がありません"; exit 1; }
echo "[setup] python: $PY  ($("$PY" -V 2>&1))"
echo "[setup] venv  : $VENV"

if [ ! -x "$VPY" ]; then
    echo "[setup] venv を作成"
    "$PY" -m venv "$VENV" || { echo "エラー: venv を作れません"; exit 1; }
fi
"$VPY" -m pip install -q --upgrade pip

# ── クライアントに要るものだけ。mujoco と opencv は sim 側の依存なので入れない ──
echo "[setup] 基本パッケージ"
"$VPY" -m pip install -q \
    "numpy==2.2.6" "pyzmq>=26" "PyYAML>=6" "websockets>=12" "msgpack==1.2.3" \
    "scipy>=1.10" aiohttp || { echo "エラー: 基本パッケージの導入に失敗"; exit 1; }

echo "[setup] 検出器 (ultralytics / torch CPU / opencv / lap)"
"$VPY" -m pip install -q "torch==2.14.1" "torchvision==0.29.1" --index-url https://download.pytorch.org/whl/cpu \
    || echo "  ⚠ torch (CPU 版) を入れられませんでした"
"$VPY" -m pip install -q "ultralytics==8.4.174" "opencv-python==5.0.0.93" "lap==0.5.13" "numpy==2.2.6" \
    || { echo "エラー: 検出器のパッケージの導入に失敗"; exit 1; }
echo "[setup] モデルファイル (data/models/、git に入っていない)"
"$VPY" "$HERE/fetch_models.py" || echo "  ⚠ モデルファイルが揃っていません（上の NG）"

echo "[setup] PyAudio"
if ! "$VPY" -m pip install -q pyaudio; then
    if [ "$IS_WIN" -eq 1 ]; then
        echo "  ⚠ pyaudio を入れられませんでした（Windows は通常 wheel があります）"
    else
        echo "  ⚠ portaudio の開発パッケージが要ります: sudo apt install portaudio19-dev"
    fi
fi

# ── 公式 API のゲートを通すための unitree_sdk2py ──────────────────────────
# --no-deps が肝。依存の cyclonedds は Windows でビルドできず、しかも
# クライアント側では**一度も使われない**（実機経路は UDP のみ）。
echo "[setup] unitree_sdk2py（公式 API の入口チェック用。--no-deps）"
if ! "$VPY" -m pip install -q --no-deps \
        "git+https://github.com/unitreerobotics/unitree_sdk2_python.git"; then
    echo "  ⚠ 入れられませんでした（git とネットワークが要ります）"
fi

# ── 確認 ────────────────────────────────────────────────────────────────
echo ""
echo "[setup] 確認"
MJLAB_REPO="${MJLAB_REPO:-}" "$VPY" - <<'PY'
import importlib.util as ilu
import os, sys
ok = True
for m in ("numpy", "zmq", "msgpack", "websockets", "aiohttp", "pyaudio", "yaml",
          "ultralytics", "cv2", "torch", "lap"):
    got = ilu.find_spec(m) is not None
    print(f"  {'OK ' if got else 'NG '} {m}")
    ok &= got
got = ilu.find_spec("unitree_sdk2py") is not None
print(f"  {'OK ' if got else 'NG '} unitree_sdk2py  （公式 API の入口チェックが見る）")
ok &= got
repo = os.environ.get("MJLAB_REPO") or ""
if repo:
    sys.path.insert(0, os.path.join(repo, "src"))
    try:
        from mjlab_ctrl import api
        api._require_venv()          # 入口チェックが通ることまで確かめる
        import gesture_player        # noqa: F401  Robot.__init__ が読む
        print("  OK  mjlab_ctrl.api（入口チェック通過・gesture_player も読める）")
    except Exception as e:
        print(f"  NG  mjlab_ctrl.api: {e}")
        ok = False
else:
    print("  ??  MJLAB_REPO が未設定なので公式 API の確認は未実施")
sys.exit(0 if ok else 1)
PY
RC=$?

echo ""
echo "══════════════════════════════════════════════"
if [ $RC -eq 0 ]; then
    echo "  完了。当日はこの python を使います（起動スクリプトが自動で拾います）:"
    echo "    $VPY"
else
    echo "  未解決の項目があります。上の NG を潰してください。"
fi
echo "══════════════════════════════════════════════"
exit $RC
