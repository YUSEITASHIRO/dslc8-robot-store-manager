#!/usr/bin/env python3
"""fetch_models.py — run_robot (実機) の検出器が使うモデルファイルを data/models/ に揃える。

  python scripts/core/fetch_models.py            # 無い物・ハッシュが違う物を取ってくる
  python scripts/core/fetch_models.py --check    # 取らずに確かめるだけ (preflight が使う)。足りなければ終了コード 1
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

MODELS = Path(__file__).resolve().parents[2] / "data" / "models"
# (ファイル名, URL, sha256, 何に使うか)
FILES = [
    ("yolo11n-pose.pt", "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-pose.pt",
     "869e83fcdffdc7371fa4e34cd8e51c838cc729571d1635e5141e3075e9319dc0", "人の検出と骨格 (姿勢モデル)"),
    ("face_detection_yunet_2023mar.onnx",
     "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
     "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4", "顔の枠と 5 点 (YuNet)"),
    ("face_recognition_sface_2021dec.onnx",
     "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
     "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79", "部長の顔の照合 (SFace)"),
    ("emotion-ferplus-8.onnx",
     "https://github.com/onnx/models/raw/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx",
     "a2a2ba6a335a3b29c21acb6272f962bd3d47f84952aaffa03b60986e04efa61c", "表情 (FER+。本選では使っていない)"),
    ("enet_b0_8_va_mtl.onnx",
     "https://github.com/sb-ai-lab/EmotiEffLib/raw/main/models/affectnet_emotions/onnx/enet_b0_8_va_mtl.onnx",
     "c43e056ad388d4a8dc911832b8291435b2af537f967e5870ebd731574ec7e812", "表情 8 種と快・不快・覚醒 (EmotiEffLib)"),
    ("yolov8n.pt", "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt",
     "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36", "COCO の人検出 (ROBOT_YOLO_MODEL で使うとき)"),
]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    check_only = "--check" in sys.argv[1:]
    MODELS.mkdir(parents=True, exist_ok=True)
    bad = 0
    for name, url, want, what in FILES:
        p = MODELS / name
        if p.exists() and sha256(p) == want:
            print(f"  OK  {name}  ({what})")
            continue
        state = "ハッシュが違う" if p.exists() else "無い"
        if check_only:
            print(f"  NG  {name}  {state}  ({what})")
            bad += 1
            continue
        print(f"  取得 {name}  ({state}) ← {url}")
        tmp = p.with_suffix(p.suffix + ".part")
        try:
            urllib.request.urlretrieve(url, tmp)
        except Exception as e:  # noqa: BLE001
            print(f"  NG  {name}  取得できない: {type(e).__name__}: {e}")
            bad += 1
            continue
        got = sha256(tmp)
        if got != want:
            print(f"  NG  {name}  取ってきた物のハッシュが違う ({got[:12]}…)。置き換えません: {tmp}")
            bad += 1
            continue
        tmp.replace(p)
        print(f"  OK  {name}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
