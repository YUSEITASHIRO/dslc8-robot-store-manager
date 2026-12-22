#!/usr/bin/env python3
"""部長アバター検出用に yolov8n を微調整する(simhost の CPU で 30 epoch ≈ 20 分)。

入力は gen_avatar_dataset.py の出力。85/15 に分割して学習し、best.pt を出す。
成果物は data/models/avatar_yolov8n.pt にコピーして使う(user_detector.py の既定)。

使い方(simhost、baseline の venv。venv には何も入れない):
  cd ~/avatar_yolo && PYTHONPATH=<repo>/scripts/compat/pystub YOLO_AUTOINSTALL=False \
    ~/organizer_package/.venv/bin/python \
    <repo>/scripts/tools/train_avatar_yolo.py /tmp/avatar_ds ~/avatar_yolo 30
"""
import os
import random
import shutil
import sys
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "False")


def main() -> int:
    root = Path(sys.argv[1]).resolve()
    work = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else root.parent / "avatar_yolo"
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 30
    out = work / "avatar_split"
    random.seed(0)
    imgs = sorted((root / "images").glob("*.jpg"))
    random.shuffle(imgs)
    nval = int(len(imgs) * 0.15)
    for split, items in (("val", imgs[:nval]), ("train", imgs[nval:])):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for p in items:
            shutil.copy(p, out / "images" / split / p.name)
            shutil.copy(root / "labels" / (p.stem + ".txt"), out / "labels" / split / (p.stem + ".txt"))
    yaml = out / "avatar.yaml"
    yaml.write_text(f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: guest\n",
                    encoding="utf-8")
    import torch
    torch.set_num_threads(int(os.environ.get("AVATAR_TRAIN_THREADS", "16")))
    from ultralytics import YOLO
    m = YOLO("yolov8n.pt")
    m.train(data=str(yaml), epochs=epochs, imgsz=512, batch=16, device="cpu", workers=4,
            project=str(work / "runs"), name="avatar", exist_ok=True, plots=False, verbose=True,
            hsv_h=0.01, hsv_s=0.3, hsv_v=0.3, degrees=3.0, fliplr=0.5, mosaic=1.0,
            close_mosaic=5, patience=12)
    best = work / "runs" / "avatar" / "weights" / "best.pt"
    print("BEST", best, best.exists(), flush=True)
    metrics = YOLO(str(best)).val(data=str(yaml), imgsz=512, device="cpu", plots=False, verbose=False)
    print("VAL mAP50=%.3f mAP50-95=%.3f P=%.3f R=%.3f" % (
        metrics.box.map50, metrics.box.map, metrics.box.mp, metrics.box.mr), flush=True)
    print("TRAIN_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
