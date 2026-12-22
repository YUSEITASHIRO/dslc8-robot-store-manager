#!/usr/bin/env python3
"""部長アバターの向き 4 クラス(front/back/left/right)検出用に yolov8n を微調整する。

入力は gen_avatar_orient_dataset.py の出力。85/15 に分割して学習し、best.pt と
**クラス別の向き正解率・混同行列**(val 分割、検出できた枠の top-1 クラス vs 正解)を出す。
成果物は data/models/avatar_orient_yolov8n.pt にコピーして使う。

train_avatar_yolo.py との違い:
- names が 4 クラス。
- **fliplr=0.0**(左右反転すると left/right のラベルが入れ替わるため禁止)。
- 学習後に向きの精度を距離帯別にも出す(遠距離ほど正面/後ろが弱いはずなので、
  どこまで信用してよいかを数値で残す)。

使い方(simhost、baseline の venv。venv には何も入れない):
  cd ~/avatar_yolo && PYTHONPATH=<repo>/scripts/compat/pystub YOLO_AUTOINSTALL=False \
    ~/organizer_package/.venv/bin/python \
    <repo>/scripts/tools/train_avatar_orient_yolo.py /tmp/avatar_orient_ds ~/avatar_yolo 40
"""
import json
import os
import random
import shutil
import sys
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "False")
NAMES = ["front", "back", "left", "right"]


def main() -> int:
    root = Path(sys.argv[1]).resolve()
    work = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else root.parent / "avatar_yolo"
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    out = work / "orient_split"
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
    yaml = out / "orient.yaml"
    yaml.write_text(f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n"
                    + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)), encoding="utf-8")
    import torch
    torch.set_num_threads(int(os.environ.get("AVATAR_TRAIN_THREADS", "16")))
    from ultralytics import YOLO
    m = YOLO("yolov8n.pt")
    m.train(data=str(yaml), epochs=epochs, imgsz=512, batch=16, device="cpu", workers=4,
            project=str(work / "runs"), name="orient", exist_ok=True, plots=False, verbose=True,
            hsv_h=0.01, hsv_s=0.3, hsv_v=0.3, degrees=3.0, fliplr=0.0, mosaic=1.0,
            close_mosaic=5, patience=15)
    best = work / "runs" / "orient" / "weights" / "best.pt"
    print("BEST", best, best.exists(), flush=True)
    model = YOLO(str(best))
    metrics = model.val(data=str(yaml), imgsz=512, device="cpu", plots=False, verbose=False)
    print("VAL mAP50=%.3f mAP50-95=%.3f P=%.3f R=%.3f" % (
        metrics.box.map50, metrics.box.map, metrics.box.mp, metrics.box.mr), flush=True)

    # ── 向きの正解率(val、検出できた枠の top-1 クラス vs 正解、距離帯別) ──
    labs = {l["i"]: l for l in json.load(open(root / "labels.json"))}
    conf_mat = [[0] * 4 for _ in range(4)]
    by_dist = {"<2m": [0, 0], "2-4m": [0, 0], ">4m": [0, 0]}
    miss = 0
    val_imgs = sorted((out / "images" / "val").glob("*.jpg"))
    for p in val_imgs:
        i = int(p.stem.split("_")[1])
        lab = labs.get(i)
        if not lab or not lab.get("bbox"):
            continue
        res = model.predict(str(p), conf=0.25, verbose=False, imgsz=512, device="cpu")
        best_box = None
        for r in res:
            for b in r.boxes:
                x1, y1, x2, y2 = b.xyxy[0].tolist()
                h = y2 - y1
                if best_box is None or h > best_box[0]:
                    best_box = (h, int(b.cls[0]), float(b.conf[0]))
        if best_box is None:
            miss += 1
            continue
        gt, pr = lab["cls"], best_box[1]
        conf_mat[gt][pr] += 1
        band = "<2m" if lab["dist"] < 2 else ("2-4m" if lab["dist"] < 4 else ">4m")
        by_dist[band][0] += int(gt == pr)
        by_dist[band][1] += 1
    tot = sum(map(sum, conf_mat))
    acc = sum(conf_mat[k][k] for k in range(4)) / max(1, tot)
    print(f"ORIENT val: n={tot} miss={miss} top1_acc={acc:.3f}", flush=True)
    print("ORIENT confusion (rows=GT front/back/left/right, cols=pred):", flush=True)
    for k in range(4):
        row = conf_mat[k]
        rec = row[k] / max(1, sum(row))
        print(f"  {NAMES[k]:>5}: {row}  recall={rec:.3f}", flush=True)
    for band, (ok, n) in by_dist.items():
        print(f"ORIENT acc {band}: {ok}/{n} = {ok / max(1, n):.3f}", flush=True)
    # 前後(front/back)を無視した左右/正対の 3 値でも出す(向きの使い道は主にこれ)
    lr_ok = sum(conf_mat[g][p] for g in range(4) for p in range(4)
                if (g >= 2) == (p >= 2) and (g < 2 or g == p))
    print(f"ORIENT side-vs-facing acc (front|back vs left vs right): {lr_ok / max(1, tot):.3f}", flush=True)
    print("TRAIN_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
