#!/usr/bin/env python3
"""cam_publisher.py — yolo.bat: a PC / USB camera stands in for the robot's head camera.

Publishes on ZMQ PUB tcp://127.0.0.1:5555 the same message the organizer's bridge sends
(msgpack {"images": {"ego_view": <base64 JPEG>}}, 512x512 — the real-robot contract in the
organizer's sim_bridge.cam_relay), so the detector, the user estimator (5569) and the WebUI
read it exactly as they read the robot's camera in run_robot.bat.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import socket
import subprocess
import sys
import time

SIZE = 512
FPS = 10.0
CTL_PORT = 5581


def windows_camera_names() -> list[str]:
    """DirectShow order (= OpenCV CAP_DSHOW numbers). [] when it cannot be read."""
    ps1 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dshow_names.ps1")
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", ps1],
            capture_output=True, text=True, timeout=30, encoding="utf-8", errors="replace")
        if out.returncode != 0:
            print(f"[cam] camera names unavailable (rc={out.returncode}): {out.stderr.strip()[-200:]}", flush=True)
        return [ln.strip() for ln in out.stdout.splitlines() if ln.strip()]
    except Exception as e:  # noqa: BLE001
        print(f"[cam] camera names unavailable: {e}", flush=True)
        return []


def kind_of(name: str) -> str:
    n = name.lower()
    if "virtual" in n:
        return "virtual"
    if re.search(r"\bir\b", n):
        return "ir"
    if "integrated" in n or "内蔵" in name or "built-in" in n or "internal" in n:
        return "pc"
    return "usb"


def probe(cv2, max_index: int = 6) -> list[dict]:
    found = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            ok, frame = cap.read()
            if ok and frame is not None:
                found.append({"index": i, "w": int(frame.shape[1]), "h": int(frame.shape[0])})
        cap.release()
    return found


def choose(which: str, cams: list[dict], names: list[str]) -> tuple[int | None, str]:
    nums = [c["index"] for c in cams]
    if not nums:
        return None, "開けるカメラが 1 台もありません"
    if not names:                                   # 名前が取れないときは番号だけで決める
        if which == "pc":
            return nums[0], ""
        others = nums[1:]
        return (others[0], "") if others else (None, "USB のカメラが見つかりません（開けるカメラは 1 台だけ）")
    kinds = {i: kind_of(names[i]) if i < len(names) else "usb" for i in nums}
    want = [i for i in nums if kinds[i] == which]
    if want:
        return want[0], ""
    seen = ", ".join(f"#{i} {names[i] if i < len(names) else '?'} ({kinds[i]})" for i in nums)
    label = "PC の内蔵カメラ" if which == "pc" else "USB のカメラ"
    return None, f"{label}が見つかりません（開けるもの: {seen}）"


def emit(kind: str, **kw) -> None:
    print("[カメラ] " + json.dumps({"kind": kind, **kw}, ensure_ascii=True), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--which", choices=["pc", "usb"], required=True)
    a = ap.parse_args()
    import cv2
    import msgpack
    import zmq

    names = windows_camera_names()
    cams = probe(cv2)
    print(f"[cam] openable: {cams}", flush=True)
    print(f"[cam] DirectShow names (number N = line N): {names}", flush=True)
    idx, err = choose(a.which, cams, names)
    emit("camera_list", cams=cams, names=names, which=a.which, index=idx, error=err)
    if idx is None:
        print(f"[cam] 停止: {err}", flush=True)
        return 2

    pub = zmq.Context.instance().socket(zmq.PUB)
    pub.setsockopt(zmq.SNDHWM, 2)
    pub.bind("tcp://127.0.0.1:5555")
    ctl = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    ctl.bind(("127.0.0.1", CTL_PORT))
    ctl.setblocking(False)

    def open_cam(i: int):
        c = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        ok = c.isOpened()
        print(f"[cam] open #{i}: {'ok' if ok else 'FAILED'}", flush=True)
        emit("camera_current", index=i, ok=ok, cams=cams, names=names)
        return c

    cap = open_cam(idx)
    period = 1.0 / FPS
    while True:
        t0 = time.time()
        try:
            data, _ = ctl.recvfrom(1024)
            req = json.loads(data.decode())
            n = int(req.get("index"))
            if n in [c["index"] for c in cams]:
                cap.release()
                idx = n
                cap = open_cam(idx)
            else:
                emit("camera_current", index=idx, ok=True, cams=cams, names=names, error=f"#{n} は開けません")
        except BlockingIOError:
            pass
        except (ValueError, TypeError, json.JSONDecodeError) as e:
            print(f"[cam] bad control message: {e}", flush=True)
        ok, frame = cap.read()
        if ok and frame is not None:
            h, w = frame.shape[:2]
            s = min(h, w)
            y0, x0 = (h - s) // 2, (w - s) // 2
            sq = cv2.resize(frame[y0:y0 + s, x0:x0 + s], (SIZE, SIZE))
            ok2, jpg = cv2.imencode(".jpg", sq, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok2:
                b64 = base64.b64encode(jpg.tobytes()).decode()
                pub.send(msgpack.packb({"images": {"ego_view": b64}}, use_bin_type=True))
        time.sleep(max(0.0, period - (time.time() - t0)))


if __name__ == "__main__":
    sys.exit(main())
