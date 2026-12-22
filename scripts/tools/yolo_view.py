#!/usr/bin/env python3
"""yolo_view.py — yolo.bat: the detection side of the dialogue, without the dialogue.

What run_robot.bat's dialogue process does for the eyes, and nothing else:
  - camera  : ZMQ 5555 through the same subscriber the user estimator uses (EgoFrameSubscriber)
  - pose    : ZMQ 5557 through the same PosePublisher, fixed at the origin facing +x
              (no robot here; the estimator needs a pose to place the user on the map)
  - detector: robot_adapter.user_detector.detect_user, ROBOT_DETECT_VIEW_HZ (default 2 Hz)
  - overlay : robot_adapter.detect_overlay.publish_detection -> "[検知枠] {json}" (the same line
              the dialogue prints; bridge.py draws the box)
  - VLM     : only when the WebUI button is pressed (UDP 127.0.0.1:5580, {"cmd": "vlm"}), through
              robot_adapter.scene_vlm.describe_scene (same model and prompt as the dialogue's
              look_around). Result as "[VLM参考] {json}". Reference only, never position/facing.
Run with PYTHONPATH=<repo>/src, stdout appended to ~/dialogue.log (bridge tails it).
"""
from __future__ import annotations

import json
import os
import socket
import sys
import threading
import time

VLM_PORT = 5580


def main() -> int:
    from robot_adapter import user_detector
    from robot_adapter.detect_overlay import publish_detection
    from robot_adapter.pose_publisher import PosePublisher
    from robot_adapter.scene_vlm import SCENE_MODEL, describe_scene
    from robot_adapter.user_estimator_service import EgoFrameSubscriber

    cam = EgoFrameSubscriber()
    cam.start()
    PosePublisher(pose_fn=lambda: {"x": 0.0, "y": 0.0, "yaw_deg": 0.0}).start()
    ok = user_detector.available()
    print(f"[yolo_view] detector: {user_detector.backend() if ok else 'off'} {user_detector.status()}", flush=True)

    api_key = os.environ.get("OPENAI_API_KEY", "")

    def vlm_loop() -> None:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.bind(("127.0.0.1", VLM_PORT))
        while True:
            data, _ = s.recvfrom(1024)
            try:
                cmd = json.loads(data.decode()).get("cmd")
            except (ValueError, AttributeError):
                cmd = "vlm"
            if cmd == "relock":         # 画面の「部長を決め直す」
                from robot_adapter import pose_remote
                from robot_adapter.user_estimator_service import RELOCK_PORT
                pose_remote.reset_lock()
                socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(b'{"cmd":"relock"}', ("127.0.0.1", RELOCK_PORT))
                print("[yolo_view] 部長のロックを消しました", flush=True)
                continue
            b64 = cam.get_latest_b64()
            t0 = time.time()
            if not b64:
                res = {"kind": "vlm", "ok": False, "text": "カメラ映像が来ていません"}
            elif not api_key:
                res = {"kind": "vlm", "ok": False, "text": "OPENAI_API_KEY がありません (configs/config.local.yaml)"}
            else:
                try:
                    res = {"kind": "vlm", "ok": True, "text": describe_scene(b64, api_key, 15)}
                except Exception as e:  # noqa: BLE001
                    res = {"kind": "vlm", "ok": False, "text": f"{type(e).__name__}: {e}"}
            res.update(model=SCENE_MODEL, latency_s=round(time.time() - t0, 2), t=round(time.time(), 3))
            print("[VLM参考] " + json.dumps(res, ensure_ascii=True), flush=True)

    threading.Thread(target=vlm_loop, daemon=True).start()

    def attrs_loop() -> None:
        from robot_adapter import person_attrs
        from robot_adapter.user_estimator import log_frame
        from robot_adapter import user_detector
        print(f"[yolo_view] person_attrs: {person_attrs.status()}", flush=True)
        while True:
            b64 = cam.get_latest_b64()
            if not b64:
                time.sleep(0.5)
                continue
            t0 = time.time()
            from robot_adapter import pose_remote
            r = pose_remote.estimate(b64)
            r.update(kind="person_attrs", latency_s=round(time.time() - t0, 3), t=round(time.time(), 3),
                     fov_deg=user_detector.EGO_FOV_DEG)
            log_frame(b64, r, 0.0, 0.0, 0.0)
            print("[人物属性] " + json.dumps(r, ensure_ascii=True), flush=True)
            time.sleep(max(0.0, 0.5 - (time.time() - t0)))

    if os.environ.get("ROBOT_PERSON_ATTRS", "1") != "0":
        threading.Thread(target=attrs_loop, daemon=True).start()

    try:
        hz = float(os.environ.get("ROBOT_DETECT_VIEW_HZ", "2") or 2)
    except ValueError:
        hz = 2.0
    period = 1.0 / max(hz, 0.1)
    last_found, last_sent = None, 0.0
    while True:
        time.sleep(period)
        if not ok:
            publish_detection(None, source="yolo")
            continue
        b64 = cam.get_latest_b64()
        if not b64:
            continue
        d = user_detector.detect_user(b64)
        found = d is not None
        now = time.time()
        # 対話の _start_detection_publisher と同じ間引き: 検出中は毎回、未検出は変化時と 2 秒毎
        if found or found != last_found or now - last_sent >= 2.0:
            publish_detection(d, source="yolo")
            last_sent = now
        last_found = found


if __name__ == "__main__":
    sys.exit(main())
