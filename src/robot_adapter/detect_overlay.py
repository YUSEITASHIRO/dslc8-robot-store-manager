"""detect_overlay — "[検知枠] {json}" を標準出力へ書く共通の関数。

対話プロセス (`g1_realtime_dialogue._publish_detection`) と yolo.bat の `scripts/tools/yolo_view.py` の
両方がこれを呼ぶ。bridge.py は dialogue.log のこの行を type="detection" として WebUI へ流し、
Robot POV の映像に枠を重ねる。yolo.bat で確かめた検出器が、run_robot.bat でも同じ行を出すようにするため、
対話の中から取り出した。
"""
from __future__ import annotations

import json
import time
from typing import Optional


def detection_payload(d: Optional[dict], source: str = "watch") -> dict:
    from robot_adapter import user_detector  # noqa: PLC0415
    payload = {"kind": "detection", "found": d is not None,
               "backend": user_detector.backend() if user_detector.available() else "off",
               "source": source, "t": round(time.time(), 3)}
    if d is not None:
        payload.update({"bbox": d["bbox"], "conf": d["conf"],
                        "offset_deg": round(d["offset_deg"], 1),
                        "h_frac": d["h_frac"],
                        "img_w": d.get("img_w"), "img_h": d.get("img_h"),
                        # 向き 4 クラス(front/back/left/right)。無いモデルでは None
                        "orient": d.get("orient"), "orient_conf": d.get("orient_conf")})
    return payload


def publish_detection(d: Optional[dict], source: str = "watch") -> None:
    """失敗しても呼び出し元(対話)を壊さない。"""
    try:
        print("[検知枠] " + json.dumps(detection_payload(d, source), ensure_ascii=True), flush=True)
    except Exception:  # noqa: BLE001
        pass
