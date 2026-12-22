"""simhost 側の推定。src/robot_adapter/pose_remote.py が ssh で起こし、標準入力と標準出力でやり取りする。
入力 1 行: {"b64": jpeg の base64, "pose": [x, y, yaw_deg] か null} / {"cmd": "reset"}
出力 1 行: person_attrs.estimate の結果 + "lockmem" (ロックの記憶、pose_remote.export_lock) + "compute_s"
最初の 1 行: {"ready": true|false, "status": person_attrs.status(), "reason": ...}。
追跡 (ByteTrack、lap が要る) が使えないと部長のロックが働かないので ready=false で終わる (手元 CPU へ任せる)。
"""
import json
import sys
import time

from robot_adapter import person_attrs as pa
from robot_adapter.pose_remote import _np, export_lock

ok = pa._load()
st = pa.status()
reason = "" if ok and st["tracking"] else (st["error"] or "追跡 (lap) が無くロックできない")
if not reason:      # 初回の推論は遅い ので、準備の返事の前に空の画像で 1 回回す (追跡はしない)
    import numpy as np
    pa._pose.predict(np.zeros((512, 512, 3), np.uint8), verbose=False)
print(json.dumps({"ready": not reason, "status": st, "reason": reason}, default=_np), flush=True)
if reason:
    sys.exit(1)
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    t0 = time.perf_counter()
    try:
        req = json.loads(line)
        if req.get("cmd") == "reset":
            pa.reset_lock()
            out = {"reset": True}
        else:
            out = pa.estimate(req["b64"], robot_pose=tuple(req["pose"]) if req.get("pose") else None)
    except Exception as e:  # noqa: BLE001
        out = {"found": False, "error": f"{type(e).__name__}: {e}"}
    out["lockmem"] = export_lock()
    out["compute_s"] = round(time.perf_counter() - t0, 4)
    print(json.dumps(out, default=_np), flush=True)
