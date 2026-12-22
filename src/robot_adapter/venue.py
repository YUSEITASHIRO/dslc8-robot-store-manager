"""Physical size of one waypoint step.

Coordinates from the bridge are venue labels. Yaw and camera distance are physical.
ROBOT_VENUE_M_PER_X / _Y come from configs/venue.env (in git); unset = 1.0, the same as the sim.
Removing that file puts every value back.
"""
import json
import math
import os

_TURNS = None
M_X = float(os.environ.get("ROBOT_VENUE_M_PER_X") or 1.0)
M_Y = float(os.environ.get("ROBOT_VENUE_M_PER_Y") or 1.0)


def heading(dy: float, dx: float) -> float:
    """Physical direction [rad] of a label difference. Same argument order as math.atan2."""
    return math.atan2(dy * M_Y, dx * M_X)


def offset(dist_m: float, rad: float) -> tuple:
    """Label difference (dx, dy) of a physical distance in a physical direction."""
    return dist_m * math.cos(rad) / M_X, dist_m * math.sin(rad) / M_Y


def _turn_table() -> dict:
    global _TURNS
    if _TURNS is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "configs", "turn_drift.json")
        with open(path, encoding="utf-8") as f:
            _TURNS = {int(k): v for k, v in json.load(f)["turns"].items()}
    return _TURNS


def after_turn(x: float, y: float, yaw_deg: float, target_deg: float) -> tuple:
    """Predicted label position after turning to target_deg.

    The robot cannot turn in place: each turn event moves it (configs/turn_drift.json).
    Same steps as turn_real. ROBOT_TURN_DRIFT=1 only on the real robot; otherwise the position is unchanged.
    """
    if os.environ.get("ROBOT_TURN_DRIFT") != "1":
        return x, y
    delta = (target_deg - yaw_deg + 180.0) % 360.0 - 180.0
    step = float(os.environ.get("ROBOT_TURN_STEP_DEG") or 45)
    n = max(1, int(math.ceil(abs(delta) / step)))
    table = _turn_table()
    for i in range(n):
        d = delta / n
        key = min((k for k in table if k * d > 0), key=lambda k: abs(abs(k) - abs(d)), default=None)
        if key is not None:
            h = math.radians(yaw_deg + d * i)
            f, l = table[key]["forward"], table[key]["left"]
            x += (f * math.cos(h) - l * math.sin(h)) / M_X
            y += (f * math.sin(h) + l * math.cos(h)) / M_Y
    return x, y


def bearing_after_turn(x: float, y: float, yaw_deg: float, tx: float, ty: float) -> float:
    """Heading [deg] to face (tx, ty) from where the robot will be once it has turned."""
    px, py = after_turn(x, y, yaw_deg, math.degrees(heading(ty - y, tx - x)))
    return math.degrees(heading(ty - py, tx - px))
