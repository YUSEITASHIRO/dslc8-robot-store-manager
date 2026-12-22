"""Checks run at every launch. Exit 1 stops the launcher with the reason."""
import filecmp
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "src")
NG = []


def package():
    repo = os.environ.get("MJLAB_REPO", "")
    for rel in ("configs/motions_selectable.json", "data/motions", "src/mjlab_ctrl/api.py"):
        if not repo or not os.path.exists(os.path.join(repo, rel)):
            NG.append(f"運営の配布物に {rel} がありません。MJLAB_REPO={repo or '(未設定)'}。"
                      "_backup/mobile-robot-dialogue-system-20261104 を置いてください")
            return None
    return repo


def motions(repo):
    own = os.path.join(ROOT, "data", "motions")
    if not os.path.isdir(own):
        return
    for n in sorted(os.listdir(own)):
        a, b = os.path.join(own, n, "sample_1.npz"), os.path.join(repo, "data", "motions", n, "sample_1.npz")
        if os.path.exists(a) and not (os.path.exists(b) and filecmp.cmp(a, b, shallow=False)):
            NG.append(f"data/motions/{n} が配布版と違います")


def untracked():
    p = subprocess.run(["git", "-C", ROOT, "ls-files", "src"], capture_output=True, text=True)
    if p.returncode != 0:
        print("  [ ?? ] git が使えないので、コードが git に入っているかは確かめていません:", p.stderr.strip()[:100])
        return
    tracked = {os.path.normpath(os.path.join(ROOT, f.removesuffix(".in"))) for f in p.stdout.split("\n") if f}
    for folder in ("robot_adapter", "dialogue_system", "evaluation", "motion", "move"):
        d = os.path.join(SRC, folder)
        for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            if f.endswith(".py") and os.path.normpath(os.path.join(d, f)) not in tracked:
                NG.append(f"src/{folder}/{f} が git に入っていません。他のPCでは動きません")


def camera():
    pick = re.compile(r'export (EGO_CAM_FOV_DEG|ROBOT_FACE_W_M|ROBOT_CAM_HEIGHT_M|ROBOT_CAM_PITCH_DEG)="\$\{\1:-([^}]+)\}"')
    a = open(os.path.join(ROOT, "scripts/core/run_realrobot.sh"), encoding="utf-8").read()
    b = open(os.path.join(ROOT, "scripts/core/run_yolo.sh"), encoding="utf-8").read()
    va = dict(pick.findall(a))
    vb = dict(pick.findall(b[b.index('if [ "$WHICH" = robot ]; then\n    # run_realrobot.sh'):]))
    for k in sorted(set(va) | set(vb)):
        if va.get(k) != vb.get(k):
            NG.append(f"{k} の既定が run_realrobot.sh ({va.get(k)}) と run_yolo.sh ({vb.get(k)}) で違います")


def main():
    repo = package()
    if repo:
        motions(repo)
    untracked()
    camera()
    if NG:
        print("  [ NG ] 起動前の検査:")
        for x in NG[:12]:
            print("         " + x)
        if len(NG) > 12:
            print(f"         ほか {len(NG) - 12} 件")
        return 1
    print("  [ OK ] 起動前の検査 (配布物、動作、git、カメラの既定)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
