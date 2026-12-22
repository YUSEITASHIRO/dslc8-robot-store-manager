"""運営の配布物の行を埋め戻して *.in から実行できるファイルを作る。

使い方: python scripts/fill_organizer_lines.py --init <初期配布のフォルダ> --v0826 <2026-08-26 版のフォルダ>
        python scripts/fill_organizer_lines.py selftest

*.in の中の `#@org <番号> <開始>-<終了> <字下げの差>` は配布物の行への参照を表す。番号は organizer_files.txt の番号に対応する。
配布物のファイルの SHA-256 が organizer_files.txt と違う時は何も書かずに止まる。
"""
import argparse
import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REF = re.compile(r"#@org (\d+) (\d+)-(\d+) ([+-]\d+)")


def shift(line, d):
    if not line.strip():
        return line
    return " " * d + line if d >= 0 else line[-d:]


def fill(text, files):
    out = []
    for line in text.split("\n"):
        m = REF.fullmatch(line)
        out += [shift(x, int(m[4])) for x in files[m[1]][int(m[2]) - 1:int(m[3])]] if m else [line]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", type=Path, required=True)
    ap.add_argument("--v0826", type=Path, required=True)
    a = ap.parse_args()
    files = {}
    for row in (ROOT / "organizer_files.txt").read_text(encoding="utf-8").splitlines():
        num, version, sha, rel = row.split(" ", 3)
        path = getattr(a, version) / rel
        if not path.is_file():
            sys.exit(f"配布物のファイルがありません: {path}")
        text = path.read_text(encoding="utf-8", errors="replace")
        if hashlib.sha256(text.encode()).hexdigest() != sha:
            sys.exit(f"配布物の版が違います: {path}")
        files[num] = text.splitlines()
    for src in sorted(ROOT.rglob("*.in")):
        dst = src.with_suffix("")
        dst.write_bytes(fill(src.read_text(encoding="utf-8"), files).encode("utf-8"))
        print("作成:", dst.relative_to(ROOT).as_posix())


def selftest():
    files = {"1": ["a", "    b", "", "c"]}
    assert fill("x\n#@org 1 2-4 +4\ny", files) == "x\n        b\n\n    c\ny"
    assert fill("#@org 1 2-2 -4", files) == "b"
    print("selftest ok")


if __name__ == "__main__":
    selftest() if sys.argv[1:] == ["selftest"] else main()
