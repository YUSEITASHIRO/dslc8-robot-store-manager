"""セッションレポート — 対話が終わった時(Ctrl+C を含む)に、内省モジュールが
出したフィードバックをメタデータ付きでまとめ、JSON と Markdown に書き出す。

- 入力: session_logger の JSONL(coach イベント = 内省フィードバック)。
- LLM は呼ばない。Ctrl+C 直後でも数十 ms で必ず書ける(self_evaluator の
  GPT 採点は別で、あれば後から attach する)。
- 出力: data/eval/reports/session_report_<session>.json / .md
- 失敗しても対話プロセスの終了を妨げない(呼び出し側で握る)。

JSON の構造(metadata として他ツールでも読めるよう平坦に保つ):
  meta        セッション名・開始/終了時刻・所要・停止理由・モデル・検知バックエンド等
  stats       self_evaluator.summarize と同じ客観統計
  feedback[]  内省フィードバック(順番、相対秒、対象項目と要旨、助言、直前の文脈、
              直後の店長発話)
  coverage[]  終了時点の審査12項目の状態
  transcript[] 発話・身振り・移動の時系列
  self_eval   GPT 採点(あれば。無ければ null)
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import time
from pathlib import Path
from typing import Optional

from .self_evaluator import CRITERIA, REPORTS_DIR, load_events, summarize, weighted_total

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONTEXT_BEFORE = 3   # 助言の直前に載せる発話数
_AFTER_WINDOW = 2     # 助言の直後に載せる店長発話数


def _git_commit() -> Optional[str]:
    try:
        out = subprocess.run(["git", "-C", str(_REPO_ROOT), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=3)
        return out.stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def _iso(t: Optional[float]) -> Optional[str]:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t)) if t else None


def _utterance_line(e: dict, t0: float) -> Optional[dict]:
    t = e.get("t")
    rel = round(t - t0, 1) if t else None
    typ = e.get("type")
    if typ == "user_utterance":
        return {"t": rel, "role": "部長", "text": e.get("text", "")}
    if typ == "robot_utterance":
        return {"t": rel, "role": "店長", "text": e.get("text", "")}
    if typ == "motion":
        return {"t": rel, "role": "身振り", "text": e.get("name", "?") + (f" ({e['desc']})" if e.get("desc") else "")}
    if typ == "motion_skipped":
        return {"t": rel, "role": "身振り見送り", "text": f"{e.get('name', '?')} ({e.get('reason', '')})"}
    if typ == "navigate":
        return {"t": rel, "role": "移動", "text": f"→ {e.get('location', '?')}" + (f" 向き={e['facing']}" if e.get("facing") else "")}
    if typ == "nav_result":
        return {"t": rel, "role": "移動結果", "text": ("到着" if e.get("ok") else "失敗") + (f" {e['detail']}" if e.get("detail") else "")}
    if typ == "walk":
        return {"t": rel, "role": "歩行", "text": f"{e.get('direction', '?')} ×{e.get('steps', '?')}"}
    if typ == "phase":
        return {"t": rel, "role": "フェーズ", "text": e.get("name", "?")}
    if typ == "coach":
        basis = f"（根拠: {e['basis']}）" if e.get("basis") else ""
        return {"t": rel, "role": "内省FB", "text": f"[{e.get('target', '?')}] {e.get('advice', '')}{basis}"}
    if typ == "coach_skip":
        return {"t": rel, "role": "内省(助言なし)", "text": str(e.get("reason", ""))}
    if typ == "barge_in":
        return {"t": rel, "role": "割込", "text": f"部長の割り込みで応答を {e.get('played_ms', '?')}ms で打ち切り({e.get('source', '')})"}
    if typ == "face_user":
        found = e.get("found")
        return {"t": rel, "role": "正対",
                "text": (f"{e.get('backend', '?')}: " + (f"検出 {e.get('offset_deg'):+.0f}°" if found else "未検出"))}
    return None


def build_report(session_path: Path, coverage: Optional[list] = None,
                 eval_result: Optional[dict] = None,
                 extra_meta: Optional[dict] = None) -> dict:
    events = load_events(session_path)
    ts = [e["t"] for e in events if e.get("t")]
    t0 = ts[0] if ts else time.time()
    t_end = ts[-1] if ts else t0
    start = next((e for e in events if e.get("type") == "session_start"), {})
    end = next((e for e in reversed(events) if e.get("type") == "session_end"), {})
    stats = summarize(events)

    # 発話系だけの時系列(文脈抽出用)と全時系列
    talk = [(i, e) for i, e in enumerate(events) if e.get("type") in ("user_utterance", "robot_utterance")]
    transcript = [ln for ln in (_utterance_line(e, t0) for e in events) if ln]

    feedback = []
    for i, e in enumerate(events):
        if e.get("type") != "coach":
            continue
        before = [ev for j, ev in talk if j < i][-_CONTEXT_BEFORE:]
        after = [ev for j, ev in talk if j > i and ev.get("type") == "robot_utterance"][:_AFTER_WINDOW]
        feedback.append({
            "n": len(feedback) + 1,
            "t": round(e["t"] - t0, 1) if e.get("t") else None,
            "at": _iso(e.get("t")),
            "target": e.get("target"),
            "criterion": CRITERIA.get(e.get("target", ""), None),
            "advice": e.get("advice"),
            "context_before": [{"role": "部長" if ev["type"] == "user_utterance" else "店長",
                                "text": ev.get("text", "")} for ev in before],
            "robot_after": [ev.get("text", "") for ev in after],
        })

    detector = end.get("detector") or (extra_meta or {}).get("detector")
    meta = {
        "session": session_path.name,
        "session_path": str(session_path),
        "generated_at": _iso(time.time()),
        "started_at": _iso(t0),
        "ended_at": _iso(t_end),
        "duration_s": round(t_end - t0, 1),
        "stop_reason": end.get("reason") or (extra_meta or {}).get("stop_reason") or "不明",
        "dialogue_model": start.get("model"),
        "vad": start.get("vad"),
        "audio_backend": start.get("backend"),
        "coach_enabled": os.environ.get("ROBOT_LIVE_COACH", "1") != "0",
        "coach_interval_s": os.environ.get("ROBOT_COACH_INTERVAL", "0"),
        "eval_model": os.environ.get("OPENAI_EVAL_MODEL", "gpt-5.4-mini"),
        "detector": detector,
        "host": platform.node(),
        "git_commit": _git_commit(),
        "feedback_count": len(feedback),
        "user_turns": stats.get("user_turns"),
        "robot_turns": stats.get("robot_turns"),
    }
    if extra_meta:
        for k, v in extra_meta.items():
            meta.setdefault(k, v)
    report = {"meta": meta, "stats": stats, "feedback": feedback,
              "coverage": coverage, "transcript": transcript,
              "criteria": CRITERIA, "self_eval": None}
    if eval_result:
        attach_eval(report, eval_result)
    return report


def attach_eval(report: dict, eval_result: dict) -> None:
    report["self_eval"] = {"scores": eval_result, "weighted": weighted_total(eval_result)}


def report_paths(session_path: Path) -> tuple[Path, Path]:
    stem = f"session_report_{session_path.stem}"
    return REPORTS_DIR / f"{stem}.json", REPORTS_DIR / f"{stem}.md"


def to_markdown(rep: dict) -> str:
    m = rep["meta"]
    L = [f"# セッションレポート — {m['session']}", "",
         "内省モジュール(live_coach)が対話中に出したフィードバックのまとめ。"
         "これは**内省であって審査ではない**。数値・所見を対外資料に使わないこと。", "",
         "## メタデータ", "", "| 項目 | 値 |", "|---|---|"]
    for k, label in (("started_at", "開始"), ("ended_at", "終了"), ("duration_s", "所要(秒)"),
                     ("stop_reason", "停止理由"), ("dialogue_model", "対話モデル"),
                     ("audio_backend", "音声バックエンド"), ("vad", "VAD"),
                     ("coach_enabled", "内省コーチ"), ("coach_interval_s", "コーチ最短間隔(秒)"),
                     ("feedback_count", "フィードバック数"), ("user_turns", "部長の発話数"),
                     ("robot_turns", "店長の発話数"), ("git_commit", "コード(commit)"),
                     ("host", "ホスト"), ("generated_at", "生成")):
        L.append(f"| {label} | {m.get(k) if m.get(k) is not None else '—'} |")
    det = m.get("detector")
    if det:
        L.append(f"| 部長検知 | {det.get('backend')} / {det.get('model') or '—'} "
                 f"(呼出 {det.get('calls')}, 検出 {det.get('hits')}, 失敗 {det.get('errors')}) |")
    L += ["", "## 内省フィードバック", ""]
    if not rep["feedback"]:
        L.append("(このセッションではフィードバックは生成されなかった)")
    for fb in rep["feedback"]:
        L += [f"### #{fb['n']}  t={fb['t']}s  対象 {fb['target']}", "",
              f"- 評価項目(要旨): {fb.get('criterion') or '—'}",
              f"- 助言: {fb['advice']}", "- 直前の文脈:"]
        for c in fb["context_before"]:
            L.append(f"    - {c['role']}: {c['text']}")
        if fb["robot_after"]:
            L.append("- 直後の店長発話:")
            for t in fb["robot_after"]:
                L.append(f"    - {t}")
        else:
            L.append("- 直後の店長発話: (なし — 注入後に発話が無いまま終了)")
        L.append("")
    if rep.get("coverage"):
        L += ["## 終了時点の審査カバレッジ", "", "| 項目 | 状態 | 評価項目(要旨) |", "|---|---|---|"]
        for it in rep["coverage"]:
            L.append(f"| {it['q']} | {it['state']} | {it['label']} |")
        L.append("")
    L += ["## 客観統計", "", "```json", json.dumps(rep["stats"], ensure_ascii=False, indent=2), "```", ""]
    se = rep.get("self_eval")
    if se and se.get("scores"):
        w = se.get("weighted") or {}
        L += ["## 自己評価(GPT 採点、参考)", ""]
        if w:
            L.append(f"傾斜集計 **{w.get('total_pct')} / 100**(採点 {w.get('scored')} 項目、未採点 {w.get('unscored')} 項目)")
            L.append("")
        L += ["| 項目 | score | 根拠 | 改善 |", "|---|---|---|---|"]
        for q in CRITERIA:
            r = se["scores"].get(q, {})
            L.append(f"| {q} | {r.get('score') or '—'} | {str(r.get('rationale', '')).replace('|', '/')} "
                     f"| {str(r.get('improve', '')).replace('|', '/')} |")
        L.append("")
    L += ["## 時系列", "", "| t(s) | 誰 | 内容 |", "|---|---|---|"]
    for ln in rep["transcript"]:
        L.append(f"| {ln['t']} | {ln['role']} | {str(ln['text']).replace('|', '/').replace(chr(10), ' ')} |")
    return "\n".join(L) + "\n"


def write_report(rep: dict, session_path: Path) -> tuple[Path, Path]:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    pj, pm = report_paths(session_path)
    pj.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    pm.write_text(to_markdown(rep), encoding="utf-8")
    return pj, pm


def build_and_write(session_path: Path, **kw) -> tuple[dict, Path, Path]:
    rep = build_report(session_path, **kw)
    pj, pm = write_report(rep, session_path)
    return rep, pj, pm


def bundle(session_path: Path, *files: Path) -> None:
    """セッション記録と渡したファイルを session_logs/<セッション名>/ へコピーする。
    bridge も同じフォルダへログを書く。data/eval/ の元のファイルは残す (最新のレポートのボタンが読む)。
    """
    d = _REPO_ROOT / "session_logs" / session_path.stem
    d.mkdir(parents=True, exist_ok=True)
    for f in (session_path, *files):
        shutil.copy2(f, d)


def latest_report(ext: str = "md") -> Optional[Path]:
    try:
        files = sorted(REPORTS_DIR.glob(f"session_report_*.{ext}"))
        return files[-1] if files else None
    except Exception:  # noqa: BLE001
        return None


def main() -> int:
    """手動生成: src/ で `python -m evaluation.session_report [session.jsonl]`。"""
    import sys
    from .session_logger import latest_session
    p = Path(sys.argv[1]) if len(sys.argv) > 1 else latest_session()
    if not p or not p.exists():
        print("セッションログが見つかりません", file=sys.stderr)
        return 1
    _, pj, pm = build_and_write(p, extra_meta={"stop_reason": "手動生成"})
    print(pj); print(pm)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
