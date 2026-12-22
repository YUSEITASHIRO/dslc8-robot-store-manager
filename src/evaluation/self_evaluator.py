"""自己評価（内省）モジュール — 予選評価12項目でセッションを自己採点する。

重要な設計判断:
- **対話とは完全に独立**(オフライン実行)。対話中の Realtime セッションには
  一切触れない。
- **証拠不足は正直に書く**。テキストログから判定できるのは主に Q1/Q2/Q5/Q9/Q10 と
  Q11/Q12 の一部(身振り・移動イベントの発話との対応)。音声の質(Q6)、視線・
  ジェスチャー認識(Q7)、映像上の動き(Q11/Q12 の見た目)はログに残らないため、
  スコアではなく evidence: "insufficient" として明示させ、動画確認に回す。
- モデルは OPENAI_EVAL_MODEL(既定 gpt-5.4-mini)。1 セッション 1 呼び出し。
  課金は公式 openai_ledger に記帳する(user_estimator.py と同じ流儀)。

使い方:
    python -m src.evaluation.self_evaluator                 # 最新セッション
    python -m src.evaluation.self_evaluator PATH.jsonl      # 指定セッション
    python -m src.evaluation.self_evaluator --offline       # API なし(統計のみ)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Optional

from .session_logger import SESSIONS_DIR, latest_session

_REPO_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = _REPO_ROOT / "data" / "eval" / "reports"

EVAL_MODEL = os.environ.get("OPENAI_EVAL_MODEL", "gpt-5.4-mini")
EVAL_TIMEOUT_S = float(os.environ.get("OPENAI_EVAL_TIMEOUT", "90"))

SECTIONS = (
    ("【第1部：全体印象】", ('Q1', 'Q2', 'Q3', 'Q4')),
    ("【第2部：受容】", ('Q5', 'Q6', 'Q7', 'Q8')),
    ("【第3部：産出】", ('Q9', 'Q10', 'Q11', 'Q12')),
)

CRITERIA = {
    "Q1": "話していて自然で心地よいか",
    "Q2": "部長を立てスタッフにも配慮する頼れる店長として振る舞えたか",
    "Q3": "部長としてこの店長と仕事をしたいか",
    "Q4": "スタッフとしてこの店長を迎えたいか",
    "Q5": "【受容：発話】部長の話の意図や背景を理解しているか",
    "Q6": "【受容：音声】部長の声に合った反応ができているか",
    "Q7": "【受容：身体動作】部長の視線や身振りに合った反応ができているか",
    "Q8": "【受容：空間】部長の立ち位置や見ている物に合った反応ができているか",
    "Q9": "【産出：発話】入口正面への設置を客の動きと合わせて論理的に説得できたか",
    "Q10": "【産出：音声】応答の速さと会話のテンポがよいか",
    "Q11": "【産出：身体動作】話の内容に合ったお辞儀や身振りができているか",
    "Q12": "【産出：空間】店内を安全に一緒に移動して視線を誘導できたか",
}


def criteria_text() -> str:
    """LLM プロンプト・レポート用。部見出しと12項目の要旨を並べる。"""
    out = []
    for head, qs in SECTIONS:
        out.append(head)
        out += [f"{q}. {CRITERIA[q]}" for q in qs]
        out.append("")
    return "\n".join(out).rstrip()


# ログだけでは原理的に判定しきれない項目(動画確認が必須)
LOG_BLIND = {"Q6": "音声の質・重なりはテキストログに残らない",
             "Q7": "部長の視線・ジェスチャーは VLM 位置推定以外ログに残らない",
             "Q11": "身振りの見た目のタイミングはログのイベント時刻でしか追えない",
             "Q12": "衝突・進路妨害の有無は座標ログがなく動画でしか確認できない"}


# ── ログの読み込みと統計 ─────────────────────────────────────────

def load_events(path: Path) -> list[dict]:
    events = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return events


def summarize(events: list[dict]) -> dict:
    """LLM に渡す前の客観統計。--offline でもこれだけは出す。"""
    s = {"user_turns": 0, "robot_turns": 0, "motions": [], "motions_skipped": 0,
         "walks": 0, "navigations": [], "nav_fail": 0, "phases": [],
         "duration_s": 0.0, "response_gaps_s": []}
    last_user_t: Optional[float] = None
    ts = [e.get("t", 0) for e in events if e.get("t")]
    if len(ts) >= 2:
        s["duration_s"] = round(ts[-1] - ts[0], 1)
    for e in events:
        t = e.get("type")
        if t == "user_utterance":
            s["user_turns"] += 1
            last_user_t = e.get("t")
        elif t == "robot_utterance":
            s["robot_turns"] += 1
            if last_user_t and e.get("t"):
                gap = e["t"] - last_user_t
                if 0 < gap < 60:
                    s["response_gaps_s"].append(round(gap, 1))
                last_user_t = None
        elif t == "motion":
            s["motions"].append(e.get("name", "?"))
        elif t == "motion_skipped":
            s["motions_skipped"] += 1
        elif t == "walk":
            s["walks"] += 1
        elif t == "navigate":
            s["navigations"].append(e.get("location", "?"))
        elif t == "nav_result" and not e.get("ok"):
            s["nav_fail"] += 1
        elif t == "phase":
            s["phases"].append(e.get("name", "?"))
    if s["response_gaps_s"]:
        gaps = s["response_gaps_s"]
        s["gap_mean_s"] = round(sum(gaps) / len(gaps), 1)
        s["gap_max_s"] = max(gaps)
    return s


def transcript_text(events: list[dict], limit_chars: int = 12000) -> str:
    """発話と行動を時系列で1本のテキストに。長すぎる場合は末尾を優先して残す
    (交渉・クロージングは終盤にあり、評価上の重みが大きい)。"""
    lines = []
    for e in events:
        t = e.get("type")
        if t == "user_utterance":
            lines.append(f"部長: {e.get('text', '')}")
        elif t == "robot_utterance":
            lines.append(f"店長(G1): {e.get('text', '')}")
        elif t == "motion":
            lines.append(f"  [身振り] {e.get('name')} ({e.get('desc', '')})")
        elif t == "motion_skipped":
            lines.append(f"  [身振り見送り] {e.get('name')} (歩行中)")
        elif t == "walk":
            lines.append(f"  [歩行] {e.get('direction')} x{e.get('steps')}")
        elif t == "navigate":
            lines.append(f"  [移動] → {e.get('location')}")
        elif t == "nav_result":
            lines.append(f"  [移動結果] {'到着' if e.get('ok') else '失敗: ' + str(e.get('detail', ''))}")
        elif t == "phase":
            lines.append(f"  [フェーズ] → {e.get('name')}")
        elif t == "coach":
            lines.append(f"  [内省FB→店長] {e.get('target')}: {e.get('advice')}")
    text = "\n".join(lines)
    if len(text) > limit_chars:
        text = "(前半省略)\n" + text[-limit_chars:]
    return text


# ── LLM による内省 ──────────────────────────────────────────────

_EVAL_PROMPT = """あなたは対話システムライブコンペティション(DSLC8)予選の審査員を \
シミュレートする、システム自身の内省モジュールです。以下は「携帯電話販売店のロボット \
店長・清水(G1)」が「本社の湯川部長」と店内で対話したセッションのログです。\
シナリオ: 図面しか見ていない部長の陳列案に対し、実際の客の動きを踏まえて \
ディスプレイの入口正面への設置を、部長の顔を立てつつ論理的に提案・説得する。\
奥にはスタッフがおり、会話を聞いている。

評価項目(各5段階: 1=全くそう思わない〜5=強くそう思う):
{criteria}

指示:
- 各項目を JSON で採点する。キーは Q1〜Q12、値は
  {{"score": 1-5 または null, "evidence": "sufficient"|"partial"|"insufficient",
    "rationale": "ログ中の根拠(引用または要約)", "improve": "次に直すべき具体策1つ"}}
- ログから判定できない項目は score を null にし evidence を "insufficient" とする。
  特に音声の質・部長のジェスチャー・映像上の動きはログに残らない。**推測で点を
  つけない**こと。
- 採点は**辛口**にする。審査員は開発の事情を知らない第三者であり、5 は「明確な
  瑕疵が一つもなく、感心する水準」の場合のみ。丁寧なだけの応答は 3〜4。迷ったら
  低い方につける。全項目 5 の採点は内省として無価値である。
- "improve" は score にかかわらず**必ず**具体策を1つ書く(null 禁止)。5 の項目でも
  「さらに良くするなら」を書く。
- 身振り(motion)・移動(navigate/walk)イベントには時刻があるため、発話との対応
  (Q11)や移動の使い方(Q12)は evidence: "partial" として時系列から部分評価してよい。
- 最後に "overall" キーで {{"strengths": [...], "weaknesses": [...],
  "top_actions": [最優先の改善3つ]}} を返す。
- 出力は JSON オブジェクトのみ。

客観統計:
{stats}

セッションログ:
{transcript}
"""


def run_llm_eval(events: list[dict], stats: dict) -> Optional[dict]:
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        print("[eval] OPENAI_API_KEY が未設定です。--offline で統計のみ出せます。")
        return None
    prompt = _EVAL_PROMPT.format(criteria=criteria_text(),
                                 stats=json.dumps(stats, ensure_ascii=False),
                                 transcript=transcript_text(events))
    payload = {
        "model": EVAL_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_completion_tokens": 2500,
        "response_format": {"type": "json_object"},
    }
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {api_key}",
                 "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=EVAL_TIMEOUT_S) as resp:
            result = json.loads(resp.read())
        usage = result.get("usage", {})
        _log_usage(usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))
        return json.loads(result["choices"][0]["message"]["content"])
    except Exception as e:  # noqa: BLE001
        print(f"[eval] LLM 評価に失敗しました: {e}")
        return None


def _log_usage_named(task: str, tok_in: int, tok_out: int) -> None:
    """公式 openai_ledger に記帳(user_estimator.py と同じ流儀)。失敗しても評価は続く。
    live_coach.py もこの口で記帳する。"""
    try:
        sys.path.insert(0, str(_REPO_ROOT / "src"))
        from robot_adapter import mjlab_adapter as adapter  # noqa: PLC0415
        adapter._ensure_path()
        from mjlab_ctrl import openai_ledger  # noqa: PLC0415
        cost = openai_ledger.est_mini_cost(tok_in, tok_out)
        openai_ledger.append({
            "task": task,
            "est_cost_usd": round(cost, 4),
            "measured": {"prompt_tokens": tok_in, "completion_tokens": tok_out},
        })
    except Exception as e:  # noqa: BLE001
        print(f"[eval] 台帳への記帳に失敗しました(評価自体には影響しません): {e}")


def _log_usage(tok_in: int, tok_out: int) -> None:
    _log_usage_named(f"予選12項目の自己評価 ({EVAL_MODEL})", tok_in, tok_out)


# ── 傾斜配点の集計 ──────────────────────────────────────────────

def weighted_total(scores: dict) -> Optional[dict]:
    """運営方式: 第1部(Q1-4)=50%、第2部+第3部(Q5-12)=50%。
    null(証拠不足)の項目は平均から除外し、除外したことを明記する。"""
    p1 = [scores[q]["score"] for q in ("Q1", "Q2", "Q3", "Q4")
          if scores.get(q, {}).get("score")]
    p23 = [scores[q]["score"] for q in ("Q5", "Q6", "Q7", "Q8", "Q9", "Q10", "Q11", "Q12")
           if scores.get(q, {}).get("score")]
    if not p1 or not p23:
        return None
    a1, a23 = sum(p1) / len(p1), sum(p23) / len(p23)
    total = (a1 * 0.5 + a23 * 0.5) / 5 * 100
    return {"part1_avg": round(a1, 2), "part23_avg": round(a23, 2),
            "total_pct": round(total, 1),
            "scored": len(p1) + len(p23), "unscored": 12 - len(p1) - len(p23)}


# ── レポート出力 ────────────────────────────────────────────────

def write_report(session: Path, stats: dict, result: Optional[dict]) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORTS_DIR / f"report_{session.stem}.md"
    lines = [f"# 自己評価レポート — {session.name}",
             "",
             f"- 生成: {time.strftime('%Y-%m-%d %H:%M:%S')} / モデル: "
             f"{EVAL_MODEL if result else '(オフライン: 統計のみ)'}",
             "- 基準: 予選評価12項目（要旨）、傾斜配点 第1部50% / 第2+3部50%",
             "- 注意: これは**内省であって審査ではない**。動画でしか確認できない項目"
             "(音声の質・ジェスチャー・衝突)は score なしで残る。数値を対外資料に使わないこと。",
             "",
             "## 客観統計",
             "```json",
             json.dumps(stats, ensure_ascii=False, indent=2),
             "```", ""]
    if result:
        tot = weighted_total(result)
        if tot:
            lines += [f"## 傾斜集計(参考): **{tot['total_pct']} / 100**",
                      f"- 第1部平均 {tot['part1_avg']} / 5、第2+3部平均 {tot['part23_avg']} / 5",
                      f"- 採点 {tot['scored']} 項目、証拠不足で未採点 {tot['unscored']} 項目", ""]
        lines.append("## 項目別")
        lines.append("")
        lines.append("| 項目 | 評価項目（要旨） | score | 証拠 | 根拠 | 改善 |")
        lines.append("|---|---|---|---|---|---|")
        for q in CRITERIA:
            r = result.get(q, {})
            sc = r.get("score")
            lines.append(f"| {q} | {CRITERIA[q]} | {sc if sc else '—'} | {r.get('evidence', '?')} "
                         f"| {str(r.get('rationale', '')).replace('|', '/')} "
                         f"| {str(r.get('improve', '')).replace('|', '/')} |")
        ov = result.get("overall", {})
        if ov:
            lines += ["", "## 総括",
                      "強み: " + " / ".join(ov.get("strengths", [])),
                      "",
                      "弱み: " + " / ".join(ov.get("weaknesses", [])),
                      "",
                      "最優先の改善:"]
            for i, a in enumerate(ov.get("top_actions", []), 1):
                lines.append(f"{i}. {a}")
        blind = [q for q in LOG_BLIND
                 if not result.get(q, {}).get("score")]
        if blind:
            lines += ["", "## 動画確認に回す項目",
                      "、".join(f"{q}({LOG_BLIND[q]})" for q in blind)]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def main() -> int:
    p = argparse.ArgumentParser(description="予選12項目でセッションを自己評価する")
    p.add_argument("session", nargs="?", help="セッション JSONL(省略時は最新)")
    p.add_argument("--offline", action="store_true", help="API を呼ばず統計のみ")
    args = p.parse_args()

    session = Path(args.session) if args.session else latest_session()
    if session is None or not session.exists():
        print(f"[eval] セッションログがありません({SESSIONS_DIR})。"
              "対話を1回実行するとログが作られます。")
        return 1
    events = load_events(session)
    if not events:
        print(f"[eval] {session.name} は空です。")
        return 1
    stats = summarize(events)
    result = None if args.offline else run_llm_eval(events, stats)
    out = write_report(session, stats, result)
    print(f"[eval] レポート: {out}")
    if result:
        tot = weighted_total(result)
        if tot:
            print(f"[eval] 傾斜集計(参考): {tot['total_pct']}/100 "
                  f"(未採点 {tot['unscored']} 項目は動画確認へ)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
