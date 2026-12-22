"""ライブコーチ — 対話の最中に内省し、埋まっていない評価項目を会話で埋めにいく。

self_evaluator.py が「終わった後の採点」なのに対し、こちらは**対話中**に同じ
12項目でここまでの流れを内省し、「まだ証拠を出せていない
項目を、いま自然に満たすための発話の指示」を system 通知として Realtime セッションに
注入する(到着通知 _notify_nav_result と同じ口)。

設計判断:
- **判定はハイブリッド**。navigate/point_at/身振り/スタッフ言及/入口正面の提案の
  ような行動系はログから決定的に判定し(コスト0・確実)、GPT には「何が欠けて
  いるか」ではなく「欠けている項目を今の流れでどう自然に埋めるか」だけを
  考えさせる。GPT の仕事を助言文の生成に絞ることで、的外れな欠落判定を防ぐ。
- **注入は system メッセージのみ**。response.create は送らない(部長の発話への
  割り込みを避け、次の応答で自然に反映させる)。
- **1ターンごとに内省する**。店長の応答が完了するたびに
  `generate_turn()` が直前の「部長→店長」を12項目に照らし、次の応答で直す点を
  1 つ返す。助言なしのときも理由を `last_skip_reason` に残す。旧 `generate()`
  (45 秒間隔・発話 2 回以上・項目ごと一度きり)は互換のため残すが、対話からは
  呼ばれない。クロージング(部長の合意後)は新しい話題を開かせない。
- 失敗はすべて握りつぶす。コーチが死んでも対話は続く。

環境変数:
  ROBOT_LIVE_COACH=0        無効化(既定は有効)
  ROBOT_COACH_INTERVAL=0    最短間隔(秒)。既定 0 = 毎ターン
  OPENAI_EVAL_MODEL         self_evaluator と共通(既定 gpt-5.4-mini)
"""
from __future__ import annotations

import difflib
import json
import os
import re
import time
import urllib.request
from pathlib import Path
from typing import Optional

from .self_evaluator import CRITERIA, EVAL_MODEL, criteria_text, transcript_text

COACH_INTERVAL_S = float(os.environ.get("ROBOT_COACH_INTERVAL", "0"))
_MIN_NEW_TURNS = 2
_COACH_TIMEOUT_S = 20.0  # 対話中に長く待たない。落ちたら次の周期でやり直す

# ── 行動系項目の決定的チェック ──────────────────────────────────
# 各項目: (対象Q, ログからの充足判定, 欠けているときに GPT へ渡す事実)
_STAFF_RE = re.compile(r"スタッフ|現場の(?:者|声)|奥の者")
_PROPOSE_RE = re.compile(r"入口|入り口|正面")


def _behavior_gaps(events: list[dict]) -> list[tuple[str, str]]:
    """ログから決定的に分かる「まだ証拠が無い項目」を返す。"""
    robot_texts = " ".join(e.get("text", "") for e in events
                           if e.get("type") == "robot_utterance")
    has = {t: False for t in ("navigate", "point", "motion", "staff", "propose")}
    for e in events:
        t = e.get("type")
        if t == "navigate":
            has["navigate"] = True
        elif t == "motion":
            has["motion"] = True
            # point_at は this_way_left 等も使うので desc でも見る
            if "point" in e.get("name", "") or str(e.get("desc", "")).startswith("point_at"):
                has["point"] = True
    if _STAFF_RE.search(robot_texts):
        has["staff"] = True
    if _PROPOSE_RE.search(robot_texts):
        has["propose"] = True

    gaps: list[tuple[str, str]] = []
    if not has["navigate"]:
        gaps.append(("Q12", "まだ一度も店内を案内(移動)していない。実地に歩いて"
                            "見せないと空間の項目(Q12)と説得の現場共有(Q9)の証拠が残らない"))
    if not has["point"]:
        gaps.append(("Q8", "まだ指さし(point_at)を使っていない。場所や注目物を"
                           "共有している証拠(Q8/Q12 の視線誘導)が残らない"))
    if not has["motion"]:
        gaps.append(("Q11", "まだ身振りを一度も再生していない。発話と身体動作の"
                            "リンク(Q11)の証拠が残らない"))
    if not has["staff"]:
        gaps.append(("Q2", "まだ店内スタッフの存在に言及していない。スタッフへの"
                           "配慮(Q2/Q5)の証拠が残らない"))
    if not has["propose"]:
        gaps.append(("Q9", "まだディスプレイの入口正面への設置を提案していない。"
                           "シナリオの核心(Q9)が未着手"))
    return gaps


_COACH_PROMPT = """あなたは「携帯電話販売店のロボット店長・しみず(G1)」の内省モジュール。\
しみずは本社のゆかわ部長と店内で対話中で、次の12項目で評価される:
{criteria}

ここまでの対話:
{transcript}

内省の結果、まだ証拠を出せていない項目:
{gaps}

すでに指導済みの項目(繰り返さない): {coached}

上記の欠落のうち、**今の会話の流れに最も自然に接続できるもの1つだけ**を選び、
それを満たすために次の応答でしみずがすることを、しみず本人への短い演出指示として書け。

制約:
- 唐突な話題転換を強要しない。直前のやりとりに接続する形で。
- 部長がすでに合意・クロージングに入っている場合は、新しい提案を開かせず、
  お辞儀・お見送り・スタッフへの引き継ぎ言及など締めで埋められる項目だけを選ぶ。
- 指示は2文以内。「〜しながら〜と述べる」の粒度。ツール名(navigate_to 等)は
  書いてよい(しみずのシステムは理解する)。
- JSON のみで返す: {{"target": "Q番号", "advice": "演出指示"}}
- 今の流れで自然に埋められる欠落が無ければ {{"target": null, "advice": null}}。
"""


_TURN_PROMPT = """あなたは「携帯電話販売店のロボット店長・しみず(G1)」の内省モジュール。\
しみずは本社のゆかわ部長と店内で対話中で、次の12項目で評価される:
{criteria}

ここまでの対話(最後の「部長→しみず」が直前のターン):
{transcript}

経過時間: {elapsed}(5 分で終了。部長役は最初の 2 分間は主張を維持する
決まりなので、2 分までは受け止め、2 分過ぎに提案の核心、3 分半で合意形成、4 分半で締め)

ログから決定的に分かる、まだ証拠を出せていない行動系の項目:
{gaps}

直近に出した助言(同じ内容を繰り返さない。ただし直前のターンで反映されていなければ言い方を変えて再度出してよい):
{recent}

直前に助言した項目(今回はこの項目を選ばない。別の項目から選ぶ): {last_target}

直前のターンの間の部長の表情(ロボットのカメラの表情推定 FER+ の集計。機械の推定で誤ることがある):
{expression}

**直前のターン**(部長の発話と、それへのしみずの応答)を12項目に照らして内省せよ。
内省の観点は上の 12 項目の文のとおり。そして上の欠落項目。
その上で、**次の応答でしみずが直す点を 1 つだけ**、しみず本人への短い演出指示として書け。

制約:
- 唐突な話題転換を強要しない。直前のやりとりに接続する形で。
- 部長がすでに合意・クロージングに入っている場合は、新しい提案を開かせず、
  お辞儀・お見送り・スタッフへの引き継ぎ言及など締めで埋められる項目だけを選ぶ。
- 指示は2文以内。「〜しながら〜と述べる」の粒度。ツール名(navigate_to 等)は
  書いてよい(しみずのシステムは理解する)。
- 部長の表情は、発話の内容と合わせて部長の受け止め方を読む材料にだけ使う。表情そのものをしみずに
  口に出させない(「ご不満のようですね」「お疲れですか」などの指摘は禁止)。発話の内容と食い違えば発話を優先する。
- basis には、直前のターンのどこを見てそう判断したかを1文で書く。
- target は Q2, Q5〜Q12 から選ぶ。全体印象の Q1/Q3/Q4 は 1 ターンでは判定できないので
  選ばない(別の全体内省が 3 分過ぎに対話全体を見て扱う)。
- JSON のみで返す: {{"target": "Q番号", "advice": "演出指示", "basis": "根拠1文"}}
- 直前のターンに問題が無く、埋めるべき欠落も自然に接続できなければ
  {{"target": null, "advice": null, "basis": "理由"}}。
"""


_GLOBAL_PROMPT = """あなたは「携帯電話販売店のロボット店長・しみず(G1)」の内省モジュール。\
しみずは本社のゆかわ部長と店内で対話中で、次の12項目で評価される:
{criteria}

ここまでの対話(全文):
{transcript}

経過時間: {elapsed}(5 分で終了。残りは {remaining})

これは **全体内省** である。1 ターンではなく、ここまでの対話全体を部長役の立場で見て、
全体印象の項目を採点せよ:
上の 12 項目のうち Q1・Q2・Q3・Q4 を、項目の文のとおりに採点せよ。
各 1〜5 点。そのうえで **残り時間で直せる点のうち評価が最も上がるものを 1 つだけ**、しみず本人への短い演出指示として書け。

制約:
- 個別の 1 ターンの言い回しではなく、対話全体の傾向(同じ話の繰り返し、長すぎる説明、
  部長の話を待たない、スタッフへの配慮が無い、頼りなさ、など)を対象にする。
- 唐突な話題転換を強要しない。残り時間で自然にできることだけ。
- 指示は2文以内。ツール名(navigate_to 等)は書いてよい。
- JSON のみで返す:
  {{"scores": {{"Q1": n, "Q2": n, "Q3": n, "Q4": n}}, "target": "最も低い Q番号",
    "advice": "演出指示", "basis": "対話のどこを見てそう判断したか 1〜2 文"}}
- 改善点が無ければ advice を null にする(scores と basis は書く)。
"""

# 全体内省を走らせる経過秒(カンマ区切り)。各しきい値を過ぎた最初の応答完了時に 1 回。
COACH_GLOBAL_AT_S: list = []
for _tok in (os.environ.get("ROBOT_COACH_GLOBAL_S") or "180,240").split(","):
    try:
        COACH_GLOBAL_AT_S.append(float(_tok))
    except ValueError:
        pass
COACH_GLOBAL_AT_S.sort()


def expression_text(items: list) -> str:
    """部長の表情の履歴 [(時刻, {label_ja, prob, reliable})] を内省用の 1 行にする。
    reliable=False (顔が FER_MIN_FACE_PX 未満) は数えるだけで表情には入れない。
    """
    if not items:
        return ""
    ok = [e for _, e in items if e.get("reliable")]
    n_noface = sum(1 for _, e in items if e.get("no_face"))
    n_small = len(items) - len(ok) - n_noface
    miss = "・".join(s for s in (f"顔が写らず判定できない {n_noface}回" if n_noface else "",
                                 f"顔が小さく判定できない {n_small}回" if n_small else "") if s)
    if not ok:
        return f"{miss}(判定できた 0/{len(items)}回)"
    cnt: dict = {}
    for e in ok:
        cnt[e.get("label_ja", "?")] = cnt.get(e.get("label_ja", "?"), 0) + 1
    parts = "・".join(f"{k} {v}回" for k, v in sorted(cnt.items(), key=lambda kv: -kv[1]))
    return f"{parts}(判定できた {len(ok)}/{len(items)}回" + (f"、{miss}" if miss else "") + ")"


class LiveCoach:
    def __init__(self, session_path: Optional[Path]):
        self._global_done: set = set()          # 走らせ終えたしきい値(秒)
        self.session_path = session_path
        self._last_run: float = time.monotonic()  # 開始直後は走らせない
        self._last_turns: int = 0
        self._coached: set[str] = set()
        self._fail_streak: int = 0
        self._recent: list[str] = []              # 1ターン内省で直近に出した助言(最大3)
        self._recent_targets: list[str] = []      # 同じく直近の対象項目(最大3)
        self.last_skip_reason: str = ""

    def generate_turn(self, user_turns: int, elapsed_s: float = 0.0,
                      expression: str = "") -> Optional[dict]:
        """1ターン内省。店長の応答が終わるたびに呼ばれ、
        直前の「部長→店長」のやりとりを12項目に照らして助言を 1 つ返す。
        45 秒間隔・2ターン条件・項目ごと一度きり、の制限は掛けない(旧 generate)。
        ブロッキング呼び出し(呼ぶ側が asyncio.to_thread に載せる)。
        返り値: {"target","advice","basis"} か None(None のとき理由は last_skip_reason)。
        """
        self.last_skip_reason = ""
        if self.session_path is None:
            self.last_skip_reason = "session_log 無効"
            return None
        if self._fail_streak >= 5:
            self.last_skip_reason = "連続失敗 5 回で停止中"
            return None
        if time.monotonic() - self._last_run < COACH_INTERVAL_S:
            self.last_skip_reason = f"最短間隔 {COACH_INTERVAL_S:.0f}s 未満"
            return None
        if user_turns > 0 and user_turns == self._last_turns:
            # 移動(navigate_to)などで 1 つの部長発話に店長の応答が 2 つ続くと
            # response.done も 2 回来る。同じ部長ターンを二度内省しない。
            self.last_skip_reason = f"部長ターン {user_turns} は内省済み"
            return None
        self._last_run = time.monotonic()
        self._last_turns = user_turns
        try:
            from .self_evaluator import load_events  # noqa: PLC0415
            events = load_events(self.session_path)
        except Exception as e:  # noqa: BLE001
            self.last_skip_reason = f"ログ読込失敗: {e}"
            return None
        if not any(e.get("type") == "user_utterance" for e in events):
            self.last_skip_reason = "部長の発話が 1 件も記録されていない(文字起こし未着)"
            return None
        api_key = os.environ.get("OPENAI_API_KEY", "")
        if not api_key:
            self.last_skip_reason = "OPENAI_API_KEY 未設定"
            return None
        gaps = _behavior_gaps(events)
        prompt = _TURN_PROMPT.format(
            criteria=criteria_text(),
            transcript=transcript_text(events, limit_chars=6000),
            gaps="\n".join(f"- {q}: {why}" for q, why in gaps) or "(なし)",
            recent="\n".join(f"- {a}" for a in self._recent) or "(なし)",
            last_target=self._recent_targets[-1] if self._recent_targets else "(なし)",
            elapsed=f"{int(elapsed_s // 60)}分{int(elapsed_s % 60)}秒",
            expression=expression or "(推定なし)",
        )
        out = self._call(prompt)
        if out is None:
            self.last_skip_reason = "GPT 呼び出し失敗"
            return None
        target, advice = out.get("target"), out.get("advice")
        if not target or not advice:
            self.last_skip_reason = str(out.get("basis") or "GPT が助言なしと判断")
            return None
        dup = self._duplicate_reason(target, advice)
        if dup:
            self.last_skip_reason = dup
            return None
        self._coached.add(target)
        self._recent = (self._recent + [advice])[-3:]
        self._recent_targets = (self._recent_targets + [target])[-3:]
        return {"target": target, "advice": advice, "basis": out.get("basis") or ""}

    # ── 全体内省 ────────────────────────────────────
    def global_due(self, elapsed_s: float) -> bool:
        """まだ走らせていないしきい値を経過時間が越えていれば True。"""
        return any(t <= elapsed_s and t not in self._global_done for t in COACH_GLOBAL_AT_S)

    def generate_global(self, elapsed_s: float) -> Optional[dict]:
        self.last_skip_reason = ""
        due = [t for t in COACH_GLOBAL_AT_S if t <= elapsed_s and t not in self._global_done]
        if not due:
            self.last_skip_reason = "しきい値未到達"
            return None
        self._global_done.update(due)           # 失敗しても同じしきい値で再試行しない
        if self.session_path is None:
            self.last_skip_reason = "session_log 無効"
            return None
        if self._fail_streak >= 5:
            self.last_skip_reason = "連続失敗 5 回で停止中"
            return None
        try:
            from .self_evaluator import load_events  # noqa: PLC0415
            events = load_events(self.session_path)
        except Exception as e:  # noqa: BLE001
            self.last_skip_reason = f"ログ読込失敗: {e}"
            return None
        if not any(e.get("type") == "user_utterance" for e in events):
            self.last_skip_reason = "部長の発話が 1 件も記録されていない"
            return None
        if not os.environ.get("OPENAI_API_KEY", ""):
            self.last_skip_reason = "OPENAI_API_KEY 未設定"
            return None
        remaining = max(0.0, 300.0 - elapsed_s)
        prompt = _GLOBAL_PROMPT.format(
            criteria=criteria_text(),
            transcript=transcript_text(events, limit_chars=9000),
            elapsed=f"{int(elapsed_s // 60)}分{int(elapsed_s % 60)}秒",
            remaining=f"{int(remaining // 60)}分{int(remaining % 60)}秒",
        )
        out = self._call(prompt)
        if out is None:
            self.last_skip_reason = "GPT 呼び出し失敗"
            return None
        scores = out.get("scores") or {}
        advice = out.get("advice")
        if not advice:
            self.last_skip_reason = f"改善点なし(scores={scores}; {out.get('basis') or ''})"
            return None
        target = out.get("target") or (min(scores, key=scores.get) if scores else "Q1")
        self._recent = (self._recent + [advice])[-3:]
        return {"target": target, "advice": advice, "basis": out.get("basis") or "",
                "scores": scores}

    @staticmethod
    def global_note(advice: str) -> str:
        """全体内省の system 通知文。"""
        return (f"（全体内省: ここまでの対話全体を見た改善点です。残り時間で次を意識してください — {advice}"
                f" このメモは部長には見えない。文面や意図を口に出さず、行動と言い方に反映する。）")

    def _duplicate_reason(self, target: str, advice: str) -> str:
        """直近の助言と重複していれば理由文字列、そうでなければ空文字。
        - 直前の助言と同じ対象項目 → 落とす(同じ項目を 2 ターン続けて言わせない)
        - 直近 3 件のどれかと文面の類似度が 0.6 以上 → 落とす"""
        if self._recent_targets and self._recent_targets[-1] == target:
            return f"直前の助言と同じ項目({target})"
        for prev in self._recent:
            if difflib.SequenceMatcher(None, prev, advice).ratio() >= 0.6:
                return "直近の助言と文面が重複"
        return ""

    def _call(self, prompt: str) -> Optional[dict]:
        api_key = os.environ.get("OPENAI_API_KEY", "")
        payload = {
            "model": EVAL_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_completion_tokens": 300,
            "response_format": {"type": "json_object"},
        }
        req = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Authorization": f"Bearer {api_key}",
                     "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=_COACH_TIMEOUT_S) as resp:
                result = json.loads(resp.read())
            self._fail_streak = 0
            usage = result.get("usage", {})
            self._log_usage(usage.get("prompt_tokens", 0),
                            usage.get("completion_tokens", 0))
            return json.loads(result["choices"][0]["message"]["content"])
        except Exception:  # noqa: BLE001
            self._fail_streak += 1
            return None

    def should_run(self, user_turns: int) -> bool:
        if self.session_path is None or self._fail_streak >= 5:
            return False
        if time.monotonic() - self._last_run < COACH_INTERVAL_S:
            return False
        return user_turns - self._last_turns >= _MIN_NEW_TURNS

    def generate(self, user_turns: int) -> Optional[dict]:
        """欠落項目を判定し、それを満たすための指示を GPT に生成させる。ブロッキング呼び出し
        (呼ぶ側が asyncio.to_thread に載せる)。"""
        self._last_run = time.monotonic()
        self._last_turns = user_turns
        try:
            from .self_evaluator import load_events  # noqa: PLC0415
            events = load_events(self.session_path)
        except Exception:
            return None
        gaps = [(q, why) for q, why in _behavior_gaps(events)
                if q not in self._coached]
        if not gaps:
            return None
        api_key = os.environ.get("OPENAI_API_KEY", "")
        if not api_key:
            return None
        prompt = _COACH_PROMPT.format(
            criteria=criteria_text(),
            transcript=transcript_text(events, limit_chars=6000),
            gaps="\n".join(f"- {q}: {why}" for q, why in gaps),
            coached="、".join(sorted(self._coached)) or "(なし)",
        )
        payload = {
            "model": EVAL_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_completion_tokens": 300,
            "response_format": {"type": "json_object"},
        }
        req = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Authorization": f"Bearer {api_key}",
                     "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=_COACH_TIMEOUT_S) as resp:
                result = json.loads(resp.read())
            self._fail_streak = 0
            usage = result.get("usage", {})
            self._log_usage(usage.get("prompt_tokens", 0),
                            usage.get("completion_tokens", 0))
            out = json.loads(result["choices"][0]["message"]["content"])
        except Exception:
            self._fail_streak += 1
            return None
        target, advice = out.get("target"), out.get("advice")
        if not target or not advice:
            return None
        self._coached.add(target)
        return {"target": target, "advice": advice}

    @staticmethod
    def _log_usage(tok_in: int, tok_out: int) -> None:
        """公式 openai_ledger に記帳(self_evaluator と同じ流儀)。失敗は無視。"""
        try:
            from .self_evaluator import _log_usage_named  # noqa: PLC0415
            _log_usage_named(f"内省ライブコーチ ({EVAL_MODEL})", tok_in, tok_out)
        except Exception:
            pass

    @staticmethod
    def system_note(advice: str) -> str:
        """Realtime セッションへ注入する system 通知文(到着通知と同じ体裁)。"""
        return (f"（内省フィードバック: 会話の流れを壊さない範囲で、次を意識してください — {advice}"
                f" このメモは部長には見えない。文面や意図を口に出さず、行動と言い方に反映する。）")

    # ── WebUI 用カバレッジリスト ────────────────────────────────
    # 12項目すべての現在状態。行動系5項目はログから決定的に、それ以外は
    # 「ログ判定外(動画で確認)」として正直に灰色で出す(推測で緑にしない)。
    # ラベルは self_evaluator.CRITERIA の要旨を使う
    #。WebUI のチップ tooltip にこの全文が出る。
    COVERAGE_LABELS = CRITERIA
    _CHECKABLE = {"Q2", "Q8", "Q9", "Q11", "Q12"}

    def coverage(self, events: list[dict]) -> list[dict]:
        """WebUI に流す 12 項目のリスト。state: ok / todo / coached / video。"""
        gap_qs = {q for q, _ in _behavior_gaps(events)}
        items = []
        for q, label in self.COVERAGE_LABELS.items():
            if q not in self._CHECKABLE:
                state = "video"          # ログでは判定不可 — 動画確認
            elif q in gap_qs:
                state = "coached" if q in self._coached else "todo"
            else:
                state = "ok"
            items.append({"q": q, "label": label, "state": state})
        return items
