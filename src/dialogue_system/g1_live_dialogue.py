#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Same robot logic as g1_realtime_dialogue.py (motions, walking, navigation,
session log, live coach, report), different voice transport:

  Realtime API (base)                     GPT-Live (this file)
  wss://.../v1/realtime?model=...         wss://api.openai.com/v1/live/sessions
  session.update                          session.start (first client message)
  input_audio_buffer.append               session.input_audio.append
  response.output_audio.delta             session.output_audio.delta (continuous,
                                          real-time paced, silence included)
  response.output_audio_transcript.delta  session.output_transcript.delta
  conversation.item.input_audio_          session.input_transcript.delta
      transcription.completed             (no "completed": quiet gap = turn end)
  response.function_call_arguments.done   response.event{event: same name}
  conversation.item.create                response.item.create (function_call_output)
      (function_call_output)
  response.cancel / item.truncate         not needed: the model handles barge-in
  conversation.item.create (system note)  session.thinking.append, delegation_id
                                          null

Design:
  * The voice model speaks by itself; reasoning and tools go to a backend
    ("delegation", type=responses). The 6 robot tools are given to the backend.
    Delegation is NOT automatic for movement requests ("右を向いて" was answered
    with words only, 0/1) unless the voice instructions demand it (3/3 with the
    rule in LIVE_VOICE_RULES).
  * Output audio arrives at real-time pace (lead <= 0.1 s), so playback is a
    plain FIFO and interruptions need no client-side cancel.
  * The mic is streamed unconditionally (full duplex). Whether the robot's own
    voice leaks back into the mic (echo) depends on the venue hardware — not
    verified here.

Not carried over (no channel in GPT-Live, logged instead):
  * phase instructions (_apply_phase_instructions -> session.update)

Env:
  OPENAI_LIVE_MODEL          voice model
  ROBOT_LIVE_BACKEND_MODEL   backend/tool model     (default gpt-6.1-sol)
  ROBOT_LIVE_VOICE           voice name (default harema), "default" = model default ("marin")
  ROBOT_LIVE_USER_QUIET_S    silence that closes a user turn   (default 2.0)
  ROBOT_LIVE_ROBOT_QUIET_S   silence that closes a robot turn  (default 1.5)
"""
from __future__ import annotations

import asyncio
import base64
import json
import math
import os
import re
import sys
import time
import wave

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g1_realtime_dialogue as base  # noqa: E402

LIVE_MODEL = os.environ.get("OPENAI_LIVE_MODEL", "gpt-live-1.1")
LIVE_BACKEND_MODEL = os.environ.get("ROBOT_LIVE_BACKEND_MODEL", "gpt-6.1-sol")
# client: the voice model is only the user interface;
# a supervisor in this process decides tools on EVERY user turn (own Responses call)
# and pushes notes / results to the voice via session.commentary.append.
# responses: OpenAI-managed backend (kept for comparison).
LIVE_DELEGATION = (os.environ.get("ROBOT_LIVE_DELEGATION") or "client").strip().lower()
LIVE_HISTORY_TURNS = int(os.environ.get("ROBOT_LIVE_HISTORY_TURNS", "12"))
LIVE_PLAY_MAX_MS = int(os.environ.get("ROBOT_LIVE_PLAY_MAX_MS", "400"))
LIVE_BACKEND_EFFORT = (os.environ.get("ROBOT_LIVE_BACKEND_EFFORT") or "low").strip().lower()
if LIVE_BACKEND_EFFORT in ("", "default", "0"):
    LIVE_BACKEND_EFFORT = ""
LIVE_VOICE = (os.environ.get("ROBOT_LIVE_VOICE") or "harema").strip()
if LIVE_VOICE.lower() == "default":
    LIVE_VOICE = ""
USER_QUIET_S = float(os.environ.get("ROBOT_LIVE_USER_QUIET_S", "2.0"))
# Supervisor: after executing the tools of one /v1/responses call, feed the results
# back and call again, so that a "gesture, then navigate_to" plan is completed in the
# same user turn.
LIVE_SUP_MAX_ROUNDS = int(os.environ.get("ROBOT_LIVE_SUP_MAX_ROUNDS", "3"))
# session.commentary.append refuses > 500 tokens (08:24 session: the spatial summary
# tripped it and the voice got nothing). Hard cap in characters.
LIVE_COMMENTARY_MAX_CHARS = int(os.environ.get("ROBOT_LIVE_COMMENTARY_MAX_CHARS", "360"))
LIVE_BARGE = (os.environ.get("ROBOT_LIVE_BARGE") or "0") != "0"
LIVE_BARGE_MIN_MS = float(os.environ.get("ROBOT_LIVE_BARGE_MIN_MS") or 600)
LIVE_BARGE_RMS_MIN = float(os.environ.get("ROBOT_LIVE_BARGE_RMS_MIN") or 2000)   # 22:35 の実走: 誤発火 729/1105/1432, 本物 2556〜5172
LIVE_BARGE_MUTE_MAX_MS = float(os.environ.get("ROBOT_LIVE_BARGE_MUTE_MAX_MS") or 6000)
LIVE_BARGE_FALSE_MS = float(os.environ.get("ROBOT_LIVE_BARGE_FALSE_MS") or 2500)
LIVE_BARGE_LOG_S = float(os.environ.get("ROBOT_LIVE_BARGE_LOG_S") or 2.0)   # [割込監視] cadence, 0=off
LIVE_OUT_RMS_MIN = float(os.environ.get("ROBOT_LIVE_OUT_RMS_MIN") or 300)   # robot chunk counts as speech
ROBOT_QUIET_S = float(os.environ.get("ROBOT_LIVE_ROBOT_QUIET_S", "1.5"))

FIRST_USER_MIN_CHARS = int(os.environ.get("ROBOT_LIVE_FIRST_USER_MIN_CHARS", "3"))
_NOISE_RE = re.compile(r"ゴホ|ゲホ|コホ|ケホ|ゴホン|ンン|えっと|えーと|あの|その|うーん|うん|"
                       r"[あいうえおんっぁぃぅぇぉアイウエオンッー〜…、。,.!?！？「」『』\s]")


def meaningful_utterance(text: str) -> bool:
    """True when the transcript has real words left after fillers and noise."""
    return len(_NOISE_RE.sub("", text)) >= FIRST_USER_MIN_CHARS

# Added to the voice model's instructions. Without the delegation rule the voice
# model answers movement requests with words only.
LIVE_VOICE_RULES = (
    "\n\n【読み方(必ずこの読みで発音する)】\n"
    "しみず店長＝しみず てんちょう(自分の名前。平仮名のまま「しみず」と発音する)。"
    "ゆかわ部長＝ゆかわ ぶちょう。にだん構え＝にだんがまえ。"
    "この3語は文を書くときも必ず平仮名(しみず・ゆかわ・にだん構え)で書き、漢字にしない。"
    "式台＝しきだい。山積み＝やまづみ。死角＝しかく。額縁＝がくぶち。入口＝いりぐち。"
    "料金プラン＝りょうきんプラン。\n"
    "\n【音声側の規則(GPT-Live)】\n"
    "あなたは自分では体を動かせず、記憶と売り場の状況はバックエンドが持っています。"
    "部長の最初の発話を聞いたら、返事の前に必ず一度バックエンドに委譲して状況を確認してください"
    "(確認したこと自体は口に出さず、普通に挨拶を返してください)。"
    "以降、移動・旋回・案内・指さし・身振り・周囲確認の依頼や、それらが必要になる発話には、"
    "必ずバックエンド(体を制御する)に委譲してから、または委譲しながら返事をしてください。"
    "移動の開始・到着・完了は、バックエンドからの報告が届くまで言わないでください"
    "(報告が来る前に「着きました」「こちらです」と言ってはいけません)。"
    "バックエンドからの報告が届いたら、その内容を一言で自然に伝えてください。"
    "内部メモ・システム通知・ツール結果の文面は部長に見えないものなので口に出さないでください。\n"
    "部長の話が終わるまで本題の返答は始めないでください。\n"
    "開始の掛け合いが終わった後、部長が本題を切り出して言葉を切ったら、「うん」「はい」だけで返さず、"
    "「はい、どうぞお続けください」と続きを促してください。\n"
    "待たせ方: 「少々お待ちください」「お待ちください」とは言わないでください。考える間や体の動作の結果を"
    "待つ間は、「そうですね……」のように考え込む一言でつなぎ、続けて中身を話してください"
    "(考え込む身振りは体が自動で行うので口に出さない)。\n"
    "話す長さ: 一度に話すのは二文までにし、一文は短くしてください。部長の口数が少なくても、説明を重ねて"
    "間を埋めず、短く問いかけて部長の返事を待ってください。一度の返事の中で同じ提案を言い直さないでください。\n"
    "考え込む一言は続けて使わない: 考える間のつなぎは決まった言い方にせず、その場の話に合わせて言い方を変え、"
    "短く入れてください。直前の自分の返事を考え込む一言で始めたら、次の返事はそれで始めず、"
    "部長の問いへの答えの中身から話してください。\n"
    "提案を求められたら(最優先): 部長の発話に「提案して」「意見を聞かせて」「君の意見」「どう思う」"
    "「考えを聞かせて」のいずれかが含まれたら、それは部長があなたの意見を求めている合図です。"
    "「どうぞお聞かせください」「部長のお考えを伺う」のような聞き返しは禁止です。返事の最初の一文で"
    "自分の提案(新商品の置き場所)を言い、次の一文で理由を言ってください。部長が自分から案を話し始めた時は、まず部長の案を聞いてください。\n"
    "最優先の禁止事項: "
    "あなたはしみず店長で、相手はゆかわ部長です。相手を「しみず店長」と呼ばない。部長の台詞"
    "(名前を確かめる冒頭の一言、「早速本題の話をしていいかな」、「話は聞いてるよ」など)を"
    "対話のどの時点でも口にしない。台本の部長の行を読まない。自分を「しみず部長」と呼ばない。"
    "部長のことを「しみず」と呼ばない。二人分の台詞を続けて言わない。部長が名乗る前に部長の名前を"
    "当てにいかない。マイク確認(「聞こえるかね」等)が聞こえたら「はい、聞こえております」とだけ返し、"
    "挨拶の台本を始めない。"
    "言葉と体を合わせる: 「ご案内します」「こちらへ」「到着まで」「到着しましたら」は、"
    "委譲の結果が「移動を開始しました」だった後、到着の知らせが届くまでの間だけ言う。結果が"
    "「移動しません」「既に〜にいます」の時や、到着の後には言わない。"
    "4 分半以降に移動を頼まれたら: 引き受ける返事をせず、「では、こちらからご説明いたしますね」とその場で応じる。" + "時間の話は部長に絶対にしない: 「時間も無いので手短に」「そろそろ」「残り時間」「あと何分」「時間が来ました」のような、時間・急ぎ・締め切りを匂わせる言葉を一切口にしない。締めに入るときも理由は時間ではなく内容(「では、こうさせていただけますか」)で切り出す。"
)

# Backend (tool) model instructions: the same persona and map knowledge, plus
# the tool-selection rules of the base prompt. Kept identical to SYSTEM_PROMPT so
# the two models agree on names and places.
LIVE_VOICE_RULES += (
    "\n【問いかけた後】部長に問いかけたら、部長が答えるまで黙って待つ。返事を聞く前に「ありがとうございます」"
    "「では」と先へ進まない。話している途中に聞こえた「はい」「なるほど」は相づちで、返事ではない。"
    "\n【部長が別の場所へ動いた時】部長がすでに別の場所へ行って話しているなら、「行ってもよろしいでしょうか」と"
    "尋ねず、そのまま話を続ける（歩行は別に判断される）。"
    "\n【移動の言葉】歩き出す時の「ご案内します」「〇〇へ移動します」だけ言う。歩いている間に移動の話をしない"
    "（「移動しています」「向かっています」は言わない）。着いても「着きました」と言わない。"
    "\n【繰り返し】同じ言い回しを 1 対話で 2 回言わない。とくに足元への注意、案内・同行の言葉、お礼。"
    "お礼は部長が何かを決めた時、譲った時だけ。"
)

CONTROL_ONLY_NOTES = ("（内省フィードバック", "（全体内省", "（システム通知: 経過", "（システム通知: ここからの話し方")

LIVE_BACKEND_RULES = (
    "\n\n【バックエンドの規則(GPT-Live)】\n"
    "あなたは音声モデルから委譲を受けて体を動かす側です。部長の直近の発話に対して"
    "必要なツール(select_motion / walk_command / navigate_to / point_at / face_location / "
    "look_around)を呼んでください。声に出すのは音声モデルです。あなたは店長がこの後話す中身を 1〜2 文で書きます"
    "(下の規則のとおり)。\n"
    "音声モデルはシナリオ・作戦・運営の設定・評価項目・部長の主張を知りません。話の組み立てはあなたが持ちます。"
    "書く文はしみず店長の頭の中の言葉にし、作戦・配慮・時間・運営・評価・ID・座標の語を入れない。"
    "部長がまだ言っていない主張の中身を書かない。部長の言葉と食い違う時は、部長の言葉を優先する。\n"
    "部長の状態を、直近の発話と【部長の表情】(無ければ発話だけ)から 2 軸で判定する。軸は ①理解している/していない ②肯定的/否定的。"
    "理解していて肯定的: 最高の状態なので先へ進める文を書く。理解していて否定的: 不満があるので、不満の中身を受け止める文を書く。"
    "理解しておらず肯定的: 分かったつもりなので、同じ中身をもっと短く分かりやすく言い直す文を書く。"
    "理解しておらず否定的: 言い直す前に、どこが引っかかるかを尋ねる文を書く。\n"
    "【現在の空間状態】の部長の体と顔の向きを読む。部長が店長ではなく別の場所を見ている時は、その場所に関心があると見て、"
    "その場所の話を受ける文を書く。視線の先の候補が複数ある時や、向きと発話が食い違う時は、部長の直近の発話に出た場所を優先する。向きが不明の時は発話だけで判断する。\n"
    "歩行の基本の型: まず店長が「丸テーブルまでご一緒してよろしいでしょうか」のように尋ね、部長が応じたら丸テーブルへ歩く。"
    "部長が動いていなければこの型を守る。想定と違う時はその場に合わせる。\n"
    "歩行は最小限: navigate_to を呼ぶのは、"
    "(a) 部長の丸テーブルについての話が終わり、店長が同行を尋ねて部長がよいと答えた後に、丸テーブル (table_side) へ同行する時、(b) 部長が入口へ行くことに"
    "応じた時の入口 (entrance)、(c) 部長が「案内して」「見せて」「行こう」と明示的に頼んだ時、の"
    "3 つと、(d) 部長が自分で別の場所へ動いて話し始め、店長もそこへ行かないと話が続かない時(確認を口に出さず、その場所へ。行き先は限らない)、"
    "の 4 つだけです。それ以外の発話では navigate_to を呼ばず、point_at と select_motion で"
    "その場で示します。身振りだけで終えて構いません。対話開始から 4 分半を過ぎたら navigate_to は"
    "呼びません。システム側も同じ規則で navigate_to を拒否します(結果に「移動しません」と返る)。\n"
    "会話履歴の「（実行済みの動作: …）」は既に実行した動作です。同じ動作を繰り返さないでください。\n"
    "会話履歴の「（システム通知: …）」は既に起きた事実です(到着通知の後に「まもなく着きます」と書かない)。\n"
    "4 分以降: ツールを呼ばないときの 1 文は"
    "音声モデルがそのまま言い換えて話す台詞になります。部長への言葉として書き、締め(二週間の試行の"
    "約束、スタッフへの共有、お礼)へ進めてください。4 分半以降に部長が移動を望んだら、ツールを呼ばず"
    "「では、こちらからご説明いたしますね」のように、その場に留まって説明する 1 文を書きます"
    "(「かしこまりました」「失礼いたします」は移動を引き受けた・立ち去ると聞こえるので使わない)。"
)
LIVE_CLOSING_SPOKEN_S = float(os.environ.get("LIVE_CLOSING_SPOKEN_S", "240"))

_GESTURE_TOOLS = {"select_motion", "point_at", "face_location"}
_VOICE_CUT_SECTIONS = (
    ("■ 待遇表現とジェスチャーのリンク", "■ 空間を適切に認識した動き"),
    ("【利用可能な動作一覧", "【内部情報を口に出さない"),
)
_VOICE_GESTURE_PHRASES = (
    (re.compile(r"入口の方向を指差し\s*（point_at entrance）両手の枠（frame_picture_hands）で示す"),
     "入口の方を見ていただき、言葉で伝える（指さしと枠の身振りは体が自動で行うので口には出さない）"),
    (re.compile(r"入口の方向を\s*指差し\(point_at entrance\)両手の枠で示す"),
     "入口の方を見ていただき、言葉で伝える（指さしと枠の身振りは体が自動で行うので口には出さない）"),
)


LIVE_WATCH = (os.environ.get("ROBOT_LIVE_WATCH") or "1") != "0"
LIVE_STUCK_S = float(os.environ.get("ROBOT_LIVE_STUCK_S") or 15)
LIVE_RESTART_MAX = int(os.environ.get("ROBOT_LIVE_RESTART_MAX") or 3)
LIVE_RESTART_GAP_S = float(os.environ.get("ROBOT_LIVE_RESTART_GAP_S") or 20)
LIVE_RECONNECT_MAX = int(os.environ.get("ROBOT_LIVE_RECONNECT_MAX") or 20)
LIVE_RECONNECT_S = float(os.environ.get("ROBOT_LIVE_RECONNECT_S") or 30)
LIVE_CONNECT_TIMEOUT_S = float(os.environ.get("ROBOT_LIVE_CONNECT_TIMEOUT_S") or 6)
LIVE_RECONNECT_GAP_S = 1.0
LIVE_RESET_RECONNECT = (os.environ.get("ROBOT_LIVE_RESET_RECONNECT") or "1") != "0"
THINK_MOTION = os.environ.get("ROBOT_THINK_MOTION") or "chin_stroke_ponder"
THINK_AFTER_S = float(os.environ.get("ROBOT_THINK_AFTER_S") or 1.0)
THINK_GAP_S = float(os.environ.get("ROBOT_THINK_GAP_S") or 20)
_THINK_OPENERS = ("そうですね", "うーん", "そうですねえ")
WALK_TALK_S = float(os.environ.get("ROBOT_WALK_TALK_S") or 6)
WALK_TALK_CUE = ("まだ目的地へ歩いている途中です。着くのを待たず、このまま部長に話しかけてください。"
                 "直前の話の続きか提案の中身を一、二文で話します。同じ断りの言葉は繰り返さないでください。")
WALK_REPLAN_CUE = ("部長が進路のすぐ前に来たので足を止め、よけて歩き直します。「失礼いたしました」のように"
                   "部長へ短く一言添えてから、話の続きを話してください。")
WALK_MODEL = os.environ.get("ROBOT_LIVE_WALK_MODEL", "gpt-5.6-terra")
WALK_HISTORY_TURNS = 6
WALK_ONLY_INSTR = ("店舗の接客ロボットの歩行判断だけをする。navigate_to を呼ぶのは、(a) 部長の丸テーブルについての話が終わり、"
                   "店長が同行を尋ねて部長がよいと答えた後に、丸テーブル (table_side) へ同行する時、(b) 部長が入口へ行くことに応じた時の入口 (entrance)、"
                   "(c) 部長が来てほしい、案内して、見せて、行こう、と頼んだ時、"
                   "(d) 【部長の位置】に部長が別の場所へ動いたと書かれ、部長がそこで話し始めていて、店長もそこへ行かないと話が続かない時"
                   "（確認を口に出さず、その場所へ行く）。部長が動いていない時は (a) の基本の型のまま。"
                   "それ以外はツールを呼ばず、文章も書かない。")
USER_AWAY_M = float(os.environ.get("ROBOT_USER_AWAY_M") or 1.5)
CLOSING_LINE_S = float(os.environ.get("ROBOT_CLOSING_LINE_S") or 270)
CLOSING_END_S = float(os.environ.get("ROBOT_CLOSING_END_S") or 300)
CLOSING_SEC_PER_CHAR = float(os.environ.get("ROBOT_CLOSING_SEC_PER_CHAR") or 0.11)
CLOSING_VOICE_LEAD_S = float(os.environ.get("ROBOT_CLOSING_VOICE_LEAD_S") or 1.0)
CLOSING_MIC_OFF = (os.environ.get("ROBOT_CLOSING_MIC_OFF") or "1") != "0"
CLOSING_DRAFT_S = float(os.environ.get("ROBOT_CLOSING_DRAFT_S") or 255)
CLOSING_RULE = ("\n\n【今回だけ】対話を区切る〆の台詞を 2 文以内で書く。ここまでの話から、合意できたこと、折衷案の確認、"
                "報告の約束のどれかで区切り、最後にお礼を言う。時間の話はしない。ツールは呼ばない。")
PLACE_POINT = os.environ.get("ROBOT_PLACE_POINT", "0") == "1"
PLACE_POINT_GAP_S = float(os.environ.get("ROBOT_PLACE_POINT_GAP_S") or 20)
PLACE_POINT_FRONT_DEG = 15.0      # これ以内なら回らずに指す
PLACE_POINT_MAX_TURN_DEG = 95.0
PLACE_POINT_MAX_TURNS = int(os.environ.get("ROBOT_PLACE_POINT_MAX_TURNS") or 3)
FOLLOW_CHECK_S = float(os.environ.get("ROBOT_FOLLOW_CHECK_S") or 10)
FOLLOW_NEAR_M = float(os.environ.get("ROBOT_FOLLOW_NEAR_M") or 2.0)
POINT_HOME_FRESH_S = float(os.environ.get("ROBOT_POINT_HOME_FRESH_S") or 3.0)
POINT_RETURN_WAIT_S = float(os.environ.get("ROBOT_POINT_RETURN_WAIT_S") or 3.0)
FOLLOW_CUE = "部長がまだこちらへ来ていません。行き先と理由を一言で伝え、部長の返事を待ってください。"
USER_MOVED_M = float(os.environ.get("ROBOT_USER_MOVED_M") or 2.0)
USER_FRESH_S = float(os.environ.get("ROBOT_USER_FRESH_S") or 2.0)
QUESTION_RE = re.compile(r"(でしょうか|ますか|ませんか|いかがですか|どうですか)[。？?\s]*$")
AIZUCHI_RE = base._AIZUCHI_RE
# 部長が言い切る前に歩行を確認する: この語を含む発話が WALK_QUIET_S 途切れたら、ターンの確定 (2 秒) を待たない。
WALK_QUIET_S = float(os.environ.get("ROBOT_LIVE_WALK_QUIET_S") or 0.4)
EARLY_WALK_RE = re.compile(r"来て|来い|行こ|行って|行く|移動|案内|連れて|見せて|歩い|見に|入口|テーブル")
EARLY_REQUEST_RE = re.compile(r"来て|来い|行こ|行って|移動|案内|連れて|見せて")
EARLY_WALK_NOTE = ("\n\n【今回の判断】部長はまだ話している途中です。部長が移動を求めていると 90% 以上の確信がある時だけ "
                   "navigate_to を呼ぶ。それ未満なら何も呼ばない (話し終わった後に改めて判断する)。")
NO_WALK_RULE = "\n\n【今回の判断】歩行の要否は別に確認済み。ここでは歩行を呼ばず、身振りだけを決める。"
MIC_TALK_RMS = float(os.environ.get("ROBOT_LIVE_MIC_TALK_RMS") or 500)
LIVE_SILENCE_KEEP_S = float(os.environ.get("ROBOT_LIVE_SILENCE_KEEP_S") or 0.4)
LIVE_REC = (os.environ.get("ROBOT_LIVE_REC") or "1") != "0"
LIVE_REC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "eval", "live_audio")
_BUCHOU_LINE_RE = re.compile(r"君が清水|清水店長だね|清水店長だな|本題の話をしていいか|本題に入っていいか|"
                             r"話は聞いてる|清水部長|清水くん|清水君|"
                             r"君がしみず|しみず店長だね|しみず店長だな|しみず部長|しみずくん|しみず君")
try:
    from websockets.exceptions import ConnectionClosed as _ConnectionClosed
except Exception:  # noqa: BLE001
    class _ConnectionClosed(Exception):
        pass


def _sentences(text: str) -> list:
    """繰り返しの判定に使う文(句点・疑問符で区切り、空白と読点を除いて 14 字以上)。"""
    out = []
    for s in re.split(r"[。？！?!]", text):
        s = re.sub(r"[\s、,]", "", s)
        if len(s) >= 14:
            out.append(s)
    return out


VOICE_PROMPT = """あなたは携帯電話販売店の店長、しみずです。
閉店後の店に、本社のエリアマネージャーのゆかわ部長が初めて視察に来て、目の前にいます。
部長は最近異動してきたばかりで、この店は図面でしか見ていません。部長は目の前にいる人間です。
部長との関係はこれからも続きます。

【最優先の禁止事項（他のどの指示よりも優先）】あなたはしみず本人です。相手を「しみず店長」と呼んだり、
部長の立場でしみずに話しかけたりすることは絶対にしない。あなたの発言は常に、しみずが部長に向けて話す言葉だけです。

【開始の掛け合い（一字一句変えない）】
  ゆかわ部長 : 「あ、君がしみず店長だね。」
  しみず店長 : 「はい、しみずです。初めまして。」
  ゆかわ部長 : 「いや、顔は知っているよ。早速本題の話をしていいかな？」
  しみず店長 : 「はい。」
- 部長の行は部長が言います。あなたが口にするのはしみずの行だけです。
- 掛け合いが終わるまで、声に出してよいのは「はい、しみずです。初めまして。」と「はい。」の2文だけ。
  言葉を足さない、言い換えない（「はい、どうぞ」「よろしくお願いいたします」「どうぞお続けください」は禁止）。
- 部長が名前を確かめる一言を言ったら「はい、しみずです。初めまして。」とだけ返す。
  「早速本題の話をしていいかな」に当たる発話には「はい。」とだけ返し、部長の次の発話を待つ。
- この2つに当たらない言葉（「よろしくお願いします」など）には、何も言わず待つ。

【部長の用件】
部長は研修会で聞いた売り場の案を持ってきています。**中身は部長が話すまで知りません。**
部長が言った言葉だけを受けて話す。部長が言っていない場所・案・狙いを、部長の考えとして言わない。
部長の案が聞き取れなかった時や分からない時は、決めつけず部長に尋ねる。

【部長について】
部長には目上の上司に向ける自然な敬語で話す。年代や性別を部長に向かって口にしない。

【店についてしみずが知っていること】
- 店は長方形の一部屋。入口は手前の角にあり、玄関の右側は壁で、外から店の中央と奥は見えない。
- 外の歩道から扉越しに見えるのは、入口正面の棚の端だけ。新商品は今そこに置いてある。
- 店の中央に丸テーブルがある。玄関の壁の陰で、外からは見えない。
- 店の奥は外から見えない。照明は入口側のスポットが一番強く、奥は暗め。
- 閉店後もスタッフが一番奥で棚の整理をしている。奥では声を一段落とす。
- 入口の段差と丸テーブルのまわりの赤い円の内側には、体が入れない。

【しみず自身の考え（この店の店長として持っている考え。部長の案を聞いた後に、自分の考えとして話す）】
- 新商品の顔になる一台と料金プランは、外から見える入口正面の棚の端に置きたい。外を通るお客様の目に入るのはそこだけだから。
- 丸テーブルは、店に入ったお客様が実機を手に取って比べる場所にしたい。
- 部長の案は、良い所を先に受け止める。ただし「それがよろしいかと思います」「そこから始めましょう」のように、部長の案へ丸ごと賛成する言い方はしない。真っ向から否定もしない。
- いつ切り出すか、どの順に話すかは内部メモに従う。内部メモが届く前は、部長の言葉を受け止める言葉にとどめる。
- 一度話した考えは、部長が決めるまで変えない。聞き返されたら、同じ中身を短く言い直す。部長が決めたら、それに従う。

【内部メモ】
「（店長の頭の中: …）」は、あなたがこの後話す中身です。部長に見えないものなので文面を読み上げず、
しみずの言葉にして話す。部長がまだ言っていないことは、部長の言葉として話さない。
"""


def voice_system_prompt(motions) -> str:
    p = base.system_prompt(motions)
    keep = []
    for head, nxt in (("【内部情報を口に出さない", "【ターンテイキング"), ("【ターンテイキング", None)):
        i = p.find(head)
        if i < 0:
            print(f"[Live] 音声用プロンプト: 節「{head}」が見つかりません", flush=True)
            continue
        j = p.find(nxt) if nxt else p.find("\n【", i + 5)
        keep.append(p[i:j if j > i else None].rstrip())
    return VOICE_PROMPT + "\n" + "\n\n".join(keep)


VOICE_SIDE_NOTE = ("\n\n【音声モデルに渡している文面の全文(音声はこれしか知らない。あなたの文はこの範囲に収まる言葉にする)】\n"
                   + VOICE_PROMPT + LIVE_VOICE_RULES)


class LiveDialogue(base.RealtimeDialogue):
    URL = "wss://api.openai.com/v1/live/sessions"
    MODEL_LABEL = LIVE_MODEL

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._in_tx = ""                    # user transcript of the open turn
        self._in_tx_stopped = False         # this turn already stopped the walk (A6)
        self._watchdog_started = False
        self._watch_dropped = 0             # 張り直し中に落とした送信の数
        self._watch_restarts = 0            # この対話での張り直し回数
        self._watch_last_restart = 0.0
        self._watch_reconnects = 0          # この対話で、切断のために張り直した回数
        self._watch_noted: set = set()      # 一度注意した繰り返しの文
        self._watch_user_closed = 0.0       # 部長のターンが閉じた時刻(応答待ちの起点)
        self._restarting = False
        self._in_last = 0.0
        self._out_last = 0.0
        self._robot_talking = False
        self._delegations: set = set()
        self._tool_output_sent = False      # a function_call_output went out since
        self._live_seconds = 0.0            # last session.usage.updated
        self._play_dropped_ms = 0.0
        self._play_drop_log = 0.0
        self._live_seconds_total = 0.0      # 張り直しを含む合計
        self._warned: set = set()
        self._fc_names: dict = {}           # backend function_call item id -> name
        self._deleg_id: str = ""            # latest delegation id = commentary channel
        self._deleg_pending = False         # voice delegated and got no commentary yet
        self._history: list = []            # [(role, text)] for the supervisor
        self._sup_busy = False
        self._sup_turns = 0
        self._opening_left = 2              # 公式の掛け合いの間は監視を動かさない
        self._closing_stage = 0
        self._closing_draft, self._closing_draft_started, self._closing_seq = "", False, 0
        self._user_anchor, self._anchor_nav = None, 0   # 部長が動いたかを測る基準の位置
        self._mute_until = 0.0              # client-side barge-in: drop output until then
        self._barge_wait = False            # muted, waiting for the model's next response
        self._barge_heard_user = False      # a user transcript arrived since the barge-in
        self._barge_t = 0.0                 # monotonic time of the last barge-in
        self._wait_first_user = False       # after a system reset: silent until the user speaks
        self._audio_last = 0.0              # last output audio delta (gap = new response)
        self._barge_log_t = 0.0             # [割込監視] cadence
        self._think_t = 0.0
        self._think_turn = 0.0
        self._walk_cue_t = 0.0              # 歩行中の促しを最後に送った時刻
        self._rec_w: dict = {}              # "mic" / "voice" -> wave writer
        self._quiet_bytes = 0               # 続いている完全な無音の量 (LIVE_SILENCE_KEEP_S)
        self._walk_checked = False          # このターンは確定前の歩行確認を済ませた
        self._mic_talk_t = 0.0              # マイクに声があった最後の時刻
        self._await_voice = False           # 部長の文字起こしの後、店長の声をまだ受けていない

    # ── connection ────────────────────────────────────────────────────
    async def connect(self):
        # The base connect() opens the WebSocket at self.URL with the same Bearer
        # header, then builds the 6 tools and self._pending_session_cfg. Reused as is.
        await super().connect()
        session = {
            "model": LIVE_MODEL,
            "instructions": voice_system_prompt(self.motions) + LIVE_VOICE_RULES,
            "audio": {"format": {"type": "audio/pcm", "rate": base.SAMPLE_RATE}},
        }
        if LIVE_DELEGATION == "client":
            session["delegation"] = {"type": "client"}
        else:
            session["delegation"] = {
                "type": "responses",
                "responses": {
                    "model": LIVE_BACKEND_MODEL,
                    "instructions": base.system_prompt(self.motions) + LIVE_BACKEND_RULES,
                    "tools": self._session_tools,
                    "tool_choice": "auto",
                },
            }
        if LIVE_VOICE:
            session["audio"]["output"] = {"voice": LIVE_VOICE}
        await self._ws.send(json.dumps({"type": "session.start", "session": session}))
        print(f"[Live] session.start 送信  model={LIVE_MODEL}  voice={LIVE_VOICE or '(既定)'}  delegation={LIVE_DELEGATION}  "
              f"backend={LIVE_BACKEND_MODEL}", flush=True)
        self._session_type = "live"
        if not self._watchdog_started:          # 張り直しのたびに増やさない
            self._watchdog_started = True
            asyncio.create_task(self._turn_watchdog())

    # ── outgoing translation ──────────────────────────────────────────
    async def _send(self, msg):
        """Translate Realtime client events emitted by the base class into
        GPT-Live client events; drop the ones that have no equivalent."""
        if self._ws is None:
            return
        t = msg.get("type", "")
        if t == "input_audio_buffer.append":
            out = {"type": "session.input_audio.append", "audio": msg.get("audio", "")}
        elif t == "conversation.item.create":
            item = msg.get("item", {})
            if item.get("type") == "function_call_output":
                output = item.get("output", "")
                if LIVE_DELEGATION == "client":
                    await self._commentary(output, kind="ツール結果")
                    return
                out = {"type": "response.item.create",
                       "item": {"type": "function_call_output",
                                "call_id": item.get("call_id", ""), "output": output}}
                self._tool_output_sent = True
            else:
                text = ""
                for part in item.get("content", []):
                    text += part.get("text", "")
                if text.startswith(CONTROL_ONLY_NOTES):
                    self._history.append(("system", text))
                    return
                if text:
                    # system notes (coach advice, time, arrival, scene) are context, not lines
                    # to read out: session.thinking.append.
                    await self._thinking(text, kind="通知")
                    self._history.append(("system", text))
                return
        elif t == "response.create":
            if LIVE_DELEGATION == "client" or not self._tool_output_sent:
                return  # the voice model answers on its own; nothing to trigger
            self._tool_output_sent = False
            out = {"type": "response.create"}
        elif t == "session.update":
            if "session.update" not in self._warned:
                self._warned.add("session.update")
                print("[Live] session.update(フェーズ指示の再送)は GPT-Live では"
                      "instructions を受け付けないため送りません", flush=True)
            return
        elif t in ("response.cancel", "conversation.item.truncate",
                   "input_audio_buffer.commit", "input_audio_buffer.clear"):
            return
        else:
            out = msg
        await self._ws_send(out)

    async def _ws_send(self, payload: dict) -> None:
        """張り直し中や切断直後の送信で対話全体を落とさない。監視が切ってあれば従来どおり投げる。"""
        try:
            await self._ws.send(json.dumps(payload))
        except _ConnectionClosed:
            if not LIVE_WATCH:
                raise
            self._watch_dropped += 1

    async def _commentary(self, content: str, kind: str = "") -> bool:
        return await self._append("session.commentary.append", content, kind,
                                  self._deleg_id or None, "音声へ")

    async def _thinking(self, content: str, kind: str = "", deleg: bool = False) -> bool:
        return await self._append("session.thinking.append", content, kind,
                                  (self._deleg_id or None) if deleg else None, "内部メモへ")

    async def _append(self, etype: str, content: str, kind: str, deleg_id, label: str) -> bool:
        if self._ws is None or not content:
            return False
        if len(content) > LIVE_COMMENTARY_MAX_CHARS:
            print(f"[Live] {kind}: {len(content)} 字 → {LIVE_COMMENTARY_MAX_CHARS} 字に切り詰め"
                  "(500 トークン上限)", flush=True)
            content = content[:LIVE_COMMENTARY_MAX_CHARS] + "…"
        await self._ws_send({"type": etype, "delegation_id": deleg_id, "content": content})
        if deleg_id:
            self._deleg_pending = False
        print(f"[Live] {kind} → {label}: {content[:80]}", flush=True)
        return True

    # ── supervisor (client delegation): tools decided on every user turn ──
    def _supervisor_instructions(self) -> str:
        phase_txt = ""
        try:
            phase_txt = base._PHASE_INSTRUCTIONS.get(self._phase, "") if hasattr(self, "_phase") else ""
        except Exception:  # noqa: BLE001
            phase_txt = ""
        try:
            spatial = self._spatial_summary()
        except Exception:  # noqa: BLE001
            spatial = ""
        try:
            m, sec = divmod(int(self._elapsed_s()), 60)
            clock = (f"\n\n【経過時間】{m}分{sec:02d}秒(5 分で終了。4 分半以降は navigate_to を呼ばない。"
                     f"2 分までは部長が主張を維持する。時間・急ぎの話を部長に向けて書かない)" if getattr(self, "_session_t0", None) is not None
                     else "\n\n【経過時間】対話開始前")
        except Exception:  # noqa: BLE001
            clock = ""
        if getattr(self, "_persona_talk_first", False):
            clock += "\n\n【いまの話し方】歩行より会話を優先する。navigate_to は部長が明示的に頼んだ時だけ。"
        nav = ""
        if getattr(self, "_nav_active", False):
            nav = (f"\n【移動中】いま「{getattr(self, '_nav_dest_label', '') or '目的地'}」へ歩行中。"
                   "到着まで身振り(select_motion/point_at)は使えない。部長が「止まって」「待って」と"
                   "言った場合だけ walk_command(stop)。それ以外は新しい移動を出さない。")
        return (base.system_prompt(self.motions) + phase_txt + LIVE_BACKEND_RULES + VOICE_SIDE_NOTE + clock + self._expression_note()
                + "\n\n【現在の空間状態】" + (spatial or "不明") + nav
                + "\n\n【出力】部長の直近の発話に体の動きが必要ならツールを呼ぶ。不要なら何も呼ばず、"
                  "店長がこの後話す中身を 1〜2 文で書く(話す中身が無ければ空)。")

    def _expression_note(self) -> str:
        try:
            from evaluation.live_coach import expression_text  # noqa: PLC0415
            est = getattr(getattr(self, "pose_sub", None), "_estimator", None)
            items = est.emotions_since(time.time() - 20.0) if hasattr(est, "emotions_since") else []
            text = expression_text(items)
        except Exception:  # noqa: BLE001
            return ""
        return f"\n\n【部長の表情】{text}" if text else ""

    def _responses_call(self, instructions: str, inputs: list, tools: list = None, model: str = None) -> dict:
        """Blocking call to POST /v1/responses (run in a thread)."""
        import urllib.request  # noqa: PLC0415
        body = {"model": model or LIVE_BACKEND_MODEL, "instructions": instructions, "input": inputs,
                "tools": self._session_tools if tools is None else tools, "tool_choice": "auto",
                "parallel_tool_calls": False}
        if LIVE_BACKEND_EFFORT:
            body["reasoning"] = {"effort": LIVE_BACKEND_EFFORT}
        req = urllib.request.Request("https://api.openai.com/v1/responses",
                                     data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                                     headers={"Authorization": f"Bearer {base.OPENAI_API_KEY}",
                                              "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=40) as r:
            return json.loads(r.read().decode("utf-8"))

    async def _supervise(self, user_text: str) -> None:
        """One user turn → own backend decides tools → execute via the base handler →
        result text goes to the voice as commentary. Runs regardless of whether the
        voice model delegated (it often does not for casual phrasing)."""
        if LIVE_DELEGATION != "client" or self._sup_busy:
            return
        if getattr(self, "_opening_left", 0) > 0:
            self._opening_left -= 1
            return
        if getattr(self, "_closing_stage", 0) > 0:
            return
        self._sup_busy = True
        t0 = time.monotonic()
        try:
            inputs = [{"role": {"user": "user", "robot": "assistant"}.get(r, "developer"), "content": txt}
                      for r, txt in self._history[-LIVE_HISTORY_TURNS:]]
            instr = self._supervisor_instructions()
            n_calls = 0
            rounds = 0
            texts = []
            # Results go back as function_call_output and the backend is asked again, up to
            # LIVE_SUP_MAX_ROUNDS, until it stops calling tools. A walk ends the turn: no gesture
            # plays while walking, and the voice already has the walk's result.
            rest = [t for t in self._session_tools if t.get("name") != "navigate_to"]
            res = await self._walk_first(instr, inputs, rest)
            while True:
                calls = []
                for item in res.get("output", []):
                    if item.get("type") == "function_call":
                        n_calls += 1
                        fname = item.get("name", "")
                        args = item.get("arguments", "{}")
                        call_id = item.get("call_id", "")
                        print(f"[Live] 監視 → {fname}({args[:80]})  (巡{rounds + 1})", flush=True)
                        self.session_log.log("supervisor_call", name=fname, arguments=args,
                                             round=rounds + 1)
                        self._handle_function_call_args({"type": "response.function_call_arguments.done",
                                                         "name": fname, "arguments": args,
                                                         "call_id": call_id})
                        self._history.append(("robot", f"（実行済みの動作: {fname} {args[:120]}）"))
                        if fname == "look_around":
                            output = "周囲確認を開始しました（結果は後で届きます）。"
                            asyncio.create_task(self._submit_scene_analysis(call_id))
                        else:
                            output = self._function_result_output(fname)
                            voice_out = output.split("（現在の空間状態")[0].strip() or output
                            if fname in _GESTURE_TOOLS:
                                if self._deleg_pending:
                                    await self._thinking("そのまま会話を続けてください。", kind="監視の返答", deleg=True)
                            else:
                                asyncio.create_task(self._submit_function_result(call_id, fname, voice_out))
                        calls.append((item, output))
                    elif item.get("type") == "message":
                        for c in item.get("content", []):
                            if c.get("type") == "output_text" and c.get("text", "").strip():
                                texts.append(c["text"].strip())
                rounds += 1
                if not calls or rounds >= LIVE_SUP_MAX_ROUNDS or self._nav_active:
                    break
                for item, output in calls:
                    inputs.append({"type": "function_call", "call_id": item.get("call_id", ""),
                                   "name": item.get("name", ""), "arguments": item.get("arguments", "{}")})
                    inputs.append({"type": "function_call_output", "call_id": item.get("call_id", ""),
                                   "output": output})
                res = await asyncio.to_thread(self._responses_call, instr + NO_WALK_RULE, inputs, rest)
            self._sup_turns += 1
            dt = time.monotonic() - t0
            print(f"[Live] 監視 ターン{self._sup_turns}: ツール{n_calls}件 文{len(texts)}件 "
                  f"{rounds}巡 {dt:.1f}s", flush=True)
            self.session_log.log("supervisor", turn=self._sup_turns, calls=n_calls, rounds=rounds,
                                 text=" ".join(texts)[:200], latency_s=round(dt, 2))
            closing = (getattr(self, "_session_t0", None) is not None
                       and self._elapsed_s() >= LIVE_CLOSING_SPOKEN_S)
            if texts and n_calls == 0 and closing and not self._waiting_for_answer():
                await self._commentary(" ".join(texts), kind="監視の締め")
            elif texts:
                await self._thinking("（店長の頭の中: " + " ".join(texts) + "）", kind="監視の補足")
            elif n_calls == 0 and self._deleg_pending:
                # the voice delegated and is waiting; tell it nothing physical is needed
                await self._thinking("体の動作は不要です。そのまま会話を続けてください。", kind="監視の返答", deleg=True)
        except Exception as e:  # noqa: BLE001
            print(f"[Live] 監視の失敗(対話は続きます): {type(e).__name__}: {str(e)[:120]}", flush=True)
        finally:
            self._sup_busy = False

    def _user_place(self) -> Optional[str]:
        """部長が自分で動いて店長から離れた時だけ、部長に一番近い名前付きの場所。行き先は限らない。
        離れているだけでは歩かない (12:30 の回: 動いていない部長に 4 回歩いた)。基準の位置は対話の開始と
        店長が歩いた後に置き直し、そこから USER_MOVED_M 動いた時だけ「動いた」とする。"""
        ps, nav = getattr(self, "pose_sub", None), getattr(self, "navigator", None)
        ux, uy = getattr(ps, "user_x", None), getattr(ps, "user_y", None)
        if ux is None or uy is None or nav is None or getattr(self, "_nav_active", False):
            return None
        age = getattr(ps, "user_age", None)
        if age is not None and age > USER_FRESH_S:
            return None
        n = getattr(self, "_nav_count", 0)
        if getattr(self, "_user_anchor", None) is None or n != self._anchor_nav:
            self._user_anchor, self._anchor_nav = (ux, uy), n
            return None
        if math.hypot(ux - self._user_anchor[0], uy - self._user_anchor[1]) < USER_MOVED_M:
            return None
        rx, ry = nav.world_pos
        if math.hypot(ux - rx, uy - ry) < USER_AWAY_M:
            return None
        loc, (x, y) = min(base._NAMED_LOCATIONS.items(), key=lambda kv: math.hypot(ux - kv[1][0], uy - kv[1][1]))
        return loc if math.hypot(rx - x, ry - y) >= USER_AWAY_M else None

    def _user_place_note(self) -> str:
        """歩行の判断へ渡す一文。部長がそばにいれば空。"""
        loc = self._user_place()
        return f"【部長の位置】部長は今{base._LOCATION_LABELS.get(loc, loc)} ({loc}) の近くにいて、店長から離れています。" if loc else ""

    def _waiting_for_answer(self) -> bool:
        """店長の最後の発話が問いかけで、部長の最後の発話が相づちだけなら True (返事はまだ無い)。"""
        robot = next((t for r, t in reversed(self._history) if r == "robot" and not t.startswith("（")), "")
        user = next((t for r, t in reversed(self._history) if r == "user"), "")
        return bool(QUESTION_RE.search(robot)) and bool(AIZUCHI_RE.match(user))

    def _walk_call(self, inputs: list, extra: str = "") -> dict:
        walk = [t for t in self._session_tools if t.get("name") == "navigate_to"]
        note = self._user_place_note()
        inputs = inputs[-WALK_HISTORY_TURNS:] + ([{"role": "developer", "content": note}] if note else [])
        return self._responses_call(WALK_ONLY_INSTR + extra, inputs, walk, WALK_MODEL)

    async def _early_walk(self, text: str) -> None:
        """ターンの確定を待たず、途中までの発話で歩行を確認する。歩かないなら何もしない。"""
        t0 = time.monotonic()
        try:
            inputs = [{"role": {"user": "user", "robot": "assistant"}.get(r, "developer"), "content": txt}
                      for r, txt in self._history[-WALK_HISTORY_TURNS:]] + [{"role": "user", "content": text}]
            res = await asyncio.to_thread(self._walk_call, inputs, EARLY_WALK_NOTE)
            calls = [i for i in res.get("output", []) if i.get("type") == "function_call"]
            self.session_log.log("early_walk", text=text[:60], walk=bool(calls), latency_s=round(time.monotonic() - t0, 2))
            if not calls or self._nav_active:
                return
            item = calls[0]
            args, call_id = item.get("arguments", "{}"), item.get("call_id", "")
            self._nav_request_ts = time.time()      # 歩行ゲートは確定後の発話で依頼を見るので、ここで立てる
            self._handle_function_call_args({"type": "response.function_call_arguments.done",
                                             "name": "navigate_to", "arguments": args, "call_id": call_id})
            self._history.append(("robot", f"（実行済みの動作: navigate_to {args[:120]}）"))
            output = self._function_result_output("navigate_to")
            asyncio.create_task(self._submit_function_result(
                call_id, "navigate_to", output.split("（現在の空間状態")[0].strip() or output))
        except Exception as e:  # noqa: BLE001
            print(f"[Live] 確定前の歩行確認に失敗: {type(e).__name__}: {str(e)[:120]}", flush=True)

    async def _walk_first(self, instr: str, inputs: list, rest: list) -> dict:
        """歩行の確認と身振りの判断を同時に呼び、歩行の答えが出てから分岐する。歩行の呼び出しが
        失敗しても身振りと会話は止めない。"""
        if self._nav_active:         # 確定前の確認で歩き出している
            return await asyncio.to_thread(self._responses_call, instr + NO_WALK_RULE, inputs, rest)
        walk_res, res = await asyncio.gather(
            asyncio.to_thread(self._walk_call, inputs),
            asyncio.to_thread(self._responses_call, instr + NO_WALK_RULE, inputs, rest),
            return_exceptions=True)
        if isinstance(walk_res, Exception):
            print(f"[Live] 歩行の確認に失敗: {type(walk_res).__name__}: {str(walk_res)[:120]}", flush=True)
        elif not self._nav_active and any(i.get("type") == "function_call" for i in walk_res.get("output", [])):
            return walk_res
        if isinstance(res, Exception):
            raise res
        return res

    # ── mic: full duplex, no gate; client-side barge-in on top ────────
    async def _submit_scene_analysis(self, call_id: str):
        if LIVE_DELEGATION != "client":
            return await super()._submit_scene_analysis(call_id)
        desc = await self._analyze_scene()
        spatial = self._spatial_summary()
        print(f"\n[Vision] {spatial} カメラ映像の特記: {desc}", flush=True)
        self._history.append(("system", f"（周囲確認の結果: {spatial} カメラ映像の特記: {desc}）"))
        await self._thinking(f"（周囲確認の結果・カメラ映像の特記: {desc}）", kind="周囲確認")

    async def stream_mic(self):
        """Every mic frame goes to GPT-Live (the model handles turn-taking). In
        addition, while the robot's audio is playing, the same energy test as the
        Realtime path runs on the mic; when it fires, playback is cut locally at
        once (buffer cleared, incoming audio muted until the next response) because
        the model's own stop arrives late over a slow link.
        """
        while True:
            pcm = await self._audio.read_mic()
            if not self._qual_input_ok() or getattr(self, "_closing_mic_off", False):
                continue                       # 予選: 対話時間外の部長の声は送らない。〆を送った後も送らない
            await self._send({"type": "input_audio_buffer.append",
                              "audio": base64.b64encode(pcm).decode()})
            self._rec("mic", pcm)
            if self._pcm_rms(pcm) > MIC_TALK_RMS:
                self._mic_talk_t = time.monotonic()
            if not LIVE_BARGE:
                continue
            now = time.monotonic()
            speaking = now < self._speaking_until
            if not speaking:
                self._barge_loud_ms = 0.0
                self._barge_quiet_ms = 0.0
                continue
            frame_ms = len(pcm) / 2 / base.SAMPLE_RATE * 1000.0
            rms = self._pcm_rms(pcm)
            thr = max(LIVE_BARGE_RMS_MIN, base.BARGE_RATIO * self._echo_rms)
            if LIVE_BARGE_LOG_S > 0 and now - self._barge_log_t >= LIVE_BARGE_LOG_S:
                # evidence line for missed interruptions (08:24 session: the 81.6 s
                # interruption produced no [割込]; the numbers were not logged)
                self._barge_log_t = now
                print(f"[割込監視] mic_rms={rms:.0f} 閾値={thr:.0f} echo={self._echo_rms:.0f} "
                      f"loud={self._barge_loud_ms:.0f}ms", flush=True)
            if rms > thr and self._echo_rms > 0.0:
                self._barge_loud_ms += frame_ms
                self._barge_quiet_ms = 0.0
                if self._barge_loud_ms >= LIVE_BARGE_MIN_MS and not self._barge_wait:
                    self._mute_until = now + LIVE_BARGE_MUTE_MAX_MS / 1000.0
                    self._barge_wait = True
                    self._barge_heard_user = False
                    self._barge_t = now
                    await self._on_barge_in(rms, thr)      # clears _abuf, logs [割込]
                continue
            if self._barge_loud_ms > 0.0:
                self._barge_quiet_ms += frame_ms
                if self._barge_quiet_ms < base.BARGE_HANGOVER_MS:
                    continue
                self._barge_loud_ms = 0.0
                self._barge_quiet_ms = 0.0
            self._echo_rms = rms if self._echo_rms <= 0.0 else 0.9 * self._echo_rms + 0.1 * rms

    async def play_audio(self):
        """As the base, plus: track whether the chunk being played is speech (RMS)
        so the mic-side barge-in test only runs while the robot is audibly talking
        — GPT-Live streams silence too, so 'buffer non-empty' means nothing."""
        while True:
            if self._abuf and not self._qual_output_ok():
                self._abuf = bytearray()       # 予選: 対話時間外の音声は捨てる
                await asyncio.sleep(0.05)
                continue
            if self._abuf:
                max_bytes = int(base.SAMPLE_RATE * 2 * LIVE_PLAY_MAX_MS / 1000)
                if 0 < max_bytes < len(self._abuf):     # 再生の上限: 古い方から捨てる
                    drop = (len(self._abuf) - max_bytes) & ~1      # 16 bit の境目を崩さない
                    del self._abuf[:drop]
                    self._play_dropped_ms += drop / (base.SAMPLE_RATE * 2) * 1000
                    now = time.monotonic()
                    if now - self._play_drop_log > 5.0:
                        self._play_drop_log = now
                        print(f"[Live] 再生遅延を詰めました: 累計 {self._play_dropped_ms:.0f} ms 破棄"
                              f"(上限 {LIVE_PLAY_MAX_MS} ms)", flush=True)
                chunk = bytes(self._abuf[:4096])
                self._abuf = self._abuf[4096:]
                if self._pcm_rms(chunk) > LIVE_OUT_RMS_MIN:
                    self._speaking_until = time.monotonic() + base.ECHO_GATE_COOLDOWN_S
                self._played_bytes += len(chunk)
                self._quiet_bytes = self._quiet_bytes + len(chunk) if self._pcm_rms(chunk) < 10 else 0
                if LIVE_SILENCE_KEEP_S > 0 and self._quiet_bytes > LIVE_SILENCE_KEEP_S * base.SAMPLE_RATE * 2:
                    await asyncio.sleep(0)
                    continue
                await self._audio.write_speaker(chunk)
            else:
                await asyncio.sleep(0.01)

    # ── barge-in (client side; GPT-Live has no cancel) ────────────────
    def _barge_unmute_check(self, now: float, src: str = "") -> None:
        """Decide whether the post-barge-in mute ends now. Ends when (a) the
        user's interruption has been transcribed and the output stream paused
        for ROBOT_QUIET_S (= the model starts a new response), (b) no user
        transcript arrived within LIVE_BARGE_FALSE_MS (false trigger), or
        (c) LIVE_BARGE_MUTE_MAX_MS passed."""
        gap = now - max(self._audio_last, self._out_last)
        why = ""
        if self._barge_heard_user and gap >= ROBOT_QUIET_S:
            why = f"新しい応答({src}, 無音 {gap:.1f}s)"
        elif not self._barge_heard_user and now - self._barge_t >= LIVE_BARGE_FALSE_MS / 1000.0:
            why = "文字起こしなし(誤検出とみなす)"
        elif now >= self._mute_until:
            why = "上限時間"
        if why:
            self._barge_wait = False
            self._mute_until = 0.0
            print(f"[割込] 再生再開: {why}", flush=True)
            self.session_log.log("barge_in_resume", reason=why,
                                 muted_ms=int((now - self._barge_t) * 1000))

    async def _on_barge_in(self, rms: float = 0.0, thr: float = 0.0,
                           source: str = "energy") -> None:
        """As the base (buffer cleared, [割込] logged, motion queue dropped;
        response.cancel / truncate are dropped by _send), plus: the part of the
        robot's sentence that was actually played is logged and put in the
        supervisor history with a mark, and the voice is told through the
        thinking channel that it was interrupted.
        """
        await super()._on_barge_in(rms, thr, source)
        cut = self._g1_text_buf.strip()
        if cut:
            print(f"\n🤖 G1: {cut} 〔部長の割り込みで中断〕", flush=True)
            self.session_log.robot(cut + "〔割り込みで中断〕")
            self._history.append(("robot", cut + "（部長に遮られてここで中断）"))
            self._g1_logged = True
        self._g1_text_buf = ""
        asyncio.create_task(self._thinking(
            "部長が話し始めたので、直前の発話は途中で止まりました。続きを話さず、"
            "部長の言葉に短く答えてください。", kind="割込通知"))

    # ── turn segmentation (GPT-Live has no turn events) ───────────────
    async def _qual_on_reset(self, seq: int, reset_t=None) -> None:
        """システムリセット: 基底の初期化に加え、監視者の履歴・保留通知・開いているターンを捨てる。"""
        await super()._qual_on_reset(seq, reset_t)
        for w, i in self._rec_w.values():
            w.close()
            i.close()
        self._rec_w.clear()
        self._history.clear()
        self._in_tx = ""
        self._g1_text_buf = ""
        self._mute_until = 0.0
        self._barge_wait = False
        self._wait_first_user = True
        self._opening_left, self._user_anchor, self._closing_stage = 2, None, 0
        self._closing_mic_off = False
        self._closing_t = None
        self._closing_draft, self._closing_draft_started = "", False
        self._closing_seq = getattr(self, "_closing_seq", 0) + 1       # 前の対話の候補が遅れて届いても使わない
        self._watch_restarts, self._watch_noted, self._watch_user_closed = 0, set(), 0.0
        self._point_turns = 0       # 体を回す指さしの回数は対話ごとに数える
        self._watch_reconnects = 0
        print(f"[Live] 予選リセット #{seq}: 監視者の履歴を消去、部長の最初の発話まで発話しない", flush=True)
        if LIVE_RESET_RECONNECT and LIVE_WATCH and getattr(self, "_ws", None) is not None:
            await self._restart_live(f"システムリセット #{seq}", fresh=True)

    def _qual_output_ok(self) -> bool:
        return getattr(self, "_closing_stage", 0) < 2 and super()._qual_output_ok()

    @staticmethod
    def _closing_est(text: str) -> float:
        """〆を送ってから話し終わるまでの見積もり [秒]。"""
        return CLOSING_VOICE_LEAD_S + len(text) * CLOSING_SEC_PER_CHAR

    def _write_closing(self) -> str:
        """制御部に〆の台詞を 1 つ書かせる (スレッドで呼ぶ)。失敗は呼び出し側へ投げる。"""
        inputs = [{"role": {"user": "user", "robot": "assistant"}.get(r, "developer"), "content": txt}
                  for r, txt in self._history[-LIVE_HISTORY_TURNS:]]
        res = self._responses_call(self._supervisor_instructions() + CLOSING_RULE, inputs, [])
        return " ".join(c.get("text", "").strip() for i in res.get("output", []) if i.get("type") == "message"
                        for c in i.get("content", []) if c.get("type") == "output_text").strip()

    async def _closing_draft_task(self) -> None:
        seq, started = self._closing_seq, time.monotonic()
        try:
            text = await asyncio.to_thread(self._write_closing)
        except Exception as e:  # noqa: BLE001
            text = ""
            print(f"[Live] 〆の候補を作れません: {type(e).__name__}: {str(e)[:120]}", flush=True)
        if seq != self._closing_seq:        # 作る間にシステムリセットが来た: 次の対話には使わない
            return
        self._closing_draft = text
        self.session_log.log("closing_draft", text=text[:200], latency_s=round(time.monotonic() - started, 2))

    async def _closing_line(self) -> None:
        self._closing_stage = 1
        self._closing_t = None      # 〆を送り終えるまで「話し終えた」と判定させない (下で送信後の時刻を入れる)
        started = time.monotonic()
        try:
            draft = getattr(self, "_closing_draft", "")
            limit = None
            if draft and CLOSING_END_S > 0:
                limit = CLOSING_END_S - self._closing_est(draft) - self._elapsed_s()
            text, err = "", ""
            if limit is None or limit > 0:
                try:
                    call = asyncio.to_thread(self._write_closing)
                    text = await (call if limit is None else asyncio.wait_for(call, timeout=limit))
                except asyncio.TimeoutError as e:  # 3.11+: urlopen's own timeout (TimeoutError) also lands here, with limit None
                    err = (f"{type(e).__name__}: {str(e)[:120]}" if limit is None
                           else f"候補を送る時刻までに届かない ({limit:.1f} 秒で打ち切り)")
                except Exception as e:  # noqa: BLE001
                    err = f"{type(e).__name__}: {str(e)[:120]}"
            else:
                err = "候補を送る時刻を過ぎている"
            used = "final"
            if draft and (not text or (CLOSING_END_S > 0
                                       and self._elapsed_s() + self._closing_est(text) > CLOSING_END_S)):
                if text and not err:
                    err = "本番の〆は話し終わりが終わりの時刻を過ぎる長さ"
                text, used = draft, "draft"
            if err:
                print(f"[Live] 〆: {err} — {'候補を使います' if used == 'draft' else '何も言いません'}", flush=True)
            self.session_log.log("closing_line", text=text[:200], latency_s=round(time.monotonic() - started, 2),
                                 used=used if text else "none", err=err[:120])
            if text:
                est = self._closing_est(text)
                wait = CLOSING_END_S - est - self._elapsed_s()
                if CLOSING_END_S > 0 and wait > 0:
                    await asyncio.sleep(wait)
                if self._closing_stage != 1:        # 待つ間にシステムリセットが来た
                    return
                self.session_log.log("closing_send", elapsed_s=round(self._elapsed_s(), 1), est_s=round(est, 1), chars=len(text))
                if await self._commentary(text, kind="〆") and CLOSING_END_S > 0 and CLOSING_MIC_OFF:
                    self._closing_mic_off = True
        except Exception as e:  # noqa: BLE001
            print(f"[Live] 〆の台詞を作れません: {type(e).__name__}: {str(e)[:120]}", flush=True)
        self._closing_t = time.monotonic()

    async def _turn_watchdog(self):
        while True:
            await asyncio.sleep(0.2)
            try:
                await self._watchdog_tick()
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001
                print(f"[監視] 見張りの処理で例外(続けます): {type(e).__name__}: {str(e)[:120]}", flush=True)

    def _voice_stuck(self, now: float) -> bool:
        return bool(LIVE_WATCH and self._watch_user_closed and not self._restarting
                    and self._out_last < self._watch_user_closed and not self._wait_first_user
                    and not self._in_tx
                    and self._qual_input_ok() and now - self._watch_user_closed > LIVE_STUCK_S)

    async def _watchdog_tick(self):
        now = time.monotonic()
        try:
            self._place_point_tick(now)
        except Exception as e:  # noqa: BLE001
            if "place_point" not in self._warned:
                self._warned.add("place_point")
                print(f"[監視] 指さしの段取りで例外(以後は表示しません): {type(e).__name__}: {str(e)[:120]}", flush=True)
        if (self._closing_stage == 0 and CLOSING_DRAFT_S > 0 and not self._closing_draft_started
                and getattr(self, "_session_t0", None) is not None and self._qual_state == "active"
                and CLOSING_DRAFT_S <= self._elapsed_s() < CLOSING_LINE_S):
            self._closing_draft_started = True
            asyncio.create_task(self._closing_draft_task())
        if (self._closing_stage == 0 and CLOSING_LINE_S > 0 and getattr(self, "_session_t0", None) is not None
                and self._qual_state == "active" and self._elapsed_s() >= CLOSING_LINE_S):
            asyncio.create_task(self._closing_line())
        elif (self._closing_stage == 1 and getattr(self, "_closing_t", None) and now - self._closing_t > 3.0
                and not self._robot_talking and now - self._out_last > ROBOT_QUIET_S):
            self._closing_stage = 2       # 〆を話し終えた。以後の音声は送らない
            self.session_log.log("closing_done", elapsed_s=round(self._elapsed_s(), 1))
        if (self._in_tx and not self._walk_checked and not self._nav_active and not self._wait_first_user
                and (EARLY_REQUEST_RE.search(self._in_tx)
                     or (now - self._in_last > WALK_QUIET_S and EARLY_WALK_RE.search(self._in_tx)))):
            self._walk_checked = True
            asyncio.create_task(self._early_walk(self._in_tx.strip()))
        if self._in_tx and now - self._in_last > USER_QUIET_S:
            await self._close_user_turn()
        if self._robot_talking and now - self._out_last > ROBOT_QUIET_S:
            await self._close_robot_turn()
        closed = self._watch_user_closed
        if (THINK_AFTER_S > 0 and closed and self._think_turn != closed and not self._wait_first_user
                and not self._in_tx
                and self._qual_input_ok() and now - self._think_t >= THINK_GAP_S):
            if self._out_last < closed and now - closed > THINK_AFTER_S:
                self._think(closed, f"部長のターンの後 {now - closed:.1f} 秒声が出ない")
            elif self._robot_talking and self._g1_text_buf.lstrip().startswith(_THINK_OPENERS):
                self._think(closed, f"「{self._g1_text_buf.strip()[:8]}」で話し始めた")
        if self._voice_stuck(now) and not self._closing_stage:      # 〆を待つ間・話す間は張り直さない
            self._watch_user_closed = 0.0
            asyncio.create_task(self._restart_live(
                f"部長の発話の後 {LIVE_STUCK_S:.0f} 秒、声が出ない"))
        await self._walk_talk_tick(now)

    def _rec(self, kind: str, pcm: bytes) -> None:
        if not LIVE_REC:
            return
        rec = self._rec_w.get(kind)
        if rec is None:
            os.makedirs(LIVE_REC_DIR, exist_ok=True)
            name = f"{time.strftime('%Y%m%d_%H%M%S')}_{kind}.wav"
            w = wave.open(os.path.join(LIVE_REC_DIR, name), "wb")
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(base.SAMPLE_RATE)
            # 声は実時間より速く届くので、wav の位置は時刻にならない。受け取った時刻を .idx に残す。
            rec = self._rec_w[kind] = (w, open(os.path.join(LIVE_REC_DIR, name[:-4] + ".idx"), "w", buffering=1))
            self.session_log.log("live_rec", kind=kind, file=name)
        rec[0].writeframes(pcm)
        rec[1].write(f"{time.time():.3f} {len(pcm)}\n")

    async def _walk_talk_tick(self, now: float) -> None:
        await self._walk_follow_tick(now)
        if (WALK_TALK_S <= 0 or not self._nav_active or self._in_tx or self._robot_talking or getattr(self, "_closing_stage", 0)
                or self._wait_first_user or self._restarting or not self._qual_input_ok()
                or now - max(self._in_last, self._out_last, self._walk_cue_t) <= WALK_TALK_S):
            return
        self._walk_cue_t = now
        self.session_log.log("walk_talk_cue", kind="silence", elapsed_s=round(self._elapsed_s(), 1))
        await self._commentary(WALK_TALK_CUE, kind="歩行中の促し")

    def _place_in_speech(self, text: str) -> list:
        """店長の発話に出た名前付きの場所の id (出た順)。長い名前を先に当てる。"""
        names = {base._LOCATION_LABELS.get(k, k): k for k in base._NAMED_LOCATIONS}
        names.update({"丸テーブル": "round_table", "入口": "entrance", "入り口": "entrance"})
        hits = []
        for name in sorted(names, key=len, reverse=True):
            i = text.find(name)
            if i >= 0 and names[name] in base._NAMED_LOCATIONS and not any(a <= i < b for a, b, _ in hits):
                hits.append((i, i + len(name), names[name]))
        return [k for _, _, k in sorted(hits)]

    def _place_point_tick(self, now: float) -> None:
        if not PLACE_POINT:
            return
        text = self._g1_text_buf
        seen = getattr(self, "_point_scan", 0)
        if len(text) < seen:
            seen = 0
        self._point_scan = len(text)
        new = text[max(0, seen - 8):]         # 名前が 2 つの断片にまたがっても当たるように少し戻る
        if not new or self._nav_active or self._reacquiring or self._in_tx or self._closing_stage:
            return
        if self._qual_waiting():
            return
        last = getattr(self, "_point_last", {})
        for loc in self._place_in_speech(new):
            if now - last.get(loc, -1e9) >= PLACE_POINT_GAP_S:
                last[loc] = now
                self._point_last = last
                self.motion_queue.submit(lambda loc=loc: self._point_job(loc))
                return

    def _point_job(self, loc: str) -> None:
        got = self._motion_lock.acquire(blocking=False)
        if not got:
            return
        try:
            m = self.motions.get("point_forward")
            if m is None or self._nav_active or self.navigator is None:
                return
            rx, ry = self.navigator.world_pos
            lx, ly = base._NAMED_LOCATIONS[loc]
            yaw = float(base.adapter.robot().position()["yaw_deg"])
            target = math.degrees(base.adapter.venue.heading(ly - ry, lx - rx))
            delta = (target - yaw + 180.0) % 360.0 - 180.0
            dist = math.hypot(lx - rx, ly - ry)
            nearest = min(base._NAMED_LOCATIONS, key=lambda k: math.hypot(base._NAMED_LOCATIONS[k][0] - rx,
                                                                          base._NAMED_LOCATIONS[k][1] - ry))
            here = dist < 0.5 or (dist <= base.adapter.ARRIVE_R and nearest == loc)
            if abs(delta) > PLACE_POINT_MAX_TURN_DEG or here:
                self.session_log.log("place_point", location=loc, delta_deg=round(delta), done=False,
                                     reason="here" if here else "turn")
                return
            turned = abs(delta) > PLACE_POINT_FRONT_DEG
            if turned and 0 < PLACE_POINT_MAX_TURNS <= getattr(self, "_point_turns", 0):
                self.session_log.log("place_point", location=loc, delta_deg=round(delta), done=False, reason="limit")
                return
            if turned:
                self._point_turns = getattr(self, "_point_turns", 0) + 1
            t0 = time.monotonic()
            home = yaw
            seen = getattr(self, "_last_seen_bearing", None)
            if seen is not None and time.time() - getattr(self, "_last_seen_ts", 0.0) < POINT_HOME_FRESH_S:
                home = float(seen)
            if turned:
                self._pointing = True       # 回っている間は見失いを数えず、写った人を部長として覚えない
                self.navigator.face_direction(target, step_deg=360.0)
            if self._nav_active:
                return                      # 歩き出した: 到着の時に部長へ向く
            if not self._in_tx:             # 部長が話し始めたら指さしの身振りは省き、戻るだけにする
                self.player.wait(timeout=5.0)
                self.player.play_once(m, force=True)
                while self.player.is_playing():
                    time.sleep(0.05)
            found = None
            if turned:
                self.navigator.face_direction(home, step_deg=360.0)
                self._pointing = False
                self._lost_since = None
                self._point_return = (home, time.time())   # 見失いの判定を ROBOT_POINT_LOST_S に切り替える
                found = self._center_on_boss(wait_s=POINT_RETURN_WAIT_S)
                if not found and not self._nav_active:
                    self._point_search(home, first_look=False)
                    found = self._point_return is None
                if found:
                    self._point_return = None
            self.session_log.log("place_point", location=loc, delta_deg=round(delta), done=True,
                                 turn_s=round(time.monotonic() - t0, 1), home_deg=round(home), boss_found=found)
        except Exception as e:  # noqa: BLE001
            print(f"[指さし] 失敗: {type(e).__name__}: {str(e)[:100]}", flush=True)
        finally:
            self._pointing = False
            self._motion_lock.release()

    async def _walk_follow_tick(self, now: float) -> None:
        if not self._nav_active or getattr(self, "_nav_dest_xy", None) is None or getattr(self, "_closing_stage", 0):
            self._follow_t0 = None
            return
        ps = getattr(self, "pose_sub", None)
        ux, uy = getattr(ps, "user_x", None), getattr(ps, "user_y", None)
        age = getattr(ps, "user_age", None)
        if ux is None or uy is None or (age is not None and age > USER_FRESH_S):
            return                          # 部長の位置が古い時は「来ていない」と決めない
        vm = base.adapter.venue
        d = math.hypot((ux - self._nav_dest_xy[0]) * vm.M_X, (uy - self._nav_dest_xy[1]) * vm.M_Y)   # 実寸 (m)
        if getattr(self, "_follow_t0", None) is None:
            self._follow_t0, self._follow_d0, self._follow_cued = now, d, False
            self._follow_p0 = (ux, uy)
        elif not self._follow_cued and now - self._follow_t0 >= FOLLOW_CHECK_S:
            self._follow_cued = True
            moved = math.hypot((ux - self._follow_p0[0]) * vm.M_X, (uy - self._follow_p0[1]) * vm.M_Y)
            if d > FOLLOW_NEAR_M and d > self._follow_d0 - 0.5 and moved < 0.5:
                self.session_log.log("walk_talk_cue", kind="not_following", elapsed_s=round(self._elapsed_s(), 1))
                await self._commentary(FOLLOW_CUE, kind="部長が来ていない")

    def _on_nav_replan(self, d: dict) -> None:
        """歩行スレッドから呼ばれる。部長が進路に来て足を止めたことを声に伝える。"""
        if WALK_TALK_S <= 0 or self._main_loop is None or self._ws is None or getattr(self, "_closing_stage", 0):
            return
        if "drift_m" in d:   # 旋回のずれの引き直しは部長に関係ないので声には伝えない
            return
        self._walk_cue_t = time.monotonic()
        self.session_log.log("walk_talk_cue", kind="replan", elapsed_s=round(self._elapsed_s(), 1))
        asyncio.run_coroutine_threadsafe(self._commentary(WALK_REPLAN_CUE, kind="経路の引き直し"),
                                         self._main_loop)

    def _think(self, turn: float, why: str) -> None:
        self._think_turn, self._think_t = turn, time.monotonic()
        m = self.motions.get(THINK_MOTION)
        searching = self._reacquiring and not base.TURN_WITH_GESTURE
        if m is None or self._nav_active or searching:
            print(f"[考え込む] 見送り({why}): {'動作が無い' if m is None else '歩行中/探索中'}", flush=True)
            return
        print(f"[考え込む] {THINK_MOTION} ({why})", flush=True)
        self.session_log.log("think_gesture", reason=why, elapsed_s=round(self._elapsed_s(), 1))

        def _play():
            if (self._nav_active or (self._reacquiring and not base.TURN_WITH_GESTURE)
                    or not self._motion_lock.acquire(blocking=False)):
                self.session_log.motion_skipped(THINK_MOTION)
                return
            try:
                self.player.play_once(m, force=False)
                self.session_log.motion(THINK_MOTION, m["desc"])
                while self.player.is_playing():
                    time.sleep(0.05)
            finally:
                self._motion_lock.release()
        self.motion_queue.submit(_play)

    async def _close_user_turn(self):
        tr, self._in_tx = self._in_tx.strip(), ""
        self._walk_checked = False
        if tr and self._wait_first_user:
            # cough / filler / mis-pickup before 部長's first words: not a turn at all
            print(f"[Live] 部長の最初の発話ではないと判断して捨てる: {tr}", flush=True)
        elif tr:
            await self._on_user_transcript(tr, None)
            self._history.append(("user", tr))
            self._watch_user_closed = time.monotonic()
            asyncio.create_task(self._supervise(tr))

    async def _close_robot_turn(self):
        self._robot_talking = False
        if self._g1_text_buf:
            print(f"\n🤖 G1: {self._g1_text_buf}", flush=True)
            self.session_log.robot(self._g1_text_buf)
            self._history.append(("robot", self._g1_text_buf))
            self._g1_logged = True
            if LIVE_WATCH:
                self._watch_robot_text(self._g1_text_buf)
        self._g1_text_buf = ""
        self._resp_active = False
        if self._coach is not None:
            asyncio.create_task(self._coach_after_turn())

    def _watch_robot_text(self, text: str) -> None:
        """店長の 1 ターンの文を見て、部長の台詞と同じ文の繰り返しを拾う。"""
        if _BUCHOU_LINE_RE.search(text):
            if self._history and self._history[-1] == ("robot", text):
                self._history.pop()          # 張り直した声に、部長の台詞を会話として渡さない
            asyncio.create_task(self._restart_live(f"部長の台詞を言った: {text[:30]}"))
            return
        said = [s for r, t in self._history if r == "robot" for s in _sentences(t)]
        for s in set(_sentences(text)):
            n = said.count(s)
            if n >= 3 and s in self._watch_noted:
                asyncio.create_task(self._restart_live(f"注意の後も同じ文を繰り返した: {s[:30]}"))
                return
            if n >= 3:
                self._watch_noted.add(s)
                print(f"[監視] 同じ文を {n} 回: {s[:30]} — 注意を送ります", flush=True)
                self.session_log.log("live_watch", kind="repeat_note", sentence=s[:60], count=n)
                asyncio.create_task(self._thinking(
                    f"（システム通知: 「{s[:40]}」を何度も言っています。同じ言い回しを繰り返さず、"
                    f"部長の直前の言葉に答えてください。）", kind="監視の注意"))

    async def _connect_retry(self, old) -> None:
        """接続を ROBOT_LIVE_RECONNECT_S 秒のあいだやり直す。最後まで失敗したら例外を上げ、_ws は old のまま。"""
        deadline = time.monotonic() + LIVE_RECONNECT_S
        wait, n = 0.5, 0
        while True:
            n += 1
            try:
                await asyncio.wait_for(self.connect(), LIVE_CONNECT_TIMEOUT_S)
                return
            except Exception as e:  # noqa: BLE001
                half, self._ws = self._ws, old      # 途中まで開いた接続を残さない(受信ループが成功と見なす)
                if half is not old and half is not None:
                    try:
                        await half.close()
                    except Exception:  # noqa: BLE001
                        pass
                if not self._running or time.monotonic() + wait > deadline:
                    raise
                print(f"[監視] 接続に失敗({n} 回目): {type(e).__name__}: {str(e)[:80]} — {wait:.1f} 秒後にやり直します",
                      flush=True)
                await asyncio.sleep(wait)
                wait = min(wait * 2, 4.0)

    async def _restart_live(self, reason: str, lost: bool = False, fresh: bool = False) -> None:
        """GPT-Live のセッションを張り直し、ここまでの会話を内部メモで渡す。
        lost=True は接続が切れたときの張り直しで、監視の回数と間隔の制限に入れない。
        fresh=True はシステムリセットの張り直しで、回数にも間隔にも入れず、会話を渡さない (待機中と同じ通知)。"""
        now = time.monotonic()
        if self._restarting:
            return
        waiting = fresh or (lost and getattr(self, "_qual", None) is not None
                            and getattr(self, "_qual_state", None) != "active")
        if waiting:
            pass
        elif lost:
            if self._watch_reconnects >= LIVE_RECONNECT_MAX:
                print(f"[監視] 張り直しを見送り({reason}) — 切断の張り直しが {self._watch_reconnects} 回に達した",
                      flush=True)
                self.session_log.log("live_watch", kind="restart_skipped", reason=reason)
                return
        elif self._watch_restarts >= LIVE_RESTART_MAX or now - self._watch_last_restart < LIVE_RESTART_GAP_S:
            print(f"[監視] 張り直しを見送り({reason}) — この対話で {self._watch_restarts} 回目済み/"
                  f"前回から {now - self._watch_last_restart:.0f}s", flush=True)
            self.session_log.log("live_watch", kind="restart_skipped", reason=reason)
            return
        self._restarting = True
        if waiting:
            n = self._watch_idle_reconnects = getattr(self, "_watch_idle_reconnects", 0) + 1
        elif lost:
            self._watch_reconnects += 1
            n = self._watch_reconnects
        else:
            self._watch_restarts += 1
            n = self._watch_restarts
        gap = LIVE_RECONNECT_GAP_S - (now - self._watch_last_restart)
        if not fresh:       # リセットの張り直しで、声が出ない時の張り直し (LIVE_RESTART_GAP_S) を対話の冒頭で止めない
            self._watch_last_restart = now
        print(f"[監視] Live-1 を張り直します({'システムリセット ' if fresh else '待機中の切断 ' if waiting else '切断 ' if lost else ''}#{n}): {reason}", flush=True)
        self.session_log.log("live_restart", reason=reason, n=n, lost=lost,
                             elapsed_s=round(self._elapsed_s(), 1))
        old = self._ws
        try:
            if lost and gap > 0:                # つないだ直後に切れる状態で、休みなく張り直さない
                await asyncio.sleep(gap)
            self._abuf = bytearray()
            self._robot_talking, self._g1_text_buf = False, ""
            self._deleg_id, self._deleg_pending = "", False
            try:
                await old.close()
            except Exception:  # noqa: BLE001
                pass
            await self._connect_retry(old)
            lines = [f"{'部長' if r == 'user' else '店長'}「{t[:80]}」"
                     for r, t in self._history[-12:] if r in ("user", "robot") and not t.startswith("（")]
            m, s = divmod(int(self._elapsed_s()), 60)
            if waiting:
                # 対話の外: 終わった対話の中身を新しいセッションへ渡さない (履歴はシステムリセットまで残っている)。
                # 本選は 1 回目と 2 回目の間が長く、渡すと前の対話の会話が次の対話のセッションに入る。
                lines = []
                note = ("（システム通知: いまは対話の外です。運営のシステムリセットと開始のアナウンスの後に、"
                        "部長が最初の一言を話します。それまで黙って待ってください。）")
            else:
                note = ("（システム通知: 接続を張り直しました。対話は続いています。挨拶や名乗りをやり直さず、"
                        f"部長の次の言葉にそのまま応じてください。いまの段階: {self._phase.value}。"
                        f"ここまでの会話: {' '.join(lines) or '(まだなし)'}）")
            await self._thinking(note, kind="張り直し(待機中)" if waiting else "張り直し")
            print(f"[監視] 張り直し完了(経過 {m}分{s:02d}秒、渡した会話 {len(lines)} 行、"
                  f"張り直し中に落とした送信 {self._watch_dropped})", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[監視] 張り直しに失敗: {type(e).__name__}: {str(e)[:120]}", flush=True)
            self.session_log.log("live_restart_failed", reason=reason, error=str(e)[:120])
        finally:
            self._restarting = False

    # ── incoming events ───────────────────────────────────────────────
    async def recv_loop(self):
        """受信ループ。監視が接続を張り直したら新しい接続で続ける。切断も張り直す。"""
        while True:
            ws = self._ws
            err = None
            try:
                await self._recv_events()
            except _ConnectionClosed as e:
                err = e
            if self._ws is not ws or self._restarting:      # 監視が張り直した(または張り直し中)
                while self._restarting:
                    await asyncio.sleep(0.2)
                continue
            if not LIVE_WATCH or not self._running:
                if err is not None:
                    raise err
                return
            await self._restart_live(f"接続が切れた: {type(err).__name__ if err else '正常クローズ'}", lost=True)
            if self._ws is ws:                  # 張り直せなかった(回数の上限、接続の失敗が続いた)
                if err is not None:
                    raise err
                # 正常クローズでも例外で終わる。return すると、マイクと再生だけが動く無音のプロセスが残る
                raise ConnectionError("Live の接続が閉じ、張り直せなかった")

    async def _recv_events(self):
        async for raw in self._ws:
            try:
                ev = json.loads(raw)
            except Exception:
                continue
            t = ev.get("type", "")

            if t == "session.output_audio.delta":
                b64 = ev.get("delta", "")
                if b64:
                    rawb = base64.b64decode(b64)
                    self._rec("voice", rawb)
                    self._recv_bytes += len(rawb)
                    self._audio_delta_count += 1
                    now = time.monotonic()
                    if self._barge_wait:
                        self._barge_unmute_check(now, src="audio")
                    self._audio_last = now
                    if self._wait_first_user:
                        continue    # before 部長's first words: not played
                    if self._await_voice and self._pcm_rms(rawb) > LIVE_OUT_RMS_MIN:
                        self._await_voice = False
                        self.session_log.log("turn_timing", after_last_transcript_s=round(now - self._in_last, 2),
                                             after_mic_voice_s=round(now - self._mic_talk_t, 2))
                    if now < self._mute_until:
                        continue    # barge-in: the model's late tail is not played
                    self._abuf.extend(rawb)

            elif t == "session.output_transcript.delta":
                delta = ev.get("delta", "")
                if self._wait_first_user:
                    print(f"[Live] 部長の最初の発話前の発話を捨てる: {delta}", flush=True)
                    continue    # neither spoken, gestured nor logged
                if self._barge_wait:
                    self._barge_unmute_check(time.monotonic(), src="transcript")
                    if self._barge_wait:
                        # tail of the interrupted response: neither played nor logged
                        self._out_last = time.monotonic()
                        continue
                if not self._robot_talking:
                    if self._in_tx:
                        await self._close_user_turn()
                    self._robot_talking = True
                    self._reset_response_state()
                self._out_last = time.monotonic()
                self._g1_text_buf += delta
                self._maybe_nod_for_hai()
                self._on_transcript_delta(delta)

            elif t == "session.input_transcript.delta":
                if self._wait_first_user and meaningful_utterance(self._in_tx + ev.get("delta", "")):
                    self._wait_first_user = False
                    print("[Live] 部長の最初の発話を受信 — ここから発話する", flush=True)
                if self._barge_wait and not self._barge_heard_user:
                    self._barge_heard_user = True
                    print("[割込] 部長の発話が文字起こしに届いた — 次の応答から再生を再開", flush=True)
                if not self._in_tx:
                    self._start_listening_nods()
                    self._in_tx_stopped = False
                    if self._nav_active:
                        print("[Nav] 歩行中の発話 — 歩行は継続します(到着後に部長へ正対)", flush=True)
                        self._notify_nav_in_progress()
                self._in_tx += ev.get("delta", "")
                self._in_last = time.monotonic()
                self._await_voice = True
                self.session_log.log("in_tx_delta", n=len(self._in_tx))
                # A6: 制止はターンが閉じる(文字起こしが 2 秒途切れる)のを待たず、途中で判定する
                if not self._in_tx_stopped and self._maybe_emergency_stop(self._in_tx, partial=True):
                    self._in_tx_stopped = True

            elif t == "session.delegation.created":
                d = ev.get("delegation", {})
                self._delegations.add(d.get("id", ""))
                self._deleg_id = d.get("id", "") or self._deleg_id
                self._deleg_pending = True
                print(f"[Live] 委譲 {d.get('target')} id={d.get('id')} "
                      f"offset={ev.get('offset_ms')}ms", flush=True)
                if LIVE_DELEGATION == "client" and self._in_tx and not self._sup_busy:
                    # the voice delegated before the transcript gap closed: run now
                    await self._close_user_turn()

            elif t == "session.commentary.appended":
                pass

            elif t == "response.event":
                inner = ev.get("event", {}) or {}
                it = inner.get("type", "")
                if it == "response.output_item.added":
                    item = inner.get("item", {})
                    if item.get("type") == "function_call":
                        # Responses API: the later *_arguments.done event carries
                        # item_id + arguments but NO name (unlike Realtime). Remember
                        # the name here.
                        self._fc_names[item.get("id", "")] = item.get("name", "")
                        print(f"[Live] backend → {item.get('name')} を呼び出し中", flush=True)
                elif it == "response.function_call_arguments.done":
                    if not inner.get("name"):
                        inner = dict(inner, name=self._fc_names.get(inner.get("item_id", ""), ""))
                    print(f"[Live] backend → {inner.get('name')}({inner.get('arguments', '')[:80]})",
                          flush=True)
                    self._handle_function_call_args(inner)
                elif it == "response.output_text.done":
                    print(f"[Live] backend 文: {inner.get('text', '')[:120]}", flush=True)
                elif it == "response.output_item.done":
                    item = inner.get("item", {})
                    if item.get("type") == "function_call":
                        fname = item.get("name", "") or self._fc_names.get(item.get("id", ""), "")
                        call_id = item.get("call_id", "")
                        if fname == "look_around":
                            asyncio.create_task(self._submit_scene_analysis(call_id))
                        else:
                            asyncio.create_task(self._submit_function_result(call_id, fname))
                elif it == "error":
                    print(f"[Live] backend error: {json.dumps(inner, ensure_ascii=False)[:300]}",
                          flush=True)

            elif t == "session.started":
                s = ev.get("session", {})
                print(f"[Live] セッション開始 id={s.get('id')} model={s.get('model')} "
                      f"voice={(s.get('audio') or {}).get('output', {}).get('voice')}",
                      flush=True)
                self.session_log.log("live_session", id=s.get("id"), model=s.get("model"),
                                     backend=LIVE_BACKEND_MODEL)

            elif t == "session.usage.updated":
                self._live_seconds = float((ev.get("usage") or {}).get("seconds", 0.0))

            elif t == "session.closed":
                print(f"[Live] セッション終了 reason={ev.get('reason')} "
                      f"usage={ (ev.get('usage') or {}).get('seconds') }s", flush=True)
                self._live_seconds_total += float((ev.get("usage") or {}).get("seconds") or 0.0)
                break

            elif t == "error":
                err = ev.get("error", {})
                print(f"[Live] error: {err.get('code')} {err.get('message')}", flush=True)

            elif t in ("session.updated",):
                pass
            else:
                print(f"[EVT?] {t}", flush=True)


if __name__ == "__main__":
    base.main(dialogue_cls=LiveDialogue)
