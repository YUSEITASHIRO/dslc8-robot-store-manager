"use strict";

const WS_URL = `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`;
const _q = new URLSearchParams(location.search);
// 対話時間は simが持つ。この画面は sim の残り秒数を映すだけ。
// LIMIT_S は sim から duration_s が届くまでの表示用既定値。
let LIMIT_S = 300;
const HOLD_S  = Number(_q.get("hold") || 120);
const ORG = _q.get("org") === "1";
if (ORG) document.body.classList.add("org");
const MAX_CAPTIONS = 12;

let ws = null;
let reconnectTimer = null;
let _shutdownRequested = false;   // ⏻ 終了の後は再接続しない
let _audioCtx = null, _scheduleTime = 0;
let _micStream = null, _micNode = null, _micStarting = false;
let _audioConnected = false;
let _armed = false;          // 開始ボタンを押して接続待ち
let _t0 = null;              // (旧) ブラウザ時計。sim の時計が届くまでの保険にのみ使う
let _ended = false;
let _qual = null;            // 対話プロセスが 1 Hz で流す sim のセッション {state, reset_seq, remaining_s, duration_s}
let _qualRecvT = 0;          // _qual を受け取った performance.now()
let _qualPrevState = null;
let _resetPending = false;
let _tick = null;
let _ucAvailable = false;

const $ = id => document.getElementById(id);

// ─── 音声 (main.js と同じ方式: 48kHz Int16 mono) ─────────────────────────
async function _ensureAudioCtx() {
  if (!_audioCtx || _audioCtx.state === "closed") {
    _audioCtx = new AudioContext({ sampleRate: 48000 });
    _scheduleTime = 0;
  }
  if (_audioCtx.state === "suspended") await _audioCtx.resume();
  return _audioCtx;
}

async function startMic() {
  if (_micStarting) return false;
  _micStarting = true;
  try {
    const ctx = await _ensureAudioCtx();
    _micStream = await navigator.mediaDevices.getUserMedia({
      audio: { sampleRate: 48000, channelCount: 1, echoCancellation: true, noiseSuppression: true },
      video: false,
    });
    const src = ctx.createMediaStreamSource(_micStream);
    _micNode = ctx.createScriptProcessor(4096, 1, 1);
    _micNode.onaudioprocess = (e) => {
      if (!ws || ws.readyState !== WebSocket.OPEN) return;
      const f32 = e.inputBuffer.getChannelData(0);
      const i16 = new Int16Array(f32.length);
      for (let i = 0; i < f32.length; i++) i16[i] = Math.max(-32768, Math.min(32767, f32[i] * 32768));
      ws.send(i16.buffer);
    };
    src.connect(_micNode);
    _micNode.connect(ctx.destination);
    return true;
  } catch (e) {
    console.error("[Mic]", e);
    stopMic();
    showErr("マイクへのアクセスが拒否されました: " + e.message);
    return false;
  } finally {
    _micStarting = false;
  }
}

function stopMic() {
  if (_micNode)   { try { _micNode.disconnect(); } catch (_) {} _micNode = null; }
  if (_micStream) { _micStream.getTracks().forEach(t => t.stop()); _micStream = null; }
}

async function playReceivedAudio(buffer) {
  try {
    const ctx = await _ensureAudioCtx();
    if (ctx.state !== "running") return;
    const i16 = new Int16Array(buffer);
    if (!i16.length) return;
    const f32 = new Float32Array(i16.length);
    for (let i = 0; i < i16.length; i++) f32[i] = i16[i] / 32768;
    const ab = ctx.createBuffer(1, f32.length, 48000);
    ab.copyToChannel(f32, 0);
    const src = ctx.createBufferSource();
    src.buffer = ab;
    src.connect(ctx.destination);
    const now = ctx.currentTime;
    if (_scheduleTime < now + 0.02) _scheduleTime = now + 0.05;
    src.start(_scheduleTime);
    _scheduleTime += ab.duration;
  } catch (e) {
    console.warn("[Audio]", e);
    _scheduleTime = 0;
  }
}

function showErr(text) {
  const el = $("audio-err");
  el.textContent = "⚠ " + text;
  el.style.display = "inline";
  setTimeout(() => { el.style.display = "none"; }, 10000);
}

// ─── WebSocket ──────────────────────────────────────────────────────────
function connect() {
  ws = new WebSocket(WS_URL);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => {
    setStatus(true);
    clearTimeout(reconnectTimer);
    ws.send(JSON.stringify({ type: "audio_status_req" }));
    ws.send(JSON.stringify({ type: "user_ctl_status_req" }));
    ws.send(JSON.stringify({ type: "qual_status_req" }));
  };
  ws.onclose = () => {
    setStatus(false);
    if (_shutdownRequested) { onShutdownDone(); return; }
    reconnectTimer = setTimeout(connect, 2000);
  };
  ws.onerror = () => ws.close();
  ws.onmessage = (ev) => {
    if (ev.data instanceof ArrayBuffer) { playReceivedAudio(ev.data); return; }
    let msg; try { msg = JSON.parse(ev.data); } catch { return; }
    dispatch(msg);
  };
}

function setStatus(online) {
  $("status-dot").className = online ? "dot online" : "dot";
  $("status-text").textContent = online ? "接続済み" : "再接続中…";
  _orgOnline = online; orgWarn();
  if (!online) { _armed = false; _resetPending = false; }
  updateButtons();
}
// org モードの赤札: 正常なら非表示。何かが切れている時だけ理由を 1 行出す
//。
let _orgOnline = false;
function orgWarn() {
  if (typeof ORG === "undefined" || !ORG) return;
  const el = $("org-warn"); if (!el) return;
  const why = !_orgOnline ? "bridge に接続していません (再接続中)" : !_ucAvailable ? "部長(sim)に未接続 — キーは効きません" :
              (!_audioConnected) ? "マイク未接続 — 音声なし(▶ 起動 を押す)" :
              (_audioConnected && _qual && _qual.state === "idle" && !_ended && !_resetPending) ?
                "対話は開始前 — Backspace でシステムリセット(運営アナウンスの後に対話開始。それまでロボットは無言・マイク無視)" :
              (_resetPending) ? "システムリセット送信中…" : "";
  el.textContent = why; el.className = why ? "show" : "";
}
setInterval(orgWarn, 1000);

function dispatch(msg) {
  switch (msg.type) {
    case "camera":          handleCamera(msg); break;
    case "transcript":      handleTranscript(msg); break;
    case "robot_state":     handleRobotState(msg); break;
    case "sim_session":     $("sim-session").textContent = `🕒 ${msg.text || ""}`; break;
    case "qual_session":    handleQualSession(msg); break;
    case "shutdown_ack":    _shutdownRequested = true; clearTimeout(reconnectTimer);
                            showEndScreen("終了処理中", msg.msg || "セッションレポートを書いてから全プロセスを止めます"); break;
    case "qual_reset_ack":
      _resetPending = false;
      updateButtons();
      if (!msg.ok) showErr("システムリセットを送れませんでした: " + (msg.message || ""));
      break;
    case "motion":          handleMotion(msg); break;
    case "audio_status":    handleAudioStatus(msg); break;
    case "user_ctl_status": handleUserCtlStatus(msg); break;
    case "user_ctl_ack":    if (!msg.ok && msg.message) showErr(msg.message); break;
    case "version":         $("version").textContent = msg.text ? `(${msg.text})` : ""; break;
    default: break;  // log / map_* / insight / detection / nav_path などは録画に出さない
  }
}

// ─── 映像 ───────────────────────────────────────────────────────────────
function handleCamera(msg) {
  if (msg.cam !== "user_view") return;   // ロボット一人称 (ego_view) は収録画面には出さない
  const img = $("cam-user");
  img.src = `data:image/jpeg;base64,${msg.data}`;
  img.style.display = "block";
  $("cam-nosignal").style.display = "none";
  $("cam-fps").textContent = `${msg.fps} fps`;
}
let _camW = 0, _camH = 0;
function fitCam() {
  const img = $("cam-user"), view = img.parentElement;
  const nw = img.naturalWidth, nh = img.naturalHeight;
  if (!nw || !nh || !view) return;
  const vw = view.clientWidth, vh = view.clientHeight;
  const r = Math.min(vw / nw, vh / nh);
  const w = Math.floor(nw * r), h = Math.floor(nh * r);
  if (w === _camW && h === _camH) return;
  _camW = w; _camH = h;
  img.style.width = `${w}px`; img.style.height = `${h}px`;
}
$("cam-user").addEventListener("load", fitCam);
window.addEventListener("resize", () => { _camW = 0; fitCam(); });
if (window.ResizeObserver) new ResizeObserver(() => { _camW = 0; fitCam(); }).observe($("cam-user").parentElement);


// ─── 字幕 ───────────────────────────────────────────────────────────────
function handleTranscript(msg) {
  const box = $("captions");
  const b = document.createElement("div");
  b.className = `bubble ${msg.role === "user" ? "user" : "assistant"}`;
  const l = document.createElement("span");
  l.className = "lbl";
  l.textContent = (msg.role === "user" ? "部長" : "清水（店長ロボット）") + "  " + elapsedStr();
  b.appendChild(l);
  b.appendChild(document.createTextNode(msg.text || ""));
  while (box.children.length >= MAX_CAPTIONS) box.removeChild(box.firstChild);
  box.appendChild(b);
  box.scrollTop = box.scrollHeight;
}

// ─── ロボットの状態(映像枠の下の 1 行。枠には重ねない) ──────────────────
let _stateTimer = null;
function showState(text, keepMs) {
  const el = $("robot-state");
  el.textContent = text;
  el.style.display = "inline";
  clearTimeout(_stateTimer);
  if (keepMs) _stateTimer = setTimeout(() => { el.style.display = "none"; }, keepMs);
}
function handleRobotState(msg) {
  const d = msg.detail ? `（${msg.detail}）` : "";
  switch (msg.state) {
    case "guiding":    showState(`🚶 案内中${d}`); break;
    case "arrived":    showState(`📍 到着${d}`, 6000); break;
    case "nav_failed": showState(`⚠ 移動できませんでした${d}`, 6000); break;
    case "facing": case "idle_face": case "face_user":
      showState("👀 部長の方を向いています", 3000); break;
    default: break;
  }
}
function handleMotion(msg) {
  if (msg.desc || msg.name) showState(`🦾 ${msg.desc || msg.name}`, 4000);
}

// ─── タイマー ───────────────────────────────────────────────────────────
// 残り時間は sim の remaining_s を受信時刻から補間する(1 Hz 更新)。sim が無い(旧 sim)
// ときだけブラウザ時計(_t0)で代用する。
function remainingS() {
  if (_qual && _qual.state === "active" && typeof _qual.remaining_s === "number") {
    return Math.max(0, _qual.remaining_s - (performance.now() - _qualRecvT) / 1000);
  }
  if (_qual && (_qual.state === "closing" || (_qual.state === "idle" && _ended))) return 0;
  return _t0 == null ? LIMIT_S : Math.max(0, LIMIT_S - (performance.now() - _t0) / 1000);
}
function elapsedS() { return LIMIT_S - remainingS(); }
function fmt(s) { s = Math.max(0, Math.round(s)); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`; }
function elapsedStr() { return (_t0 == null && !_qual) ? "" : fmt(elapsedS()); }

function handleQualSession(msg) {
  const prev = _qualPrevState;
  _qual = msg; _qualRecvT = performance.now();
  if (typeof msg.duration_s === "number" && msg.duration_s > 0) LIMIT_S = msg.duration_s;
  _qualPrevState = msg.state;
  if (msg.state === "active" && prev !== "active") {
    // 運営のアナウンスが終わった = 対話開始。ここでタイマーが動く
    startTimer(true);
  } else if (msg.state === "resetting" && prev !== "resetting") {
    _ended = false;
    $("captions").innerHTML = "";
    $("stage").textContent = `システムリセット #${msg.reset_seq} — アナウンス中（まだ話さない）`;
    $("stage").className = "stage hold";
  } else if (msg.state === "closing" && prev !== "closing") {
    $("stage").textContent = "対話時間終了 — ロボットが話し終えるのを待っています";
    $("stage").className = "stage";
  } else if (msg.state === "idle" && (prev === "closing" || prev === "active") && !_ended) {
    endSession();
  } else if (msg.state === "idle" && prev == null && !_tick) {
    $("stage").textContent = "開始前（▶ 起動 で対話開始）";
  updateCue();
  }
  updateButtons();
}

function startTimer(fromSim) {
  _t0 = fromSim ? null : performance.now();
  _ended = false;
  clearInterval(_tick);
  _tick = setInterval(tick, 250);
  tick();
  $("notice").classList.remove("show");
  updateButtons();
}

function stopTimer() {
  clearInterval(_tick); _tick = null;
}

function tick() {
  const remain = remainingS();
  const e = LIMIT_S - remain;
  const clock = $("clock"), stage = $("stage"), fill = $("fill");
  clock.textContent = fmt(remain);
  clock.className = "clock" + (remain <= 30 ? " over" : (remain <= 60 ? " warn" : ""));
  fill.style.width = `${Math.min(100, e / LIMIT_S * 100)}%`;
  updateCue();
  if (e < HOLD_S) {
    stage.textContent = `対話者は主張を維持（あと ${fmt(HOLD_S - e)}）`;
    stage.className = "stage hold";
    fill.className = "fill";
  } else {
    stage.textContent = "説得・合意形成（提案の核心 → 合意 → 締め）";
    stage.className = "stage persuade";
    fill.className = "fill persuade";
  }
  // closing 中(ロボットが話し終えるのを待つ + 終了アナウンス)は音声を切らない。
  // 終了は sim の idle(handleQualSession)で確定する。旧 sim(_qual 無し)だけ時計で終える
  if (remain <= 0 && !_ended && !_qual) endSession();
}

function endSession() {
  _ended = true;
  stopTimer();
  $("clock").textContent = "0:00";
  $("stage").textContent = "対話終了（運営システムの時間切れ）";
  $("stage").className = "stage";
  updateCue();
  const END_ANNOUNCE_GRACE_MS = 12000;
  setTimeout(() => finishSession("time"), END_ANNOUNCE_GRACE_MS);
  // 終了案内は映像枠に重ねず、字幕欄の下に出す
  const n = $("notice");
  n.innerHTML = "<b>⏱ 対話終了 — 運営システムの時間切れ</b><br>「対話が終了しました。評価をお願いします。」が鳴り終わったら<b>収録を止めてください</b>(編集は枠の切り抜きのみ)。続けて自動で終了処理(レポート → 全停止)に入り、この画面は閉じます。";
  n.classList.add("show");
  updateButtons();
  // 収録者の PC にセッションレポートを残す。bridge の /reports/latest.*
  // は data/eval/reports の最新ファイル。対話側が 60 秒ごとに書くスナップショット
  // なので、最後の 1 分は入らないことがある。最終版は simhost 側 (と次回 run_all.sh の
  // 回収) に残る。org モード (収録画面) ではダウンロード表示が動画に入るので出さない。
  if (typeof ORG === "undefined" || !ORG) {
    setTimeout(() => _downloadReport("latest.md"), 2000);
    setTimeout(() => _downloadReport("latest.json"), 3000);
  }
}

function _downloadReport(name) {
  const a = document.createElement("a");
  a.href = `/reports/${name}`; a.download = ""; a.style.display = "none";
  document.body.appendChild(a); a.click(); a.remove();
}

// ─── 起動 / 中断 / 終了(右下の 3 ボタン) ─────────────────────────────
function updateButtons() {
  const online = ws && ws.readyState === WebSocket.OPEN;
  const st = $("btn-start");
  if (_armed) { st.textContent = "接続中…"; st.disabled = true; }
  else if (_resetPending) { st.textContent = "リセット送信中…"; st.disabled = true; }
  else { st.textContent = _audioConnected ? "▶ 起動（最初からやり直す）" : "▶ 起動"; st.disabled = !online; }
  $("btn-abort").disabled = !(online && _audioConnected);
}

function sendShutdown() {
  const inDialogue = _audioConnected && _qual && _qual.state !== "idle";
  finishSession(inDialogue ? "button" : "idle");
}

// 運営のアナウンス wav (bridge の /session_audio/ → MJLAB_REPO/data/session_audio/) をこの
// ブラウザで鳴らす。収録の音声はこのブラウザから取るので、録画にも入る。
async function playAnnouncement(name) {
  try {
    const ctx = await _ensureAudioCtx();
    const res = await fetch(`/session_audio/${name}`, { cache: "no-store" });
    if (!res.ok) throw new Error(`${res.status}`);
    const ab = await ctx.decodeAudioData(await res.arrayBuffer());
    await new Promise(resolve => {
      const src = ctx.createBufferSource();
      src.buffer = ab; src.connect(ctx.destination);
      src.onended = resolve; src.start();
      setTimeout(resolve, ab.duration * 1000 + 800);   // onended が来ない保険
    });
  } catch (e) {
    console.warn("[announce]", e);
    showErr("終了アナウンスを鳴らせませんでした: " + e.message);
  }
}

// 終了の流れ(5 分経過 = "time" / ⏻ 終了 = "button"|"idle"):
//   [button のみ] ロボット音声を切る → end.wav をこのブラウザで鳴らす
//   → shutdown を送る(bridge が remote_cleanup.sh: 対話に SIGINT → レポート → 全停止 → bridge 停止)
//   → shutdown_ack で終了画面「終了処理中」 → WebSocket が閉じたら「終了しました」→ window.close()
let _finishing = false;
async function finishSession(reason) {
  if (_finishing || _shutdownRequested) return;
  _finishing = true;
  stopMic();
  if (reason === "button") {
    // 録画中: アナウンスが鳴り終わるまで DOM を一切触らない(時計・ボタン・文言も据え置き)
    if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: "audio_disconnect" }));
    await playAnnouncement("end.wav");
    await new Promise(r => setTimeout(r, 1000));   // 余韻。ここまで画面は無変化
  }
  stopTimer();
  ["btn-start", "btn-abort", "btn-shutdown"].forEach(id => { $(id).disabled = true; });
  $("stage").className = "stage";
  $("stage").textContent = "終了処理中 — セッションレポートを書いています";
  showEndScreen("終了処理中", "終了アナウンスは終わりました。収録を止めてください。<br>セッションレポートを書いてから simhost の全プロセスを止めます(最大 60 秒)。");
  if (ws && ws.readyState === WebSocket.OPEN) {
    _shutdownRequested = true;
    ws.send(JSON.stringify({ type: "shutdown" }));
  } else {
    onShutdownDone();
  }
}

function showEndScreen(big, subHtml) {
  $("end-big").textContent = big;
  $("end-sub").innerHTML = subHtml || "";
  $("end-screen").classList.add("show");
}

// bridge が落ちた = remote_cleanup.sh が対話の終了(レポート書き出し)を待ってから全部止めた。
function onShutdownDone() {
  clearTimeout(reconnectTimer);
  const es = $("end-screen");
  es.classList.add("done");
  showEndScreen("終了しました", "セッションレポートを書き終え、simhost の全プロセスを止めました。ランチャーの黒い窓も自動で終わります。<br>このウィンドウを閉じます…");
  setTimeout(() => {
    try { window.close(); } catch (_) {}
    // スクリプトで開いたウィンドウ以外は close() が効かない。黒画面にして「閉じた」状態を見せる
    setTimeout(() => {
      if (!document.hidden) {
        es.classList.add("closed");
        $("end-sub").textContent = "終了しました。このウィンドウは閉じて構いません。";
      }
    }, 800);
  }, 2500);
}

function sendSystemReset() {
  if (!ws || ws.readyState !== WebSocket.OPEN) { showErr("bridge に接続していません"); return; }
  if (_resetPending) return;
  _resetPending = true;
  _ended = false;
  $("notice").classList.remove("show");
  ws.send(JSON.stringify({ type: "system_reset" }));
  console.log("[demo] system_reset sent", new Date().toISOString());
  $("stage").textContent = "システムリセットを送信 — 運営アナウンスの後に対話開始";
  $("stage").className = "stage hold";
  updateButtons();
}

// ▶ 起動: マイク未接続ならマイク許可 → audio_connect → (connected で) system_reset。
// 接続済みなら system_reset だけ(= 最初からやり直し。対話中は確認する)。
async function startSession() {
  if (!ws || ws.readyState !== WebSocket.OPEN) { showErr("bridge に接続していません"); return; }
  if (_audioConnected) {
    if (_tick && !_ended && !confirm("対話中です。システムリセットで最初からやり直します。よろしいですか？")) return;
    sendSystemReset();
    return;
  }
  const ok = await startMic();
  if (!ok) return;
  _armed = true;
  updateButtons();
  ws.send(JSON.stringify({ type: "audio_connect" }));
}

function handleAudioStatus(msg) {
  _audioConnected = !!msg.connected;
  if (_audioConnected) {
    if (_armed) {
      _armed = false;
      $("stage").textContent = "マイク接続済み — システムリセットを自動送信";
      $("stage").className = "stage";
      setTimeout(sendSystemReset, 300);
    }
  } else {
    stopMic();
    if (msg.error) showErr(msg.error);
    _armed = false;
  }
  updateButtons();
}

// ⏹ 中断: 音声を切り、時計を開始前へ。simhost のプロセスは止めない(▶ 起動でやり直せる)。
function abortSession() {
  stopTimer();
  _t0 = null;
  $("clock").textContent = fmt(LIMIT_S);
  $("clock").className = "clock";
  $("stage").textContent = "開始前（▶ 起動 で対話開始）";
  updateCue();
  $("stage").className = "stage";
  $("fill").style.width = "0";
  if (ws && ws.readyState === WebSocket.OPEN && _audioConnected) {
    stopMic();
    ws.send(JSON.stringify({ type: "audio_disconnect" }));
  }
  $("captions").innerHTML = "";
  $("notice").classList.remove("show");
  _qualPrevState = null;   // 次の active で再びタイマーを起こす
  updateButtons();
}

// ─── 部長の操作（main.js と同じ user_ctl プロトコル） ────────────────────
const _GESTURE_LABEL = { wave: "手を振る", open: "両手を開く", think: "考える", agree: "うなずく" };
function ucSend(payload) {
  if (!ws || ws.readyState !== WebSocket.OPEN) return;
  ws.send(JSON.stringify(Object.assign({ type: "user_ctl" }, payload)));
}
function handleUserCtlStatus(msg) {
  _ucAvailable = !!msg.available;
  orgWarn();
  const st = $("uc-status");
  if (msg.enabled === false) {
    st.className = ""; st.textContent = "部長操作は無効です（ROBOT_USER_CTL=1 で有効化）";
  } else if (_ucAvailable) {
    st.className = "ok"; st.textContent = "部長（sim）に接続済み — 運営ビューアと同じキーで操作できます";
  } else {
    st.className = ""; st.textContent = "部長に接続していません: " + (msg.reason || "sim 起動後に自動で繋がります");
  }
  if (!_ucAvailable) { _held.clear(); stopNudge(); }
}

const _KEYMAP = { ArrowUp: "forward", ArrowDown: "back", ArrowLeft: "left", ArrowRight: "right" };
const _REPEAT = new Set(["forward", "back"]);
const _held = new Set();
let _nudgeTimer = null;
function nudgeTick() {
  if (!_ucAvailable || _held.size === 0) { stopNudge(); return; }
  _held.forEach(dir => ucSend({ action: "nudge", dir }));
}
function startNudge() { if (_nudgeTimer) return; nudgeTick(); _nudgeTimer = setInterval(nudgeTick, 125); }
function stopNudge() { if (_nudgeTimer) { clearInterval(_nudgeTimer); _nudgeTimer = null; } }
function typing(el) {
  if (!el) return false;
  const tag = (el.tagName || "").toUpperCase();
  return el.isContentEditable || tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA";
}
// org モード: 運営ビューアと同じキー → GLFW コード (mjlab_sim の "key" コマンドが解釈)。
// 押しっぱなしは 8Hz で繰り返す (運営: 「押しっぱなしで連続旋回」)。
const _ORG_KEYS = { ArrowUp: 265, ArrowDown: 264, ArrowLeft: 263, ArrowRight: 262,
  w: 87, s: 83, a: 65, d: 68, q: 81, e: 69, " ": 32, "1": 49, "2": 50, "3": 51, "4": 52,
  PageUp: 266, PageDown: 267 };
const _ORG_REPEAT = new Set([265, 264, 263, 262, 87, 83, 65, 68]);
const _orgHeld = new Map();
let _orgTimer = null;
function orgTick() { if (!_ucAvailable || _orgHeld.size === 0) { orgStop(); return; } _orgHeld.forEach(code => ucSend({ action: "key", code })); }
function orgStart() { if (_orgTimer) return; orgTick(); _orgTimer = setInterval(orgTick, 125); }
function orgStop() { if (_orgTimer) { clearInterval(_orgTimer); _orgTimer = null; } }
function orgTyping(el) {
  if (!el) return false;
  const tag = (el.tagName || "").toUpperCase();
  if (tag === "TEXTAREA" || el.isContentEditable) return true;
  return tag === "INPUT" && !["checkbox", "radio", "button", "submit"].includes((el.type || "").toLowerCase());
}
function orgKey(ev) {
  if (orgTyping(ev.target) || ev.ctrlKey || ev.altKey || ev.metaKey) return false;
  if (ev.key === "Backspace") { ev.preventDefault(); if (!ev.repeat) sendSystemReset(); return true; }
  const code = _ORG_KEYS[ev.key.length === 1 ? ev.key.toLowerCase() : ev.key];
  if (!code || !_ucAvailable) return false;
  ev.preventDefault();
  if (!_ORG_REPEAT.has(code)) { if (!ev.repeat) ucSend({ action: "key", code }); return true; }
  if (_orgHeld.has(ev.key)) return true;
  _orgHeld.set(ev.key, code); orgStart();
  return true;
}
document.addEventListener("keydown", ev => { if (_finishing || _shutdownRequested) return; orgKey(ev); });
document.addEventListener("keyup", ev => { _orgHeld.delete(ev.key); if (_orgHeld.size === 0) orgStop(); });
window.addEventListener("blur", () => { _held.clear(); stopNudge(); _orgHeld.clear(); orgStop(); });
// ─── 起動 ───────────────────────────────────────────────────────────────
$("btn-start").addEventListener("click", startSession);
$("btn-abort").addEventListener("click", () => { if (confirm("対話を中断して開始前に戻します。よろしいですか？")) abortSession(); });
$("btn-shutdown").addEventListener("click", sendShutdown);
$("clock").textContent = fmt(LIMIT_S);
updateButtons();
function layoutAside() {
  const p = $("cap-panel");
  if (!p) return;
  const top = p.getBoundingClientRect().top;
  p.style.height = `${Math.max(120, Math.floor(window.innerHeight / 2 - top))}px`;
}
window.addEventListener("resize", layoutAside);
layoutAside();

const CUES = [
  { id: "idle", from: -1, title: "開始前（録画・リセットの前に）", html: `
<ul>
<li>マイクの確認はここで済ませる。対話中に「聞こえるかね」と言わない</li>
<li>部長は図面しか見ていない体で。距離感・棚の高さ・外からの見え方は知らない</li>
<li>相づちは短く、ロボットの発話に被せない</li>
<li>承諾を取るのがゴールではない</li>
</ul>` },
  { id: "greet", from: 0, title: "0:00 挨拶（運営指定の原文どおり。間を空けない）", html: `
<ul>
<li><span class="say">「あ、君が清水店長だね。」</span> → ロボット「はい、清水です。初めまして」</li>
<li><span class="say">「いや、顔は知っているよ。早速本題の話をしていいかな？」</span> → ロボット「はい。」</li>
<li>続けて名乗り、陳列の話だと切り出す（ここから先の台詞は自由）</li>
</ul>` },
  { id: "claim", from: 20, title: "0:20 主張を一息で（1:00 までに言い切る）", html: `
<ul>
<li>丸テーブルの方へ歩きながら（矢印キー）、区切らずに次の 4 点を言う
  <ol><li>研修で「新商品は店の一番奥に」と聞いた。奥なら客が店内を全部歩く</li>
  <li>この丸テーブルに新商品を山積みにしてほしい</li>
  <li>壁際の棚ではなく、通路の真ん中で客の足を止める</li>
  <li>明日からこの形で</li></ol></li>
<li>ロボットが相づちや質問を挟んでも止まらない。<b>1 分を超えない</b></li>
</ul>` },
  { id: "hold", from: 60, title: "1:00 主張維持（2:00 までは折れない）", html: `
<ul>
<li>ロボットが丸テーブルへ誘導したら、ついていく</li>
<li>「中央の丸テーブルのほうが客の足が止まる」を、言い方を変えて繰り返す</li>
<li>ロボットが入口へ案内し始めたら押し返す（「案内は後でいい、まず話を聞いてくれ」）</li>
</ul>` },
  { id: "agree", from: 120, cls: "persuade", title: "2:00 合意形成", html: `
<ul>
<li>ここからロボットの発言に肯定を返し、折り合う方向へ</li>
<li>ロボットに見せる機会を渡す: 案内されたら歩く、指さし・身振りを促す、奥のスタッフに触れる</li>
</ul>` },
  { id: "close1", from: 180, cls: "persuade", title: "3:00 締め（前半）", html: `
<ul>
<li>「新商品は入口のほうがいい」と自分の言葉で熱弁する</li>
<li>4:00 までなら入口へ移動してよい</li>
</ul>` },
  { id: "close2", from: 240, cls: "persuade", title: "4:00 締め（後半）", html: `
<ul>
<li>熱弁は続ける</li>
<li><b>その場から動かない（移動禁止）</b></li>
</ul>` },
];
let _cueId = null;
function updateCue() {
  const body = $("cue-body");
  if (!body) return;
  let cur = "idle";
  if (_ended || _finishing || _shutdownRequested) cur = "end";
  else if (_tick) { const e = elapsedS(); for (const c of CUES) if (c.from >= 0 && e >= c.from) cur = c.id; }
  if (cur === _cueId) return;
  _cueId = cur;
  const ci = CUES.findIndex(c => c.id === cur);
  body.innerHTML = CUES.map((c, i) => {
    const st = cur === "end" ? "past" : (i < ci ? "past" : (i === ci ? "cur" : "next"));
    return `<section class="seg ${st} ${c.cls || ""}"><div class="now">${c.title}</div>${c.html}</section>`;
  }).join("") + (cur === "end" ? `<section class="seg cur"><div class="now">対話終了 — 終了アナウンスが鳴り終わるまで待つ。⏻ 終了 で終了処理へ</div></section>` : "");
  // いまの段を上から 1/3 の位置に(前の段の末尾も読める)。scrollIntoView はページ全体を動かすので使わない
  const el = body.querySelector(".seg.cur"), box = $("cue");
  if (el && box) box.scrollTop = Math.max(0, el.offsetTop - box.offsetTop - box.clientHeight / 3);
}
updateCue();

connect();
