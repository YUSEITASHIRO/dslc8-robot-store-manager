/**
 * main.js — G1 Web UI クライアント
 * WebSocket でブリッジサーバーと通信し、各パネルをリアルタイム更新する。
 */

const WS_URL = `ws://${location.host}/ws`;
const MAX_LOG_LINES    = 300;
const MAX_TRANSCRIPT   = 100;
const MAX_MOTION_HIST  = 30;

let ws = null;
let reconnectTimer = null;

// ─── 音声ストリーミング ──────────────────────────────────────────────────────
let _audioCtx       = null;
let _micStream      = null;
let _micNode        = null;
let _scheduleTime   = 0;
let _audioConnected = false;
let _micStarting    = false;  // startMic() の二重呼び出しを防止
let _testAudioPending = false;  // audio_output_test: 次の再生完了で audio_test_played を送信
let _testEchoActive   = false;  // echo_test: 次の再生完了で echo_played を送信

async function _ensureAudioCtx() {
  if (!_audioCtx || _audioCtx.state === "closed") {
    _audioCtx     = new AudioContext({ sampleRate: 48000 });
    _scheduleTime = 0;
  }
  if (_audioCtx.state === "suspended") {
    await _audioCtx.resume();  // ユーザー操作後に必要; await しないと再生が無効になる
  }
  return _audioCtx;
}

async function startMic() {
  if (_micStarting) return;  // getUserMedia を二重に呼ばない
  _micStarting = true;
  try {
    const ctx = await _ensureAudioCtx();
    _micStream = await navigator.mediaDevices.getUserMedia({
      audio: { sampleRate: 48000, channelCount: 1, echoCancellation: true, noiseSuppression: true },
      video: false,
    });
    const src = ctx.createMediaStreamSource(_micStream);
    _micNode  = ctx.createScriptProcessor(4096, 1, 1);
    _micNode.onaudioprocess = (e) => {
      if (!ws || ws.readyState !== WebSocket.OPEN) return;
      const f32 = e.inputBuffer.getChannelData(0);
      const i16 = new Int16Array(f32.length);
      for (let i = 0; i < f32.length; i++) {
        i16[i] = Math.max(-32768, Math.min(32767, f32[i] * 32768));
      }
      ws.send(i16.buffer);
    };
    src.connect(_micNode);
    _micNode.connect(ctx.destination);
  } catch (e) {
    console.error("[Mic]", e);
    stopMic();
    alert("マイクへのアクセスが拒否されました: " + e.message);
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
    if (ctx.state !== "running") return;  // resume 待ち中はスキップ
    const i16 = new Int16Array(buffer);
    if (i16.length === 0) return;
    const f32 = new Float32Array(i16.length);
    for (let i = 0; i < i16.length; i++) f32[i] = i16[i] / 32768;
    const ab  = ctx.createBuffer(1, f32.length, 48000);
    ab.copyToChannel(f32, 0);
    const src = ctx.createBufferSource();
    src.buffer = ab;
    src.connect(ctx.destination);
    const now = ctx.currentTime;
    if (_scheduleTime < now + 0.02) _scheduleTime = now + 0.05;
    src.start(_scheduleTime);
    _scheduleTime += ab.duration;

    // テストモード: 再生完了を bridge に通知（最初の1チャンクだけ送信）
    if (_testAudioPending) {
      _testAudioPending = false;
      src.onended = () => {
        if (ws && ws.readyState === WebSocket.OPEN)
          ws.send(JSON.stringify({ type: "audio_test_played" }));
      };
    } else if (_testEchoActive) {
      _testEchoActive = false;  // 1回だけ通知
      src.onended = () => {
        if (ws && ws.readyState === WebSocket.OPEN)
          ws.send(JSON.stringify({ type: "echo_played" }));
      };
    }
  } catch (e) {
    console.warn("[Audio] playback error, resetting schedule:", e);
    _scheduleTime = 0;
  }
}

async function toggleAudio() {
  if (!ws || ws.readyState !== WebSocket.OPEN) return;
  if (_micStarting) return;  // startMic() 処理中の連打を無視
  if (_audioConnected) {
    stopMic();
    ws.send(JSON.stringify({ type: "audio_disconnect" }));
  } else {
    await startMic();
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "audio_connect" }));
    }
  }
}

function handleAudioStatus(msg) {
  _audioConnected = !!msg.connected;
  const btn = document.getElementById("audio-toggle-btn");
  if (!btn) return;
  if (_audioConnected) {
    btn.textContent = "🔇 切断";
    btn.style.background = "var(--red)";
    btn.style.color = "#fff";
  } else {
    stopMic();
    btn.textContent = "🎤 接続";
    btn.style.background = "var(--green)";
    btn.style.color = "#000";
    if (msg.error) {
      console.warn("[Audio] disconnected:", msg.error);
      const statusEl = document.getElementById("audio-error-msg");
      if (statusEl) {
        statusEl.textContent = `⚠ ${msg.error}`;
        statusEl.style.display = "block";
        setTimeout(() => { statusEl.style.display = "none"; }, 10000);
      }
    }
  }
}

// ─── パネル要素 ──────────────────────────────────────────────────────────────
const els = {
  statusDot:    document.getElementById("status-dot"),
  statusText:   document.getElementById("status-text"),
  camUserImg:   document.getElementById("cam-user"),
  camRobotImg:  document.getElementById("cam-robot"),
  camUserFps:   document.getElementById("cam-user-fps"),
  camRobotFps:  document.getElementById("cam-robot-fps"),
  camUserVis:   document.getElementById("cam-user-vis"),
  logSim:       document.getElementById("log-sim"),
  logDial:      document.getElementById("log-dial"),
  transcript:   document.getElementById("transcript"),
  motionCur:    document.getElementById("motion-current"),
  motionHist:   document.getElementById("motion-history"),
  phaseBadge:   document.getElementById("phase-badge"),
  keyStatus:    document.getElementById("key-status"),
};

// ─── WebSocket 接続 ──────────────────────────────────────────────────────────
function connect() {
  ws = new WebSocket(WS_URL);

  ws.onopen = () => {
    setStatus(true);
    clearTimeout(reconnectTimer);
    ws.send(JSON.stringify({ type: "audio_status_req" }));
    ws.send(JSON.stringify({ type: "process_status_req" }));
  };

  ws.onclose = () => {
    setStatus(false);
    reconnectTimer = setTimeout(connect, 2000);
  };

  ws.onerror = () => ws.close();

  ws.onmessage = (ev) => {
    if (ev.data instanceof ArrayBuffer) {
      playReceivedAudio(ev.data);
      return;
    }
    let msg;
    try { msg = JSON.parse(ev.data); } catch { return; }
    dispatch(msg);
  };

  ws.binaryType = "arraybuffer";
}

function setStatus(online) {
  els.statusDot.className    = online ? "dot online" : "dot offline";
  els.statusText.textContent = online ? "Connected" : "Reconnecting…";
  // 切断中はキー操作・音声ボタンを視覚的に無効化（操作しても WS が繋がっていない）
  document.querySelectorAll("[data-key], #audio-toggle-btn").forEach(el => {
    el.style.opacity       = online ? "" : "0.4";
    el.style.pointerEvents = online ? "" : "none";
  });
}

// ─── メッセージディスパッチ ───────────────────────────────────────────────────
function dispatch(msg) {
  switch (msg.type) {
    case "camera":       handleCamera(msg);      break;
    case "camera_status": handleCameraStatus(msg); break;
    case "log":          handleLog(msg);         break;
    case "transcript":   handleTranscript(msg);  break;
    case "motion":       handleMotion(msg);      break;
    case "phase":        handlePhase(msg);       break;
    case "audio_status":    handleAudioStatus(msg);    break;
    case "process_status":  handleProcessStatus(msg);  break;
    case "test_step":       handleTestStep(msg);        break;
    case "test_request":    handleTestRequest(msg).catch(e => console.warn("[Test]", e)); break;
    case "test_complete":   handleTestComplete(msg);    break;
    case "shutdown_ack":    handleShutdownAck(msg);     break;
  }
}

// ─── カメラパネル ─────────────────────────────────────────────────────────────
function handleCamera(msg) {
  const src = `data:image/jpeg;base64,${msg.data}`;
  if (msg.cam === "user_eye") {
    els.camUserImg.src  = src;
    els.camUserFps.textContent = `${msg.fps} fps`;
    if (msg.robot_visible !== undefined) {
      els.camUserVis.textContent = msg.robot_visible ? "🟢 Robot IN VIEW" : "🟠 Robot NOT IN VIEW";
      els.camUserVis.className   = msg.robot_visible ? "vis-badge visible" : "vis-badge hidden";
    }
  } else if (msg.cam === "ego_view") {
    els.camRobotImg.src  = src;
    els.camRobotFps.textContent = `${msg.fps} fps`;
  }
}

function handleCameraStatus(msg) {
  if (msg.status === "waiting") {
    if (els.camUserImg.src) els.camUserImg.removeAttribute("src");
    const noUser = document.getElementById("cam-user-no");
    if (noUser) {
      noUser.textContent = msg.message;
      noUser.style.display = "block";
    }
    if (els.camRobotImg.src) els.camRobotImg.removeAttribute("src");
    const noRobot = document.getElementById("cam-robot-no");
    if (noRobot) {
      noRobot.textContent = msg.message;
      noRobot.style.display = "block";
    }
  }
}

// ─── ターミナルログパネル ─────────────────────────────────────────────────────
const _logLines = { sim: [], dialogue: [] };

function handleLog(msg) {
  const key  = msg.source === "sim" ? "sim" : "dialogue";
  const el   = key === "sim" ? els.logSim : els.logDial;
  const arr  = _logLines[key];
  const text = typeof msg.text === "string" ? msg.text : String(msg.text ?? "");

  const line = document.createElement("div");
  line.className = "log-line";
  line.textContent = text;
  _colorLogLine(line, text);

  arr.push(line);
  if (arr.length > MAX_LOG_LINES) {
    el.removeChild(arr.shift());
  }
  el.appendChild(line);
  el.scrollTop = el.scrollHeight;
}

function _colorLogLine(el, text) {
  if (text.startsWith("▶") || text.includes("[started")) el.classList.add("log-start");
  else if (text.includes("Error") || text.includes("error")) el.classList.add("log-error");
  else if (text.includes("Warning") || text.includes("warn")) el.classList.add("log-warn");
  else if (text.includes("[Motion]")) el.classList.add("log-motion");
  else if (text.includes("[Phase]"))  el.classList.add("log-phase");
  else if (text.includes("[Vision]") || text.includes("[Camera]")) el.classList.add("log-vision");
}

// ─── 音声対話パネル ──────────────────────────────────────────────────────────
function handleTranscript(msg) {
  const el    = els.transcript;
  const items = el.querySelectorAll(".bubble");

  const bubble = document.createElement("div");
  bubble.className = `bubble ${msg.role}`;

  const label = document.createElement("span");
  label.className = "bubble-label";
  label.textContent = msg.role === "user" ? "部長" : "ロボット";

  const text = document.createElement("span");
  text.className = "bubble-text";
  text.textContent = msg.text;

  const time = document.createElement("span");
  time.className = "bubble-time";
  time.textContent = _timeStr();

  bubble.appendChild(label);
  bubble.appendChild(text);
  bubble.appendChild(time);

  if (items.length >= MAX_TRANSCRIPT) {
    el.removeChild(el.querySelector(".bubble"));
  }
  el.appendChild(bubble);
  el.scrollTop = el.scrollHeight;
}

// ─── 動作パネル ───────────────────────────────────────────────────────────────
const _motionHistory = [];

function handleMotion(msg) {
  _motionHistory.unshift({ name: msg.name, ts: msg.ts });
  if (_motionHistory.length > MAX_MOTION_HIST) _motionHistory.pop();

  els.motionCur.textContent = `▶ ${msg.name}`;
  els.motionCur.classList.add("flash");
  setTimeout(() => els.motionCur.classList.remove("flash"), 800);

  // 履歴リスト再描画
  els.motionHist.innerHTML = "";
  _motionHistory.forEach((m, i) => {
    const row = document.createElement("div");
    row.className = i === 0 ? "motion-row active" : "motion-row";
    row.innerHTML = `<span class="motion-name">${m.name}</span><span class="motion-ts">${_timeStr(m.ts)}</span>`;
    els.motionHist.appendChild(row);
  });
}

// ─── フェーズバッジ ──────────────────────────────────────────────────────────
const _PHASE_COLORS = {
  GREETING:    "#4caf50",
  TOURING:     "#2196f3",
  NEGOTIATING: "#ff9800",
  CLOSING:     "#9c27b0",
};

function handlePhase(msg) {
  const phase = msg.phase.toUpperCase();
  els.phaseBadge.textContent = phase;
  els.phaseBadge.style.background = _PHASE_COLORS[phase] || "#607d8b";
}

// ─── プロセス制御 ────────────────────────────────────────────────────────────
const _processRunning = { sim: true, dialogue: false };

function controlProcess(target) {
  if (!ws || ws.readyState !== WebSocket.OPEN) return;
  const action = _processRunning[target] ? "stop" : "start";
  ws.send(JSON.stringify({ type: "process_control", target, action }));
}

function handleProcessStatus(msg) {
  const target = msg.target;
  const running = !!msg.running;
  _processRunning[target] = running;
  const btnId = target === "sim" ? "sim-ctrl-btn" : "dial-ctrl-btn";
  const btn = document.getElementById(btnId);
  if (!btn) return;
  if (running) {
    btn.textContent = "⏹ 停止";
    btn.style.background = "var(--red)";
    btn.style.color = "#fff";
  } else {
    btn.textContent = "▶ 起動";
    btn.style.background = "var(--green)";
    btn.style.color = "#000";
  }
}

// ─── キーボード制御 ──────────────────────────────────────────────────────────
const _KEY_LABELS = {
  ArrowUp:    "↑ 前進",
  ArrowDown:  "↓ 後退",
  ArrowLeft:  "← 左転向",
  ArrowRight: "→ 右転向",
  " ":        "SPACE 180°反転",
};

let _lastKeyTs = 0;

document.addEventListener("keydown", (e) => {
  if (!_KEY_LABELS[e.key]) return;
  e.preventDefault();

  const now = Date.now();
  if (now - _lastKeyTs < 80) return;  // デバウンス 80ms
  _lastKeyTs = now;

  sendKey(e.key);
  els.keyStatus.textContent = _KEY_LABELS[e.key];
  els.keyStatus.classList.add("key-flash");
  setTimeout(() => els.keyStatus.classList.remove("key-flash"), 300);
});

// タッチ/クリックボタン対応
document.querySelectorAll("[data-key]").forEach(btn => {
  btn.addEventListener("click", () => {
    const key = btn.dataset.key;
    sendKey(key);
    els.keyStatus.textContent = _KEY_LABELS[key] || key;
    els.keyStatus.classList.add("key-flash");
    setTimeout(() => els.keyStatus.classList.remove("key-flash"), 300);
  });
});

function sendKey(key) {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ type: "key", key }));
  } else {
    els.keyStatus.textContent = "⚠ 切断中";
    els.keyStatus.classList.add("key-flash");
    setTimeout(() => els.keyStatus.classList.remove("key-flash"), 600);
  }
}

// ─── ユーティリティ ───────────────────────────────────────────────────────────
function _timeStr(ts) {
  const d = ts ? new Date(ts * 1000) : new Date();
  return d.toTimeString().slice(0, 8);
}

// ─── テストモード ────────────────────────────────────────────────────────────
const _TEST_LABELS = {
  bridge_start:   "bridge.py 起動",
  ws_connection:  "WebSocket 接続",
  zmq_camera:     "カメラ ZMQ",
  deploy_check:   "Deploy 確認",
  dialogue_check: "対話システム",
  panels_check:   "WebUI パネル",
  tts_test:       "TTS 音声テスト",
  mic_permission: "マイク許可",
  echo_test:      "音声エコー",
  move_test:      "移動コマンド",
};
const _TEST_ICONS = {
  running: '<span class="spin">↻</span>',
  ok:      "✅",
  fail:    "❌",
  skip:    "⏭",
};

const _testStepEls  = {};
let   _testMicStream = null;

function handleTestStep(msg) {
  const overlay = document.getElementById("test-overlay");
  const list    = document.getElementById("test-steps-list");
  if (overlay && !overlay.classList.contains("active")) {
    overlay.classList.add("active");
  }

  const { name, status, msg: detail } = msg;
  const label = _TEST_LABELS[name] || name;

  if (!_testStepEls[name]) {
    const row = document.createElement("div");
    row.className = "test-step-row";
    row.innerHTML =
      `<span class="test-icon"></span>` +
      `<span class="test-name">${label}</span>` +
      `<span class="test-detail"></span>`;
    list.appendChild(row);
    _testStepEls[name] = row;
  }

  const row = _testStepEls[name];
  row.className = `test-step-row ${status}`;
  row.querySelector(".test-icon").innerHTML   = _TEST_ICONS[status] || "?";
  if (detail) row.querySelector(".test-detail").textContent = detail;

  if (detail) {
    const box = document.getElementById("test-status-box");
    if (box) box.textContent = detail;
  }
}

async function handleTestRequest(msg) {
  const action = msg.action;

  if (action === "panels_check") {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "test_panels_ready" }));
    }

  } else if (action === "start_audio_test") {
    // bridge から送られてくる次のバイナリ音声チャンクで audio_test_played を返す
    await _ensureAudioCtx();
    _testAudioPending = true;

  } else if (action === "mic_permission") {
    const box = document.getElementById("test-status-box");
    if (box) box.textContent = "[マイク許可を待っています]";
    try {
      _testMicStream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type: "test_mic_status", granted: true }));
      }
      if (box) box.textContent = "マイク許可取得 ✅";
    } catch (e) {
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type: "test_mic_status", granted: false, error: e.message }));
      }
      if (box) box.textContent = `マイク許可エラー: ${e.message}`;
    }

  } else if (action === "start_echo") {
    const box = document.getElementById("test-status-box");
    if (box) box.textContent = "話してください — 自分の声が返ってきたら成功";
    _testEchoActive = true;   // 次の受信音声再生完了で echo_played を送信
    await startMic();

  } else if (action === "stop_echo") {
    stopMic();
    _testEchoActive = false;
    const box = document.getElementById("test-status-box");
    if (box) box.textContent = "エコーテスト終了";
  }
}

function requestShutdown() {
  if (!confirm('全プロセスを終了してシステムをシャットダウンしますか？\n（sim / dialogue / bridge がすべて停止します）')) return;
  const btn = document.getElementById('shutdown-btn');
  if (btn) { btn.disabled = true; btn.textContent = '終了中...'; }
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({type: 'shutdown'}));
  }
}

function handleShutdownAck(msg) {
  const overlay = document.getElementById('shutdown-overlay');
  const msgEl   = document.getElementById('shutdown-msg');
  if (msgEl) msgEl.textContent = msg.msg || 'シャットダウン中...';
  if (overlay) overlay.classList.add('active');
  setTimeout(() => { if (ws) ws.close(); }, 2000);
}

function handleTestComplete(msg) {
  const overlay = document.getElementById("test-overlay");
  if (overlay) overlay.classList.remove("active");

  if (msg.success) {
    const banner = document.getElementById("test-done-banner");
    if (banner) banner.style.display = "block";
  }
}

// ─── 起動 ────────────────────────────────────────────────────────────────────
connect();
