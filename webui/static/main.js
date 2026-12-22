

const WS_URL = `ws://${location.host}/ws`;
const MAX_LOG_LINES    = 300;
const MAX_TRANSCRIPT   = 100;
const MAX_MOTION_HIST  = 30;

let ws = null;
let reconnectTimer = null;
let _shutdownRequested = false;   // ⏻ 終了の後は再接続しない(bridge は落ちるのが正常)

const LISTEN_ONLY = new URLSearchParams(location.search).has("listen");
const YOLO_VIEW = new URLSearchParams(location.search).get("view") === "yolo";
const REAL_ROBOT = new URLSearchParams(location.search).has("real");   // run_realrobot.sh が実機の時だけ付ける
let _audioCtx       = null;
let _micStream      = null;
let _micNode        = null;
let _scheduleTime   = 0;
let _audioConnected = false;
let _micStarting    = false;  // startMic() の二重呼び出しを防止
let _testAudioPending = false;  // audio_output_test: 次の再生完了で audio_test_played を送信
let _testEchoActive   = false;  // echo_test: 次の再生完了で echo_played を送信

// ─── 音声認識 (Web Speech API / Whisper 相当) ────────────────────────────────
let _recognition = null;

function startSpeechRecognition() {
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (LISTEN_ONLY) return;
  if (!SR) { console.warn("[STT] SpeechRecognition API not available"); return; }
  if (_recognition) return;

  _recognition = new SR();
  _recognition.lang = 'ja-JP';
  _recognition.continuous = true;
  _recognition.interimResults = true;
  _recognition.maxAlternatives = 1;

  _recognition.onresult = (e) => {
    let finalText = '';
    let interimText = '';
    for (let i = e.resultIndex; i < e.results.length; i++) {
      if (e.results[i].isFinal) finalText  += e.results[i][0].transcript;
      else                       interimText += e.results[i][0].transcript;
    }
    const box = document.getElementById('interim-box');
    if (box) box.textContent = interimText ? `🎤 ${interimText}` : '';

    if (finalText.trim()) {
      if (box) box.textContent = '';
      if (ws && ws.readyState === WebSocket.OPEN)
        ws.send(JSON.stringify({ type: 'user_transcript', text: finalText.trim() }));
    }
  };

  _recognition.onerror = (e) => {
    if (e.error === 'not-allowed' || e.error === 'service-not-allowed')
      stopSpeechRecognition();
    // no-speech / audio-capture は onend で自動リスタート
  };

  _recognition.onend = () => {
    if (_recognition && _audioConnected) {
      try { _recognition.start(); } catch (_) {}
    }
  };

  try {
    _recognition.start();
    console.log('[STT] started (ja-JP)');
  } catch (e) {
    console.warn('[STT] start failed:', e);
    _recognition = null;
  }
}

function stopSpeechRecognition() {
  if (_recognition) {
    _recognition.onend = null;
    try { _recognition.stop(); } catch (_) {}
    _recognition = null;
  }
  const box = document.getElementById('interim-box');
  if (box) box.textContent = '';
}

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
  if (LISTEN_ONLY) return;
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
  if (LISTEN_ONLY) { await _ensureAudioCtx(); return; }  // 対話側の接続を切らない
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
  if (_audioConnected) _micOverlay(false);
  const btn = document.getElementById("audio-toggle-btn");
  if (!btn) return;
  if (_audioConnected) {
    btn.textContent = "🔇 切断";
    btn.style.background = "var(--red)";
    btn.style.color = "#fff";
    startSpeechRecognition();
  } else {
    stopMic();
    stopSpeechRecognition();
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
  camRobotImg:  document.getElementById("cam-robot"),
  camRobotFps:  document.getElementById("cam-robot-fps"),
  camRobotVis:  document.getElementById("cam-robot-vis"),
  logSim:       document.getElementById("log-sim"),
  logDial:      document.getElementById("log-dial"),
  transcript:   document.getElementById("transcript"),
  motionCur:    document.getElementById("motion-current"),
  motionHist:   document.getElementById("motion-history"),
  robotState:   document.getElementById("robot-state"),
  simSession:   document.getElementById("sim-session"),
  phaseBadge:   document.getElementById("phase-badge"),
  mapSvg:            document.getElementById("map-svg"),
  mapDistanceBadge:  document.getElementById("map-distance-badge"),
};

// ─── WebSocket 接続 ──────────────────────────────────────────────────────────
function connect() {
  ws = new WebSocket(WS_URL);

  ws.onopen = () => {
    setStatus(true);
    clearTimeout(reconnectTimer);
    // 再接続時に旧テスト行をクリア
    const tl = document.getElementById("test-list");
    if (tl) tl.innerHTML = "";
    const tb = document.getElementById("test-status-box");
    if (tb) tb.textContent = "";
    ws.send(JSON.stringify({ type: "audio_status_req" }));
    ws.send(JSON.stringify({ type: "process_status_req" }));
    // 部長操作パネル（開発・デバッグ専用）の接続状態を取りにいく
    ws.send(JSON.stringify({ type: "user_ctl_status_req" }));
    // 聞くだけ: ロボット音声の写しだけを受け取る。再接続のたびに申し出る
    if (LISTEN_ONLY) ws.send(JSON.stringify({ type: "listen_audio" }));
    if (YOLO_VIEW) ws.send(JSON.stringify({ type: "yolo_status_req" }));
  };

  ws.onclose = () => {
    setStatus(false);
    if (_shutdownRequested) {
      const msgEl = document.getElementById('shutdown-msg');
      if (msgEl) msgEl.textContent = '終了しました。手元のランチャーも数十秒で閉じます。このタブは閉じてください。';
      return;
    }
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
  document.querySelectorAll("[data-key], [data-uc], #audio-toggle-btn").forEach(el => {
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
    case "robot_state":  handleRobotState(msg);  break;
    case "sim_session":  handleSimSession(msg);  break;
    case "qual_session": handleQualSession(msg); break;
    case "phase":        handlePhase(msg);       break;
    case "insight":      handleInsight(msg);     break;
    case "report":       handleReport(msg);      break;
    case "detection":    handleDetection(msg); if (YOLO_VIEW) _yoloDetection(msg); break;
    case "yolo_camera":  _yoloCamera(msg);       break;
    case "yolo_vlm":     _yoloVlm(msg);          break;
    case "person_attrs": _yoloAttrs(msg);        break;
    case "nav_path":     handleNavPath(msg);     break;
    case "audio_status":    handleAudioStatus(msg);    break;
    case "process_status":  handleProcessStatus(msg);  break;
    case "test_step":       handleTestStep(msg);        break;
    case "test_request":    handleTestRequest(msg).catch(e => console.warn("[Test]", e)); break;
    case "test_complete":   handleTestComplete(msg);    break;
    case "shutdown_ack":    handleShutdownAck(msg);     break;
    case "map_layout":      handleMapLayout(msg); _renderNavPath(); break;
    case "map_state":       handleMapState(msg);        break;
    case "map_status":      handleMapStatus(msg);       break;
    case "user_ctl_status": handleUserCtlStatus(msg);   break;
    case "user_ctl_ack":    handleUserCtlAck(msg);      break;
    case "qual_reset_ack":  _sysresetNotice(msg.ok ? "リセット: simhost が受け付けました" : "リセット: ✖ " + (msg.message || ""), msg.ok); break;
    case "user_estimate_status": handleUserEstimateStatus(msg); break;
    case "version":        handleVersion(msg);          break;
  }
}

// bridge が配信している版をヘッダに出す。直したはずの画面が古いままに見えたとき、
// 古い bridge が生き残っているのかブラウザのキャッシュなのかをここで切り分ける。
function handleVersion(msg) {
  const el = document.getElementById("webui-version");
  if (el) el.textContent = msg.text || "?";
}

let _userEstStatus = null;     // {state, detail, calls, model, interval_s}
let _userEstRecvTs = 0;

const _USER_EST_LABEL = {
  ok:          "推定中",
  starting:    "起動中",
  no_frame:    "カメラ映像がまだ届いていません",
  no_pose:     "ロボットの位置が取れません（対話プロセスは動いていますか）",
  not_visible: "一人称カメラに写っていません",
  low_conf:    "自信が足りません",
  api_error:   "VLM の呼び出しに失敗しています",
  rejected:    "答えが妥当でないので捨てました",
  error:       "推定ループがエラーです",
};

function handleUserEstimateStatus(msg) {
  _userEstStatus = msg;
  _userEstRecvTs = Date.now();
  _refreshUserEstimate();      // 推定なしの理由表示をすぐ更新する
}

// 「VLM: …」の 1 行。推定器の生死と、出ていない理由を書く。
function _userEstLine() {
  if (!_userEstStatus) return "VLM: 推定サービスからの受信なし（起動していますか）";
  const quiet = (Date.now() - _userEstRecvTs) / 1000;
  if (quiet > 15) return `VLM: ${quiet.toFixed(0)} 秒間 無応答（推定サービスが落ちています）`;
  const st = _userEstStatus.state || "?";
  const label = _USER_EST_LABEL[st] || st;
  const calls = (_userEstStatus.calls === undefined) ? "" : ` / 呼び出し ${_userEstStatus.calls} 回`;
  const model = _userEstStatus.model ? ` / ${_userEstStatus.model}` : "";
  return `VLM: ${label}${calls}${model}`;
}

function handleCamera(msg) {
  // カメラ映像として出すのは ego_view(ロボット主観) と user_view(店長主観) だけ。
  // store_view などの俯瞰は主催者環境専用で、bridge 側で捨てているのでここには来ない。
  if (msg.cam === "ego_view") {
    els.camRobotImg.src = `data:image/jpeg;base64,${msg.data}`;
    els.camRobotFps.textContent = `${msg.fps} fps`;
    const no = document.getElementById("cam-robot-no");
    if (no) no.style.display = "none";
    return;
  }
  // 店長一人称。届き始めたかどうか**だけ**で判断する（設定では切り替えない）。
  if (msg.cam === "user_view") {
    const img = document.getElementById("cam-user");
    const un  = document.getElementById("cam-user-unavailable");
    if (un) un.style.display = "none";
    if (img) {
      img.style.display = "";
      img.src = `data:image/jpeg;base64,${msg.data}`;
    }
    const fps = document.getElementById("cam-user-fps");
    if (fps) fps.textContent = `${msg.fps} fps`;
  }
}

function handleCameraStatus(msg) {
  // ロボット一人称のみが対象。
  if (msg.status === "waiting") {
    if (els.camRobotImg.src) els.camRobotImg.removeAttribute("src");
    els.camRobotFps.textContent = "— fps";
    const no = document.getElementById("cam-robot-no");
    if (no) {
      no.textContent = msg.message;
      no.style.display = "block";
    }
  }
}

// 部長の検出バッジ（一人称カメラ上のオーバーレイ）。
// 旧 robot_in_user_view（部長の視界にロボットが入っているか）は配信元ごと
// 消えたので、逆向きの「ロボットが部長を見つけられているか」に置き換えた。
// 値は VLM の推定なので、文言でそれと分かるようにする。
function _updateUserDetectBadge(user, ageSec) {
  const b = els.camRobotVis;
  if (!b) return;
  if (!user) {
    b.textContent = "⚫ 部長 未検出";
    b.className = "vis-badge hidden";
    return;
  }
  const conf = (user.conf === null || user.conf === undefined)
    ? null : Math.round(user.conf * 100);
  const confStr = conf === null ? "確度不明" : `確度${conf}%`;
  if (ageSec !== null && ageSec > USER_STALE_S) {
    b.textContent = `🟠 部長 推定(${confStr}・${ageSec.toFixed(1)}s前)`;
    b.className = "vis-badge stale";
  } else {
    b.textContent = `🟢 部長 推定検出(${confStr})`;
    b.className = "vis-badge visible";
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
  _motionHistory.unshift({ name: msg.name, desc: msg.desc || "", ts: msg.ts });
  if (_motionHistory.length > MAX_MOTION_HIST) _motionHistory.pop();

  // 具体的に何のモーションか: 名前 + 日本語説明（dialogueログの説明をそのまま表示）
  els.motionCur.textContent = msg.desc ? `▶ ${msg.name} — ${msg.desc}` : `▶ ${msg.name}`;
  els.motionCur.classList.add("flash");
  setTimeout(() => els.motionCur.classList.remove("flash"), 800);

  // 履歴リスト再描画
  els.motionHist.innerHTML = "";
  _motionHistory.forEach((m, i) => {
    const row = document.createElement("div");
    row.className = i === 0 ? "motion-row active" : "motion-row";
    const label = m.desc ? `${m.name} <span class="motion-desc">${m.desc}</span>` : m.name;
    row.innerHTML = `<span class="motion-name">${label}</span><span class="motion-ts">${_timeStr(m.ts)}</span>`;
    els.motionHist.appendChild(row);
  });
}

// ─── ロボット状態バッジ（案内中/到着/向き直り。同時多展開の把握用） ─────────
// 予選セッション: sim.log の「[mjlab_sim] session: …」を
// そのまま表示する。リセット受理 → アナウンス → 対話開始 #n → 終了 の順に来る。
function handleSimSession(msg) {
  if (!els.simSession) return;
  const t = String(msg.text || "");
  const active = /対話開始/.test(t);
  const over = /終了|idle/.test(t) && !active;
  els.simSession.textContent = `🕒 予選セッション: ${t}`;
  els.simSession.className = "robot-state" + (active ? " arrived" : (over ? " active" : ""));
}

let _robotStateResetTimer = null;

function handleRobotState(msg) {
  if (!els.robotState) return;
  const jpDest = (d) => _locLabel(d);
  let text = "🧭 状態: 待機中", cls = "", holdMs = 0;
  switch (msg.state) {
    case "guiding":
      text = `🚶 案内中 → ${jpDest(msg.detail)}（到着までつなぎトーク中）`;
      cls = "active"; holdMs = 0;  // 到着/失敗イベントまで保持
      break;
    case "arrived":
      text = `✅ 到着: ${jpDest(msg.detail)}`; cls = "arrived"; holdMs = 8000;
      break;
    case "nav_failed":
      text = `⚠ 未到達: ${jpDest(msg.detail)}`; cls = "active"; holdMs = 8000;
      break;
    case "facing":
      text = `🔄 向き直り → ${jpDest(msg.detail)}`; cls = "active"; holdMs = 6000;
      break;
    case "idle_face":
      text = "🔄 部長へ向き直り（アイドル正対）"; cls = "active"; holdMs = 6000;
      break;
    case "face_user":
      text = "🔄 部長へ向き直り（歩行完了後）"; cls = "active"; holdMs = 6000;
      break;
  }
  els.robotState.textContent = text;
  els.robotState.className = "robot-state" + (cls ? ` ${cls}` : "");
  if (_robotStateResetTimer) { clearTimeout(_robotStateResetTimer); _robotStateResetTimer = null; }
  if (holdMs > 0) {
    _robotStateResetTimer = setTimeout(() => {
      els.robotState.textContent = "🧭 状態: 待機中";
      els.robotState.className = "robot-state";
    }, holdMs);
  }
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

// ─── 内省: 審査カバレッジ ────────────────────────────────────────────────────
// bridge が対話ログの "[内省] {json}" を insight として配信してくる。
// kind="coverage": 予選12項目のリスト(数秒おき・変化時のみ)。
// kind="advice":   埋まっていない項目を埋める一手(店長へ system 注入済みの写し)。
const _INSIGHT_STATE_LABELS = {
  ok: "済", todo: "未", coached: "指導中", video: "動画で確認",
};
function handleInsight(msg) {
  if (msg.kind === "coverage" && Array.isArray(msg.items)) {
    const list = document.getElementById("insight-list");
    if (!list) return;
    list.innerHTML = "";
    for (const it of msg.items) {
      const chip = document.createElement("span");
      chip.className = `insight-chip ${it.state}`;
      chip.textContent = it.q;
      chip.title = `${it.label} — ${_INSIGHT_STATE_LABELS[it.state] || it.state}`;
      list.appendChild(chip);
    }
  } else if (msg.kind === "advice" && msg.advice) {
    const box = document.getElementById("insight-advice");
    if (!box) return;
    box.style.display = "";
    box.textContent = `💡 ${msg.target}: ${msg.advice}`;
  } else if (msg.kind === "global" && msg.advice) {
    // 全体内省(3 分過ぎ、対話全体を Q1/Q2/Q3/Q4 で採点して改善点 1 つ)
    const box = document.getElementById("insight-advice");
    if (!box) return;
    const sc = msg.scores ? Object.entries(msg.scores).map(([q, v]) => `${q}=${v}`).join(" ") : "";
    box.style.display = "";
    box.textContent = `🧭 全体内省(${Math.round(msg.elapsed_s || 0)}s) ${sc} → ${msg.target}: ${msg.advice}`;
  }
}

function _downloadUrl(url, filename) {
  const a = document.createElement("a");
  a.href = url; a.download = filename || ""; a.style.display = "none";
  document.body.appendChild(a); a.click();
  setTimeout(() => a.remove(), 1000);
}
function handleReport(msg) {
  if (msg.kind !== "session_report") return;
  const box = document.getElementById("report-box");
  const info = document.getElementById("report-info");
  if (box) box.style.display = "";
  if (info) {
    info.textContent = `📝 レポート生成(${msg.stop_reason || "終了"}): 内省FB ${msg.feedback_count ?? "?"} 件`
      + (msg.self_eval ? " + GPT採点" : "") + " → session_logs/";
  }
}
function downloadLatestReport(ext) {
  _downloadUrl(`/reports/latest.${ext}`, "");
}

// ─── 機械的画像検知(YOLO/HOG)の枠 ────────────────────────────────
// dialogue が "[検知枠] {json}" で流す検出結果(bridge: type="detection")を、
// Robot POV の <img> に重ねた <canvas> へ描く。bbox は元画像のピクセル座標なので、
// img_w/img_h で正規化してから表示矩形へ写像する。1.5 秒新しい検出が来なければ
// 枠を消す(対話側は未検出を 2 秒毎の心拍でしか送らないため)。
let _detLastFoundAt = 0;
let _detClearTimer = null;
function _detCanvas() {
  const img = els.camRobotImg;
  const cv = document.getElementById("cam-robot-box");
  if (!img || !cv) return null;
  // object-fit: contain の <img> は要素矩形 = 映像矩形。親(.cam-body)基準の位置へ合わせる
  const parent = cv.parentElement;
  const pr = parent.getBoundingClientRect();
  const ir = img.getBoundingClientRect();
  if (ir.width < 2 || ir.height < 2) return null;
  cv.style.left = `${ir.left - pr.left}px`;
  cv.style.top  = `${ir.top - pr.top}px`;
  cv.style.width  = `${ir.width}px`;
  cv.style.height = `${ir.height}px`;
  if (cv.width !== Math.round(ir.width) || cv.height !== Math.round(ir.height)) {
    cv.width = Math.round(ir.width);
    cv.height = Math.round(ir.height);
  }
  return cv;
}
function _detClear() {
  const cv = document.getElementById("cam-robot-box");
  if (!cv) return;
  cv.getContext("2d").clearRect(0, 0, cv.width, cv.height);
  cv.style.display = "none";
}
function handleDetection(msg) {
  if (msg.kind !== "detection") return;
  const badge = document.getElementById("cam-robot-det");
  const be = msg.backend || "?";
  if (be === "off") {
    if (badge) { badge.textContent = "検知: 無効(YOLO/HOG なし)"; badge.className = "det-badge off"; }
    _detClear();
    return;
  }
  if (!msg.found || !Array.isArray(msg.bbox) || !msg.img_w || !msg.img_h) {
    if (badge) { badge.textContent = `検知: ${be.toUpperCase()} 部長なし`; badge.className = "det-badge missing"; }
    // 直近の検出から 1.5 秒以内なら枠は残す(未検出の心拍で即消えてちらつくのを防ぐ)
    if (Date.now() - _detLastFoundAt > 1500) _detClear();
    return;
  }
  _detLastFoundAt = Date.now();
  const cv = _detCanvas();
  if (!cv) return;
  const [x1, y1, x2, y2] = msg.bbox;
  const sx = cv.width / msg.img_w, sy = cv.height / msg.img_h;
  const ctx = cv.getContext("2d");
  ctx.clearRect(0, 0, cv.width, cv.height);
  cv.style.display = "block";
  const rx = x1 * sx, ry = y1 * sy, rw = (x2 - x1) * sx, rh = (y2 - y1) * sy;
  ctx.lineWidth = 3;
  ctx.strokeStyle = msg.source === "face_user" ? "#f0c000" : "#3fb950";
  ctx.strokeRect(rx, ry, rw, rh);
  // 画面中心線と検出中心(正対の判断に使う横ずれ)を描く
  ctx.setLineDash([4, 4]);
  ctx.lineWidth = 1;
  ctx.strokeStyle = "rgba(255,255,255,0.5)";
  ctx.beginPath(); ctx.moveTo(cv.width / 2, 0); ctx.lineTo(cv.width / 2, cv.height); ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = ctx.strokeStyle = msg.source === "face_user" ? "#f0c000" : "#3fb950";
  ctx.beginPath(); ctx.arc(rx + rw / 2, ry + rh / 2, 4, 0, Math.PI * 2); ctx.fill();
  // 向き 4 クラス(avatar_orient_yolov8n.pt)があれば表示。1 クラスモデルでは orient=null
  const ORIENT_JA = {front: "正面", back: "後ろ", left: "左横顔", right: "右横顔"};
  const orientTxt = msg.orient ? ` ${ORIENT_JA[msg.orient] || msg.orient}` : "";
  const label = `部長${orientTxt} ${(msg.conf ?? 0).toFixed(2)}  ${msg.offset_deg >= 0 ? "+" : ""}${msg.offset_deg ?? "?"}°`;
  ctx.font = "bold 12px ui-monospace, monospace";
  const tw = ctx.measureText(label).width + 8;
  const ty = ry > 18 ? ry - 18 : ry + rh;
  ctx.fillRect(rx, ty, tw, 18);
  ctx.fillStyle = "#000";
  ctx.fillText(label, rx + 4, ty + 13);
  if (badge) {
    badge.textContent = `検知: ${be.toUpperCase()} 部長${orientTxt} conf ${(msg.conf ?? 0).toFixed(2)} / 中心から ${msg.offset_deg >= 0 ? "+" : ""}${msg.offset_deg}°`;
    badge.className = "det-badge found";
  }
  if (_detClearTimer) clearTimeout(_detClearTimer);
  _detClearTimer = setTimeout(() => {
    if (Date.now() - _detLastFoundAt >= 1500) _detClear();
  }, 1600);
}
window.addEventListener("resize", () => { if (Date.now() - _detLastFoundAt < 1500) _detCanvas(); });

const SVG_NS = "http://www.w3.org/2000/svg";
const MAP_SCALE = 100; // 1m = 100px
const DEFAULT_BOUNDS = {x_min: -0.5, x_max: 9.5, y_min: -2.5, y_max: 3.0};
let _mapBounds = null;

// 部長の推定が「古い」とみなす秒数と、マーカーを消すまでの秒数。
const USER_STALE_S  = 3.0;   // これを超えたら薄く描き、経過秒を明示する
const USER_ABSENT_S = 10.0;  // これを超えたら「推定なし」に戻す

function _mapToSvg(x, y) {
  const b = _mapBounds || DEFAULT_BOUNDS;
  const px = (x - b.x_min) * MAP_SCALE;
  const py = (b.y_max - y) * MAP_SCALE;   // SVG は下向き正 → 上下反転する
  return [px, py];
}

// 場所の一覧は map_layout（= configs/locations.json）から受け取る。
// ブラウザ側に座標表を持たない（旧 _LOC_POINTS は廃止）。
let _locations = [];              // [{id, label, x, y, facing?, note?}, ...]
let _locById   = Object.create(null);

function _locLabel(id) {
  const l = _locById[id];
  return (l && l.label) ? l.label : id;
}

function _svgEl(tag, attrs, text) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  if (text !== undefined) el.textContent = text;
  return el;
}

function _rectWorld(cx, cy, hdx, hdy, cls) {
  const [x1, y1] = _mapToSvg(cx - hdx, cy - hdy);
  const [x2, y2] = _mapToSvg(cx + hdx, cy + hdy);
  return _svgEl("rect", {
    x: Math.min(x1, x2), y: Math.min(y1, y2),
    width: Math.abs(x2 - x1), height: Math.abs(y2 - y1), class: cls,
  });
}

function _textWorld(wx, wy, text, cls, anchor = "middle") {
  const [px, py] = _mapToSvg(wx, wy);
  return _svgEl("text", {x: px, y: py, "text-anchor": anchor, class: cls}, text);
}

function handleMapLayout(msg) {
  _mapBounds = msg.bounds || DEFAULT_BOUNDS;
  _locations = Array.isArray(msg.locations) ? msg.locations : [];
  _locById = Object.create(null);
  _locations.forEach(l => { _locById[l.id] = l; });
  // 部長操作パネルの地点プルダウンも同じ一覧から作る（座標表は持たない）
  fillUserCtlLocations();

  const svg = els.mapSvg;
  if (!svg) return;
  svg.innerHTML = "";

  // 床（ベージュ）
  const b = _mapBounds;
  const [fx1, fy1] = _mapToSvg(b.x_min, b.y_min);
  const [fx2, fy2] = _mapToSvg(b.x_max, b.y_max);
  svg.appendChild(_svgEl("rect", {
    x: Math.min(fx1, fx2), y: Math.min(fy1, fy2),
    width: Math.abs(fx2 - fx1), height: Math.abs(fy2 - fy1), class: "map-floor",
  }));

  // 店の境界（物理的な壁は無く、床に引かれた黄色いライン）
  (msg.boundaries || []).forEach(([cx, cy, hdx, hdy]) =>
    svg.appendChild(_rectWorld(cx, cy, Math.max(hdx, 0.03), Math.max(hdy, 0.03), "map-boundary")));

  // 玄関土間（ロボット立入不可）
  if (msg.genkan) {
    const [gx, gy, ghx, ghy] = msg.genkan;
    svg.appendChild(_rectWorld(gx, gy, ghx, ghy, "map-genkan"));
    svg.appendChild(_textWorld(gx, gy + 0.05, "玄関 (立入不可)", "map-location-label"));
  }

  // 什器（商品陳列棚 = 白い矩形）
  (msg.obstacles || []).forEach(([cx, cy, hdx, hdy]) =>
    svg.appendChild(_rectWorld(cx, cy, hdx, hdy, "map-obstacle")));

  // 丸テーブルと、その周りの立入禁止円（床に赤く描いてある r=0.70m）
  if (msg.table) {
    const t = msg.table;
    const [tx, ty] = _mapToSvg(t.cx, t.cy);
    svg.appendChild(_svgEl("circle",
      {cx: tx, cy: ty, r: (t.r_keepout || 0.7) * MAP_SCALE, class: "map-keepout"}));
    svg.appendChild(_svgEl("circle",
      {cx: tx, cy: ty, r: (t.r_top || 0.2) * MAP_SCALE, class: "map-table"}));
    svg.appendChild(_textWorld(t.cx, t.cy - (t.r_keepout || 0.7) - 0.18,
                               "丸テーブル (半径0.70m 立入禁止)", "map-label-red"));
  }

  // 移動先候補の青い円 35 点（床のマーカー）。goto の目標はこの点。
  (msg.grid_points || []).forEach(([gx, gy]) => {
    const [px, py] = _mapToSvg(gx, gy);
    svg.appendChild(_svgEl("circle", {cx: px, cy: py, r: 5, class: "map-grid-point"}));
  });

  // 什器の注記
  svg.appendChild(_textWorld(3.75, 2.95, "商品陳列棚 (奥棚)", "map-label-muted"));
  svg.appendChild(_textWorld(7.95, 1.00, "商品陳列棚 (突き当たり)", "map-label-muted"));
  svg.appendChild(_textWorld(0.0, 0.28, "入口(原点)", "map-label-red"));

  // 名前付き地点（configs/locations.json が正。ここには座標表を持たない）
  _locations.forEach(l => {
    const [px, py] = _mapToSvg(l.x, l.y);
    svg.appendChild(_svgEl("circle", {cx: px, cy: py, r: 4.5, class: "map-location"}));
    svg.appendChild(_svgEl("text", {x: px + 7, y: py + 4, class: "map-location-label"}, l.label));
  });
  if (_locations.length === 0) {
    // 「地点が 1 つも出ない」ことが不具合ではなく設定の問題だと分かるようにする
    svg.appendChild(_textWorld(4.5, -2.15,
      `⚠ 場所定義が読み込まれていません (${msg.locations_path || "configs/locations.json"})`,
      "map-label-red"));
  }

  // ロボットマーカー（真値）
  {
    const g = _svgEl("g", {id: "map-robot"});
    g.style.display = "none";
    g.appendChild(_svgEl("line", {class: "map-robot-heading"}));
    g.appendChild(_svgEl("circle", {r: 9, class: "map-robot"}));
    svg.appendChild(g);
  }
  // 部長マーカー（**推定**。真値と見分けがつくよう破線 + 誤差円 + "推定" タグ）
  {
    const g = _svgEl("g", {id: "map-user"});
    g.style.display = "none";
    g.appendChild(_svgEl("circle", {r: 26, class: "map-user-uncertainty"}));
    g.appendChild(_svgEl("line", {class: "map-user-heading"}));
    g.appendChild(_svgEl("circle", {r: 9, class: "map-user"}));
    g.appendChild(_svgEl("text", {class: "map-user-tag", "text-anchor": "middle"}, "推定"));
    svg.appendChild(g);
  }
  const distLine = _svgEl("line", {id: "map-distance-line", class: "map-distance"});
  distLine.style.display = "none";
  svg.appendChild(distLine);
}

// world (cosθ, sinθ) → screen (cosθ, −sinθ)。
// 旧コードはマップ全体を 90°回転していたので (sinθ, cosθ) だった。回転をやめた
// ぶん、向きベクトルの変換も戻す必要がある（ここを直し忘れると、位置は合って
// いるのに向きだけ 90°ずれる）。
function _headingScreenDelta(yaw, len) {
  return [Math.cos(yaw) * len, -Math.sin(yaw) * len];
}

function _updateMapMarker(who, x, y, yaw, hasYaw = true) {
  const g = document.getElementById(`map-${who}`);
  if (!g) return;
  g.style.display = "";
  const [px, py] = _mapToSvg(x, y);
  g.querySelectorAll("circle").forEach(c => {
    c.setAttribute("cx", px);
    c.setAttribute("cy", py);
  });
  const tag = g.querySelector("text");
  if (tag) { tag.setAttribute("x", px); tag.setAttribute("y", py - 32); }
  const heading = g.querySelector("line");
  if (heading) {
    if (!hasYaw) {
      heading.style.display = "none";     // 向きが推定できていないなら描かない
    } else {
      heading.style.display = "";
      const [dx, dy] = _headingScreenDelta(yaw, 18);
      heading.setAttribute("x1", px);
      heading.setAttribute("y1", py);
      heading.setAttribute("x2", px + dx);
      heading.setAttribute("y2", py + dy);
    }
  }
}

let _mapRobotPos = null;      // ロボット = 真値
let _mapUserPos  = null;      // 部長 = 推定（無いことがある）
let _mapUserRecvTs = 0;       // 推定を最後に受け取ったブラウザ時刻(ms)

function _mapAreaLabel(x, y) {
  const depth = x < 2.5 ? "手前(入口付近)" : (x < 5.5 ? "真ん中" : "店奥(突き当たり側)");
  const lane  = y > 1.2 ? "奥棚側の通路" : (y < -0.8 ? "観客側の通路" : "中央通路");
  return `${depth}・${lane}`;
}

function _mapHeadingLabel(yaw) {
  let deg = yaw * 180 / Math.PI;
  while (deg > 180) deg -= 360;
  while (deg < -180) deg += 360;
  if (deg >= -45 && deg < 45)   return "店奥(突き当たり)";   // +x
  if (deg >= 45 && deg < 135)   return "奥棚側";             // +y
  if (deg >= 135 || deg < -135) return "入口(玄関)";         // -x
  return "観客側";                                           // -y
}

function _normRad(a) {
  while (a >  Math.PI) a -= 2 * Math.PI;
  while (a < -Math.PI) a += 2 * Math.PI;
  return a;
}

// 部長の視線の推定: 推定した体の向きから「何を見ていそうか」を機械推定する。
// 位置も向きも推定なので、呼び出し側で必ず「推定」と添えること。
function _gazeLabel(user, robot) {
  const toRobot = Math.atan2(robot.y - user.y, robot.x - user.x);
  if (Math.abs(_normRad(toRobot - user.yaw)) < Math.PI / 6) {
    return "🟢 ロボットの方を向いていそう";
  }
  // 視線レイ（±30°）上にある地点のうち、角度ズレ最小のものへ解決
  let best = null, bestAng = Math.PI / 6;
  for (const l of _locations) {
    const dx = l.x - user.x, dy = l.y - user.y;
    if (Math.hypot(dx, dy) < 0.4) continue;  // ほぼ足元は除外
    const ang = Math.abs(_normRad(Math.atan2(dy, dx) - user.yaw));
    if (ang < bestAng) { bestAng = ang; best = l.label; }
  }
  if (best) return `👀 ${best}の方を見ていそう`;
  return `👀 ${_mapHeadingLabel(user.yaw)}を見ていそう`;
}

// ─── 歩行予定経路（A* 計画）の破線表示 ───────────────────────────────────────
// mjlab_adapter が goto 前に出す "[経路] {json}" を bridge が nav_path として配信。
// kind="nav_path": points=[[x,y],...] を破線ポリラインで描く。
// kind="nav_path_clear": 歩行終了（成否によらず）で消す。
// map_layout の再描画で svg.innerHTML が消えるため、点列は変数に保持して再描画する。
let _navPathPoints = null;
function handleNavPath(msg) {
  if (msg.kind === "nav_path_clear") {
    _navPathPoints = null;
  } else if (msg.kind === "nav_path" && Array.isArray(msg.points)) {
    _navPathPoints = msg.points;
  }
  _renderNavPath();
}
function _renderNavPath() {
  const svg = els.mapSvg;
  if (!svg) return;
  let el = document.getElementById("map-nav-path");
  if (!_navPathPoints || _navPathPoints.length < 2) {
    if (el) el.remove();
    return;
  }
  const pts = _navPathPoints
    .map(([x, y]) => _mapToSvg(x, y).join(",")).join(" ");
  if (!el) {
    el = _svgEl("polyline", {id: "map-nav-path", class: "map-nav-path"});
    // ロボット/部長マーカーより下、床・什器より上に重ねる
    const robotG = document.getElementById("map-robot");
    svg.insertBefore(el, robotG || null);
  }
  el.setAttribute("points", pts);
}

function handleMapState(msg) {
  if (!els.mapSvg) return;
  if (msg.robot) {
    _updateMapMarker("robot", msg.robot.x, msg.robot.y, msg.robot.yaw);
    _mapRobotPos = msg.robot;
  }
  if (msg.user) {
    _mapUserPos = msg.user;
    _mapUserRecvTs = Date.now();
    _updateMapMarker("user", msg.user.x, msg.user.y, msg.user.yaw,
                     msg.user.has_yaw !== false);
  }
  _refreshUserEstimate();
  const noMap = document.getElementById("map-no");
  if (noMap) noMap.style.display = "none";
}

// 部長の推定表示を更新する。map_state が来なくても 1 秒ごとに呼ばれるので、
// 「推定が古くなっていく」ことが黙って見過ごされない。
function _refreshUserEstimate() {
  const st = document.getElementById("user-status");
  const line = document.getElementById("map-distance-line");
  const g = document.getElementById("map-user");

  // 推定の鮮度 = 対話側が付けた age（無ければブラウザ受信からの経過）
  let age = null;
  if (_mapUserPos) {
    const sinceRecv = (Date.now() - _mapUserRecvTs) / 1000;
    age = (_mapUserPos.age === null || _mapUserPos.age === undefined)
      ? sinceRecv : _mapUserPos.age + sinceRecv;
  }

  // 一定時間更新が無ければ「推定なし」に戻す（古い点を出しっぱなしにしない）
  if (!_mapUserPos || age === null || age > USER_ABSENT_S) {
    _mapUserPos = null;
    if (g) g.style.display = "none";
    if (line) line.style.display = "none";
    if (els.mapDistanceBadge) els.mapDistanceBadge.textContent = "— m";
    if (st) {
      st.className = "user-status absent";
      st.textContent = "👤 部長: 推定なし\n"
                     + _userEstLine() + "\n"
                     + "※ 部長の位置は API では取得できない（競技設計）。表示は常に推定値。";
    }
    _updateUserDetectBadge(null, null);
    return;
  }

  const stale = age > USER_STALE_S;
  if (g) g.classList.toggle("stale", stale);
  _updateUserDetectBadge(_mapUserPos, age);

  if (!_mapRobotPos) return;
  const dx = _mapUserPos.x - _mapRobotPos.x, dy = _mapUserPos.y - _mapRobotPos.y;
  const dist = Math.hypot(dx, dy);
  // ロボット正面を基準にした部長の相対方位（-180°〜180°、0°=正面）
  const rel = _normRad(Math.atan2(dy, dx) - _mapRobotPos.yaw);
  const relDeg = rel * 180 / Math.PI;
  const aligned = Math.abs(relDeg) < 20;   // dialogue側 FACE_USER_TOLERANCE_DEG と揃える
  if (line) {
    const [x1, y1] = _mapToSvg(_mapRobotPos.x, _mapRobotPos.y);
    const [x2, y2] = _mapToSvg(_mapUserPos.x, _mapUserPos.y);
    line.setAttribute("x1", x1); line.setAttribute("y1", y1);
    line.setAttribute("x2", x2); line.setAttribute("y2", y2);
    line.style.display = "";
    line.classList.toggle("aligned", aligned);
  }
  if (els.mapDistanceBadge) els.mapDistanceBadge.textContent = `~${dist.toFixed(1)} m`;

  if (st) {
    const conf = (_mapUserPos.conf === null || _mapUserPos.conf === undefined)
      ? "確度不明" : `確度${Math.round(_mapUserPos.conf * 100)}%`;
    const side = aligned ? "ほぼ正対" :
      `${relDeg > 0 ? "左" : "右"}${Math.abs(relDeg).toFixed(0)}°`;
    const gaze = (_mapUserPos.has_yaw === false)
      ? "向きは推定できていない" : _gazeLabel(_mapUserPos, _mapRobotPos);
    st.className = "user-status" + (stale ? " stale" : "");
    st.textContent =
      `👤 部長【推定 / ${_mapUserPos.source || "estimate"} / ${conf} / ${age.toFixed(1)}s前】` +
      (stale ? " ⚠古い\n" : "\n") +
      `推定位置: ${_mapAreaLabel(_mapUserPos.x, _mapUserPos.y)} ` +
      `(≈${_mapUserPos.x.toFixed(1)}, ≈${_mapUserPos.y.toFixed(1)})\n` +
      `向き: ${_mapUserPos.has_yaw === false ? "不明" : _mapHeadingLabel(_mapUserPos.yaw)} / ` +
      `ロボット→部長: 約${dist.toFixed(1)}m・${side}\n` +
      `視線: ${gaze}`;
  }
}

// 1 秒ごとに鮮度だけ描き直す（配信が止まったことが画面から分かるように）
setInterval(_refreshUserEstimate, 1000);

function handleMapStatus(msg) {
  if (msg.status !== "waiting") return;
  const noMap = document.getElementById("map-no");
  if (noMap) {
    noMap.textContent = msg.message;
    noMap.style.display = "block";
  }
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

// ─── 【廃止】キーボードによる部長マーカー操作 ────────────────────────────────
// 旧構成では ↑↓←→ / SPACE を bridge へ送り、ZMQ 5559 → 改造 sim の base_sim.py で
// 部長マーカーを動かしていた。新スタックには 5559 も base_sim.py も無いため、
// 送信経路ごと削除した（押しても何も起きないキーを残すと、動かない理由が
// 分からなくなるため）。
// 部長を動かしたいときは baseline の UserModel
// (move_to / face / gesture / say) か、シミュレータ窓のキー操作を使う。

// ─── ユーティリティ ───────────────────────────────────────────────────────────
function _timeStr(ts) {
  const d = ts ? new Date(ts * 1000) : new Date();
  return d.toTimeString().slice(0, 8);
}

// ─── テストモード ────────────────────────────────────────────────────────────
const _TEST_LABELS = {
  bridge_start:      "bridge.py 起動",
  ws_connection:      "WebSocket 接続",
  sim_ready:          "シミュレーター完全起動待ち",
  zmq_camera:         "一人称カメラ ZMQ (ego_view)",
  map_check:          "空間マップ（姿勢再配信）",
  deploy_check:       "運動制御の接続と自動起立",
  dialogue_check:     "対話システム",
  robot_motion_check: "ロボット動作応答（モーション往復）",
  panels_check:       "WebUI パネル",
  audio_ctx_unlock:   "音声再生の許可",
  audio_output_test:  "音声出力テスト",
  mic_permission:     "マイク許可",
  echo_test:          "音声エコー",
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

  const box = document.getElementById("test-status-box");
  if (box) {
    if (name === "audio_ctx_unlock" && status === "running") {
      // ボタンを直接生成（test_request メッセージへの依存をなくす）
      box.innerHTML = "";
      const btn = document.createElement("button");
      btn.textContent = "▶ 音声テスト開始";
      btn.style.cssText = "padding:8px 20px;font-size:1em;cursor:pointer;background:#4a9;color:#fff;border:none;border-radius:6px;";
      btn.onclick = async () => {
        btn.disabled = true;
        btn.textContent = "AudioContext を起動中...";
        await _ensureAudioCtx();
        box.textContent = "AudioContext 起動完了 ✅";
        if (ws && ws.readyState === WebSocket.OPEN)
          ws.send(JSON.stringify({ type: "audio_ctx_unlocked" }));
      };
      box.appendChild(btn);
    } else if (detail) {
      box.textContent = detail;
    }
  }
}

async function handleTestRequest(msg) {
  const action = msg.action;

  if (action === "panels_check") {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "test_panels_ready" }));
    }

  } else if (action === "unlock_audio_ctx") {
    _pendingUnlockAck = true;
    if (await _tryUnlockAudio()) {
      const box0 = document.getElementById("test-status-box");
      if (box0) box0.textContent = "AudioContext 起動完了 ✅ (自動)";
      return;
    }
    const box = document.getElementById("test-status-box");
    if (box) {
      box.innerHTML = "";
      const btn = document.createElement("button");
      btn.textContent = "▶ 音声テスト開始";
      btn.style.cssText = "padding:8px 20px;font-size:1em;cursor:pointer;background:#4a9;color:#fff;border:none;border-radius:6px;";
      btn.onclick = async () => {
        btn.disabled = true;
        btn.textContent = "AudioContext を起動中...";
        await _ensureAudioCtx();
        box.textContent = "AudioContext 起動完了 ✅";
        if (ws && ws.readyState === WebSocket.OPEN)
          ws.send(JSON.stringify({ type: "audio_ctx_unlocked" }));
      };
      box.appendChild(btn);
    }

  } else if (action === "start_audio_test") {
    // bridge から送られてくる次のバイナリ音声チャンクで audio_test_played を返す
    // (AudioContext は unlock_audio_ctx ステップで既にアンロック済み)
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
  // Ctrl+C と同じ: simhost の remote_cleanup.sh(SIGINT → レポート → 全停止)。bridge も止まり、
  // ランチャーがそれを検知してトンネルを閉じて終わる。
  if (!confirm('全プロセスを終了してシステムをシャットダウンしますか？\n（sim / dialogue / bridge がすべて停止します）')) return;
  const btn = document.getElementById('shutdown-btn');
  if (btn) { btn.disabled = true; btn.textContent = '終了中...'; }
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({type: 'shutdown'}));
  }
}

function handleShutdownAck(msg) {
  _shutdownRequested = true;
  clearTimeout(reconnectTimer);
  const overlay = document.getElementById('shutdown-overlay');
  const msgEl   = document.getElementById('shutdown-msg');
  if (msgEl) msgEl.textContent = msg.msg || 'シャットダウン中...';
  if (overlay) overlay.classList.add('active');
  // 接続は bridge 側が落ちるまで保つ(進捗メッセージを受けるため)。
}

function handleTestComplete(msg) {
  const overlay = document.getElementById("test-overlay");
  if (overlay) overlay.classList.remove("active");
  // 「✅ 全テスト完了 — 待機中」バナーは MAP に被るため廃止
}

// ─── 部長(店長)操作パネル【開発・デバッグ専用】 ──────────────────────────────
// bridge が公式 API user_avatar.api.UserModel（UDP 5572）へ中継するだけの経路。
// **対話プログラム(src/dialogue_system/)には一切繋がっていない。**
// 競技本番では部長の位置は robot から見えず、部長視点も配信されないので、
// ここで動かせることに対話側のロジックを依存させないこと。
// 地点の一覧は map_layout（= configs/locations.json）が正。ここに座標表は持たない。
const _UC_GESTURE_LABEL = {   // baseline の GESTURES にある名前だけが届く
  wave: "手振り", open: "両手を開く", think: "思案", agree: "うなずき",
};
let _ucAvailable = false;
let _ucPoseKnown = false;   // bridge が「指令した位置」を持っているか（真値ではない）

function _ucEl(id) { return document.getElementById(id); }

function fillUserCtlLocations() {
  const sel = _ucEl("user-ctl-loc");
  if (!sel) return;
  const prev = sel.value;
  sel.innerHTML = "";
  _locations.forEach(l => {
    const o = document.createElement("option");
    o.value = l.id;
    o.textContent = l.label || l.id;
    sel.appendChild(o);
  });
  if (prev && _locById[prev]) sel.value = prev;
  _ucApplyEnabled();
}

function _ucApplyEnabled() {
  const hasLoc = _locations.length > 0;
  document.querySelectorAll("#user-ctl [data-uc]").forEach(btn => {
    const act = btn.dataset.uc;
    // 「再接続」は繋がっていないときこそ押せる必要がある
    if (act === "reconnect") { btn.disabled = false; return; }
    btn.disabled = !_ucAvailable || (act === "move_to" && !hasLoc);
  });
  const sel = _ucEl("user-ctl-loc");
  if (sel) sel.disabled = !hasLoc;
}

function ucSend(payload) {
  if (!ws || ws.readyState !== WebSocket.OPEN) return;
  ws.send(JSON.stringify(Object.assign({ type: "user_ctl" }, payload)));
}

function handleUserCtlStatus(msg) {
  _ucAvailable = !!msg.available;
  _sysresetKey = !!msg.sysreset_key;
  if (!_ucAvailable) { _ucHeld.clear(); _ucStopNudge(); }
  const box = _ucEl("user-ctl-status");
  const gbox = _ucEl("user-ctl-gestures");

  // 所作は baseline の GESTURES から来たものだけを出す（実在しない名前を作らない）
  if (gbox) {
    gbox.innerHTML = "";
    (msg.gestures || []).forEach(name => {
      const b = document.createElement("button");
      b.dataset.uc = "gesture";
      b.dataset.gesture = name;
      b.textContent = _UC_GESTURE_LABEL[name] || name;
      b.title = `gesture("${name}")`;
      gbox.appendChild(b);
    });
    if (!(msg.gestures || []).length) {
      gbox.textContent = "（所作一覧を取得できていません）";
      gbox.style.fontSize = "10px";
      gbox.style.color = "var(--muted)";
    }
  }

  if (box) {
    if (msg.enabled === false) {
      box.className = "badge";
      box.textContent = "部長: 操作無効（ROBOT_USER_CTL=1 で有効化）";
    } else if (_ucAvailable) {
      box.className = "badge";
      box.style.color = "var(--green)";
      box.textContent = "部長: 接続済み（↑↓ 前後 / ←→ 30°）";
    } else {
      box.className = "badge";
      box.style.color = "var(--amber)";
      box.title = msg.reason || "";
      box.textContent = "部長: 未接続（sim 起動で自動接続）";
    }
  }
  _ucRenderPose(msg.cmd_pose);
  _ucApplyEnabled();
}

function handleUserCtlAck(msg) {
  _ucRenderPose(msg.cmd_pose);
  const box = _ucEl("user-ctl-status");
  if (!box) return;
  // 成功はバッジを触らない(矢印キーのたびに文言が変わらないように)。失敗だけ出す。
  if (msg.ok) return;
  box.className = "badge";
  box.style.color = "var(--red)";
  box.textContent = "部長: ✖ " + (msg.message || msg.action || "");
}

// 「bridge が最後に指令した位置」。**真値ではない**（部長の位置は競技では
// 取得できない）。表示と地図のためだけに持つ値で、矢印キーはこれに依存しない。
function _ucRenderPose(p) {
  const el = _ucEl("user-ctl-pose");
  if (!p) return;
  _ucPoseKnown = !!p.known;
  if (!el) return;
  el.textContent = p.known
    ? `指令位置(真値ではない): (${p.x.toFixed(2)}, ${p.y.toFixed(2)}) / 向き ${p.yaw.toFixed(0)}°`
    : "指令位置: 不明（矢印キーは位置が不明でも使えます）";
}

// ─── 矢印キーによる部長の連続移動【開発・デバッグ専用】 ──────────────────────
// ↑前進 / ↓後退 / ←→ その場で 30° 回転（体も視線も一緒に回る。角度は bridge.py の USER_TURN_STEP_DEG）。
// 前後は押している間 8Hz で "nudge" を送り、bridge が UDP の "key"
// （体基準の相対移動 0.15m）を打つ。相対移動なので**部長の現在位置を知らなくても
// 動く**。左右は 1 打で 30° 変わるので**押しっぱなしでは繰り返さない**
// （繰り返すと 1 秒で 8 回転してしまう）。入力欄にフォーカスがあるときは奪わない。
const _UC_KEYMAP = {
  ArrowUp: "forward", ArrowDown: "back", ArrowLeft: "left", ArrowRight: "right",
};
//: 押しっぱなしで繰り返す方向（前後だけ）。左右は keydown 1 回につき 1 度だけ送る。
const _UC_REPEAT = new Set(["forward", "back"]);
const _UC_NUDGE_HZ = 8;
const _ucHeld = new Set();
let _ucNudgeTimer = null;

function _ucTypingTarget(el) {
  if (!el) return false;
  if (el.isContentEditable) return true;
  const tag = (el.tagName || "").toUpperCase();
  // BUTTON は除く。ボタンを押した直後もフォーカスが残るため、含めると
  // クリック後に矢印キーが効かなくなる（矢印キーはボタンでは何もしない）。
  return tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA";
}

function _ucNudgeTick() {
  if (!_ucAvailable || _ucHeld.size === 0) { _ucStopNudge(); return; }
  _ucHeld.forEach(dir => ucSend({ action: "nudge", dir }));
}

function _ucStartNudge() {
  const panel = _ucEl("user-ctl");
  if (panel) panel.classList.add("key-active");
  if (_ucNudgeTimer) return;
  _ucNudgeTick();
  _ucNudgeTimer = setInterval(_ucNudgeTick, Math.round(1000 / _UC_NUDGE_HZ));
}

function _ucStopNudge() {
  if (_ucNudgeTimer) { clearInterval(_ucNudgeTimer); _ucNudgeTimer = null; }
  const panel = _ucEl("user-ctl");
  if (panel) panel.classList.remove("key-active");
}

document.addEventListener("keydown", ev => {
  const dir = _UC_KEYMAP[ev.key];
  if (!dir) return;                       // 矢印キー以外は一切触らない
  if (_ucTypingTarget(ev.target)) return; // 入力欄・ボタン上ではキーを奪わない
  if (ev.ctrlKey || ev.altKey || ev.metaKey) return;
  if (!_ucAvailable) return;              // 部長に繋がっていないときは何もしない
  ev.preventDefault();                    // ページのスクロールを止める
  if (!_UC_REPEAT.has(dir)) {
    // 左右 = その場で 30° 回転。押しっぱなしでは繰り返さない。
    // OS のキーリピートも無視する（ev.repeat）。
    if (!ev.repeat) ucSend({ action: "nudge", dir });
    return;
  }
  if (_ucHeld.has(dir)) return;           // OS のキーリピートは無視（自前の 8Hz を使う）
  _ucHeld.add(dir);
  _ucStartNudge();
});

document.addEventListener("keyup", ev => {
  const dir = _UC_KEYMAP[ev.key];
  if (!dir) return;
  _ucHeld.delete(dir);
  if (_ucHeld.size === 0) _ucStopNudge();
});

// フォーカスが外れた/タブが隠れたときにキーが押しっぱなしのまま残らないようにする
window.addEventListener("blur", () => { _ucHeld.clear(); _ucStopNudge(); });
document.addEventListener("visibilitychange", () => {
  if (document.hidden) { _ucHeld.clear(); _ucStopNudge(); }
});

document.addEventListener("click", ev => {
  const btn = ev.target.closest ? ev.target.closest("#user-ctl [data-uc]") : null;
  if (!btn || btn.disabled) return;
  const act = btn.dataset.uc;
  if (act === "move_to") {
    const sel = _ucEl("user-ctl-loc");
    const loc = sel ? _locById[sel.value] : null;
    if (!loc) return;
    // facing があれば矢印キーの向きの初期値としても使う（bridge が覚える）
    ucSend({ action: "move_to", x: loc.x, y: loc.y, label: loc.label || loc.id,
             facing: (typeof loc.facing === "number" ? loc.facing : undefined) });
  } else if (act === "gesture") {
    ucSend({ action: "gesture", name: btn.dataset.gesture });
  } else if (act === "face") {
    const inp = _ucEl("user-ctl-yaw");
    ucSend({ action: "face", yaw: Number(inp && inp.value ? inp.value : 0) });
  } else if (act === "reconnect") {
    const box = _ucEl("user-ctl-status");
    if (box) { box.className = "user-ctl-status"; box.textContent = "接続中..."; }
    ucSend({ action: "reconnect" });
  } else {
    ucSend({ action: act });   // stop
  }
});

// ─── 起動 ────────────────────────────────────────────────────────────────────
connect();


function handleQualSession(msg) {
  if (msg.kind === "session_rollover") { _resetSessionPanels(msg); return; }
  _qual = msg; _qualRecvT = performance.now();
  _renderQual();
}

// システムリセット: 常時起動でリセットを繰り返す運用なので、前のセッションの
// 対話ログ・会話・内省・レポート表示・検知枠・予定経路を画面から消して新しいセッションを待つ。
// 前のセッションのログとレポートは session_logs/<セッション名>/ に入る。
function _resetSessionPanels(msg) {
  for (const key of ["dialogue"]) {
    const el = key === "sim" ? els.logSim : els.logDial;
    for (const line of _logLines[key]) el.removeChild(line);
    _logLines[key] = [];
    const mark = document.createElement("div");
    mark.className = "log-line log-start";
    mark.textContent = `▶ システムリセット #${msg.reset_seq ?? "-"} — 前のセッションは退避済み (${msg.prev_log || ""})`;
    _logLines[key].push(mark); el.appendChild(mark);
  }
  if (els.transcript) els.transcript.querySelectorAll(".bubble").forEach(b => b.remove());
  const il = document.getElementById("insight-list");  if (il) il.innerHTML = "";
  const ia = document.getElementById("insight-advice"); if (ia) ia.textContent = "";
  const rb = document.getElementById("report-box");     if (rb) rb.style.display = "none";
  try { _detClear(); } catch (e) { console.warn("[reset] detClear", e); }
  _navPathPoints = null;
  try { _renderNavPath(); } catch (e) { console.warn("[reset] navPath", e); }
}
(function () {
  const b = document.getElementById("btn-sysreset");
  if (!b) return;
  b.addEventListener("click", () => {
    if (!ws || ws.readyState !== WebSocket.OPEN) { alert("bridge に接続していません"); return; }
    ws.send(JSON.stringify({ type: "system_reset" }));
    b.disabled = true; setTimeout(() => { b.disabled = false; }, 5000);
  });
})();

let _sysresetKey = false;
let _sysresetLast = 0;
function _sysresetNotice(text, ok) {
  let el = document.getElementById("sysreset-notice");
  if (!el) {
    el = document.createElement("div");
    el.id = "sysreset-notice";
    el.style.cssText = "position:fixed;top:8px;left:50%;transform:translateX(-50%);z-index:9999;" +
      "padding:6px 14px;border-radius:6px;background:#222;color:#fff;font-size:14px;";
    document.body.appendChild(el);
  }
  el.textContent = text;
  el.style.background = ok === false ? "#a33" : "#222";
  el.style.display = "block";
  clearTimeout(el._t);
  el._t = setTimeout(() => { el.style.display = "none"; }, 4000);
}
document.addEventListener("keydown", (e) => {
  if (e.key !== "Shift" || e.repeat || !_sysresetKey) return;
  if (_ucTypingTarget(document.activeElement)) return;
  if (!ws || ws.readyState !== WebSocket.OPEN) { _sysresetNotice("リセット: bridge に接続していません", false); return; }
  const now = Date.now();
  if (now - _sysresetLast < 5000) return;   // 5 秒以内の 2 回目は送らない(ボタンと同じ間隔)
  _sysresetLast = now;
  ws.send(JSON.stringify({ type: "system_reset" }));
  _sysresetNotice("リセットを送りました (Shift)");
});


let _pendingUnlockAck = false;
let _autoAudioDone = false;
async function _tryUnlockAudio() {
  try {
    const ctx = await _ensureAudioCtx();
    if (ctx.state !== "running") return false;
  } catch (e) { return false; }
  if (_pendingUnlockAck && ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ type: "audio_ctx_unlocked" }));
    _pendingUnlockAck = false;
  }
  return true;
}
function _micOverlay(on) {
  const el = document.getElementById("mic-overlay");
  if (el) el.classList.toggle("active", !!on);
}
async function autoConnectAudio() {
  if (YOLO_VIEW) return;    // yolo.bat の画面は対話を起動しないので、マイクも音声も繋がない
  if (REAL_ROBOT) return;
  if (_autoAudioDone || _audioConnected) return;
  if (!(await _tryUnlockAudio())) { if (!LISTEN_ONLY) _micOverlay(true); return; }   // 聞くだけの画面はマイクを使わないので案内を出さない
  _autoAudioDone = true;
  _micOverlay(false);
  if (LISTEN_ONLY) return;  // 再生のアンロックだけ。マイクも audio_connect も出さない
  await toggleAudio();     // startMic() + audio_connect
}
["pointerdown", "keydown"].forEach(ev => document.addEventListener(ev, () => { autoConnectAudio(); }, { capture: true }));
// WS が開いたら一度試す (ws.onopen は connect() 内で組まれるので、少し遅らせて状態を見る)
setInterval(() => { if (ws && ws.readyState === WebSocket.OPEN && !_audioConnected && !_autoAudioDone) autoConnectAudio(); }, 3000);

// ─── 予選セッションの時計 (運営 sim の remaining_s を受信時刻から補間) ────────
let _qual = null, _qualRecvT = 0;
function _fmtMMSS(sec) { sec = Math.max(0, Math.round(sec)); return `${Math.floor(sec / 60)}:${String(sec % 60).padStart(2, "0")}`; }
function _qualRemaining() {
  if (!_qual) return null;
  if (_qual.state === "active" && typeof _qual.remaining_s === "number")
    return Math.max(0, _qual.remaining_s - (performance.now() - _qualRecvT) / 1000);
  if (_qual.state === "closing" || _qual.state === "idle") return 0;
  return typeof _qual.duration_s === "number" ? _qual.duration_s : null;
}
function _renderQual() {
  const el = document.getElementById("qual-badge");
  if (!el || !_qual) return;
  const st = _qual.state || "—";
  const label = { idle: "開始前 — システムリセットで対話開始", resetting: "リセット中 (アナウンス)",
                  active: "対話中", closing: "時間切れ — 話し終えるまで" }[st] || st;
  const rem = _qualRemaining();
  el.textContent = `予選 #${_qual.reset_seq ?? "-"}  ${rem == null ? "" : _fmtMMSS(rem) + "  "}${label}`;
  el.style.background = st === "active" ? "#1f5f2a" : (st === "idle" ? "#5a2a2a" : "#4a3a10");
}
setInterval(_renderQual, 1000);

// ─── yolo.bat の画面 /?view=yolo ─────────────────────────────────
// 出すもの: カメラの映像と枠 (Robot POV)、検出の数値、部長の位置推定 (#user-status)、VLM の結果、
// カメラの切り替え。対話のログ・地図・内省・身振り・時計など視線の情報でないものは隠す。
function _yoloEl(id) { return document.getElementById(id); }
function _yoloSetup() {
  const hide = sel => document.querySelectorAll(sel).forEach(e => { e.style.display = "none"; });
  hide("#phase-badge, #qual-badge, #btn-sysreset, main > .panel, .panel-userview, .panel-voice, .panel-map");
  hide("#motion-current, #motion-history, #robot-state, #sim-session, #insight-box, #report-box");
  const mainEl = document.querySelector("main");
  if (mainEl) mainEl.style.gridTemplateRows = "0 1fr 0";
  const rowMain = document.querySelector(".row-main");
  if (rowMain) { rowMain.style.gridTemplateColumns = "1.15fr 1fr"; rowMain.style.gridTemplateRows = "1fr"; }
  const motionP = document.querySelector(".panel-motion");
  if (motionP) motionP.style.overflowY = "auto";
  const h1 = document.querySelector("header h1");
  if (h1) h1.textContent = "👁 yolo — 視線の確認 (対話は起動していません)";
  const motion = document.querySelector(".panel-motion");
  if (!motion) return;
  const t = motion.querySelector(".panel-header .title");
  if (t) t.textContent = "👁 検出と推定";
  const box = document.createElement("div");
  box.id = "yolo-box";
  box.style.cssText = "font-size:16px;line-height:1.6;padding:6px 2px;";
  box.innerHTML =
    '<div>カメラ: <select id="yolo-cam" style="font-size:15px"></select> <span id="yolo-cam-msg" style="color:var(--muted)"></span></div>' +
    '<div id="yolo-cam-names" style="font-size:13px;color:var(--muted)"></div>' +
    '<canvas id="yolo-map" style="width:100%;max-width:560px;aspect-ratio:1/1;display:block;margin:8px auto;' +
      'background:#0b1a12;border-radius:6px"></canvas>' +
    '<div id="yolo-det" style="margin-top:6px">検出: 待機中</div>' +
    '<div id="yolo-attrs" style="margin-top:6px">向き・表情 (pose / YuNet / FER+): 待機中</div>' +
    '<div style="margin-top:6px"><button id="yolo-vlm-btn">VLM に今の 1 枚を見せる (参考)</button> ' +
      '<button id="yolo-relock-btn">部長を決め直す</button></div>' +
    '<div id="yolo-vlm" style="margin-top:4px;white-space:pre-wrap;color:var(--muted)">VLM: まだ呼んでいません (押したときだけ呼びます)</div>';
  motion.insertBefore(box, motion.querySelector("#user-status"));
  _yoloEl("yolo-cam").addEventListener("change", ev => {
    if (ws && ws.readyState === WebSocket.OPEN)
      ws.send(JSON.stringify({ type: "yolo_camera_select", index: Number(ev.target.value) }));
  });
  _yoloEl("yolo-vlm-btn").addEventListener("click", () => {
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    ws.send(JSON.stringify({ type: "yolo_vlm_req" }));
    _yoloEl("yolo-vlm").textContent = "VLM: 問い合わせ中…";
  });
  _yoloEl("yolo-relock-btn").addEventListener("click", () => {
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    ws.send(JSON.stringify({ type: "yolo_relock_req" }));
    _yoloLastBoss = null;
  });
}
function _yoloCamera(msg) {
  if (!YOLO_VIEW) return;
  const sel = _yoloEl("yolo-cam");
  if (sel && Array.isArray(msg.cams)) {
    sel.innerHTML = "";
    msg.cams.forEach(c => {
      const o = document.createElement("option");
      o.value = c.index;
      o.textContent = `#${c.index} ${(msg.names || [])[c.index] || ""} (${c.w}x${c.h})`;
      if (c.index === msg.index) o.selected = true;
      sel.appendChild(o);
    });
  }
  const m = _yoloEl("yolo-cam-msg");
  if (m) m.textContent = msg.error ? `✖ ${msg.error}` : (msg.which ? `起動時の選択: ${msg.which === "usb" ? "USB" : "PC"}` : "");
  const n = _yoloEl("yolo-cam-names");
  if (n && Array.isArray(msg.names))
    n.textContent = "カメラ名 (DirectShow の順 = 番号順): " +
      (msg.names.map((s, i) => `#${i} ${s}`).join(" / ") || "取得できず (番号だけで選んでいます)");
}
function _yoloDetection(msg) {
  const el = _yoloEl("yolo-det");
  if (!el || msg.kind !== "detection") return;
  if (!msg.found) { el.textContent = `検出: ${(msg.backend || "?").toUpperCase()} 部長なし`; return; }
  const ORIENT_JA = {front: "正面", back: "後ろ", left: "左横顔", right: "右横顔"};
  el.textContent = `検出: ${(msg.backend || "?").toUpperCase()} 信頼度 ${(msg.conf ?? 0).toFixed(2)} / ` +
    `中心から ${msg.offset_deg >= 0 ? "+" : ""}${msg.offset_deg}° / 枠の高さ ${((msg.h_frac ?? 0) * 100).toFixed(0)}%` +
    (msg.orient ? ` / 向き ${ORIENT_JA[msg.orient] || msg.orient} (${(msg.orient_conf ?? 0).toFixed(2)})` : " / 向き なし");
}
const YOLO_MAP_RANGE_M = 4;
let _yoloLastBoss = null;   // {p, t}
function _yoloMap(people, fovDeg) {
  const seen = (people || []).find(p => p.boss && p.dist_m != null);
  if (seen) _yoloLastBoss = { p: seen, t: Date.now() };
  else if (_yoloLastBoss) people = [...(people || []), { ..._yoloLastBoss.p, lost_s: (Date.now() - _yoloLastBoss.t) / 1000 }];
  const cv = _yoloEl("yolo-map");
  if (!cv) return;
  const W = cv.clientWidth;
  if (!W) return;
  if (cv.width !== W) { cv.width = W; cv.height = W; }
  const g = cv.getContext("2d");
  const ox = W / 2, oy = 18, s = (W - 36) / YOLO_MAP_RANGE_M;       // 1 m あたりの画素
  const P = (x, y) => [ox - x * s, oy + y * s];                     // x: カメラの右, y: 前 [m]。前は画面の下、カメラの右は画面の左
  g.clearRect(0, 0, W, W);
  g.strokeStyle = "rgba(80,220,140,0.35)"; g.fillStyle = "rgba(80,220,140,0.7)";
  g.lineWidth = 1; g.font = "13px sans-serif";
  for (let m = 1; m <= YOLO_MAP_RANGE_M; m++) {
    g.beginPath(); g.arc(ox, oy, m * s, 0, Math.PI); g.stroke();
    g.fillText(`${m} m`, ox + 4, oy + m * s - 4);
  }
  const half = (Number(fovDeg) > 0 ? Number(fovDeg) : 75) / 2 * Math.PI / 180;
  [-half, half].forEach(a => {
    const [x, y] = P(Math.sin(a) * YOLO_MAP_RANGE_M, Math.cos(a) * YOLO_MAP_RANGE_M);
    g.beginPath(); g.moveTo(ox, oy); g.lineTo(x, y); g.stroke();
  });
  g.fillStyle = "#4fc3f7"; g.beginPath(); g.arc(ox, oy, 8, 0, 2 * Math.PI); g.fill();
  g.fillText("ロボット", ox + 12, oy + 4);
  const R = Math.max(6, 0.09 * s);
  (people || []).forEach(p => {
    if (p.dist_m == null) return;
    const b = p.bearing_deg * Math.PI / 180;
    const wx = Math.sin(b) * p.dist_m, wy = Math.cos(b) * p.dist_m;
    const [x, y] = P(wx, Math.min(wy, YOLO_MAP_RANGE_M));
    g.fillStyle = p.boss ? "#ef5350" : "#9e9e9e";
    g.beginPath(); g.arc(x, y, R, 0, 2 * Math.PI);
    if (p.lost_s != null) { g.strokeStyle = g.fillStyle; g.lineWidth = 2; g.stroke(); }   // 見失い = 白抜き
    else g.fill();
    const yaw = p.body_yaw_deg ?? p.head_yaw_deg;
    if (yaw != null) {
      // 正対(0) = ロボットの方を向く。+ = 映像の右へ回す (x: 右, y: 前 の座標で、ロボット向きの単位ベクトルを回す)
      const a = yaw * Math.PI / 180;
      let dx = -Math.sin(b), dy = -Math.cos(b);
      [dx, dy] = [dx * Math.cos(a) - dy * Math.sin(a), dx * Math.sin(a) + dy * Math.cos(a)];
      const [nx, ny] = [x - dx * R * 1.8, y + dy * R * 1.8];     // 位置と同じく、カメラの右 (+dx) は画面の左
      g.strokeStyle = g.fillStyle; g.lineWidth = 3;
      g.beginPath(); g.moveTo(x, y); g.lineTo(nx, ny); g.stroke();
      g.beginPath(); g.arc(nx, ny, 3, 0, 2 * Math.PI); g.fill();
    }
    g.fillStyle = "#fff";
    g.fillText(`${p.boss ? "部長 " : ""}#${p.id ?? "?"} ${p.dist_m} m${p.dist_src === "box" ? "?" : ""}` +
      (p.lost_s != null ? ` 見失い ${p.lost_s.toFixed(0)} 秒 (最後の位置)` : "") +
      (yaw == null ? " 向き不明" : (p.body_yaw_deg == null ? " (顔)" : "")), x + R + 4, y + 4);
  });
}
function _yoloAttrs(msg) {
  const el = _yoloEl("yolo-attrs");
  if (!el) return;
  _yoloMap(msg.people, msg.fov_deg);
  if (msg.error) { el.textContent = `向き・表情: ✖ ${msg.error}`; return; }
  const lk = msg.lock || {};
  const lockLine = !msg.tracking ? "ロック: 追跡なしのため不可" : lk.locked
    ? `ロック中: 部長 #${lk.boss_id}${msg.lost ? " (見失い中・他の人には移しません)" : ""}${lk.reid_best != null ? ` 色の一致 ${lk.reid_best}` : ""}`
    : `ロック前 (2.5 m 以内に 3 秒で決定): ` + (Object.entries(lk.dwell || {}).map(([k, v]) => `#${k} ${v} 秒`).join(", ") || "候補なし");
  if (!msg.found) {
    el.style.whiteSpace = "pre-wrap";
    el.textContent = (msg.lost ? "向き・表情: 部長が写っていません" : `向き・表情: 人なし (${msg.latency_s ?? "?"} 秒)`) + "\n" + lockLine;
    return;
  }
  const deg = v => (v === null || v === undefined) ? "不明" : `${v >= 0 ? "+" : ""}${v}°`;
  const lines = [
    `体の向き ${deg(msg.body_yaw_deg)} / 顔の向き ${deg(msg.head_yaw_deg)}  (0 = ロボットに正対、+ = 画面の右、180 = 背中)`,
  ];
  const boss = (msg.people || []).find(p => p.boss);
  const SRC_JA = {face: "顔の幅", ground: "足首の見下ろし角", height: "全身の高さ", shoulder: "肩幅", box: "切れた枠の高さ・不確か"};
  if (boss) lines.push(`距離 ${boss.dist_m ?? "不明"} m (${SRC_JA[boss.dist_src] || "-"}から) / 方位 ${deg(boss.bearing_deg)}` +
    ` / 顔の向きは ${boss.head_src === "face5" ? "顔の 5 点" : "体の点(耳と鼻)"}から`);
  if (!msg.face) {
    lines.push("顔: 見つからない");
  } else {
    lines.push(`顔: ${msg.face.size_px} 画素 (確度 ${msg.face.conf})`);
    const em = msg.emotion;
    if (em) {
      const top = Object.entries(em.probs || {}).sort((a, b) => b[1] - a[1]).slice(0, 3)
        .map(([k, v]) => `${k} ${v.toFixed(2)}`).join(", ");
      lines.push(`表情: ${em.label_ja} ${em.prob.toFixed(2)}${em.reliable ? "" : "  ⚠ 顔が小さく参考にならない"}  [${top}]`);
      if (em.valence != null) lines.push(`快・不快 ${em.valence.toFixed(2)}  覚醒 ${em.arousal.toFixed(2)}  (${em.model || ""})`);
    }
  }
  lines.push(`(1 回 ${msg.latency_s ?? "?"} 秒、見えた点 ${msg.kp_visible ?? "?"}/17、写った人 ${(msg.people || []).length}、` +
    `${msg.tracking ? "追跡あり 部長 #" + (msg.id ?? "?") : "追跡なし (lap 未導入)"})`);
  lines.push(lockLine);
  el.style.whiteSpace = "pre-wrap";
  el.textContent = lines.join("\n");
}
function _yoloVlm(msg) {
  const el = _yoloEl("yolo-vlm");
  if (!el) return;
  el.textContent = `VLM (${msg.model || "?"}, ${msg.latency_s ?? "?"} 秒, 参考・位置と向きの根拠にしない): ` +
    (msg.ok ? msg.text : "✖ " + msg.text);
}
if (YOLO_VIEW) _yoloSetup();
