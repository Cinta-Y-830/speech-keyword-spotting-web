const TARGET_SR = 16000;
const MAX_RECORD_SECONDS = 5;

const $ = (id) => document.getElementById(id);

const state = {
  labels: [],
  labelCn: {},
  arch: "cnn",
  recording: false,
  busy: false,
  mediaRecorder: null,
  stream: null,
  chunks: [],
  timerId: null,
  startTs: 0,
  lastAudioUrl: null,
  threshold: 0.3,
};

function escapeHtml(text) {
  return String(text).replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}

function toast(message) {
  const el = $("toast");
  el.textContent = message;
  el.hidden = false;
  clearTimeout(el._timer);
  el._timer = setTimeout(() => { el.hidden = true; }, 4200);
}

function setStatus(kind) {
  const dot = $("statusDot");
  dot.className = "status-dot" + (kind ? " " + kind : "");
}

function setBusy(busy, text) {
  state.busy = busy;
  $("recordBtn").disabled = busy;
  document.querySelectorAll(".sample-chip").forEach((el) => { el.disabled = busy; });
  if (busy) {
    setStatus("busy");
    $("recStatus").textContent = text || "正在识别…";
  } else if (!state.recording) {
    $("recStatus").textContent = "点击麦克风开始录音";
  }
}

/* ---------- 音频转 WAV（16kHz 单声道），避免服务端依赖 ffmpeg ---------- */
function mixdown(audioBuffer) {
  const channels = audioBuffer.numberOfChannels;
  const length = audioBuffer.length;
  const mono = new Float32Array(length);
  for (let c = 0; c < channels; c += 1) {
    const data = audioBuffer.getChannelData(c);
    for (let i = 0; i < length; i += 1) {
      mono[i] += data[i] / channels;
    }
  }
  return mono;
}

function encodeWav(samples, sampleRate) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const writeString = (offset, text) => {
    for (let i = 0; i < text.length; i += 1) view.setUint8(offset + i, text.charCodeAt(i));
  };
  writeString(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeString(8, "WAVE");
  writeString(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeString(36, "data");
  view.setUint32(40, samples.length * 2, true);
  let offset = 44;
  for (let i = 0; i < samples.length; i += 1) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    offset += 2;
  }
  return new Blob([view], { type: "audio/wav" });
}

async function blobToWav(blob) {
  const arrayBuffer = await blob.arrayBuffer();
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  const ctx = new AudioCtx();
  let decoded;
  try {
    decoded = await ctx.decodeAudioData(arrayBuffer.slice(0));
  } finally {
    if (ctx.state !== "closed") ctx.close();
  }
  const mono = mixdown(decoded);
  // 用原始采样率构造独立 AudioBuffer：若直接在 OfflineAudioContext(16k) 上
  // createBuffer，sampleRate 会被浏览器钳制到 16000，导致 48k 录音被当成 16k 快放。
  const srcBuffer = new AudioBuffer({
    length: mono.length,
    sampleRate: decoded.sampleRate,
    numberOfChannels: 1,
  });
  srcBuffer.copyToChannel(mono, 0);

  const targetLength = Math.max(1, Math.ceil(decoded.duration * TARGET_SR));
  const offline = new OfflineAudioContext(1, targetLength, TARGET_SR);
  const source = offline.createBufferSource();
  source.buffer = srcBuffer;
  source.connect(offline.destination);
  source.start(0);
  const rendered = await offline.startRendering();
  return encodeWav(rendered.getChannelData(0), TARGET_SR);
}

/* ---------- 调用后端 ---------- */
async function sendAudio(blob, filename) {
  if (state.busy) return;
  setBusy(true, "正在识别…");
  try {
    const form = new FormData();
    form.append("file", blob, filename || "audio.wav");
    const response = await fetch("/api/predict", { method: "POST", body: form });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.detail || "识别失败，请稍后重试");

    if (state.lastAudioUrl) URL.revokeObjectURL(state.lastAudioUrl);
    state.lastAudioUrl = URL.createObjectURL(blob);
    $("player").src = state.lastAudioUrl;
    renderResult(data);
    setStatus("ok");
  } catch (error) {
    setStatus("err");
    toast(error.message || "请求失败");
  } finally {
    setBusy(false);
  }
}

function renderResult(data) {
  $("placeholder").hidden = true;
  $("resultBody").hidden = false;

  const predEn = $("predEn");
  predEn.textContent = data.label;
  predEn.classList.toggle("unknown", !!data.is_unknown);
  $("predCn").textContent = data.label_cn;
  $("confValue").textContent = (data.confidence * 100).toFixed(1) + "%";

  const bars = data.topk.map((item, index) => `
    <div class="bar-row ${index === 0 ? "first" : ""}">
      <span class="bar-label">${escapeHtml(item.label)}<span class="cn">${escapeHtml(item.label_cn)}</span></span>
      <span class="bar-track"><span class="bar-fill" data-width="${(item.prob * 100).toFixed(1)}"></span></span>
      <span class="bar-value">${(item.prob * 100).toFixed(1)}%</span>
    </div>`).join("");
  $("bars").innerHTML = bars;
  requestAnimationFrame(() => {
    document.querySelectorAll(".bar-fill").forEach((el) => {
      el.style.width = el.dataset.width + "%";
    });
  });

  $("melImg").src = data.mel_png;
  const totalMs = data.total_ms == null ? "-" : data.total_ms;
  $("meta").innerHTML = [
    `音频时长 ${data.duration_s}s`,
    `模型推理 ${data.inference_ms} ms`,
    `端到端 ${totalMs} ms`,
    `模型 ${state.arch.toUpperCase()}`,
  ].map((text) => `<span>${escapeHtml(text)}</span>`).join("");

  if (data.is_unknown) {
    toast("置信度低于阈值，模型认为不是这 15 个关键词，请靠近麦克风重试。");
  }
}

/* ---------- 录音 ---------- */
function updateTimer() {
  const seconds = Math.min(MAX_RECORD_SECONDS, (performance.now() - state.startTs) / 1000);
  $("recTimer").textContent = `${seconds.toFixed(1)} s / ${MAX_RECORD_SECONDS.toFixed(1)} s`;
  if (seconds >= MAX_RECORD_SECONDS) stopRecording();
}

function stopRecording() {
  if (state.mediaRecorder && state.mediaRecorder.state === "recording") {
    state.mediaRecorder.stop();
  }
}

async function startRecording() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    toast("当前地址无法使用麦克风（需要 localhost 或 HTTPS），请上传音频或点击示例。");
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
    const mimeType = window.MediaRecorder && MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
      ? "audio/webm;codecs=opus" : "";
    const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);

    state.stream = stream;
    state.mediaRecorder = recorder;
    state.chunks = [];
    state.recording = true;

    recorder.ondataavailable = (event) => {
      if (event.data && event.data.size) state.chunks.push(event.data);
    };
    recorder.onstop = async () => {
      clearInterval(state.timerId);
      state.recording = false;
      state.stream.getTracks().forEach((track) => track.stop());
      $("recordBtn").classList.remove("recording");
      $("recTimer").textContent = `${MAX_RECORD_SECONDS.toFixed(1)} s / ${MAX_RECORD_SECONDS.toFixed(1)} s`;
      $("recStatus").textContent = "正在处理录音…";

      const blob = new Blob(state.chunks, { type: recorder.mimeType || "audio/webm" });
      try {
        const wav = await blobToWav(blob);
        await sendAudio(wav, "recording.wav");
      } catch (error) {
        setStatus("err");
        toast("录音处理失败：" + (error.message || "浏览器不支持该音频格式"));
        $("recStatus").textContent = "点击麦克风开始录音";
      }
    };

    recorder.start();
    $("recordBtn").classList.add("recording");
    $("recStatus").textContent = "正在录音，请说出关键词…";
    state.startTs = performance.now();
    $("recTimer").textContent = `0.0 s / ${MAX_RECORD_SECONDS.toFixed(1)} s`;
    state.timerId = setInterval(updateTimer, 100);
  } catch (error) {
    state.recording = false;
    const name = error && error.name;
    let msg;
    if (name === "NotAllowedError" || name === "SecurityError") {
      msg = "麦克风权限被拒绝：请点击浏览器地址栏右侧的摄像头/麦克风图标，选择“允许”，然后刷新页面。";
    } else if (name === "NotFoundError" || name === "DevicesNotFoundError") {
      msg = "未检测到麦克风设备：请确认麦克风已连接，并在 Windows 设置 → 隐私 → 麦克风中允许桌面应用访问。";
    } else if (name === "NotReadableError" || name === "TrackStartError") {
      msg = "麦克风被占用：请关闭正在使用麦克风的程序（如会议软件、录音机、其他浏览器标签）后重试。";
    } else if (name === "NotSupportedError") {
      msg = "当前浏览器不支持录音：请使用最新版 Chrome 或 Edge。";
    } else {
      msg = "无法访问麦克风：" + (error.message || "请检查浏览器权限") + "（若用 IP 访问，需改用 localhost/127.0.0.1 或 HTTPS）";
    }
    toast(msg);
    $("recStatus").textContent = "点击麦克风开始录音";
  }
}

/* ---------- 文件与示例 ---------- */
async function handleFile(file) {
  if (!file) return;
  if (file.size > 10 * 1024 * 1024) {
    toast("音频文件不能超过 10MB");
    return;
  }
  setBusy(true, "正在转换音频…");
  try {
    let wav;
    try {
      wav = await blobToWav(file);
    } catch (error) {
      wav = file; // 浏览器无法解码时交给服务端尝试
    }
    setBusy(false);
    await sendAudio(wav, file.name);
  } catch (error) {
    setBusy(false);
    setStatus("err");
    toast(error.message || "音频处理失败");
  }
}

async function playSample(sample, button) {
  if (state.busy) return;
  button.disabled = true;
  try {
    const response = await fetch("/static/samples/" + encodeURIComponent(sample.file));
    if (!response.ok) throw new Error("示例音频不存在，请先运行 scripts/export_samples.py");
    const blob = await response.blob();
    await sendAudio(blob, sample.file);
  } catch (error) {
    setStatus("err");
    toast(error.message);
  } finally {
    button.disabled = false;
  }
}

/* ---------- 初始化 ---------- */
async function loadModelInfo() {
  try {
    const response = await fetch("/api/model-info");
    if (!response.ok) throw new Error("模型未加载");
    const info = await response.json();
    state.labels = info.labels || [];
    state.labelCn = info.label_cn || {};
    state.arch = info.arch || "cnn";
    state.threshold = info.threshold || 0.3;

    $("statKeywords").textContent = state.labels.length || 15;
    $("statArch").textContent = state.arch.toUpperCase();
    if (typeof info.test_accuracy === "number") {
      $("statAcc").textContent = (info.test_accuracy * 100).toFixed(1) + "%";
    } else if (typeof info.val_acc === "number") {
      $("statAcc").textContent = (info.val_acc * 100).toFixed(1) + "%";
    } else {
      $("statAcc").textContent = "训练中";
    }
    await loadSamples();
  } catch (error) {
    setStatus("err");
    toast("加载模型失败：" + (error.message || "请确认已训练模型并启动服务"));
  }
}

async function loadSamples() {
  const response = await fetch("/api/samples");
  const data = await response.json();
  const existing = new Set((data.samples || []).map((item) => item.label));
  const ordered = state.labels.filter((label) => existing.has(label));
  const container = $("sampleList");
  container.innerHTML = "";
  ordered.forEach((label) => {
    const button = document.createElement("button");
    button.className = "sample-chip";
    button.type = "button";
    button.innerHTML = `${escapeHtml(label)}<span class="cn">${escapeHtml(state.labelCn[label] || "")}</span>`;
    button.addEventListener("click", () => playSample({ file: label + ".wav" }, button));
    container.appendChild(button);
  });
  if (!ordered.length) {
    container.innerHTML = '<span class="hint">暂无示例音频</span>';
  }
}

function bindEvents() {
  $("recordBtn").addEventListener("click", () => {
    if (state.recording) stopRecording();
    else startRecording();
  });

  const dropzone = $("dropzone");
  const fileInput = $("fileInput");
  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      fileInput.click();
    }
  });
  fileInput.addEventListener("change", () => {
    const file = fileInput.files && fileInput.files[0];
    fileInput.value = "";
    handleFile(file);
  });

  ["dragenter", "dragover"].forEach((name) => {
    dropzone.addEventListener(name, (event) => {
      event.preventDefault();
      dropzone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((name) => {
    dropzone.addEventListener(name, (event) => {
      event.preventDefault();
      dropzone.classList.remove("dragover");
    });
  });
  dropzone.addEventListener("drop", (event) => {
    const file = event.dataTransfer && event.dataTransfer.files[0];
    handleFile(file);
  });

  // 麦克风能力检测：getUserMedia 仅在安全上下文（HTTPS / localhost）可用
  const micHint = $("micHint");
  if (!window.isSecureContext || !navigator.mediaDevices) {
    const origin = window.location.origin;
    micHint.innerHTML =
      `⚠ 麦克风被禁用：当前地址 <code>${origin}</code> 不是安全上下文。` +
      `请改用 <a href="http://127.0.0.1:8000" style="color:#67e8f9">http://127.0.0.1:8000</a> 或 localhost 访问；` +
      `若必须用此 IP 演示，用 Chrome 启动参数 <code>--unsafely-treat-insecure-origin-as-secure="${origin}"</code>。也可直接上传音频或点示例。`;
  } else {
    micHint.textContent = "点击麦克风录音（需在浏览器弹窗中允许权限），或上传音频 / 点示例";
  }
}

/* ===================== 全流程可视化平台 ===================== */

const vizState = { label: "yes", file: null };
const API = {
  overview: "/api/dataset/overview",
  samples: (l) => `/api/dataset/samples/${encodeURIComponent(l)}`,
  audio: (l, f) => `/api/dataset/audio/${encodeURIComponent(l)}/${encodeURIComponent(f)}`,
  wm: (l, f) => `/api/visualize/waveform-mel?label=${encodeURIComponent(l)}&file=${encodeURIComponent(f)}`,
  fp: (l, f) => `/api/visualize/feature-pipeline?label=${encodeURIComponent(l)}&file=${encodeURIComponent(f)}`,
  aug: (l, f) => `/api/visualize/augmentation?label=${encodeURIComponent(l)}&file=${encodeURIComponent(f)}`,
  history: "/api/training/history",
  metrics: "/api/results/metrics",
  historyArch: (a) => `/api/training/history?arch=${encodeURIComponent(a)}`,
  hparamsArch: (a) => `/api/training/hparams?arch=${encodeURIComponent(a)}`,
  architecture: (a) => `/api/model/architecture?arch=${encodeURIComponent(a)}`,
  metricsArch: (a) => `/api/results/metrics?arch=${encodeURIComponent(a)}`,
  comparison: "/api/comparison",
};

function switchTab(name) {
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.dataset.tab === name));
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === "tab-" + name));
  const bar = $("tabBar");
  if (bar) window.scrollTo({ top: bar.offsetTop - 6, behavior: "smooth" });
  // 首次进入特征/增强板块时，若图还没加载则用当前样本生成
  if ((name === "feature" || name === "augment") && vizState.file) {
    const imgId = name === "feature" ? "featImg" : "augImg";
    if (!$(imgId).src.includes("api/visualize")) refreshVizImage(name);
  }
  // 进入训练板块时播放曲线生长动画
  if (name === "train" && _chartData.loss) startTrainAnim();
}

function bindPlatformEvents() {
  document.querySelectorAll(".tab").forEach((t) => {
    t.addEventListener("click", () => switchTab(t.dataset.tab));
  });
  document.querySelectorAll(".preview-actions [data-jump]").forEach((b) => {
    b.addEventListener("click", () => {
      const target = b.dataset.jump;
      if (target === "infer" && vizState.file) {
        runInferenceOnVizSample();
      } else {
        switchTab(target);
      }
    });
  });
  $("featRefresh").addEventListener("click", () => {
    vizState.label = $("featClass").value;
    vizState.file = $("featFile").value;
    refreshVizImage("feature");
  });
  $("augRefresh").addEventListener("click", () => {
    vizState.label = $("augClass").value;
    vizState.file = $("augFile").value;
    refreshVizImage("augment");
  });
  ["featClass", "augClass"].forEach((id) => {
    $(id).addEventListener("change", async () => {
      const sel = id === "featClass" ? "featFile" : "augFile";
      const label = $(id).value;
      const files = await fetchSamples(label);
      fillSelect(sel, files);
      vizState.label = label;
      vizState.file = files[0];
      refreshVizImage(id === "featClass" ? "feature" : "augment");
    });
  });
  const archSel = $("trainArch");
  if (archSel) archSel.addEventListener("change", () => loadTraining(archSel.value));
  const playBtn = $("playAnim");
  if (playBtn) playBtn.addEventListener("click", startTrainAnim);

  const startBtn = $("startTrain");
  if (startBtn) startBtn.addEventListener("click", startRealTraining);
  const stopBtn = $("stopTrain");
  if (stopBtn) stopBtn.addEventListener("click", stopRealTraining);
  initLiveTrain();
}

/* ---------- 真实训练 ---------- */
const liveTrain = { timer: null, running: false };
const liveChart = { token: 0, lastN: 0 };

/* 用训练进程写出的真实 history 逐轮生长曲线（每完成一个 epoch 就向前延伸一段） */
function renderLiveCharts(h) {
  const box = $("liveCharts");
  if (!box || !h || !Array.isArray(h.epoch) || h.epoch.length === 0) return;
  const lossEl = $("liveChartLoss");
  const accEl = $("liveChartAcc");
  const n = h.epoch.length;
  const seriesLoss = [
    { name: "Train", values: h.train_loss, color: "#22d3ee" },
    { name: "Val", values: h.val_loss, color: "#f472b6" },
  ];
  const seriesAcc = [
    { name: "Train", values: h.train_acc, color: "#34d399" },
    { name: "Val", values: h.val_acc, color: "#a78bfa" },
  ];
  const lossOpts = { fmt: (v) => v.toFixed(2), tip: (v) => v.toFixed(4) };
  const accOpts = { min: 0, max: 1, fmt: (v) => (v * 100).toFixed(0) + "%", tip: (v) => (v * 100).toFixed(2) + "%" };

  box.hidden = false;
  const from = liveChart.lastN;
  liveChart.lastN = n;

  // 与主曲线同一套平滑生长：从上一轮位置画到最新一轮
  if (n < 2 || from === 0 || n <= from) {
    lossEl._pc = null; accEl._pc = null;
    paintChart(lossEl, h.epoch, seriesLoss, lossOpts, 1, true);
    paintChart(accEl, h.epoch, seriesAcc, accOpts, 1, true);
    revealProgress(lossEl, 0, 1, Math.min(2400, Math.max(900, n * 220)));
    revealProgress(accEl, 0, 1, Math.min(2400, Math.max(900, n * 220)));
    return;
  }

  const fromP = (from - 1) / (n - 1);   // 上一轮已画到的位置
  paintChart(lossEl, h.epoch, seriesLoss, lossOpts, 1, true);
  paintChart(accEl, h.epoch, seriesAcc, accOpts, 1, true);
  revealProgress(lossEl, fromP, 1, 900);
  revealProgress(accEl, fromP, 1, 900);
}

function resetLiveCharts() {
  liveChart.token += 1;
  liveChart.lastN = 0;
  const box = $("liveCharts");
  if (box) box.hidden = true;
  if ($("liveChartLoss")) $("liveChartLoss").innerHTML = "";
  if ($("liveChartAcc")) $("liveChartAcc").innerHTML = "";
}

async function loadTrainDevice() {
  try {
    const r = await fetch("/api/train/device");
    const d = await r.json();
    const el = $("liveDevice");
    if (!el) return;
    el.textContent = d.cuda ? `${d.device} · CUDA ${d.torch}` : `CPU · torch ${d.torch}`;
    el.classList.toggle("gpu", !!d.cuda);
  } catch (e) {
    if ($("liveDevice")) $("liveDevice").textContent = "检测失败";
  }
}

async function initLiveTrain() {
  await loadTrainDevice();
  try {
    const r = await fetch("/api/train/status");
    const d = await r.json();
    if (d.running) {
      liveTrain.running = true;
      $("startTrain").disabled = true;
      $("stopTrain").hidden = false;
      $("liveState").textContent = `训练中 · ${(d.arch || "").toUpperCase()}`;
      pollTrainStatus();
      liveTrain.timer = setInterval(pollTrainStatus, 1000);
    }
  } catch (e) { /* 忽略 */ }
}

async function startRealTraining() {
  if (liveTrain.running) return;
  const arch = $("trainArch") ? $("trainArch").value : "cnn";
  const epochs = parseInt($("liveEpochs").value, 10) || 5;
  const maxPerClass = parseInt($("liveMaxPerClass").value, 10) || 400;
  const batch = parseInt($("liveBatch").value, 10) || 96;
  const log = $("liveLog");
  $("startTrain").disabled = true;
  $("stopTrain").hidden = false;
  $("stopTrain").disabled = false;
  $("liveBar").style.width = "0%";
  $("liveEpochInfo").textContent = "";
  resetLiveCharts();
  $("liveState").textContent = "正在启动训练进程…";
  log.textContent = "正在启动训练进程…\n";
  try {
    const r = await fetch("/api/train/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ arch, epochs, max_per_class: maxPerClass, batch_size: batch }),
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || "启动失败");
    liveTrain.running = true;
    $("liveState").textContent = `训练中 · ${d.arch.toUpperCase()} · ${d.epochs} epochs · ${d.device}`;
    pollTrainStatus();
    liveTrain.timer = setInterval(pollTrainStatus, 1000);
  } catch (e) {
    $("startTrain").disabled = false;
    $("stopTrain").hidden = true;
    $("liveState").textContent = "启动失败";
    log.textContent += "\n" + (e.message || e);
  }
}

async function pollTrainStatus() {
  try {
    const r = await fetch("/api/train/status");
    const d = await r.json();
    const log = $("liveLog");
    if (d.log) {
      const atBottom = log.scrollTop + log.clientHeight >= log.scrollHeight - 24;
      log.textContent = d.log;
      if (atBottom) log.scrollTop = log.scrollHeight;
    }
    const h = d.history;
    const done = h && Array.isArray(h.epoch) ? h.epoch.length : 0;
    const total = d.epochs || 0;
    if (h && done > 0) renderLiveCharts(h);
    if (total) {
      $("liveBar").style.width = Math.min(100, (done / total) * 100) + "%";
      const lastAcc = h && h.val_acc && h.val_acc.length
        ? ` · 最新 Val Acc ${(h.val_acc[h.val_acc.length - 1] * 100).toFixed(2)}%` : "";
      $("liveEpochInfo").textContent = `Epoch ${done}/${total}${lastAcc}`;
    }
    if (h && h.best_val_acc != null && fullEpochs(h, done)) {
      $("liveEpochInfo").textContent =
        `最佳验证准确率 ${(h.best_val_acc * 100).toFixed(2)}% · ${(h.train_seconds / 60).toFixed(1)} 分钟`;
    }
    if (!d.running) {
      clearInterval(liveTrain.timer);
      liveTrain.timer = null;
      liveTrain.running = false;
      $("startTrain").disabled = false;
      $("stopTrain").hidden = true;
      if (d.returncode === 0) {
        $("liveState").textContent = "训练完成";
        $("liveBar").style.width = "100%";
      } else {
        $("liveState").textContent = `训练结束（退出码 ${d.returncode}）`;
      }
    }
  } catch (e) { /* 忽略单次轮询失败 */ }
}

function fullEpochs(h, done) {
  return Array.isArray(h.epoch) && done >= h.epoch.length && h.train_seconds != null;
}

async function stopRealTraining() {
  $("stopTrain").disabled = true;
  try { await fetch("/api/train/stop", { method: "POST" }); } catch (e) { /* 忽略 */ }
  $("stopTrain").disabled = false;
}

async function fetchSamples(label) {
  const r = await fetch(API.samples(label));
  const j = await r.json();
  return j.samples || [];
}

function fillSelect(selectId, files) {
  const sel = $(selectId);
  sel.innerHTML = files.map((f) => `<option value="${escapeHtml(f)}">${escapeHtml(f)}</option>`).join("");
  if (files.length) sel.value = files[0];
}

function refreshVizImage(kind) {
  if (!vizState.file) return;
  const imgId = kind === "feature" ? "featImg" : "augImg";
  const url = (kind === "feature" ? API.fp : API.aug)(vizState.label, vizState.file) + `&_=${Date.now()}`;
  $(imgId).src = url;
}

/* ---------- 数据集可视化 ---------- */
async function loadDataset() {
  try {
    const r = await fetch(API.overview);
    const data = await r.json();
    $("dsTotal").textContent = data.total;
    $("dsTrain").textContent = data.split.train;
    $("dsVal").textContent = data.split.val;
    $("dsTest").textContent = data.split.test;

    const max = Math.max(1, ...data.classes.map((c) => c.count));
    $("datasetDist").innerHTML = data.classes.map((c) => `
      <div class="dist-row">
        <span class="dist-label">${escapeHtml(c.name)}<span class="cn">${escapeHtml(c.cn || "")}</span></span>
        <span class="dist-track"><span class="dist-fill" data-width="${(c.count / max * 100).toFixed(1)}"></span></span>
        <span class="dist-count">${c.count}</span>
      </div>`).join("");
    requestAnimationFrame(() => {
      document.querySelectorAll(".dist-fill").forEach((el) => { el.style.width = el.dataset.width + "%"; });
    });

    // 类别按钮
    const list = $("classList");
    list.innerHTML = data.classes.map((c) =>
      `<button class="class-chip" data-label="${escapeHtml(c.name)}">${escapeHtml(c.name)}<span class="cn">${escapeHtml(c.cn || "")}</span></button>`
    ).join("");
    list.querySelectorAll(".class-chip").forEach((b) => {
      b.addEventListener("click", () => selectClass(b.dataset.label));
    });

    // 填充特征/增强的类别下拉
    ["featClass", "augClass"].forEach((id) => {
      $(id).innerHTML = data.classes.map((c) => `<option value="${escapeHtml(c.name)}">${escapeHtml(c.name)} ${escapeHtml(c.cn || "")}</option>`).join("");
    });

    selectClass(data.classes[0].name);
  } catch (e) {
    toast("加载数据集失败：" + (e.message || e));
  }
}

async function selectClass(label) {
  vizState.label = label;
  document.querySelectorAll(".class-chip").forEach((b) => b.classList.toggle("active", b.dataset.label === label));
  const files = await fetchSamples(label);
  renderSampleGrid(label, files);
  // 同步两个下拉
  fillSelect("featFile", files);
  fillSelect("augFile", files);
  $("featClass").value = label;
  $("augClass").value = label;
  if (files.length) {
    vizState.file = files[0];
    previewSample(label, files[0]);
  }
}

function renderSampleGrid(label, files) {
  const grid = $("sampleGrid");
  grid.innerHTML = files.map((f) =>
    `<button class="sample-file" data-label="${escapeHtml(label)}" data-file="${escapeHtml(f)}" title="${escapeHtml(f)}">${escapeHtml(f)}</button>`
  ).join("");
  grid.querySelectorAll(".sample-file").forEach((b) => {
    b.addEventListener("click", () => previewSample(b.dataset.label, b.dataset.file));
  });
}

function previewSample(label, file) {
  vizState.label = label;
  vizState.file = file;
  document.querySelectorAll(".sample-file").forEach((b) =>
    b.classList.toggle("active", b.dataset.file === file && b.dataset.label === label));
  $("previewLabel").textContent = `${label} / ${file}`;
  $("previewImg").src = API.wm(label, file);
  $("previewAudio").src = API.audio(label, file);
  // 同步下拉选中
  $("featClass").value = label;
  $("augClass").value = label;
  $("featFile").value = file;
  $("augFile").value = file;
}

async function runInferenceOnVizSample() {
  if (!vizState.file) return;
  switchTab("infer");
  setBusy(true, "正在识别…");
  try {
    const r = await fetch(API.audio(vizState.label, vizState.file));
    const blob = await r.blob();
    await sendAudio(blob, vizState.file);
  } catch (e) {
    setBusy(false);
    setStatus("err");
    toast("识别失败：" + (e.message || e));
  }
}

/* ---------- 训练过程可视化 ---------- */
/* ---------- 训练过程可视化 ---------- */
function fmtNum(n) {
  if (n == null) return "—";
  if (n >= 1e6) return (n / 1e6).toFixed(2) + " M";
  if (n >= 1e3) return (n / 1e3).toFixed(1) + " K";
  return String(n);
}

function paintChart(svg, epochs, series, opts = {}, progress = 1, revealMode = false) {
  if (!svg) return;
  const W = 560, H = 240;
  const pad = { l: 52, r: 16, t: 26, b: 30 };
  const iw = W - pad.l - pad.r, ih = H - pad.t - pad.b;
  const all = series.flatMap((s) => s.values);
  let min = opts.min != null ? opts.min : Math.min(...all);
  let max = opts.max != null ? opts.max : Math.max(...all);
  if (min === max) { min -= 0.5; max += 0.5; }
  const span = max - min;
  if (opts.min == null) min -= span * 0.08;
  if (opts.max == null) max += span * 0.08;
  const yFmt = opts.fmt || ((v) => v.toFixed(2));

  const n = epochs.length;
  const state = svg._pc;
  const needRebuild = !state || state.n !== n ||
    state.seriesLen !== series.length ||
    series.some((s, i) => (state.seriesColors[i] || "") !== s.color);

  if (needRebuild) {
    let staticHtml = "";
    for (let k = 0; k <= 4; k += 1) {
      const v = max - ((max - min) * k) / 4;
      const yy = pad.t + ih - ((v - min) / (max - min)) * ih;
      staticHtml += `<line class="chart-grid" x1="${pad.l}" y1="${yy}" x2="${W - pad.r}" y2="${yy}"/>`;
      staticHtml += `<text class="chart-tick" x="${pad.l - 8}" y="${yy + 3}" text-anchor="end">${yFmt(v)}</text>`;
    }
    staticHtml += `<line class="chart-axis" x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${pad.t + ih}"/>`;
    staticHtml += `<line class="chart-axis" x1="${pad.l}" y1="${pad.t + ih}" x2="${W - pad.r}" y2="${pad.t + ih}"/>`;
    const stride = n > 16 ? 3 : n > 9 ? 2 : 1;
    epochs.forEach((e, i) => {
      if (i % stride !== 0 && i !== n - 1) return;
      const xx = pad.l + (n === 1 ? iw / 2 : (i / (n - 1)) * iw);
      staticHtml += `<text class="chart-tick" x="${xx}" y="${H - 10}" text-anchor="middle">${e}</text>`;
    });
    let lx = pad.l;
    series.forEach((s) => {
      staticHtml += `<g class="chart-legend"><circle cx="${lx + 5}" cy="12" r="4" fill="${s.color}"/>` +
        `<text x="${lx + 14}" y="16">${s.name}</text></g>`;
      lx += 92;
    });

    const NS = "http://www.w3.org/2000/svg";
    svg.innerHTML = staticHtml;
    const dyn = document.createElementNS(NS, "g");
    dyn.setAttribute("class", "chart-dyn");
    const polylines = series.map(() => document.createElementNS(NS, "polyline"));
    const dots = series.map((s, si) =>
      Array.from({ length: n }, (_, i) => {
        const c = document.createElementNS(NS, "circle");
        c.setAttribute("r", "3");
        c.setAttribute("opacity", "0");
        const title = document.createElementNS(NS, "title");
        title.textContent = `epoch ${epochs[i]} · ${s.name}: ${opts.tip ? opts.tip(s.values[i]) : s.values[i]}`;
        c.appendChild(title);
        return c;
      })
    );
    const heads = series.map(() => {
      const c = document.createElementNS(NS, "circle");
      c.setAttribute("r", "4.5");
      return c;
    });
    const liveText = document.createElementNS(NS, "text");
    liveText.setAttribute("class", "chart-live");
    liveText.setAttribute("text-anchor", "end");
    liveText.setAttribute("x", W - pad.r);
    liveText.setAttribute("y", 16);

    series.forEach((s, i) => {
      polylines[i].setAttribute("class", "chart-line"); // 静态绘制默认可见，等 revealMode 才加 reveal-hidden
      polylines[i].setAttribute("stroke", s.color);
      dyn.appendChild(polylines[i]);
      dots[i].forEach((c) => { c.setAttribute("class", "chart-dot"); dyn.appendChild(c); });
      heads[i].setAttribute("fill", s.color);
      heads[i].setAttribute("opacity", "0");
      dyn.appendChild(heads[i]);
    });
    dyn.appendChild(liveText);
    svg.appendChild(dyn);

    svg._pc = {
      n, seriesLen: series.length, seriesColors: series.map((s) => s.color),
      polylines, dots, heads, liveText, pad, iw, ih, W, H,
    };
  }

  const st = svg._pc;
  const x = (i) => st.pad.l + (n === 1 ? st.iw / 2 : (i / (n - 1)) * st.iw);
  const y = (v) => st.pad.t + st.ih - ((v - min) / (max - min)) * st.ih;

  const k = Math.max(0, Math.min(n - 1, progress * (n - 1)));
  const i0 = Math.floor(k);
  const frac = k - i0;
  const full = progress >= 1;

  series.forEach((s, si) => {
    const pts = [];
    for (let i = 0; i <= i0; i += 1) pts.push(`${x(i).toFixed(1)},${y(s.values[i]).toFixed(1)}`);
    if (i0 < n - 1) {
      const v = s.values[i0] + (s.values[i0 + 1] - s.values[i0]) * frac;
      pts.push(`${x(k).toFixed(1)},${y(v).toFixed(1)}`);
    }
    st.polylines[si].setAttribute("points", pts.join(" "));

    if (full) {
      // 完整绘制：polyline 是否可见取决于 revealMode
      if (!revealMode) {
        // 静态绘制：立即可见（移除 reveal-hidden 类，内联 style 留空让 CSS 类或默认值生效）
        st.polylines[si].classList.remove("reveal-hidden");
        st.polylines[si].style.strokeDashoffset = "";
        st.polylines[si].style.transition = "";
      } else {
        // revealMode：隐藏整条线，等 triggerReveal 触发 CSS transition 画出来
        st.polylines[si].classList.add("reveal-hidden");
      }
      // dots：revealMode 下保持全隐藏（等 JS 触发 transition），否则直接显示
      if (revealMode) {
        for (let i = 0; i < n; i += 1) st.dots[si][i].setAttribute("opacity", "0");
      } else {
        for (let i = 0; i < n; i += 1) {
          const c = st.dots[si][i];
          c.setAttribute("cx", x(i).toFixed(1));
          c.setAttribute("cy", y(s.values[i]).toFixed(1));
          c.setAttribute("opacity", "1");
          c.style.opacity = "";
          c.style.transition = "";
          c.style.transitionDelay = "";
        }
      }
    } else {
      // 帧更新：已到达的点显示，未到达的隐藏
      for (let i = 0; i <= i0; i += 1) {
        const c = st.dots[si][i];
        c.setAttribute("cx", x(i).toFixed(1));
        c.setAttribute("cy", y(s.values[i]).toFixed(1));
        c.setAttribute("opacity", "1");
      }
      for (let i = i0 + 1; i < n; i += 1) st.dots[si][i].setAttribute("opacity", "0");
    }

    if (i0 < n - 1 && !full) {
      const v = s.values[i0] + (s.values[i0 + 1] - s.values[i0]) * frac;
      st.heads[si].setAttribute("cx", x(k).toFixed(1));
      st.heads[si].setAttribute("cy", y(v).toFixed(1));
      st.heads[si].setAttribute("opacity", "0.65");
    } else {
      st.heads[si].setAttribute("opacity", "0");
    }
  });

  st.liveText.textContent = full
    ? `共 ${n} 个 epoch`
    : `epoch ${epochs[i0]} / ${epochs[n - 1]} · ` +
      series.map((s) => `${s.name} ${yFmt(s.values[i0])}`).join(" · ");
}

/* ---------- 训练过程可视化 ---------- */

const _chartData = { loss: null, acc: null };
let _animToken = 0;

function easeOutCubic(t) { return 1 - Math.pow(1 - t, 3); }

// GPU 硬件加速的平滑生长：把 polyline 按"可见长度"从 fromP 过渡到 toP，
// 新增的数据点在自己的位置到达时淡入。所有图表（主曲线 / 学习率 / 梯度 / 现场训练）共用。
function revealProgress(svg, fromP, toP, durMs) {
  const st = svg._pc;
  if (!st) return;
  const n = st.n;
  fromP = Math.max(0, Math.min(1, fromP));
  toP = Math.max(fromP, Math.min(1, toP));
  const token = (st._revealToken = (st._revealToken || 0) + 1);

  // 第一步：把线条直接设到 fromP 的可见长度（无过渡），并同步旧点可见性
  st.polylines.forEach((p) => {
    let L = 0;
    try { L = p.getTotalLength(); } catch (e) { L = 0; }
    p._len = (L > 1 && isFinite(L)) ? L : null;
    p.classList.remove("reveal-hidden");
    p.style.transition = "none";
    if (p._len) {
      p.style.strokeDasharray = String(p._len);
      p.style.strokeDashoffset = String(p._len * (1 - fromP));
    } else {
      p.style.strokeDasharray = "";
      p.style.strokeDashoffset = "";
    }
  });
  st.dots.forEach((row) => {
    row.forEach((c, i) => {
      const f = n <= 1 ? 1 : i / (n - 1);
      c.style.transition = "none";
      c.style.transitionDelay = "0ms";
      c.style.opacity = f <= fromP + 1e-6 ? "1" : "0";
    });
  });

  // 第二步：提交一帧后再过渡到 toP
  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      if (st._revealToken !== token) return;
      st.polylines.forEach((p) => {
        if (!p._len) return;
        p.style.transition = `stroke-dashoffset ${durMs}ms cubic-bezier(0.33,1,0.68,1)`;
        p.style.strokeDashoffset = String(p._len * (1 - toP));
      });
      const span = Math.max(1e-6, toP - fromP);
      st.dots.forEach((row) => {
        row.forEach((c, i) => {
          const f = n <= 1 ? 1 : i / (n - 1);
          if (f <= fromP + 1e-6) return;
          const delay = Math.max(0, ((f - fromP) / span) * durMs);
          c.style.transition = "opacity 260ms ease-out";
          c.style.transitionDelay = `${delay.toFixed(0)}ms`;
          c.style.opacity = "1";
        });
      });
      // 动画结束后清掉 dash 内联样式，恢复实线（避免长线与圆点接头处的细微断裂）
      setTimeout(() => {
        if (st._revealToken !== token) return;
        st.polylines.forEach((p) => {
          if (!p._len) return;
          p.style.transition = "";
          p.style.strokeDasharray = "";
          p.style.strokeDashoffset = "";
        });
      }, durMs + 120);
    });
  });
}

function startTrainAnim() {
  if (!_chartData.loss || !_chartData.acc) return;
  const btn = $("playAnim");
  const token = ++_animToken;
  if (btn) { btn.disabled = true; btn.textContent = "播放中…"; }
  const n = _chartData.loss.epochs.length;
  const durMs = Math.min(6500, Math.max(2800, n * 340));

  const lossEl = $("chartLoss"), accEl = $("chartAcc");
  lossEl._pc = null; accEl._pc = null;
  paintChart(lossEl, _chartData.loss.epochs, _chartData.loss.series, _chartData.loss.opts, 1, true);
  paintChart(accEl, _chartData.acc.epochs, _chartData.acc.series, _chartData.acc.opts, 1, true);

  if (token !== _animToken) return;
  revealProgress(lossEl, 0, 1, durMs);
  revealProgress(accEl, 0, 1, durMs);
  if (btn) btn.textContent = `播放中… ${(durMs / 1000).toFixed(1)}s`;
  setTimeout(() => {
    if (token !== _animToken) return;
    if (btn) { btn.disabled = false; btn.textContent = "▶ 回放训练动画（GPU 真实数据）"; }
  }, durMs + 400);
}

function drawLineChart(svgId, epochs, series, opts = {}) {
  const svg = $(svgId);
  if (!svg || !epochs || epochs.length === 0) return;
  svg._pc = null;
  paintChart(svg, epochs, series, opts, 1, true);
  const n = epochs.length;
  revealProgress(svg, 0, 1, Math.min(4200, Math.max(1400, n * 240)));
}

function renderParamViz(h, arch) {
  const hint = $("paramVizHint");
  const hasData = Array.isArray(h.lr) && h.lr.length > 0 &&
    h.layer_stats && Object.keys(h.layer_stats).length > 0;
  if (!hasData) {
    ["chartLr", "chartGrad", "layerHeatmap"].forEach((id) => { if ($(id)) $(id).innerHTML = ""; });
    if (hint) {
      hint.hidden = false;
      hint.textContent = `${arch.toUpperCase()} 的历史记录未采集参数演化数据（训练于该功能上线前），重新训练该架构后这里会显示学习率、梯度范数与各层权重演化。`;
    }
    return;
  }
  if (hint) hint.hidden = true;

  drawLineChart("chartLr", h.epoch, [
    { name: "lr", values: h.lr, color: "#fbbf24" },
  ], { fmt: (v) => v.toExponential(1), tip: (v) => String(v) });

  drawLineChart("chartGrad", h.epoch, [
    { name: "grad_norm", values: h.grad_norm, color: "#fb7185" },
  ], { fmt: (v) => v.toFixed(2), tip: (v) => v.toFixed(3) });

  renderLayerHeatmap(h);
}

function renderLayerHeatmap(h) {
  const box = $("layerHeatmap");
  if (!box) return;
  const layers = Object.entries(h.layer_stats);
  const epochs = h.epoch;
  const allVals = layers.flatMap(([, s]) => s.std);
  const minV = Math.min(...allVals);
  const maxV = Math.max(...allVals);
  const shortName = (n) => n.replace(/\.weight$/, "");
  const color = (v) => {
    const t = maxV === minV ? 0.5 : (v - minV) / (maxV - minV);
    const hue = 200 - t * 160;
    return `hsl(${hue} 65% ${26 + t * 26}%)`;
  };
  let html = `<table class="heatmap"><thead><tr><th class="hm-name">层 / Epoch</th>` +
    epochs.map((e) => `<th>${e}</th>`).join("") + `</tr></thead><tbody>`;
  layers.forEach(([name, s]) => {
    const label = escapeHtml(shortName(name));
    html += `<tr><td class="hm-name" title="${escapeHtml(name)}">${label}</td>`;
    s.std.forEach((v, i) => {
      html += `<td class="hm-cell" style="background:${color(v)}" ` +
        `title="${label} · epoch ${epochs[i]}：std=${v}，mean=${s.mean[i]}">${v.toFixed(3)}</td>`;
    });
    html += `</tr>`;
  });
  html += `</tbody></table>`;
  box.innerHTML = html;
}

async function loadHparams(arch) {
  const r = await fetch(API.hparamsArch(arch));
  const d = await r.json();
  const hp = d.hparams || {};
  const val = (v, suffix = "") => (v == null || v === "" ? "—" : `${v}${suffix}`);
  const items = [
    ["优化器", val(hp.optimizer)],
    ["初始学习率", val(hp.lr)],
    ["Batch Size", val(hp.batch_size)],
    ["训练轮数", val(hp.epochs)],
    ["权重衰减", val(hp.weight_decay)],
    ["标签平滑", val(hp.label_smoothing)],
    ["学习率调度", val(hp.scheduler)],
    ["梯度裁剪", val(hp.grad_clip)],
    ["随机种子", val(hp.seed)],
    ["Dropout", val(hp.dropout)],
    ["每类样本上限", val(hp.max_per_class)],
    ["类别权重", val(hp.class_weight)],
    ["采样率", val(d.audio && d.audio.sample_rate, " Hz")],
    ["梅尔维度", val(d.audio && d.audio.n_mels)],
    ["FFT / Hop", d.audio ? `${d.audio.n_fft} / ${d.audio.hop_length}` : "—"],
    ["数据增强", (d.augmentations || []).join("、") || "—"],
  ];
  $("hpGrid").innerHTML = items.map(([l, v]) =>
    `<div class="item"><div class="v small">${escapeHtml(String(v))}</div><div class="l">${l}</div></div>`).join("");
  return d;
}

function renderArchFlow(data) {
  const layers = data.layers || [];
  const maxParam = Math.max(1, ...layers.map((l) => l.params || 0));
  const nodes = layers.map((l, i) => {
    const last = i === layers.length - 1;
    const shape = (l.out_shape || []).join(" × ");
    const ratio = l.params ? Math.max(3, (l.params / maxParam) * 100) : 0;
    return `<div class="arch-node${i === 0 ? " is-input" : ""}${last ? " is-output" : ""}">
      <div class="arch-idx">${i + 1}</div>
      <div class="arch-main">
        <div><span class="arch-name">${escapeHtml(l.name)}</span><span class="arch-type">${escapeHtml(l.type)}</span></div>
        <div class="arch-bar"><span style="width:${ratio}%"></span></div>
      </div>
      <div class="arch-shape">${shape}</div>
      <div class="arch-params">${l.params ? fmtNum(l.params) : "—"}</div>
    </div>`;
  });
  $("archFlow").innerHTML = nodes.join(`<div class="arch-arrow">▼</div>`);

  const meta = [
    ["输入尺寸", `${data.input.n_mels} × ${data.input.frames}`],
    ["输出类别数", data.n_classes],
    ["总参数量", fmtNum(data.total_params)],
    ["网络架构", String(data.arch || "").toUpperCase()],
  ];
  $("archMeta").innerHTML = meta.map(([l, v]) =>
    `<div class="item"><div class="v small">${escapeHtml(String(v))}</div><div class="l">${l}</div></div>`).join("");
}

async function loadTraining(arch = "cnn") {
  try {
    const [r, archData] = await Promise.all([
      fetch(API.historyArch(arch)),
      fetch(API.architecture(arch)).then((x) => x.json()),
    ]);
    const h = await r.json();
    $("trainHint").textContent = `${arch.toUpperCase()} · ${h.epoch.length} epochs`;

    const bestIdx = h.val_acc.indexOf(Math.max(...h.val_acc));
    const trainN = $("dsTrain").textContent;
    const valN = $("dsVal").textContent;
    const summary = [
      ["最佳验证准确率", (h.best_val_acc * 100).toFixed(2) + "%"],
      ["训练轮数", h.epoch.length + " epochs"],
      ["训练/验证样本", trainN && valN ? `${trainN} / ${valN}` : "—"],
      ["参数量", (h.n_params / 1e6).toFixed(2) + " M"],
      ["训练耗时", (h.train_seconds / 60).toFixed(1) + " 分钟"],
      ["最佳 Epoch", String(bestIdx >= 0 ? h.epoch[bestIdx] : "—")],
    ];
    $("trainSummary").innerHTML = summary.map(([l, v]) =>
      `<div class="item"><div class="v">${v}</div><div class="l">${l}</div></div>`).join("");

    _chartData.loss = {
      epochs: h.epoch,
      series: [
        { name: "Train", values: h.train_loss, color: "#22d3ee" },
        { name: "Val", values: h.val_loss, color: "#f472b6" },
      ],
      opts: { fmt: (v) => v.toFixed(2), tip: (v) => v.toFixed(4) },
    };
    _chartData.acc = {
      epochs: h.epoch,
      series: [
        { name: "Train", values: h.train_acc, color: "#34d399" },
        { name: "Val", values: h.val_acc, color: "#a78bfa" },
      ],
      opts: { min: 0, max: 1, fmt: (v) => (v * 100).toFixed(0) + "%", tip: (v) => (v * 100).toFixed(2) + "%" },
    };
    drawLineChart("chartLoss", _chartData.loss.epochs, _chartData.loss.series, _chartData.loss.opts);
    drawLineChart("chartAcc", _chartData.acc.epochs, _chartData.acc.series, _chartData.acc.opts);
    renderParamViz(h, arch);

    const playBtn = $("playAnim");
    if (playBtn) {
      playBtn.disabled = false;
      playBtn.textContent = "▶ 重播训练动画";
    }

    const tbody = $("trainTable").querySelector("tbody");
    let rows = "";
    for (let i = 0; i < h.epoch.length; i += 1) {
      const best = h.val_acc[i] === h.best_val_acc;
      rows += `<tr${best ? ' style="background:rgba(52,211,153,0.08)"' : ""}>
        <td>${h.epoch[i]}${best ? " ★" : ""}</td>
        <td>${h.train_loss[i]}</td>
        <td>${(h.train_acc[i] * 100).toFixed(2)}%</td>
        <td>${h.val_loss[i]}</td>
        <td>${(h.val_acc[i] * 100).toFixed(2)}%</td>
      </tr>`;
    }
    tbody.innerHTML = rows;

    renderArchFlow(archData);
    await loadHparams(arch);
  } catch (e) {
    toast("加载训练历史失败：" + (e.message || e));
  }
}

/* ---------- CNN vs CRNN 架构对比 ---------- */
let _cmpPolling = false;
function _cmpCell(val, win) {
  return `<td${win ? ' class="cmp-win"' : ""}>${val}</td>`;
}
function _cmpRow(label, cnnV, crnnV, fmt, note, better) {
  const cnnWin = !!(better && cnnV != null && crnnV != null &&
    (better === "max" ? cnnV > crnnV : cnnV < crnnV));
  const crnnWin = !!(better && cnnV != null && crnnV != null &&
    (better === "max" ? crnnV > cnnV : crnnV < cnnV));
  return `<tr><td>${label}</td>${_cmpCell(fmt(cnnV), cnnWin)}` +
    `${_cmpCell(fmt(crnnV), crnnWin)}<td style="color:var(--muted);font-size:12px">${note}</td></tr>`;
}
async function loadComparison() {
  try {
    const r = await fetch(API.comparison);
    const data = await r.json();
    const cnn = data.cnn || {}, crnn = data.crnn || {};

    // 训练板块的架构下拉：仅列出已训练的架构
    const archSel = $("trainArch");
    const opts = [];
    if (cnn.available) opts.push(`<option value="cnn">CNN</option>`);
    if (crnn.available) opts.push(`<option value="crnn">CRNN</option>`);
    archSel.innerHTML = opts.join("");
    archSel.value = "cnn";

    const cm = cnn.metrics || {}, crm = crnn.metrics || {};
    const ch = cnn.history_summary || {}, crh = crnn.history_summary || {};
    const acc = (v) => (v == null ? "—" : (v * 100).toFixed(2) + "%");
    const mparam = (v) => (v == null ? "—" : (v / 1e6).toFixed(2) + " M");
    const ms = (v) => (v == null ? "—" : v + " ms");
    const mins = (v) => (v == null ? "—" : (v / 60).toFixed(1) + " 分钟");
    const ep = (v) => (v == null ? "—" : v);

    const rows = [
      _cmpRow("测试准确率", cm.test_accuracy, crm.test_accuracy, acc, "测试集 781 条，越高越好", "max"),
      _cmpRow("最佳验证准确率", ch.best_val_acc, crh.best_val_acc, acc, "训练中验证集峰值", "max"),
      _cmpRow("参数量", cm.n_params, crm.n_params, mparam, "模型体积，越小越轻量", "min"),
      _cmpRow("推理延迟", cm.batch_latency_ms_per_clip, crm.batch_latency_ms_per_clip, ms, "CPU 单条推理，越小越快", "min"),
      _cmpRow("训练耗时", ch.train_seconds, crh.train_seconds, mins, "12 epoch 总训练时间", "min"),
      _cmpRow("训练轮数", ch.epochs, crh.epochs, ep, "两者均为 12 epochs", null),
    ];
    $("cmpTable").querySelector("tbody").innerHTML = rows.join("");

    if (crnn.available) {
      $("cmCrnn").src = `/results/confusion_matrix_crnn.png?_=${Date.now()}`;
      $("cmCrnnFig").hidden = false;
    } else {
      $("cmCrnnFig").hidden = true;
    }

    const analysis = [];
    if (crnn.available && cm.test_accuracy != null && crm.test_accuracy != null) {
      const diff = (crm.test_accuracy - cm.test_accuracy) * 100;
      const winner = diff > 0 ? "CRNN" : (diff < 0 ? "CNN" : "两者持平");
      analysis.push(`测试准确率：<strong>${winner}</strong> 领先，差距 ${Math.abs(diff).toFixed(2)} 个百分点。`);
      if (cm.n_params != null && crm.n_params != null) {
        analysis.push(`参数量：CRNN（${(crm.n_params / 1e6).toFixed(2)}M）约为 CNN（${(cm.n_params / 1e6).toFixed(2)}M）的 ${(crm.n_params / cm.n_params).toFixed(1)} 倍。`);
      }
      if (cm.batch_latency_ms_per_clip != null && crm.batch_latency_ms_per_clip != null) {
        analysis.push(`推理延迟：CRNN（${crm.batch_latency_ms_per_clip}ms）慢于 CNN（${cm.batch_latency_ms_per_clip}ms）。`);
      }
      analysis.push(`结论：追求最高精度且资源充足可选 CRNN；部署在边缘/低功耗设备时，CNN 以更小体积与更低延迟提供接近性能，更均衡。`);
    } else {
      analysis.push(`CRNN 训练尚未完成，目前仅 CNN 数据可用。训练结束后本页会自动刷新对比表（每 15 秒检测一次）。`);
      analysis.push(`训练命令：<code>py -m src.train --arch crnn --epochs 12</code>，结束后运行 <code>py -m src.evaluate --checkpoint checkpoints/kws_crnn.pt</code> 生成评估指标。`);
    }
    $("cmpAnalysis").innerHTML = analysis.map((c) => `<li>${c}</li>`).join("");

    // CRNN 尚未就绪时，定时轮询直至出现（最多约 10 分钟）
    if (!crnn.available && !_cmpPolling) {
      _cmpPolling = true;
      setTimeout(() => { _cmpPolling = false; loadComparison(); }, 15000);
    }
  } catch (e) {
    toast("加载对比数据失败：" + (e.message || e));
  }
}

/* ---------- 结论可视化 ---------- */
async function loadMetrics() {
  try {
    const r = await fetch(API.metrics);
    const m = await r.json();
    $("resNtest").textContent = m.n_test;

    const cards = [
      ["测试准确率", (m.test_accuracy * 100).toFixed(2) + "%"],
      ["测试样本数", m.n_test],
      ["参数量", (m.n_params / 1e6).toFixed(2) + " M"],
      ["单条推理延迟", m.batch_latency_ms_per_clip + " ms"],
    ];
    $("metricCards").innerHTML = cards.map(([l, v]) =>
      `<div class="metric-card"><div class="v">${v}</div><div class="l">${l}</div></div>`).join("");

    // hero 顶部统计
    $("statParams").textContent = (m.n_params / 1e6).toFixed(2) + "M";
    $("statLatency").textContent = m.batch_latency_ms_per_clip + "ms";
    if (m.test_accuracy) $("statAcc").textContent = (m.test_accuracy * 100).toFixed(1) + "%";

    // 各类别准确率（降序）
    const entries = Object.entries(m.per_class_accuracy || {}).sort((a, b) => b[1] - a[1]);
    const tbody = $("perClassTable").querySelector("tbody");
    tbody.innerHTML = entries.map(([k, v]) => `
      <tr>
        <td>${escapeHtml(k)}</td>
        <td>${escapeHtml(state.labelCn[k] || "")}</td>
        <td>${(v * 100).toFixed(2)}%</td>
        <td class="bar-cell"><div class="mini-bar" data-width="${(v * 100).toFixed(1)}"></div></td>
      </tr>`).join("");
    requestAnimationFrame(() => {
      document.querySelectorAll("#perClassTable .mini-bar").forEach((el) => { el.style.width = el.dataset.width + "%"; });
    });

    // 结论分析
    const best = entries[0], worst = entries[entries.length - 1];
    const conclusions = [
      `整体测试准确率 <strong>${(m.test_accuracy * 100).toFixed(2)}%</strong>（${m.n_test} 条样本），模型具备良好的泛化能力。`,
      `表现最好的类别是 <strong>${best[0]}（${state.labelCn[best[0]] || ""}）</strong>，准确率 ${(best[1] * 100).toFixed(2)}%；最差是 <strong>${worst[0]}（${state.labelCn[worst[0]] || ""}）</strong>，准确率 ${(worst[1] * 100).toFixed(2)}%。`,
      `从混淆矩阵可观察易混淆词对，这通常源于发音相近或频谱模式相似（如 stop/go、up/down 等）。`,
      `模型仅 <strong>${(m.n_params / 1e6).toFixed(2)}M</strong> 参数，CPU 单条推理约 <strong>${m.batch_latency_ms_per_clip} ms</strong>，适合边缘设备实时关键词唤醒。`,
      `CNN 与 CRNN 的完整架构对比（准确率 / 参数量 / 延迟 / 混淆矩阵）见上方表格；当前实时推理默认采用更轻量、更快的 CNN。`,
    ];
    $("conclusionList").innerHTML = conclusions.map((c) => `<li>${c}</li>`).join("");
  } catch (e) {
    toast("加载评估指标失败：" + (e.message || e));
  }
}

bindEvents();
bindPlatformEvents();
loadModelInfo().then(() => loadMetrics()); // 结论板块依赖模型返回的中文标签
loadDataset();
loadTraining();
loadComparison();
