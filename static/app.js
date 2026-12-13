const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");
const statusEl = document.getElementById("status");
const scoreEl = document.getElementById("score");
const verdictEl = document.getElementById("verdict");
const meterFill = document.getElementById("meterFill");
const faceWarning = document.getElementById("faceWarning");
const probsPre = document.getElementById("probs");
const calibrateBtn = document.getElementById("calibrate");
const probeBtn = document.getElementById("probe");
const resetBtn = document.getElementById("reset");
const labeling = document.getElementById("labeling");
const collectBox = document.getElementById("collect");
const subjectInput = document.getElementById("subject");
const countsEl = document.getElementById("counts");
const emotionCanvas = document.getElementById("emotionChart");
const emotionCtx = emotionCanvas.getContext("2d");
const emotionLegend = document.getElementById("emotionLegend");
const emotionSummary = document.getElementById("emotionSummary");
const emotionWindowLabel = document.getElementById("emotionWindow");

const EMOTION_ZH = {
  Anger: "生氣",
  Contempt: "輕蔑",
  Disgust: "厭惡",
  Fear: "恐懼",
  Happiness: "開心",
  Neutral: "平靜",
  Sadness: "難過",
  Surprise: "驚訝",
};

const VERDICT_CLASS = { 誠實: "honest", 可疑: "shaky", 心虛: "lying", 無法判定: "unknown" };

// 堆疊順序：平靜放最底下當底盤，通常占比最大，畫面才不會整塊在跳
const EMOTION_ORDER = ["Neutral", "Happiness", "Surprise", "Anger", "Contempt", "Disgust", "Fear", "Sadness"];
const EMOTION_COLORS = {
  Neutral: "#4c5a7a",
  Happiness: "#f2c14e",
  Surprise: "#7f9bff",
  Anger: "#ff5d73",
  Contempt: "#c98b5e",
  Disgust: "#6fae6a",
  Fear: "#a06bff",
  Sadness: "#4b8ea8",
};

const EMOTION_WINDOW_SECONDS = 12;
const EMOTION_KEEP_SECONDS = 30;
const CHART_HEIGHT = 160;

const clockOrigin = performance.now();
const clock = () => (performance.now() - clockOrigin) / 1000;

// probs 是 8 類 softmax，和為 1，所以縱軸畫 100% 堆疊是精確的，不是近似
const emotionHistory = [];
const emotionMarks = [];

// 每一帧都要做一次推論，frame 送太快只是排隊。10fps 對 5 秒窗（50 帧）已經夠，
// 雲端 0.1 CPU 的機器也吃不下更多。
const FRAME_INTERVAL_MS = { idle: 120, calibrating: 100, probing: 100, verdict: 120 };

const live = {
  phase: "idle",
  found: false,
  score: null,
  verdict: null,
  progress: 0,
  pending: false,
  thresholds: { suspicious: 60, lying: 75 },
};

let ws = null;

function send(obj) {
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(obj));
}

function initWebSocket() {
  const protocol = location.protocol === "https:" ? "wss:" : "ws:";
  ws = new WebSocket(`${protocol}//${location.host}/ws/analyze`);

  ws.onopen = () => {
    statusEl.textContent = "連線完成";
    send({ action: "mode", collect: collectBox.checked });
    send({ action: "subject", name: subjectInput.value });
    sendNextFrame();
  };

  ws.onmessage = (event) => {
    const data = JSON.parse(event.data);
    if (data.result) pushEmotion(data.result);
    live.found = data.found ?? false;
    live.phase = data.phase ?? live.phase;
    live.score = data.score ?? null;
    live.verdict = data.verdict ?? null;
    live.progress = data.progress ?? 0;
    live.pending = data.pending_label ?? false;
    live.thresholds = data.thresholds ?? live.thresholds;
    render(data);
    // 判定完就不用再算了，等使用者按下一個動作再恢復
    if (live.phase === "verdict") return;
    setTimeout(sendNextFrame, FRAME_INTERVAL_MS[live.phase] ?? 120);
  };

  ws.onclose = () => {
    statusEl.textContent = "斷線，3 秒後重連…";
    setTimeout(initWebSocket, 3000);
  };
}

function render(data) {
  const { phase, found, score, verdict, progress, pending } = live;

  faceWarning.hidden = found;
  labeling.hidden = !pending;

  const busy = phase === "calibrating" || phase === "probing" || pending;
  calibrateBtn.disabled = busy;
  probeBtn.disabled = !(phase === "ready" || phase === "probing") || pending;
  probeBtn.textContent = phase === "probing" ? "測謊中…" : "2. 測謊";

  if (data.counts) {
    const { calm = 0, excited = 0, lie = 0 } = data.counts;
    countsEl.textContent = `已收 平靜${calm} 激動${excited} 說謊${lie}`;
  }
  if (data.subject && document.activeElement !== subjectInput) {
    subjectInput.value = data.subject;
  }

  const left = data.remaining == null ? null : data.remaining.toFixed(1);
  if (pending) statusEl.textContent = "盲測中：按下方標記，之後才公布分數";
  else if (phase === "idle") statusEl.textContent = found ? "按「校準」，請對方保持面無表情" : "把臉放進畫面";
  else if (phase === "calibrating") statusEl.textContent = `校準中 ${left}s：保持面無表情`;
  else if (phase === "ready") statusEl.textContent = "校準完成，開始提問後按「測謊」";
  else if (phase === "probing") statusEl.textContent = `測謊中 ${left}s：請他回答問題`;
  else if (phase === "verdict") statusEl.textContent = "判定完成";

  scoreEl.textContent = score === null ? "--" : Math.round(score);
  // 分數公式下限就是 50（誠實），所以 50..100 才是有效範圍，指針不能照 0..100 畫
  const pct = score === null ? 0 : Math.min(100, Math.max(0, (score - 50) * 2));
  meterFill.style.width = `${pct}%`;
  meterFill.className = score === null ? "" : VERDICT_CLASS[verdictText(score)];

  verdictEl.textContent = verdict ?? (phase === "probing" ? "分析中" : pending ? "待標記" : "待機");
  verdictEl.className = verdict ? VERDICT_CLASS[verdict] : "";

  const result = data.result;
  if (result && result.probabilities) {
    const sorted = Object.entries(result.probabilities).sort((a, b) => b[1] - a[1]);
    probsPre.textContent = sorted
      .slice(0, 4)
      .map(([key, s]) => `${EMOTION_ZH[key] || key} ${(s * 100).toFixed(0)}%`)
      .join("  ");
  } else {
    probsPre.textContent = "";
  }

  drawEmotionChart();
}

function pushEmotion(result) {
  const probs = result.probabilities;
  if (!probs) return;
  const t = clock();
  emotionHistory.push({
    t,
    probs: EMOTION_ORDER.map((name) => Number(probs[name]) || 0),
  });
  while (emotionHistory.length && emotionHistory[0].t < t - EMOTION_KEEP_SECONDS) emotionHistory.shift();
  while (emotionMarks.length && emotionMarks[0].t < t - EMOTION_KEEP_SECONDS) emotionMarks.shift();
}

function markEmotion(label) {
  emotionMarks.push({ t: clock(), label });
}

function clearEmotions() {
  emotionHistory.length = 0;
  emotionMarks.length = 0;
}

function fitEmotionCanvas() {
  const dpr = window.devicePixelRatio || 1;
  const width = emotionCanvas.clientWidth || 480;
  emotionCanvas.width = Math.round(width * dpr);
  emotionCanvas.height = Math.round(CHART_HEIGHT * dpr);
  emotionCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
}

function drawEmotionChart() {
  const width = emotionCanvas.clientWidth;
  if (!width) return;
  const padLeft = 30;
  const padRight = 6;
  const padTop = 10;
  const padBottom = 16;
  const plotW = width - padLeft - padRight;
  const plotH = CHART_HEIGHT - padTop - padBottom;
  const ctx2d = emotionCtx;
  ctx2d.clearRect(0, 0, width, CHART_HEIGHT);

  const last = emotionHistory[emotionHistory.length - 1];
  if (!last) {
    emotionLegend.innerHTML = "";
    emotionSummary.textContent = "等資料…";
    return;
  }

  const firstT = emotionHistory[0].t;
  const span = Math.min(EMOTION_WINDOW_SECONDS, Math.max(4, last.t - firstT));
  const left = last.t - span;
  emotionWindowLabel.textContent = `最近 ${Math.round(span)} 秒`;
  const xOf = (t) => padLeft + ((t - left) / span) * plotW;
  const yOf = (value) => padTop + (1 - value) * plotH;

  ctx2d.strokeStyle = "rgba(78, 95, 130, 0.35)";
  ctx2d.lineWidth = 1;
  for (const level of [0, 0.5, 1]) {
    const y = Math.round(yOf(level)) + 0.5;
    ctx2d.beginPath();
    ctx2d.moveTo(padLeft, y);
    ctx2d.lineTo(padLeft + plotW, y);
    ctx2d.stroke();
  }

  ctx2d.fillStyle = "#5c6b8a";
  ctx2d.font = "10px system-ui, sans-serif";
  ctx2d.textAlign = "right";
  ctx2d.fillText("100%", padLeft - 6, padTop + 4);
  ctx2d.fillText("50%", padLeft - 6, yOf(0.5) + 4);
  ctx2d.fillText("0%", padLeft - 6, yOf(0) - 1);

  // 一個像素一欄：同欄多幀取平均。10fps 的資料比像素稀，欄與欄之間用前值補滿；
  // 連續空白超過 0.4 秒（沒抓到臉）才留白，不然會畫成一條一條的條紋
  const buckets = Math.max(1, Math.floor(plotW));
  const sums = EMOTION_ORDER.map(() => new Float32Array(buckets));
  const counts = new Uint16Array(buckets);
  for (const record of emotionHistory) {
    if (record.t < left) continue;
    const index = Math.min(buckets - 1, Math.floor(((record.t - left) / span) * buckets));
    counts[index] += 1;
    for (let e = 0; e < EMOTION_ORDER.length; e += 1) sums[e][index] += record.probs[e];
  }

  const drawColumn = (index, values) => {
    let bottom = padTop + plotH;
    for (let e = 0; e < EMOTION_ORDER.length; e += 1) {
      const height = values[e] * plotH;
      if (height <= 0.01) continue;
      ctx2d.fillStyle = EMOTION_COLORS[EMOTION_ORDER[e]];
      ctx2d.fillRect(padLeft + index, bottom - height, 1, height);
      bottom -= height;
    }
  };

  const holdBuckets = Math.max(1, Math.round((0.4 / span) * buckets));
  let previous = -1;
  let previousValues = null;
  for (let i = 0; i < buckets; i += 1) {
    if (!counts[i]) continue;
    const values = EMOTION_ORDER.map((_, e) => sums[e][i] / counts[i]);
    if (previousValues && i - previous <= holdBuckets) {
      for (let j = previous + 1; j < i; j += 1) drawColumn(j, previousValues);
    }
    drawColumn(i, values);
    previous = i;
    previousValues = values;
  }

  ctx2d.setLineDash([3, 3]);
  for (const mark of emotionMarks) {
    // 左緣就是這一輪的起點，貼在邊上的標記不畫，不然文字會壓到軸上
    if (mark.t < left + 0.3 || mark.t > last.t) continue;
    const x = Math.round(xOf(mark.t)) + 0.5;
    ctx2d.strokeStyle = "rgba(232, 236, 248, 0.45)";
    ctx2d.beginPath();
    ctx2d.moveTo(x, padTop);
    ctx2d.lineTo(x, padTop + plotH);
    ctx2d.stroke();
    const toLeft = x > padLeft + plotW - 34;
    const textWidth = ctx2d.measureText(mark.label).width;
    ctx2d.fillStyle = "rgba(19, 26, 41, 0.82)";
    ctx2d.fillRect(toLeft ? x - 6 - textWidth : x + 3, padTop - 2, textWidth + 4, 14);
    ctx2d.fillStyle = "#cbd6ee";
    ctx2d.textAlign = toLeft ? "right" : "left";
    ctx2d.fillText(mark.label, toLeft ? x - 4 : x + 5, padTop + 9);
  }
  ctx2d.setLineDash([]);

  ctx2d.fillStyle = "#5c6b8a";
  ctx2d.textAlign = "center";
  const step = span > 8 ? 3 : 1;
  for (let tick = 0; tick <= span + 0.001; tick += step) {
    const t = left + tick;
    if (t > last.t + 0.2) break;
    const x = Math.min(padLeft + plotW - 8, Math.max(padLeft + 8, xOf(t)));
    ctx2d.fillText(tick === 0 ? "0s" : `${tick.toFixed(0)}s`, x, CHART_HEIGHT - 4);
  }

  updateEmotionLegend(last.probs);
  updateEmotionSummary();
}

function updateEmotionLegend(probs) {
  emotionLegend.innerHTML = EMOTION_ORDER.map((name, index) => ({ name, value: probs[index] }))
    .sort((a, b) => b.value - a.value)
    .map(
      ({ name, value }) =>
        `<span class="emotionChip"><i style="background:${EMOTION_COLORS[name]}"></i>${
          EMOTION_ZH[name] || name
        } ${(value * 100).toFixed(0)}%</span>`
    )
    .join("");
}

// 開頭 1 秒 vs 最後 1 秒：只講「這段時間哪個情緒動最多」，不下判定
function updateEmotionSummary() {
  const end = emotionHistory[emotionHistory.length - 1].t;
  const begin = emotionHistory[0].t;
  if (end - begin < 1.5) {
    emotionSummary.textContent = "資料累積中…";
    return;
  }
  const head = emotionHistory.filter((record) => record.t <= begin + 1);
  const tail = emotionHistory.filter((record) => record.t >= end - 1);
  const mean = (records, index) =>
    records.reduce((sum, record) => sum + record.probs[index], 0) / records.length;

  let best = { index: 0, delta: 0 };
  for (let index = 0; index < EMOTION_ORDER.length; index += 1) {
    const delta = mean(tail, index) - mean(head, index);
    if (Math.abs(delta) > Math.abs(best.delta)) best = { index, delta };
  }

  const name = EMOTION_ZH[EMOTION_ORDER[best.index]] || EMOTION_ORDER[best.index];
  const percent = Math.round(best.delta * 100);
  emotionSummary.textContent =
    Math.abs(percent) < 3
      ? "相對開頭 1 秒，各情緒變動都在 3% 內"
      : `相對開頭 1 秒，變化最大：${name} ${percent > 0 ? "+" : "−"}${Math.abs(percent)}%`;
}

function verdictText(score) {
  if (score === null) return null;
  const { suspicious, lying } = live.thresholds;
  if (score >= lying) return "心虛";
  if (score >= suspicious) return "可疑";
  return "誠實";
}

let inFlight = false;

function sendNextFrame() {
  if (!ws || ws.readyState !== WebSocket.OPEN || inFlight) return;
  if (video.videoWidth === 0) return;

  inFlight = true;
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
  canvas.toBlob(
    (blob) => {
      inFlight = false;
      if (blob && ws.readyState === WebSocket.OPEN) ws.send(blob);
    },
    "image/jpeg",
    0.8
  );
}

function resume(action) {
  if (action.action === "calibrate") {
    clearEmotions();
    markEmotion("校準");
  } else if (action.action === "probe") {
    markEmotion("測謊");
  } else if (action.action === "reset") {
    clearEmotions();
  }
  send(action);
  sendNextFrame(); // verdict 之後帧圈是停的，按任何控制鍵都要重新啟動
}

calibrateBtn.addEventListener("click", () => resume({ action: "calibrate" }));
probeBtn.addEventListener("click", () => resume({ action: "probe" }));
resetBtn.addEventListener("click", () => resume({ action: "reset" }));

labeling.addEventListener("click", (event) => {
  const button = event.target.closest("button[data-label]");
  if (!button) return;
  const label = button.dataset.label;
  send({ action: "label", label: label === "skip" ? null : label });
});

collectBox.addEventListener("change", () => send({ action: "mode", collect: collectBox.checked }));
subjectInput.addEventListener("change", () => send({ action: "subject", name: subjectInput.value }));

async function startCamera() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 480 },
      audio: false,
    });
    video.srcObject = stream;
    statusEl.textContent = "攝影機啟動中…";
    video.onloadedmetadata = () => {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      initWebSocket();
    };
  } catch (err) {
    console.error("failed to open camera", err);
    statusEl.textContent = "請允許攝影機權限";
  }
}

startCamera();
fitEmotionCanvas();
window.addEventListener("resize", fitEmotionCanvas);
