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
