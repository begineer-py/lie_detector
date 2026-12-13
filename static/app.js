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

const live = {
  phase: "idle",
  found: false,
  score: null,
  verdict: null,
  progress: 0,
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
    sendNextFrame();
  };

  ws.onmessage = (event) => {
    const data = JSON.parse(event.data);
    live.found = data.found ?? false;
    live.phase = data.phase ?? live.phase;
    live.score = data.score ?? null;
    live.verdict = data.verdict ?? null;
    live.progress = data.progress ?? 0;
    render(data);
    setTimeout(sendNextFrame, live.phase === "idle" ? 120 : 30);
  };

  ws.onclose = () => {
    statusEl.textContent = "斷線，3 秒後重連…";
    setTimeout(initWebSocket, 3000);
  };
}

function render(data) {
  const { phase, found, score, verdict, progress } = live;

  faceWarning.hidden = found;

  calibrateBtn.disabled = phase === "calibrating" || phase === "probing";
  probeBtn.disabled = !(phase === "ready" || phase === "probing");
  probeBtn.textContent = phase === "probing" ? "測謊中…" : "2. 測謊";

  if (phase === "idle") statusEl.textContent = found ? "按「校準」，請對方保持面無表情" : "把臉放進畫面";
  else if (phase === "calibrating") statusEl.textContent = `校準中 ${Math.round(progress * 100)}%：保持面無表情`;
  else if (phase === "ready") statusEl.textContent = "校準完成，開始提問後按「測謊」";
  else if (phase === "probing") statusEl.textContent = "測謊中：請他回答問題";
  else if (phase === "verdict") statusEl.textContent = "判定完成";

  const shown = score === null ? "--" : Math.round(score);
  scoreEl.textContent = shown;
  meterFill.style.width = `${score ?? 0}%`;
  meterFill.className = score === null ? "" : VERDICT_CLASS[verdictText(score)];

  verdictEl.textContent = verdict ?? (phase === "probing" ? "分析中" : "待機");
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
  if (score >= 65) return "心虛";
  if (score >= 45) return "可疑";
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

calibrateBtn.addEventListener("click", () => send({ action: "calibrate" }));
probeBtn.addEventListener("click", () => send({ action: "probe" }));
resetBtn.addEventListener("click", () => send({ action: "reset" }));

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
