const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const emotionH2 = document.getElementById("emotion");
const probsPre = document.getElementById("probs");
const ctx = canvas.getContext("2d");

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

let ws = null;

// 1. 初始化 WebSocket 連線
function initWebSocket() {
  const protocol = location.protocol === "https:" ? "wss:" : "ws:";
  ws = new WebSocket(`${protocol}//${location.host}/ws/analyze`);

  ws.onopen = () => {
    console.log("WebSocket 已連線！");
    // 連線成功且鏡頭已經就緒，就發送第一幀啟動水管
    sendNextFrame();
  };

  // 2. 接收後端算完的結果（★ 關鍵乒乓機制）
  ws.onmessage = (event) => {
    const data = JSON.parse(event.data);

    if (data.found && data.result) {
      const { emotion, probabilities } = data.result;
      const sorted = Object.entries(probabilities).sort((a, b) => b[1] - a[1]);
      const mainLabel = EMOTION_ZH[emotion] || emotion;
      const mainScore = probabilities[emotion] ?? sorted[0][1];

      emotionH2.textContent = `目前情緒：${mainLabel} (${(mainScore * 100).toFixed(1)}%)`;
      probsPre.textContent = sorted
        .map(([key, score]) => {
          const label = EMOTION_ZH[key] || key;
          const pct = (score * 100).toFixed(1).padStart(5, " ");
          const bar = "█".repeat(Math.round(score * 10));
          return `${label}：${pct}%  ${bar}`;
        })
        .join("\n");
    } else {
      emotionH2.textContent = "未偵測到人臉";
    }

    // ★ 收到結果後，才抓取並送出下一幀！
    // 稍微延遲 30ms 避免榨乾 CPU，想極致低延遲也可以直接呼叫
    setTimeout(sendNextFrame, 30);
  };

  ws.onclose = () => {
    console.log("WebSocket 已斷開，3 秒後嘗試重連...");
    setTimeout(initWebSocket, 3000);
  };

  ws.onerror = (err) => {
    console.error("WS 錯誤:", err);
  };
}

// 3. 抓取畫面並用裸 binary 直接丟進水管
function sendNextFrame() {
  if (!ws || ws.readyState !== WebSocket.OPEN) return;
  if (video.videoWidth === 0) return; // 鏡頭還沒吐畫面出來

  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

  canvas.toBlob(
    (blob) => {
      // 不用 FormData，直接把 blob 丟進去！
      if (blob && ws.readyState === WebSocket.OPEN) {
        ws.send(blob);
      }
    },
    "image/jpeg",
    0.8
  );
}

// 4. 啟動攝影機
async function StartCamera() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 480 },
      audio: false,
    });
    video.srcObject = stream;
    emotionH2.textContent = "攝影機啟動中，等待連線...";

    video.onloadedmetadata = () => {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      // 鏡頭準備好了，建立 WebSocket 連線
      initWebSocket();
    };
  } catch (err) {
    console.log("failed to open camera", err);
    emotionH2.textContent = "請允許攝影機權限！";
  }
}

StartCamera();
