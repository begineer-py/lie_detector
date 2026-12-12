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
async function StartCamera() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 480 },
      audio: false,
    });
    video.srcObject = stream;
    emotionH2.textContent = "camera already start";
    video.onloadedmetadata = () => {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      captureAndSend();
    };
  } catch (err) {
    console.log("failed to open camera", err);
    emotionH2.textContent = "please allow camera privlege";
  }
}
async function captureAndSend() {
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
  canvas.toBlob(
    async (blob) => {
      if (!blob) {
        setTimeout(captureAndSend, 100);
        return;
      }
      const formData = new FormData();
      formData.append("frame", blob, "emotion.jpg");
      try {
        const response = await fetch("/analyze", {
          method: "POST",
          body: formData,
        });
        const data = await response.json();
        if (data.found) {
          const { emotion, probabilities } = data.result;
          const sorted = Object.entries(probabilities).sort(
            (a, b) => b[1] - a[1],
          );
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
          emotionH2.textContent = "No human face were detected";
        }
      } catch (err) {
        console.log("error occured while capturing face", err);
      }
      setTimeout(captureAndSend, 100);
    },
    "image/jpeg",
    0.8,
  );
}
StartCamera();
