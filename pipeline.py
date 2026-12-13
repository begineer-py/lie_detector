import json
import cv2
import numpy as np
import mediapipe as mp
from loader import fer

BaseOptions = mp.tasks.BaseOptions
FaceDetector = mp.tasks.vision.FaceDetector
FaceDetectorOptions = mp.tasks.vision.FaceDetectorOptions
VisionRunningMode = mp.tasks.vision.RunningMode


class FaceEmotionPipeline:
    def __init__(self, detector_model: str = "blaze_face_short_range.tflite") -> None:
        options = FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=detector_model),
            running_mode=VisionRunningMode.IMAGE,
            min_detection_confidence=0.3,
        )
        self.detector = FaceDetector.create_from_options(options)
        self.fer = fer  # 直接拿 loader.py 已經載好的模型

    def analyze(self, source, padding: float = 0.15):
        if isinstance(source, (bytes, bytearray)):
            arr = np.frombuffer(source, np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is None:
                return None
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        else:
            mp_image = mp.Image.create_from_file(source)
        result = self.detector.detect(mp_image)

        if not result.detections:
            return None

        # 取最大的人臉，避免背景路人搶走 detections[0]
        detections = sorted(result.detections, key=lambda d: d.bounding_box.width * d.bounding_box.height)
        bbox = detections[-1].bounding_box
        # [:, :, :3] 順便防呆：萬一你讀到透明背景 PNG (RGBA 4通道) 不會炸掉
        img_rgb = mp_image.numpy_view()[:, :, :3]
        h, w, _ = img_rgb.shape

        pad_x = int(bbox.width * padding)
        pad_y = int(bbox.height * padding)

        x1 = max(0, bbox.origin_x - pad_x)
        y1 = max(0, bbox.origin_y - pad_y)
        x2 = min(w, bbox.origin_x + bbox.width + pad_x)
        y2 = min(h, bbox.origin_y + bbox.height + pad_y)

        if x2 <= x1 or y2 <= y1:
            return None

        # 切片後轉成記憶體連續陣列，避免底層 ONNX / OpenCV 處理 slice 出怪問題
        face_rgb = np.ascontiguousarray(img_rgb[y1:y2, x1:x2])

        # logits=False 會直接幫你算好 softmax 機率
        emotions, scores = self.fer.predict_emotions(face_rgb, logits=False)
        row = scores[0]
        # enet_b0_8_va_mtl 的輸出是 8 個情緒 + valence + arousal，前 8 個才是情緒
        probs = {
            self.fer.idx_to_emotion_class[i]: round(float(score), 4)
            for i, score in enumerate(row[: len(self.fer.idx_to_emotion_class)])
        }

        return {
            "emotion": emotions[0],
            "probabilities": probs,
            "valence": round(float(row[-2]), 4),
            "arousal": round(float(row[-1]), 4),
        }

    def close(self) -> None:
        self.detector.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
