"""心虛指數：只看「相對自己平常狀態的變化」，不看絕對情緒。

單張照片的情緒分數個體差異極大（同一張平靜的照片壓力情緒可以佔 0.71），
所以流程一定是：先校準這個人，再測這題，用 z 分數判斷。

這是遊戲道具，不是測謊儀。
"""

from dataclasses import dataclass

STRESS_EMOTIONS = ("Anger", "Contempt", "Disgust", "Fear", "Sadness")

CALIBRATION_FRAMES = 30
PROBE_FRAMES = 45
MIN_PROBE_FRAMES = 10

EMA_ALPHA = 0.25
WEIGHTS = {"arousal": 0.6, "stress": 0.4}
# 實測標準差：固定裁切、只加 JPEG 雜訊約 0.016；live webcam 人物會晃、取景會飄則到 0.184。
# 遊戲現場是後者，下限就取這個值，代價是小幅度表情變化會被當成雜訊。
SIGMA_FLOOR = {"arousal": 0.18, "stress": 0.15}
# 低於這個 z 的起伏當成雜訊，不記在帳上
DEAD_ZONE = 0.8

SUSPICIOUS_AT = 60.0
LYING_AT = 75.0
NEUTRAL_SCORE = 50.0
SCORE_GAIN = 25.0


@dataclass(frozen=True)
class Sample:
    arousal: float
    stress: float


@dataclass(frozen=True)
class Baseline:
    arousal: float
    stress: float
    std_arousal: float
    std_stress: float


def sample_from_result(result: dict) -> Sample | None:
    """把 pipeline 的單幀輸出整理成評分用的兩個特徵。"""
    if not result or "arousal" not in result:
        return None
    probs = result.get("probabilities") or {}
    return Sample(
        arousal=float(result["arousal"]),
        stress=sum(float(probs.get(name, 0.0)) for name in STRESS_EMOTIONS),
    )


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def _std(xs: list[float], mu: float) -> float:
    return (sum((x - mu) ** 2 for x in xs) / len(xs)) ** 0.5


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def build_baseline(samples: list[Sample]) -> Baseline:
    arousal = [s.arousal for s in samples]
    stress = [s.stress for s in samples]
    mu_a, mu_s = _mean(arousal), _mean(stress)
    return Baseline(
        arousal=mu_a,
        stress=mu_s,
        std_arousal=_std(arousal, mu_a),
        std_stress=_std(stress, mu_s),
    )


def score_sample(sample: Sample, baseline: Baseline) -> float:
    z_arousal = _clamp(
        (sample.arousal - baseline.arousal)
        / max(baseline.std_arousal, SIGMA_FLOOR["arousal"]),
        -3.0,
        3.0,
    )
    z_stress = _clamp(
        (sample.stress - baseline.stress) / max(baseline.std_stress, SIGMA_FLOOR["stress"]),
        -3.0,
        3.0,
    )
    lift = WEIGHTS["arousal"] * z_arousal + WEIGHTS["stress"] * z_stress
    return _clamp(NEUTRAL_SCORE + SCORE_GAIN * max(0.0, lift - DEAD_ZONE), 0.0, 100.0)


def verdict_for(score: float | None) -> str:
    if score is None:
        return "無法判定"
    if score >= LYING_AT:
        return "心虛"
    if score >= SUSPICIOUS_AT:
        return "可疑"
    return "誠實"


class LieDetector:
    """一個玩家的一次盤問。狀態只在單一 WebSocket 連線內活著。"""

    def __init__(self) -> None:
        self.phase = "idle"
        self._calibration: list[Sample] = []
        self._baseline: Baseline | None = None
        self._smoothed: Sample | None = None
        self._scores: list[float] = []

    def start_calibration(self) -> None:
        self.phase = "calibrating"
        self._calibration = []
        self._baseline = None
        self._smoothed = None
        self._scores = []

    def start_probe(self) -> bool:
        if self._baseline is None:
            return False
        self.phase = "probing"
        self._smoothed = Sample(self._baseline.arousal, self._baseline.stress)
        self._scores = []
        return True

    def reset(self) -> None:
        self.__init__()

    def observe(self, sample: Sample | None) -> dict:
        if sample is not None:
            if self.phase == "calibrating":
                self._calibration.append(sample)
                if len(self._calibration) >= CALIBRATION_FRAMES:
                    self._baseline = build_baseline(self._calibration)
                    self.phase = "ready"
            elif self.phase == "probing":
                self._observe_probe(sample)
            elif self.phase == "ready":
                self._smoothed = sample
        return self.snapshot()

    def _observe_probe(self, sample: Sample) -> None:
        assert self._baseline is not None
        if self._smoothed is None:
            self._smoothed = sample
        else:
            self._smoothed = Sample(
                arousal=EMA_ALPHA * sample.arousal + (1 - EMA_ALPHA) * self._smoothed.arousal,
                stress=EMA_ALPHA * sample.stress + (1 - EMA_ALPHA) * self._smoothed.stress,
            )
        self._scores.append(score_sample(self._smoothed, self._baseline))
        if len(self._scores) >= PROBE_FRAMES:
            self.phase = "verdict"

    def snapshot(self) -> dict:
        if self.phase == "calibrating":
            progress = len(self._calibration) / CALIBRATION_FRAMES
        elif self.phase == "probing":
            progress = len(self._scores) / PROBE_FRAMES
        elif self.phase in ("ready", "verdict"):
            progress = 1.0
        else:
            progress = 0.0

        score = None
        if self._scores:
            recent = self._scores[-MIN_PROBE_FRAMES:] if len(self._scores) > MIN_PROBE_FRAMES else self._scores
            score = round(_mean(recent), 1)

        return {
            "phase": self.phase,
            "progress": round(progress, 3),
            "samples": len(self._scores),
            "score": score,
            "verdict": verdict_for(score) if self.phase == "verdict" else None,
            "live": score is not None and self.phase == "probing",
        }
