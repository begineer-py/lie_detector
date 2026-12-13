"""心虛指數：只看「相對自己平常狀態的變化」，不看絕對情緒。

單張照片的情緒分數個體差異極大（同一張平靜的照片壓力情緒可以佔 0.71），
所以流程一定是：先校準這個人，再測這題，用 z 分數判斷。

這是遊戲道具，不是測謊儀。
"""

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

STRESS_EMOTIONS = ("Anger", "Contempt", "Disgust", "Fear", "Sadness")

# 窗長算秒數不算幀數：本機 30 幀只要 0.5 秒、手機要 4 秒，用幀數會讓不同裝置錄到不同的東西
CALIBRATION_SECONDS = 5.0
PROBE_SECONDS = 5.0
# 最終分數取最後這麼多秒的平均
TAIL_SECONDS = 1.0
# 舊資料沒有時間戳時，退回用最後這麼多幀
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
SCORE_GAIN = 40.0


@dataclass(frozen=True)
class Params:
    """所有可調旋鈕。預設值等於下面的模組常數，tools/fit.py 會用實測資料覆蓋它。"""

    ema_alpha: float = EMA_ALPHA
    weight_arousal: float = WEIGHTS["arousal"]
    weight_stress: float = WEIGHTS["stress"]
    sigma_floor_arousal: float = SIGMA_FLOOR["arousal"]
    sigma_floor_stress: float = SIGMA_FLOOR["stress"]
    dead_zone: float = DEAD_ZONE
    gain: float = SCORE_GAIN
    neutral: float = NEUTRAL_SCORE
    suspicious_at: float = SUSPICIOUS_AT
    lying_at: float = LYING_AT
    calibration_seconds: float = CALIBRATION_SECONDS
    probe_seconds: float = PROBE_SECONDS
    tail_seconds: float = TAIL_SECONDS
    min_probe_frames: int = MIN_PROBE_FRAMES


DEFAULT = Params()


def load_params(path: Path) -> Params:
    """參數檔存在就用它，不存在或壞掉就退回預設值。"""
    if not path.exists():
        return DEFAULT
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return DEFAULT
    known = {k: v for k, v in saved.items() if k in Params.__dataclass_fields__}
    return replace(DEFAULT, **known)


def save_params(params: Params, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(params), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


@dataclass(frozen=True)
class Sample:
    arousal: float
    stress: float
    t: float = 0.0  # 距「按下校準」的秒數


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


def score_sample(sample: Sample, baseline: Baseline, params: Params = DEFAULT) -> float:
    z_arousal = _clamp(
        (sample.arousal - baseline.arousal) / max(baseline.std_arousal, params.sigma_floor_arousal),
        -3.0,
        3.0,
    )
    z_stress = _clamp(
        (sample.stress - baseline.stress) / max(baseline.std_stress, params.sigma_floor_stress),
        -3.0,
        3.0,
    )
    lift = params.weight_arousal * z_arousal + params.weight_stress * z_stress
    return _clamp(params.neutral + params.gain * max(0.0, lift - params.dead_zone), 0.0, 100.0)


def probe_scores(
    baseline: list[Sample], probe: list[Sample], params: Params = DEFAULT
) -> list[float]:
    """把一段探測幀轉成逐幀分數。EMA 從校準平均值起跑，避免前幾幀亂跳。"""
    if not baseline or not probe:
        return []
    base = build_baseline(baseline)
    smoothed = Sample(base.arousal, base.stress)
    scores = []
    for sample in probe:
        smoothed = Sample(
            arousal=params.ema_alpha * sample.arousal + (1 - params.ema_alpha) * smoothed.arousal,
            stress=params.ema_alpha * sample.stress + (1 - params.ema_alpha) * smoothed.stress,
        )
        scores.append(score_sample(smoothed, base, params))
    return scores


def tail_scores(
    probe: list[Sample], scores: list[float], params: Params = DEFAULT
) -> list[float]:
    """最終分數只看尾巴。有時間戳就用秒數切，舊資料沒有時間戳才退回幀數。"""
    if not scores:
        return []
    timed = len(probe) > 1 and probe[-1].t > probe[0].t
    if timed:
        cutoff = probe[-1].t - params.tail_seconds
        tail = [score for sample, score in zip(probe, scores) if sample.t >= cutoff]
    else:
        tail = scores[-params.min_probe_frames :]
    return tail or scores


def trial_score(
    baseline: list[Sample], probe: list[Sample], params: Params = DEFAULT
) -> float | None:
    """一次盤問的分數：尾巴那一秒的平均。"""
    scores = probe_scores(baseline, probe, params)
    if not scores:
        return None
    return round(_mean(tail_scores(probe, scores, params)), 1)


def verdict_for(score: float | None, params: Params = DEFAULT) -> str:
    if score is None:
        return "無法判定"
    if score >= params.lying_at:
        return "心虛"
    if score >= params.suspicious_at:
        return "可疑"
    return "誠實"


class LieDetector:
    """一個玩家的一次盤問。狀態只在單一 WebSocket 連線內活著。

    從按下校準到判定結束的每一帧都留著（Sample.t 是相對秒數），
    事後要切哪一段、要不要看反應延遲，都留給離線的 tools/fit.py 決定。
    這裡只負責「5 秒到了就換階段」。

    collect_mode 開啟時分數不顯示（盲標），按完標記才揭示，
    避免操作者看著指針決定要標什麼。
    """

    def __init__(self, params: Params = DEFAULT, collect_mode: bool = False) -> None:
        self.params = params
        self.collect_mode = collect_mode
        self.phase = "idle"
        self._t0 = 0.0
        self._probe_start: float | None = None
        self._calibrate_end: float | None = None
        self._frames: list[Sample] = []
        self._baseline: Baseline | None = None
        self._smoothed: Sample | None = None
        self._probe: list[Sample] = []
        self._scores: list[float] = []
        self._pending_label = False

    def set_collect_mode(self, collect_mode: bool) -> None:
        self.collect_mode = collect_mode

    def can_swap_params(self) -> bool:
        """正在校準或探測時換參數會讓這一輪前後不一致，所以只在不忙的時候換。"""
        return self.phase in ("idle", "verdict") and not self._pending_label

    def set_params(self, params: Params) -> None:
        self.params = params

    def start_calibration(self, now: float) -> None:
        self.phase = "calibrating"
        self._t0 = now
        self._probe_start = None
        self._calibrate_end = None
        self._frames = []
        self._baseline = None
        self._smoothed = None
        self._probe = []
        self._scores = []
        self._pending_label = False

    def start_probe(self, now: float) -> bool:
        # 時間剛好在邊界時，按鈕可能比最後一帧早到，這裡補收一次校準
        if self.phase == "calibrating":
            self._finish_calibration()
        if self._baseline is None:
            return False
        self.phase = "probing"
        self._probe_start = now
        self._probe = []
        self._scores = []
        self._pending_label = False
        self._smoothed = Sample(self._baseline.arousal, self._baseline.stress)
        return True

    def reset(self) -> None:
        self.__init__(self.params, self.collect_mode)

    def label(self, label: str | None) -> dict | None:
        """標註這輪。回傳要寫進檔案的内容；label 為 None 代表不記錄。"""
        if not self._pending_label:
            return None
        payload = self.trial_payload() if label else None
        self._pending_label = False
        return payload

    def trial_payload(self) -> dict | None:
        if not self._frames or not self._probe:
            return None
        return {
            "frames": [
                {"t": round(s.t, 3), "arousal": s.arousal, "stress": s.stress}
                for s in self._frames
            ],
            "marks": {
                "calibrate_start": 0.0,
                "calibrate_end": round(self._calibrate_end or 0.0, 3),
                "probe_start": round((self._probe_start or self._t0) - self._t0, 3),
                "end": round(self._frames[-1].t, 3),
            },
            "params": {
                "ema_alpha": self.params.ema_alpha,
                "calibration_seconds": self.params.calibration_seconds,
                "probe_seconds": self.params.probe_seconds,
                "weight_arousal": self.params.weight_arousal,
                "weight_stress": self.params.weight_stress,
                "sigma_floor_arousal": self.params.sigma_floor_arousal,
                "sigma_floor_stress": self.params.sigma_floor_stress,
                "dead_zone": self.params.dead_zone,
                "gain": self.params.gain,
                "suspicious_at": self.params.suspicious_at,
                "lying_at": self.params.lying_at,
            },
            "score": self._current_score(),
        }

    def observe(self, sample: Sample | None, now: float) -> dict:
        if sample is not None and self.phase in ("calibrating", "ready", "probing"):
            sample = Sample(sample.arousal, sample.stress, round(now - self._t0, 3))
            self._frames.append(sample)
            if self.phase == "calibrating":
                self._collect_calibration(now)
            elif self.phase == "probing":
                self._collect_probe(sample, now)
        self._check_deadlines(now)
        return self.snapshot(now)

    def _collect_calibration(self, now: float) -> None:
        if now - self._t0 >= self.params.calibration_seconds:
            self._finish_calibration()

    def _finish_calibration(self) -> None:
        window = [s for s in self._frames if s.t < self.params.calibration_seconds]
        if len(window) < 5:
            return
        self._baseline = build_baseline(window)
        # 記下校準實際結束在哪一帧，否則離線重算會把「校準後到按下探測」的空檔也算進基準
        self._calibrate_end = window[-1].t
        self.phase = "ready"

    def _collect_probe(self, sample: Sample, now: float) -> None:
        if self._probe_start is None or self._baseline is None:
            return
        self._probe.append(sample)
        alpha = self.params.ema_alpha
        assert self._smoothed is not None
        self._smoothed = Sample(
            arousal=alpha * sample.arousal + (1 - alpha) * self._smoothed.arousal,
            stress=alpha * sample.stress + (1 - alpha) * self._smoothed.stress,
        )
        self._scores.append(score_sample(self._smoothed, self._baseline, self.params))
        if now - self._probe_start >= self.params.probe_seconds:
            self._finish_probe()

    def _finish_probe(self) -> None:
        self.phase = "verdict"
        self._pending_label = self.collect_mode

    def _check_deadlines(self, now: float) -> None:
        if self.phase == "calibrating" and now - self._t0 >= self.params.calibration_seconds:
            self._finish_calibration()
        elif self.phase == "probing" and self._probe_start is not None:
            if now - self._probe_start >= self.params.probe_seconds:
                self._finish_probe()

    def _current_score(self) -> float | None:
        if not self._scores:
            return None
        return round(_mean(tail_scores(self._probe, self._scores, self.params)), 1)

    def _blind(self) -> bool:
        if not self.collect_mode:
            return False
        return self.phase == "probing" or self._pending_label

    def snapshot(self, now: float | None = None) -> dict:
        now = self._t0 if now is None else now
        remaining = None
        if self.phase == "calibrating":
            remaining = self.params.calibration_seconds - (now - self._t0)
            progress = (now - self._t0) / self.params.calibration_seconds
        elif self.phase == "probing" and self._probe_start is not None:
            remaining = self.params.probe_seconds - (now - self._probe_start)
            progress = (now - self._probe_start) / self.params.probe_seconds
        elif self.phase in ("ready", "verdict"):
            progress = 1.0
        else:
            progress = 0.0

        score = None if self._blind() else self._current_score()
        revealed = score is not None and self.phase == "verdict"

        return {
            "phase": self.phase,
            "progress": round(min(1.0, max(0.0, progress)), 3),
            "remaining": None if remaining is None else round(max(0.0, remaining), 1),
            "samples": len(self._scores),
            "score": score,
            "verdict": verdict_for(score, self.params) if revealed else None,
            "live": score is not None and self.phase == "probing",
            "pending_label": self._pending_label,
            "collect_mode": self.collect_mode,
            # 門檻會隨自動調參改變，前端不能自己寫死
            "thresholds": {
                "suspicious": self.params.suspicious_at,
                "lying": self.params.lying_at,
            },
        }
