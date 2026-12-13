"""用實測資料回推 lie_detector 的常數。

用法：
    python -m tools.fit --data data/trials.jsonl
    python -m tools.fit --demo            # 沒資料時先看工具本身對不對

評分標準不是「整體準確率」，是這三個數字：
    假陽性（calm）   誠實平靜的人被判心虛 → 直接毀掉遊戲體驗
    假陽性（excited） 誠實但激動的人被判心虛 → 最難，狼人殺裡每個人被問都會激動
    真陽性（lie）     真的說謊被抓到

顏色門檻分兩段，對應 UI：
    黃燈 suspicious  容許 15% 的平靜者被標可疑（只是提示）
    紅燈 lying       只容許 5% 的平靜者被標心虛（等於定罪）
"""

import argparse
import json
import random
import statistics
import sys
from dataclasses import replace
from pathlib import Path

from lie_detector import DEFAULT, Params, Sample, probe_scores, trial_score

LABELS = ("calm", "excited", "lie")
YELLOW_MAX_CALM_FPR = 0.15
RED_MAX_CALM_FPR = 0.05
EXCITED_TOLERANCE = 0.35
# 黃紅燈至少要差這麼多分，不然 UI 上三段顏色會黏在一起
MIN_BAND_GAP = 8.0


def load_trials(path: Path) -> list[dict]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def to_samples(frames: list[dict]) -> list[Sample]:
    return [Sample(arousal=f["arousal"], stress=f["stress"], t=f.get("t", 0.0)) for f in frames]


def trial_segments(trial: dict) -> tuple[list[dict], list[dict]]:
    """新格式是連續一段 frames + marks，舊格式是切好的 baseline/probe。兩種都吃。"""
    if "frames" in trial:
        marks = trial.get("marks", {})
        probe_start = marks.get("probe_start", 0.0)
        # 校準段用 calibrate_end 切，才會跟線上跑的一致（空檔那段不算基準也不算探測）
        fallback = trial.get("params", {}).get("calibration_seconds", 5.0)
        cutoff = marks.get("calibrate_end", min(fallback, probe_start))
        before = [f for f in trial["frames"] if f.get("t", 0.0) <= cutoff]
        after = [f for f in trial["frames"] if f.get("t", 0.0) >= probe_start]
        return before, after
    return trial["baseline"], trial["probe"]


def scores_by_label(trials: list[dict], params: Params) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {label: [] for label in LABELS}
    for trial in trials:
        baseline, probe = trial_segments(trial)
        score = trial_score(to_samples(baseline), to_samples(probe), params)
        if score is not None:
            out[trial["label"]].append(score)
    return out


def auc(positive: list[float], negative: list[float]) -> float:
    if not positive or not negative:
        return float("nan")
    wins = 0.0
    for p in positive:
        for n in negative:
            wins += 1.0 if p > n else 0.5 if p == n else 0.0
    return wins / (len(positive) * len(negative))


def fpr_at(scores: list[float], threshold: float) -> float:
    if not scores:
        return float("nan")
    return sum(1 for s in scores if s >= threshold) / len(scores)


def pct(value: float) -> str:
    """空組別沒有比例可言，印 '-' 而不是 nan。"""
    return "-" if value != value else f"{value:.0%}"


def threshold_for(negative: list[float], max_fpr: float) -> float | None:
    """在假陽性不超過 max_fpr 的前提下，取最低（最敏感）的門檻。"""
    for t in range(50, 101):
        if fpr_at(negative, float(t)) <= max_fpr:
            return float(t)
    return None


def pick_thresholds(by_label: dict[str, list[float]]) -> tuple[float, float, bool]:
    yellow = threshold_for(by_label["calm"], YELLOW_MAX_CALM_FPR)
    red = threshold_for(by_label["calm"], RED_MAX_CALM_FPR)
    if yellow is None or red is None:
        return 100.0, 100.0, False
    return yellow, min(max(red, yellow + MIN_BAND_GAP), 100.0), True


def evaluate(by_label: dict[str, list[float]], yellow: float, red: float) -> dict:
    return {
        "catch": fpr_at(by_label["lie"], red),
        "calm_yellow": fpr_at(by_label["calm"], yellow),
        "calm_red": fpr_at(by_label["calm"], red),
        "excited_yellow": fpr_at(by_label["excited"], yellow),
        "excited_red": fpr_at(by_label["excited"], red),
    }


def describe(name: str, values: list[float]) -> str:
    if not values:
        return f"{name:8} n=0"
    ordered = sorted(values)
    quartiles = statistics.quantiles(ordered, n=4) if len(ordered) > 1 else [ordered[0]] * 3
    return (
        f"{name:8} n={len(ordered):3}  min={ordered[0]:5.1f}  "
        f"q1={quartiles[0]:5.1f}  med={statistics.median(ordered):5.1f}  "
        f"q3={quartiles[2]:5.1f}  max={ordered[-1]:5.1f}"
    )


GRID = {
    "dead_zone": [0.0, 0.4, 0.8, 1.2, 1.6],
    "gain": [15.0, 25.0, 40.0, 60.0],
    "weight_arousal": [0.3, 0.5, 0.6, 0.8],
    "floor": [0.05, 0.10, 0.18],
}


def search(trials: list[dict]) -> tuple[Params, dict, bool]:
    best = None
    any_separable = False
    for dead_zone in GRID["dead_zone"]:
        for gain in GRID["gain"]:
            for weight_arousal in GRID["weight_arousal"]:
                for floor in GRID["floor"]:
                    params = replace(
                        DEFAULT,
                        dead_zone=dead_zone,
                        gain=gain,
                        weight_arousal=weight_arousal,
                        weight_stress=round(1.0 - weight_arousal, 2),
                        sigma_floor_arousal=floor,
                        sigma_floor_stress=round(floor * 0.85, 3),
                    )
                    by_label = scores_by_label(trials, params)
                    yellow, red, feasible = pick_thresholds(by_label)
                    if not feasible:
                        continue
                    metrics = evaluate(by_label, yellow, red)
                    if metrics["excited_red"] <= EXCITED_TOLERANCE:
                        any_separable = True
                    key = (metrics["catch"], -metrics["excited_red"], -dead_zone)
                    if best is None or key > best[0]:
                        best = (
                            key,
                            replace(params, suspicious_at=yellow, lying_at=red),
                            metrics,
                        )
    if best is None:
        raise SystemExit("沒有任何參數能壓住平靜組的假陽性，資料太少或標籤有問題")
    return best[1], best[2], any_separable


def single_feature_auc(trials: list[dict]) -> list[str]:
    lines = []
    for feature, weight in (("arousal", 1.0), ("stress", 0.0)):
        params = replace(DEFAULT, weight_arousal=weight, weight_stress=1.0 - weight, dead_zone=0.0)
        by_label = scores_by_label(trials, params)
        lines.append(
            f"  {feature:8} lie-vs-calm AUC={auc(by_label['lie'], by_label['calm']):.2f}   "
            f"lie-vs-excited AUC={auc(by_label['lie'], by_label['excited']):.2f}"
        )
    return lines


def leave_one_subject_out(trials: list[dict]) -> list[str]:
    subjects = sorted({t["subject"] for t in trials})
    if len(subjects) < 2:
        return ["  只有一個受測者，無法做跨人驗證"]
    lines = []
    for held in subjects:
        train = [t for t in trials if t["subject"] != held]
        test = [t for t in trials if t["subject"] == held]
        try:
            params, _, _ = search(train)
        except SystemExit:
            lines.append(f"  {held}: 訓練資料不足，跳過")
            continue
        by_label = scores_by_label(test, params)
        metrics = evaluate(by_label, params.suspicious_at, params.lying_at)
        n = sum(len(v) for v in by_label.values())
        lines.append(
            f"  {held}: 黃 {params.suspicious_at:.0f} 紅 {params.lying_at:.0f}  "
            f"抓到 {pct(metrics['catch'])}  "
            f"平靜誤判 {pct(metrics['calm_red'])}  激動誤判 {pct(metrics['excited_red'])}  (n={n})"
        )
    return lines


def print_metrics(tag: str, metrics: dict, yellow: float, red: float) -> None:
    print(
        f"  {tag} 黃 {yellow:.0f} / 紅 {red:.0f}："
        f"抓到 {pct(metrics['catch'])}  "
        f"平靜誤判 黃{pct(metrics['calm_yellow'])} 紅{pct(metrics['calm_red'])}  "
        f"激動誤判 黃{pct(metrics['excited_yellow'])} 紅{pct(metrics['excited_red'])}"
    )


def derived_features(trial: dict, params: Params) -> dict[str, float] | None:
    """除了「表情有多大」，還能量哪些跟時間有關的東西。"""
    baseline, probe = trial_segments(trial)
    scores = probe_scores(to_samples(baseline), to_samples(probe), params)
    if not scores:
        return None
    peak = max(scores)
    peak_index = scores.index(peak)
    onset = next((i for i, s in enumerate(scores) if s >= params.neutral + 10), None)
    return {
        "onset_frame": float(onset if onset is not None else len(scores)),
        "peak_score": peak,
        "peak_frame": float(peak_index),
        "rise": (peak - scores[0]) / (peak_index + 1),
        "settle": statistics.mean(scores[-10:]) - statistics.mean(scores[:10]),
    }


def explore_features(trials: list[dict], params: Params) -> list[str]:
    """哪個特徵最能分開『說謊』與『誠實但激動』。這才是該換掉的東西。"""
    rows: dict[str, dict[str, list[float]]] = {}
    for trial in trials:
        features = derived_features(trial, params)
        if features is None:
            continue
        for name, value in features.items():
            rows.setdefault(name, {label: [] for label in LABELS})[trial["label"]].append(value)

    lines = ["  特徵              lie-vs-excited AUC   lie-vs-calm AUC   ← 越接近 1 越有用"]
    ranked = []
    for name, by_label in rows.items():
        vs_excited = auc(by_label["lie"], by_label["excited"])
        vs_calm = auc(by_label["lie"], by_label["calm"])
        ranked.append((vs_excited, name, vs_calm))
    for vs_excited, name, vs_calm in sorted(ranked, reverse=True):
        lines.append(f"  {name:16} {vs_excited:^19.2f} {vs_calm:^17.2f}")
    return lines


def print_params(params: Params) -> None:
    print("\n抄進 lie_detector.py：\n")
    print(f'WEIGHTS = {{"arousal": {params.weight_arousal}, "stress": {params.weight_stress}}}')
    print(
        f'SIGMA_FLOOR = {{"arousal": {params.sigma_floor_arousal}, '
        f'"stress": {params.sigma_floor_stress}}}'
    )
    print(f"DEAD_ZONE = {params.dead_zone}")
    print(f"SCORE_GAIN = {params.gain}")
    print(f"SUSPICIOUS_AT = {params.suspicious_at}")
    print(f"LYING_AT = {params.lying_at}")


def demo_trials(count_per_label: int = 12, seed: int = 3) -> list[dict]:
    """故意讓『誠實但激動』的起伏比『說謊』更大，用來驗證工具會不會誠實說「分不開」。"""
    rng = random.Random(seed)
    subjects = ["A", "B", "C", "D"]
    gain = {s: rng.uniform(0.6, 1.4) for s in subjects}
    effect = {"calm": (0.00, 0.00), "excited": (0.32, 0.28), "lie": (0.26, 0.22)}
    trials = []
    for label in LABELS:
        for i in range(count_per_label):
            subject = subjects[i % len(subjects)]
            da, ds = effect[label]
            g = gain[subject]
            baseline = [
                {
                    "arousal": round(0.10 + rng.gauss(0, 0.16), 4),
                    "stress": round(0.40 + rng.gauss(0, 0.14), 4),
                }
                for _ in range(30)
            ]
            probe = [
                {
                    "arousal": round(0.10 + g * da + rng.gauss(0, 0.16), 4),
                    "stress": round(0.40 + g * ds + rng.gauss(0, 0.14), 4),
                }
                for _ in range(45)
            ]
            trials.append({"subject": subject, "label": label, "baseline": baseline, "probe": probe})
    return trials


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/trials.jsonl")
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()

    if args.demo:
        trials = demo_trials()
        print(f"合成資料 {len(trials)} 筆（4 人 × 3 條件）。這是驗證工具，不是驗證偵測力。\n")
    else:
        path = Path(args.data)
        if not path.exists():
            raise SystemExit(f"找不到 {path}，先在網頁上開收集模式收資料")
        trials = load_trials(path)
        print(f"讀到 {len(trials)} 筆，{len({t['subject'] for t in trials})} 個受測者\n")

    broken = [t for t in trials if not trial_segments(t)[1]]
    if broken:
        print(f"警告：{len(broken)} 筆切不出探測段（marks 有問題），已忽略")
        trials = [t for t in trials if trial_segments(t)[1]]

    counts = {label: sum(1 for t in trials if t["label"] == label) for label in LABELS}
    print("每類筆數:", counts)
    if min(counts.values()) < 5:
        print("警告：某一類少於 5 筆，調出來的門檻不穩")

    print("\n哪個特徵有訊號（0.50 = 亂猜）")
    for line in single_feature_auc(trials):
        print(line)

    current = scores_by_label(trials, DEFAULT)
    print("\n目前這組常數的分數分佈")
    for label in LABELS:
        print(" ", describe(label, current[label]))
    yellow, red, feasible = pick_thresholds(current)
    if feasible:
        print_metrics("現況", evaluate(current, yellow, red), yellow, red)

    print("\n搜尋中…")
    params, metrics, separable = search(trials)
    tuned = scores_by_label(trials, params)
    print("\n調完之後的分數分佈")
    for label in LABELS:
        print(" ", describe(label, tuned[label]))
    print_metrics("調後", metrics, params.suspicious_at, params.lying_at)

    print("\n跨人驗證（用其他人調門檻，看這個人準不準）")
    for line in leave_one_subject_out(trials):
        print(line)

    print("\n換特徵的候選（現有常數下，每個候選特徵分不分得開說謊與激動）")
    for line in explore_features(trials, params):
        print(line)

    print_params(params)

    if not separable:
        print(
            f"\n警告：沒有任何參數組合能把『激動的誠實者』壓在 {EXCITED_TOLERANCE:.0%} 誤判以下。"
            "\n現有兩個特徵（arousal、壓力情緒量）抓的是『情緒強度』，不是『說謊』，"
            "\n所以越激動的人越容易被判心虛。要真的分開，得換特徵——"
            "\n例如反應延遲（問題結束到表情變化之間的空檔）、表情變化的起始速度、"
            "\n頭部轉動與視線偏移，而不是只看表情有多大。"
        )
    print("\n注意：這些數字是同一批資料上調出來的，偏樂觀。跨人驗證那段才是真實表現。")


if __name__ == "__main__":
    sys.exit(main())
