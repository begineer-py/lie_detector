"""把「收資料 → 調參數 → 換上新參數」串成程式自己跑的迴路。

三種情況它會拒絕動手，而且會把原因寫進 data/fit_log.jsonl：
    資料不夠        某一類不到 5 筆、或只有一個受測者
    分不開          說謊與「誠實但激動」在資料上重疊，調了也只是亂判
    沒有更好        跨人驗證的表現沒有超過現在這組

「分不開就不調」是刻意的。自動調參最大的風險不是調壞，是把它調到一個
「每個被問的人都判心虛」的操作點然後再也沒人發現。

CLI：
    python -m tools.autofit              # 判斷並套用（有閘門）
    python -m tools.autofit --dry-run    # 只看判斷結果，不動 params.json
"""

import argparse
import statistics
import sys
from pathlib import Path

from lie_detector import Params
from storage import FileStore
from tools import fit

DATA_PATH = Path("data/trials.jsonl")
PARAMS_PATH = Path("params.json")

MIN_PER_CLASS = 5
MIN_SUBJECTS = 2
MIN_CATCH_GAIN = 0.05
EXCITED_TOLERANCE = 0.35


def _median(values: list[float]) -> float:
    return statistics.median(values)


def _mean_valid(values: list[float]) -> float | None:
    valid = [v for v in values if v == v]  # 濾掉 nan
    return statistics.mean(valid) if valid else None


def loso_metrics(trials: list[dict], params: Params) -> dict | None:
    """留一站出來：用其他人的資料決定門檻，量這個人的表現。"""
    subjects = sorted({t["subject"] for t in trials})
    if len(subjects) < 2:
        return None

    catches, excited_fprs, calm_fprs = [], [], []
    for held in subjects:
        train = [t for t in trials if t["subject"] != held]
        test = [t for t in trials if t["subject"] == held]
        if not train or not test:
            continue
        _, red, usable = fit.pick_thresholds(fit.scores_by_label(train, params))
        if not usable:
            continue
        metrics = fit.evaluate(fit.scores_by_label(test, params), red, red)
        catches.append(metrics["catch"])
        excited_fprs.append(metrics["excited_red"])
        calm_fprs.append(metrics["calm_red"])

    catch = _mean_valid(catches)
    if catch is None:
        return None
    return {
        "catch": round(catch, 3),
        "excited_fpr": _mean_valid(excited_fprs),
        "calm_fpr": _mean_valid(calm_fprs),
        "folds": len(catches),
    }


def readiness(trials: list[dict]) -> str | None:
    """資料夠不夠。回傳 None 代表可以往下走。"""
    counts = {label: 0 for label in fit.LABELS}
    for trial in trials:
        if trial["label"] in counts:
            counts[trial["label"]] += 1
    thin = {k: v for k, v in counts.items() if v < MIN_PER_CLASS}
    if thin:
        return f"資料不足：{thin} 未達 {MIN_PER_CLASS} 筆（現在 {counts}）"

    subjects = {t["subject"] for t in trials}
    if len(subjects) < MIN_SUBJECTS:
        return f"資料不足：只有 {len(subjects)} 個受測者，跨人驗證沒有意義"
    return None


def decide(trials: list[dict], current: Params) -> dict:
    """回傳要不要換、換成什麼、為什麼。"""
    blocked = readiness(trials)
    if blocked:
        return {"apply": False, "reason": blocked}

    broken = [t for t in trials if not fit.trial_segments(t)[1]]
    trials = [t for t in trials if fit.trial_segments(t)[1]]

    candidate, metrics, separable = fit.search(trials)
    if not separable:
        return {
            "apply": False,
            "reason": (
                f"說謊與激動分不開（激動誤判最低 {metrics['excited_red']:.0%}，"
                f"超過容許的 {EXCITED_TOLERANCE:.0%}），調門檻只會變成亂判"
            ),
        }

    base = loso_metrics(trials, current)
    cand = loso_metrics(trials, candidate)
    if base is None or cand is None:
        return {"apply": False, "reason": "跨人驗證的摺數不足，無法比較"}

    if cand["excited_fpr"] is not None and cand["excited_fpr"] > EXCITED_TOLERANCE:
        return {
            "apply": False,
            "reason": f"候選參數的激動誤判 {cand['excited_fpr']:.0%} 太高",
            "current": base,
            "candidate": cand,
        }

    if cand["catch"] < base["catch"] + MIN_CATCH_GAIN:
        return {
            "apply": False,
            "reason": (
                f"沒有更好：跨人驗證抓到率 {cand['catch']:.0%} vs 現在 {base['catch']:.0%}"
            ),
            "current": base,
            "candidate": cand,
        }

    return {
        "apply": True,
        "reason": f"抓到率 {base['catch']:.0%} → {cand['catch']:.0%}",
        "params": candidate,
        "current": base,
        "candidate": cand,
        "broken": len(broken),
    }


def refit(store: FileStore | None = None, dry_run: bool = False) -> dict:
    """讀資料 → 判斷 → 換參數。回傳判斷結果，不管有沒有套用。"""
    store = store or FileStore()
    trials = store.load_trials()
    if not trials:
        return {"apply": False, "reason": "還沒有任何 trial"}

    current = store.load_params()
    outcome = decide(trials, current)

    if outcome["apply"] and not dry_run:
        store.save_params(outcome["params"], outcome["reason"])
        outcome["written"] = True

    store.log_fit({**{k: v for k, v in outcome.items() if k != "params"},
                   "applied": outcome["apply"] and not dry_run})
    return outcome


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(DATA_PATH))
    parser.add_argument("--params", default=str(PARAMS_PATH))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--reset", action="store_true", help="刪掉調參結果，回到程式裡的預設值")
    args = parser.parse_args()

    store = FileStore(Path(args.data), Path(args.params))
    if args.reset:
        store.reset_params()
        print(f"已刪除 {store.params_path} 與備份，回到預設參數")
        return

    outcome = refit(store, args.dry_run)

    print("可以換" if outcome["apply"] else "不換")
    print("理由:", outcome["reason"])

    if "current" in outcome:
        print(f"  現在   : 抓到 {outcome['current']['catch']:.0%}  "
              f"平靜誤判 {outcome['current']['calm_fpr'] or 0:.0%}  "
              f"激動誤判 {outcome['current']['excited_fpr'] or 0:.0%}")
        print(f"  候選   : 抓到 {outcome['candidate']['catch']:.0%}  "
              f"平靜誤判 {outcome['candidate']['calm_fpr'] or 0:.0%}  "
              f"激動誤判 {outcome['candidate']['excited_fpr'] or 0:.0%}")

    if outcome["apply"]:
        params = outcome["params"]
        print(f"\n新參數：dead_zone={params.dead_zone} gain={params.gain} "
              f"weights={params.weight_arousal}/{params.weight_stress} "
              f"floor={params.sigma_floor_arousal}/{params.sigma_floor_stress} "
              f"黃={params.suspicious_at} 紅={params.lying_at}")
        print("已寫入" if outcome.get("written") else "（--dry-run，沒有寫入）")


if __name__ == "__main__":
    sys.exit(main())
