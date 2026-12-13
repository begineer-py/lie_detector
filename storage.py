"""trial 資料的落地方式。

目前只有檔案模式：data/trials.jsonl 一行一筆、params.json 存現行參數。
app.py 與 tools/autofit.py 只透過這個介面碰資料，之後要換成資料庫只改這裡。
"""

import json
from datetime import datetime, timezone
from pathlib import Path

from lie_detector import Params, load_params, save_params

LABELS = ("calm", "excited", "lie")
LOAD_LIMIT = 500


class FileStore:
    def __init__(self, data_path: Path | None = None, params_path: Path | None = None) -> None:
        self.data_path = data_path or Path("data/trials.jsonl")
        self.params_path = params_path or Path("params.json")
        self.log_path = self.data_path.parent / "fit_log.jsonl"

    def save_trial(self, row: dict) -> None:
        self.data_path.parent.mkdir(parents=True, exist_ok=True)
        with self.data_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    def load_trials(self) -> list[dict]:
        """只取最近 LOAD_LIMIT 筆。調參用不到更舊的，讀全檔只會變慢。"""
        if not self.data_path.exists():
            return []
        lines = self.data_path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines[-LOAD_LIMIT:] if line.strip()]

    def counts(self) -> dict[str, int]:
        # 不能走 load_trials()：它只取最近 500 筆，超過就會停止成長
        counts = {label: 0 for label in LABELS}
        if not self.data_path.exists():
            return counts
        for line in self.data_path.read_text(encoding="utf-8").splitlines():
            try:
                label = json.loads(line).get("label")
            except json.JSONDecodeError:
                continue
            if label in counts:
                counts[label] += 1
        return counts

    def load_params(self) -> Params:
        return load_params(self.params_path)

    def save_params(self, params: Params, reason: str) -> None:
        if self.params_path.exists():
            self.params_path.with_suffix(".prev.json").write_text(
                self.params_path.read_text(encoding="utf-8"), encoding="utf-8"
            )
        save_params(params, self.params_path)

    def log_fit(self, entry: dict) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        entry = dict(entry)
        entry.setdefault("at", datetime.now(timezone.utc).isoformat(timespec="seconds"))
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")

    def reset_params(self) -> None:
        """丟掉調參結果，回到 lie_detector.py 裡的預設值。"""
        for path in (self.params_path, self.params_path.with_suffix(".prev.json")):
            path.unlink(missing_ok=True)
