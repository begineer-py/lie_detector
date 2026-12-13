import asyncio
import atexit
import json
import time
from datetime import datetime, timezone

from fastapi import FastAPI, WebSocket
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.websockets import WebSocketDisconnect

import caller
from lie_detector import LieDetector, sample_from_result
from storage import FileStore
from tools import autofit

store = FileStore()
REFIT_EVERY = 6
refit_state = {"since": 0, "running": False}
LABELS = {"calm", "excited", "lie"}

app: FastAPI = FastAPI(title="情緒監控")
model_lock = asyncio.Lock()
file_lock = asyncio.Lock()

app.mount("/static", StaticFiles(directory="static"), name="static")
atexit.register(caller.pp.close)


counts = store.counts()


@app.websocket("/ws/analyze")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    detector = LieDetector(store.load_params())
    session = {"subject": "A"}
    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break

            if message.get("text") is not None:
                payload = _parse(message["text"])
                action = payload.get("action")

                now = time.monotonic()
                if action == "calibrate":
                    detector.start_calibration(now)
                elif action == "probe":
                    detector.start_probe(now)
                elif action == "reset":
                    detector.reset()
                elif action == "mode":
                    detector.set_collect_mode(bool(payload.get("collect")))
                elif action == "subject":
                    session["subject"] = str(payload.get("name") or "A")[:12]
                elif action == "label":
                    label = payload.get("label")
                    label = label if label in LABELS else None
                    trial = detector.label(label)
                    if trial is not None:
                        row = {"subject": session["subject"], "label": label, "source": "web",
                               "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
                        row.update(trial)
                        async with file_lock:
                            await asyncio.to_thread(store.save_trial, row)
                            counts[label] += 1
                        refit_state["since"] += 1
                        if refit_state["since"] >= REFIT_EVERY and not refit_state["running"]:
                            asyncio.create_task(_maybe_refit(detector))

                await websocket.send_json({
                    "type": "state",
                    "subject": session["subject"],
                    "counts": dict(counts),
                    **detector.snapshot(now),
                })
                continue

            data = message.get("bytes") or b""
            async with model_lock:
                res = await asyncio.to_thread(caller.pp.analyze, data)
            now = time.monotonic()
            await websocket.send_json({
                "type": "frame",
                "found": res is not None,
                "result": res,
                "subject": session["subject"],
                "counts": dict(counts),
                **detector.observe(sample_from_result(res), now),
            })
    except WebSocketDisconnect:
        print("連線正常斷開")


async def _maybe_refit(detector: LieDetector) -> None:
    """累積夠多筆就自己重算參數。閘門在 tools/autofit.py，沒過就不動。"""
    refit_state["running"] = True
    try:
        outcome = await asyncio.to_thread(autofit.refit, store)
        print(f"[autofit] {'換' if outcome['apply'] else '不換'}：{outcome['reason']}")
        if outcome["apply"] and detector.can_swap_params():
            detector.set_params(outcome["params"])
            refit_state["since"] = 0
    finally:
        refit_state["running"] = False


def _parse(raw: str) -> dict:
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


@app.get("/")
async def index():
    return FileResponse("templates/index.html")
