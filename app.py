import asyncio
from fastapi import FastAPI, WebSocket
from fastapi.websockets import WebSocketDisconnect
import caller
import atexit
import json
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from lie_detector import LieDetector, sample_from_result

app: FastAPI = FastAPI(title="情緒監控")
model_lock = asyncio.Lock()

app.mount("/static", StaticFiles(directory="static"), name="static")
atexit.register(caller.pp.close)


def _handle_command(detector: LieDetector, raw: str) -> dict:
    try:
        action = json.loads(raw).get("action")
    except json.JSONDecodeError:
        return detector.snapshot()
    if action == "calibrate":
        detector.start_calibration()
    elif action == "probe":
        detector.start_probe()
    elif action == "reset":
        detector.reset()
    return detector.snapshot()


@app.websocket("/ws/analyze")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    detector = LieDetector()
    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break
            if message.get("text") is not None:
                await websocket.send_json({"type": "state", **_handle_command(detector, message["text"])})
                continue

            data = message.get("bytes") or b""
            async with model_lock:
                res = await asyncio.to_thread(caller.pp.analyze, data)
            state = detector.observe(sample_from_result(res))
            await websocket.send_json({"type": "frame", "found": res is not None, "result": res, **state})
    except WebSocketDisconnect:
        print("連線正常斷開")


@app.get("/")
async def index():
    return FileResponse("templates/index.html")
