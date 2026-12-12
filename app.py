import asyncio
from fastapi import FastAPI, WebSocket
from fastapi.websockets import WebSocketDisconnect
import caller
import atexit
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

app: FastAPI = FastAPI(title="情緒監控")
model_lock = asyncio.Lock()

app.mount("/static", StaticFiles(directory="static"), name="static")
atexit.register(caller.pp.close)


@app.websocket("/ws/analyze")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_bytes()
            async with model_lock:
                res = await asyncio.to_thread(caller.pp.analyze, data)
            await websocket.send_json({"found": res is not None, "result": res})
    except WebSocketDisconnect:
        print("連線正常斷開")


@app.get("/")
async def index():
    return FileResponse("templates/index.html")
