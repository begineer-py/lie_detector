import atexit
import re
import threading
from flask import Flask, json, jsonify, render_template, request
import caller

app = Flask(__name__)

lock = threading.Lock()
atexit.register(caller.pp.close)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    if "frame" not in request.files:
        return jsonify({"error": "沒有frame"}), 400
    img_bytes = request.files["frame"].read()
    with lock:
        res = caller.pp.analyze(img_bytes)
    if res is None:
        return jsonify({"found": False, "result": None})
    return jsonify({"found": True, "result": res})
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True, use_reloader=False)
