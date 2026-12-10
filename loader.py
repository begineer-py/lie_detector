from pathlib import Path
import emotiefflib.facial_analysis as fa

model_dir = Path(__file__).parent / "models" / "hsemotion"
fa.get_model_path_onnx = lambda name: str(model_dir / f"{name}.onnx")
fa.get_model_path_torch = lambda name: str(model_dir / f"{name}.pt")
from emotiefflib.facial_analysis import EmotiEffLibRecognizer

fer = EmotiEffLibRecognizer(engine="onnx", model_name="enet_b0_8_best_vgaf")
