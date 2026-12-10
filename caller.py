import pipeline
import json

pp = pipeline.FaceEmotionPipeline()
if __name__ == "__main_":
    for path in ["face.png"]:
        res = pp.analyze(path)
        print(json.dumps(res, indent=4))
