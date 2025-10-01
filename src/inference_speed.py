import time
import glob
from infer import run_inference  # assume your infer.py has a function run_inference(img_path, model_path)

model_path = "models/best_model.onnx"
img_files = glob.glob("data/realtime_frames/*.*")

times = []
for img in img_files:
    start = time.time()
    _ = run_inference(img, model_path)
    end = time.time()
    times.append(end - start)

avg_time_ms = sum(times)/len(times) * 1000
print(f"Average inference time per frame: {avg_time_ms:.2f} ms")
