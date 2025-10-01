import argparse
import os
import glob
import time
import csv
import shutil
import numpy as np
import torch
from infer import preprocess_image, run_onnx, load_labels

def simulate(folder, model_path, out_csv="results/realtime_results.csv",
             interval=1.0, threshold=0.5, loop=True):
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    files = sorted(glob.glob(os.path.join(folder, "*.*")))
    if len(files) == 0:
        print("No frames in folder:", folder)
        return

    labels = load_labels(os.path.dirname(model_path))

    # Open CSV and write header
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "timestamp", "frame", "predicted_label", "predicted_idx",
            "confidence", "low_confidence_flag",
            "manual_override", "override_label"
        ])

    idx = 0
    while True:
        img_path = files[idx % len(files)]
        in_t = preprocess_image(img_path)
        scores = run_onnx(model_path, in_t)
        probs = torch.nn.functional.softmax(torch.tensor(scores), dim=0).numpy()

        top_idx = int(np.argmax(probs))
        top_prob = float(probs[top_idx])
        label = labels[top_idx] if labels else str(top_idx)

        low_flag = 1 if top_prob < threshold else 0
        ts = time.strftime("%Y-%m-%d %H:%M:%S")

        # Console output
        print(f"[{ts}] frame={os.path.basename(img_path)} "
              f"pred={label} conf={top_prob:.3f} low_flag={low_flag}")

        # === Enhancement 1: Save classified images into label-specific folders ===
        classified_dir = "results/classified"
        class_dir = os.path.join(classified_dir, label)
        os.makedirs(class_dir, exist_ok=True)
        shutil.copy(img_path, os.path.join(class_dir, os.path.basename(img_path)))

        # === Enhancement 2: Manual override simulation ===
        manual_override = 0
        override_label = ""
        if low_flag:  # simulate operator checking low-confidence predictions
            manual_override = 1
            override_label = "manual_check_needed"

        # Write to CSV
        with open(out_csv, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                ts, os.path.basename(img_path), label, top_idx,
                f"{top_prob:.4f}", low_flag, manual_override, override_label
            ])

        idx += 1
        time.sleep(interval)
        if not loop and idx >= len(files):
            break

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--img_folder", default="data/realtime_frames",
                        help="folder with images representing frames")
    parser.add_argument("--model", default="models/best_model.onnx")
    parser.add_argument("--out_csv", default="results/realtime_results.csv")
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--loop", action="store_true", help="loop continuously")
    args = parser.parse_args()

    simulate(args.img_folder, args.model,
             args.out_csv, args.interval, args.threshold, loop=args.loop)
