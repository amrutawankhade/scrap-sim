import os
import csv
from infer import preprocess_image, run_inference

# Paths
model_path = "models/best_model.onnx"
frames_folder = "data/realtime_frames"
results_file = "results/inference_results.csv"

# Confidence threshold
threshold = 0.5

def main():
    # Create results folder if not exists
    os.makedirs("results", exist_ok=True)

    # List images in folder
    images = [f for f in os.listdir(frames_folder) if f.lower().endswith(('.jpg', '.png'))]

    if not images:
        print("No images found in folder:", frames_folder)
        return

    # Open CSV for writing
    with open(results_file, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Image", "Predicted_Class", "Confidence", "Low_Confidence_Flag"])

        for img_name in images:
            img_path = os.path.join(frames_folder, img_name)
            input_tensor = preprocess_image(img_path)
            pred_class, conf = run_inference(model_path, input_tensor)

            low_conf_flag = "YES" if conf < threshold else "NO"

            # Print to console
            print(f"Image: {img_name} --> Predicted: {pred_class}, Confidence: {conf:.2f}")
            if conf < threshold:
                print("   Warning: Low confidence prediction!")

            # Write to CSV
            writer.writerow([img_name, pred_class, f"{conf:.2f}", low_conf_flag])

    print(f"\n✅ Results saved to {results_file}")

if __name__ == "__main__":
    main()
