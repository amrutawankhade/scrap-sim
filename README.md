🗑️ Scrap Simulation Challenge — End-to-End ML Pipeline

## 🎯 Objective

Build a **material classification pipeline** for scrap materials (metal, plastic, paper, fabric, e-waste) using **ResNet18 transfer learning**.  
The model is converted to **ONNX/TorchScript** for lightweight inference and run in a **simulated real-time conveyor loop**, logging predictions and confidence.

This assignment tests **data handling, modeling, deployment, and reporting skills**.

---

## 📦 Dataset

- **Dataset Used:** [TrashNet](https://github.com/garythung/trashnet)
- **Classes:** `metal`, `plastic`, `paper`, `fabric`, `ewaste`
- **Reason for Choice:**  
  TrashNet provides clear, labeled images for common material types, which allows training a CNN-based classifier efficiently.
- **Data Preparation:**
  - Split into `train/` (80%) and `val/` (20%) folders per class.
  - Applied **data augmentations** (random horizontal flips, rotations, normalization) for better model generalization.
  - Stored real-time frames in `data/realtime_frames/` for simulation.

---

## 📂 Folder Structure

scrap-sim/
├ src/ # All Python source code
│ ├ train.py # Training script
│ ├ evaluate.py # Model evaluation
│ ├ export_model.py # Export to ONNX/TorchScript
│ ├ infer.py # Single image inference
│ ├ simulate_realtime.py # Real-time conveyor simulation
│ └ utils.py # Helper functions
├ data/
│ ├ train/<class_name>/ # Training images per class
│ ├ val/<class_name>/ # Validation images per class
│ └ realtime_frames/ # Simulation images
├ models/ # Saved trained models
│ ├ best_model.pth
│ ├ best_model.onnx
│ └ best_model.pt # TorchScript
├ results/ # Inference & evaluation outputs
│ ├ confusion_matrix.csv
│ └ realtime_results.csv
├ requirements.txt # Python dependencies
├ README.md # This file
└ performance_report.md # Model performance summary

yaml
Copy code

---

## ⚙️ Environment Setup

1. **Create virtual environment (recommended):**

```bash
python -m venv venv
venv\Scripts\activate        # CMD/PowerShell (Windows)
# OR
# source venv/bin/activate   # Linux/macOS
Install dependencies:

bash
Copy code
pip install -r requirements.txt
🏗️ Model Architecture & Training
Base Model: ResNet18 (pretrained on ImageNet)

Modifications: Final fully connected layer changed to 5 outputs (for 5 material classes)

Training Details:

Optimizer: Adam

Loss: CrossEntropy

Batch size: 16

Epochs: 6

Early stopping based on validation loss

Metrics Recorded: Accuracy, Precision, Recall, F1-Score, Confusion Matrix

Training Command:

bash
Copy code
python src/train.py --data_dir data --epochs 6 --batch_size 16 --out_dir models
🧪 Model Evaluation
Run evaluation to check metrics:

bash
Copy code
python src/evaluate.py --model models/best_model.pth --data data --batch_size 16
Outputs:

Classification report (accuracy, precision, recall, f1-score)

Confusion matrix saved as results/confusion_matrix.csv

🚀 Export & Inference
Export model to ONNX / TorchScript:

bash
Copy code
python src/export_model.py --ckpt models/best_model.pth --format onnx --out_dir models
Single image inference:

bash
Copy code
python src/infer.py --model models/best_model.onnx --image data/realtime_frames/frame1.jpg --threshold 0.5
Outputs predicted class and confidence

Warns if confidence < threshold

🏭 Real-Time Simulation
Simulate a conveyor belt capturing frames:

bash
Copy code
python src/simulate_realtime.py --img_folder data/realtime_frames --model models/best_model.onnx --out_csv results/realtime_results.csv --interval 1.0 --threshold 0.5 --loop
Each frame is classified and logged in realtime_results.csv

Prints low-confidence warnings
```
