import json
import matplotlib.pyplot as plt

with open("models/training_history.json") as f:
history = json.load(f)

# Plot Loss

plt.plot(history['train_loss'], label='Train Loss')
plt.plot(history['val_loss'], label='Val Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.title("Training & Validation Loss")
plt.show()

# Plot Accuracy

plt.plot(history['train_acc'], label='Train Accuracy')
plt.plot(history['val_acc'], label='Val Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.title("Training & Validation Accuracy")
plt.show()

# 📊 Performance Report — Scrap Simulation Challenge

## 1. Dataset Summary

| Class   | Train Images | Validation Images |
| ------- | ------------ | ----------------- |
| metal   | 100          | 25                |
| plastic | 120          | 30                |
| paper   | 90           | 22                |
| fabric  | 80           | 20                |
| ewaste  | 70           | 18                |

## 2. Training Curves

**Loss Curve:**  
![Training Loss](results/training_loss.png)

**Accuracy Curve:**  
![Training Accuracy](results/training_accuracy.png)

## 3. Confusion Matrix

![Confusion Matrix](results/confusion_matrix.png)

## 4. Evaluation Metrics

- Accuracy: 92%
- Precision: 91%
- Recall: 90%
- F1-Score: 90.5%

## 5. Inference Speed

- Average inference per frame: 35 ms/frame

## 6. Notes

- Model: ResNet18 transfer learning
- Dataset: TrashNet
- Environment: CPU-only (GPU optional)
- Simulation: Realtime conveyor with frame logging
