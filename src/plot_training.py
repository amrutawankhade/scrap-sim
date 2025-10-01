import os
import json
import matplotlib.pyplot as plt

# Ensure results folder exists
os.makedirs("results", exist_ok=True)

# Load training history
with open("models/training_history.json") as f:
    history = json.load(f)

# Plot Loss
plt.figure(figsize=(6,4))
plt.plot(history['train_loss'], label='Train Loss')
plt.plot(history['val_loss'], label='Val Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title("Training & Validation Loss")
plt.legend()
plt.grid(True)
plt.savefig("results/training_loss.png")  # save loss plot
plt.close()  # close figure to avoid overlap

# Plot Accuracy
plt.figure(figsize=(6,4))
plt.plot(history['train_acc'], label='Train Accuracy')
plt.plot(history['val_acc'], label='Val Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title("Training & Validation Accuracy")
plt.legend()
plt.grid(True)
plt.savefig("results/training_accuracy.png")  # save accuracy plot
plt.close()
