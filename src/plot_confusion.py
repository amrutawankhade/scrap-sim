import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load CSV
cm = pd.read_csv("results/confusion_matrix.csv", index_col=0)

plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.savefig("results/confusion_matrix.png")
plt.show()
