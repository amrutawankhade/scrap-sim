import os
from PIL import Image
import random

# Classes
classes = ["metal", "plastic", "paper", "fabric", "ewaste"]
num_images_per_class = 20  # small sample for testing
img_size = (64, 64)

# Folders
train_root = "data/train"
val_root = "data/val"

for root in [train_root, val_root]:
    os.makedirs(root, exist_ok=True)
    for cls in classes:
        os.makedirs(os.path.join(root, cls), exist_ok=True)

# Generate random colored images for each class
for cls in classes:
    for i in range(num_images_per_class):
        # Random RGB image
        img = Image.new("RGB", img_size, tuple(random.randint(0,255) for _ in range(3)))
        # Save to train
        img.save(f"{train_root}/{cls}/{cls}_{i}.jpg")
        # Save to val (smaller number)
        if i < 5:
            img.save(f"{val_root}/{cls}/{cls}_{i}.jpg")

print("Sample dataset created in data/train and data/val!")
