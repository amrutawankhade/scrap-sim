import os

data_dir = "data/train"  # point to your train folder
classes = os.listdir(data_dir)

print("Number of images per class (Train):")
for c in classes:
    class_path = os.path.join(data_dir, c)
    num_images = len([f for f in os.listdir(class_path) if f.lower().endswith((".jpg",".png"))])
    print(f"{c}: {num_images}")

# Optional: Validation count
val_dir = "data/val"
print("\nNumber of images per class (Val):")
for c in classes:
    class_path = os.path.join(val_dir, c)
    num_images = len([f for f in os.listdir(class_path) if f.lower().endswith((".jpg",".png"))])
    print(f"{c}: {num_images}")
