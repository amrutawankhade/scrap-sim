import os
from torchvision import transforms, datasets
from torch.utils.data import DataLoader

def get_transforms(img_size=224, train=True):
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(img_size),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.2,0.2,0.2,0.02),
            transforms.RandomRotation(15),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485,0.456,0.406],
                                 std=[0.229,0.224,0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize(int(img_size*1.15)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485,0.456,0.406],
                                 std=[0.229,0.224,0.225])
        ])

def build_dataloaders(data_dir, batch_size=32, img_size=224, num_workers=4):
    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")

    # 🔍 Debug: list folders & file counts
    print("Train folders:", os.listdir(train_dir))
    for folder in os.listdir(train_dir):
        folder_path = os.path.join(train_dir, folder)
        if os.path.isdir(folder_path):
            print(folder, "->", len(os.listdir(folder_path)), "files")

    print("Val folders:", os.listdir(val_dir))
    for folder in os.listdir(val_dir):
        folder_path = os.path.join(val_dir, folder)
        if os.path.isdir(folder_path):
            print(folder, "->", len(os.listdir(folder_path)), "files")

    train_ds = datasets.ImageFolder(train_dir, transform=get_transforms(img_size, train=True))
    val_ds = datasets.ImageFolder(val_dir, transform=get_transforms(img_size, train=False))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, train_ds.classes
