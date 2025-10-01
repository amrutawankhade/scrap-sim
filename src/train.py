import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models
import argparse
from tqdm import tqdm
from dataset import build_dataloaders
from utils import ensure_dir, save_json
import os
from sklearn.metrics import accuracy_score

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    losses = []
    preds = []
    targets = []
    for imgs, labels in tqdm(loader, desc="train"):
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        out = model(imgs)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        preds += out.argmax(dim=1).cpu().tolist()
        targets += labels.cpu().tolist()
    return sum(losses)/len(losses), accuracy_score(targets, preds)

def validate(model, loader, criterion, device):
    model.eval()
    losses = []
    preds = []
    targets = []
    with torch.no_grad():
        for imgs, labels in tqdm(loader, desc="val"):
            imgs, labels = imgs.to(device), labels.to(device)
            out = model(imgs)
            loss = criterion(out, labels)
            losses.append(loss.item())
            preds += out.argmax(dim=1).cpu().tolist()
            targets += labels.cpu().tolist()
    from sklearn.metrics import accuracy_score
    return sum(losses)/len(losses), accuracy_score(targets, preds), preds, targets

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data", help="root data dir with train/val folders")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--out_dir", default="models")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, classes = build_dataloaders(args.data_dir, args.batch_size)
    num_classes = len(classes)

    # Model: ResNet18 transfer learning
    model = models.resnet18(pretrained=True)
    for param in model.parameters():
        param.requires_grad = True  # fine-tune all layers (can freeze earlier if desired)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    ensure_dir(args.out_dir)
    best_acc = 0.0
    history = {"train_loss":[], "train_acc":[], "val_loss":[], "val_acc":[]}

    for epoch in range(1, args.epochs+1):
        print(f"Epoch {epoch}/{args.epochs}")
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, _, _ = validate(model, val_loader, criterion, device)
        print(f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | val_loss={val_loss:.4f} val_acc={val_acc:.4f}")
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        # Save best
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({"model_state": model.state_dict(), "classes": classes}, os.path.join(args.out_dir, "best_model.pth"))
            print("Saved best model")

    save_json(os.path.join(args.out_dir, "training_history.json"), history)
    print("Training complete. Best val acc:", best_acc)

if __name__ == "__main__":
    main()
