import torch
from dataset import build_dataloaders
import argparse
from utils import load_json
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
import pandas as pd
import os
from torchvision import models
import torch.nn as nn

def load_model(path, device):
    data = torch.load(path, map_location=device)
    classes = data.get("classes", None)
    # instantiate a resnet18 and load
    model = models.resnet18(pretrained=False)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(data["model_state"])
    model.to(device).eval()
    return model, classes

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/best_model.pth")
    parser.add_argument("--data", default="data")
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, classes = load_model(args.model, device)
    _, val_loader, _ = build_dataloaders(args.data, batch_size=args.batch_size)
    preds = []
    targs = []
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(device)
            out = model(imgs)
            preds += out.argmax(dim=1).cpu().tolist()
            targs += labels.tolist()

    print("Classification report:\n", classification_report(targs, preds, target_names=classes, digits=4))
    cm = confusion_matrix(targs, preds)
    print("Confusion matrix:\n", cm)
    # Save csv
    df_cm = pd.DataFrame(cm, index=classes, columns=classes)
    os.makedirs("results", exist_ok=True)
    df_cm.to_csv("results/confusion_matrix.csv")
    print("Saved confusion_matrix to results/confusion_matrix.csv")

if __name__ == "__main__":
    main()
