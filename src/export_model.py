import argparse
import torch
from torchvision import models
import torch.nn as nn
import os
from utils import ensure_dir

def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location=device)
    classes = ckpt["classes"]
    model = models.resnet18(pretrained=False)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, classes

def export_torchscript(model, out_path, device):
    model.eval()
    example = torch.randn(1,3,224,224).to(device)
    traced = torch.jit.trace(model.to(device), example)
    traced.save(out_path)
    print("Saved torchscript:", out_path)

def export_onnx(model, out_path):
    model.eval()
    dummy = torch.randn(1,3,224,224)
    torch.onnx.export(model, dummy, out_path, opset_version=11, input_names=['input'], output_names=['output'],
                      dynamic_axes={'input':{0:'batch'}, 'output':{0:'batch'}})
    print("Saved onnx:", out_path)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="models/best_model.pth")
    parser.add_argument("--out_dir", default="models")
    parser.add_argument("--format", choices=["onnx","torchscript"], default="onnx")
    args = parser.parse_args()

    device = torch.device("cpu")
    model, classes = load_checkpoint(args.ckpt, device)
    ensure_dir(args.out_dir)
    if args.format == "torchscript":
        export_torchscript(model, os.path.join(args.out_dir, "best_model.pt"), device)
    else:
        export_onnx(model, os.path.join(args.out_dir, "best_model.onnx"))

if __name__ == "__main__":
    main()
