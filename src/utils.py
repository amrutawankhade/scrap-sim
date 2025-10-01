import os
import torch
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np
import pandas as pd
import json

def save_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)

def load_json(path):
    import json
    with open(path) as f:
        return json.load(f)

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def to_numpy(tensor):
    if isinstance(tensor, torch.Tensor):
        return tensor.detach().cpu().numpy()
    return np.array(tensor)
