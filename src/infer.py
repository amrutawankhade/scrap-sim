import onnxruntime as ort
import torch
from torchvision import transforms
from PIL import Image

# Define your fixed set of classes
CLASSES = ['metal', 'plastic', 'paper', 'fabric', 'ewaste']

def load_labels(model_dir=None):
    """Return list of class labels."""
    return CLASSES

def preprocess_image(img_path):
    """Preprocess image for the model."""
    img = Image.open(img_path).convert("RGB")
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    return preprocess(img).unsqueeze(0)  # Add batch dimension

def run_inference(model_path, input_tensor):
    """Run ONNX model and return predicted class and confidence (simple)."""
    # Load ONNX model
    ort_session = ort.InferenceSession(model_path)

    # Convert PyTorch tensor to numpy
    input_numpy = input_tensor.numpy()

    # Get input name
    input_name = ort_session.get_inputs()[0].name

    # Run inference
    outputs = ort_session.run(None, {input_name: input_numpy})
    outputs = outputs[0]  # first output

    # Softmax for probabilities
    probs = torch.softmax(torch.tensor(outputs), dim=1)
    conf, pred_idx = torch.max(probs, 1)

    pred_class = CLASSES[pred_idx.item()]
    return pred_class, conf.item()

def run_onnx(model_path, input_tensor):
    """Run ONNX model and return raw scores (used in real-time simulation)."""
    ort_session = ort.InferenceSession(model_path)
    ort_inputs = {ort_session.get_inputs()[0].name: input_tensor.numpy()}
    ort_outs = ort_session.run(None, ort_inputs)
    return ort_outs[0].squeeze()
