import torch
from torchvision import transforms
from PIL import Image
from pathlib import Path
import sys

from build_model import build_resnet50_model

# ─── Configuration ────────────────────────────────────────────────────────────
# List of animal classes in order (matches ImageFolder folder names)
CLASSES = [
    'Bear', 'Bird', 'Cat', 'Cow', 'Deer', 
    'Dog', 'Dolphin', 'Elephant', 'Giraffe', 'Horse', 
    'Kangaroo', 'Lion', 'Panda', 'Tiger', 'Zebra'
]

MODEL_PATH = Path(r"c:\Users\Acer\OneDrive\Documents\AI\Animal classifier\animal_classifier_resnet50.pth")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─── Prediction Logic ─────────────────────────────────────────────────────────
def predict_image(image_path):
    print(f"Analyzing: {image_path}")
    
    # 1. Image transformations (Same as training/val/eval)
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # 2. Load and preprocess image
    try:
        img = Image.open(image_path).convert('RGB')
        input_tensor = preprocess(img)
        input_batch = input_tensor.unsqueeze(0).to(DEVICE)
    except Exception as e:
        print(f"Error loading image: {e}")
        return

    # 3. Load Model
    model = build_resnet50_model(num_classes=len(CLASSES))
    if not MODEL_PATH.exists():
        print(f"Error: Model not found at {MODEL_PATH}")
        return
    
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model = model.to(DEVICE)
    model.eval()

    # 4. Inference
    with torch.no_grad():
        output = model(input_batch)
        probabilities = torch.nn.functional.softmax(output[0], dim=0)
        confidence, index = torch.max(probabilities, 0)

    # 5. Output Result
    predicted_class = CLASSES[index.item()]
    conf_percent = confidence.item() * 100
    
    print("\n" + "="*30)
    print(f"RESULT: {predicted_class}")
    print(f"CONFIDENCE: {conf_percent:.2f}%")
    print("="*30)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <path_to_image>")
    else:
        predict_image(sys.argv[1])
