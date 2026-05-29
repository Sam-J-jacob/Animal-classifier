import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, precision_recall_fscore_support
import pandas as pd

from build_model import build_resnet50_model

# ─── Configuration ────────────────────────────────────────────────────────────
DATASET_DIR = Path(r"c:\Users\Acer\OneDrive\Documents\AI\Animal classifier\dataset")
VAL_DIR = DATASET_DIR / "val"
BATCH_SIZE = 32
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = Path(r"c:\Users\Acer\OneDrive\Documents\AI\Animal classifier\animal_classifier_resnet50.pth")
PLOT_PATH = Path(r"c:\Users\Acer\OneDrive\Documents\AI\Animal classifier\confusion_matrix.png")

# ─── Evaluation Logic ─────────────────────────────────────────────────────────
def evaluate():
    print(f"Using device: {DEVICE}")

    # 1. Image transformations (Same as training/val)
    standard_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # 2. Dataset & Loader
    val_dataset = datasets.ImageFolder(VAL_DIR, transform=standard_transform)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    class_names = val_dataset.classes
    num_classes = len(class_names)

    # 3. Load Fine-Tuned Model
    print("Loading model and weights...")
    model = build_resnet50_model(num_classes=num_classes)
    if not MODEL_PATH.exists():
        print(f"Error: Final model not found at {MODEL_PATH}")
        return
    
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model = model.to(DEVICE)
    model.eval()

    # 4. Inference
    print("Running inference on validation set...")
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs = inputs.to(DEVICE)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # 5. Metrics Calculation
    acc = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='weighted')
    
    print("\n" + "="*40)
    print("        CLASSIFICATION METRICS")
    print("="*40)
    print(f"  Accuracy  : {acc:.4f}")
    print(f"  Precision : {precision:.4f} (weighted)")
    print(f"  Recall    : {recall:.4f} (weighted)")
    print(f"  F1 Score  : {f1:.4f} (weighted)")
    print("-"*40)
    
    print("\nDetailed Classification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names))

    # 6. Confusion Matrix Plotting
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix — Animal Classifier', fontsize=16)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    plt.savefig(PLOT_PATH, dpi=120)
    print(f"\n📊 Confusion matrix plot saved to: {PLOT_PATH}")
    # plt.show()

if __name__ == "__main__":
    evaluate()
