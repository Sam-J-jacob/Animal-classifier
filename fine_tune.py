import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from pathlib import Path
import time
import copy

from build_model import build_resnet50_model
from augment_utils import apply_training_augmentations

# ─── Configuration ────────────────────────────────────────────────────────────
DATASET_DIR = Path(r"c:\Users\Acer\OneDrive\Documents\AI\Animal classifier\dataset")
TRAIN_DIR = DATASET_DIR / "train"
VAL_DIR = DATASET_DIR / "val"

BATCH_SIZE = 32
LEARNING_RATE = 0.0001  # Smaller LR for fine-tuning
EPOCHS = 5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_LOAD_PATH = Path(r"c:\Users\Acer\OneDrive\Documents\AI\Animal classifier\best_model.pth")
MODEL_SAVE_PATH = Path(r"c:\Users\Acer\OneDrive\Documents\AI\Animal classifier\animal_classifier_resnet50.pth")

# ─── Data Support (Same as train.py) ──────────────────────────────────────────
class AugmentedDataset(torch.utils.data.Dataset):
    def __init__(self, dataset, transform=None, use_custom_aug=False):
        self.dataset = dataset
        self.transform = transform
        self.use_custom_aug = use_custom_aug

    def __getitem__(self, index):
        image, label = self.dataset[index]
        if self.use_custom_aug:
            image = apply_training_augmentations(image)
        if self.transform:
            image = self.transform(image)
        return image, label

    def __len__(self):
        return len(self.dataset)

# ─── Main Fine-Tuning Logic ───────────────────────────────────────────────────
def main():
    print(f"Using device: {DEVICE}")

    # 1. Load Model and Weights
    train_base = datasets.ImageFolder(TRAIN_DIR)
    num_classes = len(train_base.classes)
    
    model = build_resnet50_model(num_classes=num_classes)
    
    if MODEL_LOAD_PATH.exists():
        print(f"Loading weights from {MODEL_LOAD_PATH.name}...")
        model.load_state_dict(torch.load(MODEL_LOAD_PATH, map_location=DEVICE))
    else:
        print(f"Warning: {MODEL_LOAD_PATH} not found. Starting from pretrained ResNet50.")

    model = model.to(DEVICE)

    # 2. Unfreeze last 10 parameter-containing layers
    # We'll identify all modules that have parameters and unfreeze the last 10.
    layers_with_params = []
    for name, module in model.named_modules():
        if list(module.parameters(recurse=False)):
            layers_with_params.append((name, module))
    
    print(f"\nTotal layers with parameters: {len(layers_with_params)}")
    print("Unfreezing the last 10 layers...")
    
    # Freeze everything first (already done in build_resnet50_model, but let's be safe)
    for param in model.parameters():
        param.requires_grad = False
        
    # Unfreeze the last 10 layers (modules)
    for name, module in layers_with_params[-10:]:
        print(f"  Unfreezing: {name}")
        for param in module.parameters():
            param.requires_grad = True

    # 3. DataLoaders
    standard_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    val_base = datasets.ImageFolder(VAL_DIR)
    train_dataset = AugmentedDataset(train_base, transform=standard_transform, use_custom_aug=True)
    val_dataset = AugmentedDataset(val_base, transform=standard_transform, use_custom_aug=False)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    dataset_sizes = {'train': len(train_dataset), 'val': len(val_dataset)}

    # 4. Training Config
    criterion = nn.CrossEntropyLoss()
    # Optimize only the trainable parameters
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LEARNING_RATE)
    
    # Optional: Keep the scheduler but maybe less aggressive
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=1)

    # 5. Fine-Tuning Loop
    best_acc = 0.0
    since = time.time()

    print("\nStarting fine-tuning...")
    for epoch in range(EPOCHS):
        print(f"Epoch {epoch+1}/{EPOCHS}")
        print("-" * 10)

        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
                dataloader = train_loader
            else:
                model.eval()
                dataloader = val_loader

            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in dataloader:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]

            print(f"{phase.capitalize()} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")

            if phase == 'val':
                scheduler.step(epoch_loss)
                if epoch_acc > best_acc:
                    best_acc = epoch_acc
                    torch.save(model.state_dict(), MODEL_SAVE_PATH)
                    print(f"  --> Saved refined model to {MODEL_SAVE_PATH.name}")
        print()

    time_elapsed = time.time() - since
    print(f"Fine-tuning complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s")
    print(f"Best Fine-tuned Val Acc: {best_acc:4f}")

if __name__ == "__main__":
    main()
