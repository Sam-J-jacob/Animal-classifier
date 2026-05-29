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
LEARNING_RATE = 0.001
EPOCHS = 15
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_SAVE_PATH = Path(r"c:\Users\Acer\OneDrive\Documents\AI\Animal classifier\best_model.pth")

# ─── Early Stopping Class ─────────────────────────────────────────────────────
class EarlyStopping:
    """Stops training if validation loss doesn't improve after a given patience."""
    def __init__(self, patience=3, verbose=False, delta=0):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = float('inf')
        self.delta = delta

    def __call__(self, val_loss, model):
        score = -val_loss

        if self.best_score is None:
            self.best_score = score
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0

# ─── Custom Augmentation Wrapper ──────────────────────────────────────────────
class AugmentedDataset(torch.utils.data.Dataset):
# ... [rest of the class remains same]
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

# ─── Main Training Logic ──────────────────────────────────────────────────────
def main():
    print(f"Using device: {DEVICE}")
    standard_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    print("Preparing datasets and loaders...")
    train_base = datasets.ImageFolder(TRAIN_DIR)
    val_base = datasets.ImageFolder(VAL_DIR)
    train_dataset = AugmentedDataset(train_base, transform=standard_transform, use_custom_aug=True)
    val_dataset = AugmentedDataset(val_base, transform=standard_transform, use_custom_aug=False)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    num_classes = len(train_base.classes)
    dataset_sizes = {'train': len(train_dataset), 'val': len(val_dataset)}

    model = build_resnet50_model(num_classes=num_classes)
    model = model.to(DEVICE)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.fc.parameters(), lr=LEARNING_RATE)
    
    # scheduler: reduce LR on plateau
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=2)
    
    # early stopping
    early_stopping = EarlyStopping(patience=3, verbose=True)

    since = time.time()
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0

    print("\nStarting training...")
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
                inputs = inputs.to(DEVICE)
                labels = labels.to(DEVICE)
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
                # update scheduler
                scheduler.step(epoch_loss)
                
                # check early stopping
                early_stopping(epoch_loss, model)
                
                if epoch_acc > best_acc:
                    best_acc = epoch_acc
                    best_model_wts = copy.deepcopy(model.state_dict())
                    torch.save(best_model_wts, MODEL_SAVE_PATH)
                    print(f"  --> Saved best model to {MODEL_SAVE_PATH.name}")

        if early_stopping.early_stop:
            print("Early stopping triggered")
            break
        print()

    time_elapsed = time.time() - since
    print(f"Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s")
    print(f"Best Val Acc: {best_acc:4f}")
    model.load_state_dict(best_model_wts)
    return model

if __name__ == "__main__":
    main()
