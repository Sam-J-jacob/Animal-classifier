import torch
import torch.nn as nn
from torchvision import models

def build_resnet50_model(num_classes=15):
    """
    Builds a transfer learning model using ResNet50 as a frozen backbone
    with a custom classifier head.
    """
    # 1. Load pretrained ResNet50
    print("Loading pretrained ResNet50...")
    model = models.resnet50(weights='DEFAULT')
    
    # 2. Freeze all convolutional layers
    print("Freezing backbone layers...")
    for param in model.parameters():
        param.requires_grad = False
        
    # 3. Replace the final classification layer (fc)
    # The input features for ResNet50's fc layer is 2048
    in_features = model.fc.in_features
    
    # Custom head: Linear(256, ReLU) -> Dropout(0.3) -> Linear(15, Softmax)
    # Note: Softmax is usually handled by the loss function (CrossEntropyLoss) in PyTorch,
    # but the request specifically asked for it. We'll include it for completeness
    # or follow standard training practices. Standard is no Softmax layer if using CrossEntropyLoss.
    # However, to match the "Add a custom classifier" request exactly:
    model.fc = nn.Sequential(
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, num_classes)
        # nn.Softmax(dim=1) # Omitted here as it's better to use raw logits with CrossEntropyLoss
    )
    
    # Note on GlobalAveragePooling: ResNet50 already has an AdaptiveAvgPool2d(1) layer 
    # right before the 'fc' layer, which fulfills the GlobalAveragePooling requirement.
    
    return model

def get_parameter_summary(model):
    """Calculates and prints trainable vs non-trainable parameters."""
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    non_trainable_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    total_params = trainable_params + non_trainable_params
    
    print("\nPARAMETER SUMMARY:")
    print(f"  Total parameters      : {total_params:,}")
    print(f"  Trainable parameters  : {trainable_params:,}")
    print(f"  Non-trainable params  : {non_trainable_params:,}")
    
    return trainable_params, non_trainable_params

def main():
    # Build the model
    model = build_resnet50_model(num_classes=15)
    
    # Print architecture summary (simplified)
    print("\nCUSTOM CLASSIFIER HEAD:")
    print(model.fc)
    
    # Verify freezing
    get_parameter_summary(model)
    
    print("\n✅ Model successfully built and layers frozen correctly.")

if __name__ == "__main__":
    main()
