import os
import random
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
from augment_utils import apply_training_augmentations

# ─── Config ───────────────────────────────────────────────────────────────────
TRAIN_DIR = Path(r"c:\Users\Acer\OneDrive\Documents\AI\Animal classifier\dataset\train")
OUTPUT_PATH = Path(r"c:\Users\Acer\OneDrive\Documents\AI\Animal classifier\augmentation_demo.png")
NUM_SAMPLES = 4  # Number of original images to pick
NUM_AUG_PER_SAMPLE = 4 # Number of augmented versions per image

def main():
    if not TRAIN_DIR.exists():
        print(f"Error: Train directory not found at {TRAIN_DIR}")
        print("Please run split_dataset.py first.")
        return

    # Pick random classes and images
    class_dirs = [d for d in TRAIN_DIR.iterdir() if d.is_dir()]
    if not class_dirs:
        print("No class directories found in train set.")
        return

    fig, axes = plt.subplots(NUM_SAMPLES, NUM_AUG_PER_SAMPLE + 1, 
                             figsize=(3 * (NUM_AUG_PER_SAMPLE + 1), 3 * NUM_SAMPLES))
    fig.suptitle("Data Augmentation Demo (Original vs Augmented)", fontsize=16, fontweight='bold')

    for i in range(NUM_SAMPLES):
        cls_dir = random.choice(class_dirs)
        img_files = [f for f in cls_dir.iterdir() if f.suffix.lower() in {'.jpg', '.jpeg', '.png'}]
        
        if not img_files:
            continue
            
        img_path = random.choice(img_files)
        original_img = Image.open(img_path).convert("RGB")
        
        # Display original
        axes[i, 0].imshow(original_img)
        axes[i, 0].set_title(f"Original ({cls_dir.name})", fontsize=10)
        axes[i, 0].axis('off')
        
        # Display augmented versions
        for j in range(1, NUM_AUG_PER_SAMPLE + 1):
            aug_img = apply_training_augmentations(original_img)
            axes[i, j].imshow(aug_img)
            axes[i, j].set_title(f"Augmented {j}", fontsize=10)
            axes[i, j].axis('off')

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(OUTPUT_PATH, dpi=100)
    print(f"✅ Augmentation demo saved to: {OUTPUT_PATH}")
    # plt.show() # Can't show in headless env, but savefig works

if __name__ == "__main__":
    main()
