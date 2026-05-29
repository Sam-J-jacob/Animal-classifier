from pathlib import Path

DATASET_DIR = Path(r"c:\Users\Acer\OneDrive\Documents\AI\Animal classifier\dataset")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tiff"}

class_dirs = sorted([d for d in DATASET_DIR.iterdir() if d.is_dir()])
total = 0
print("IMAGE COUNT PER CLASS:")
for cls_dir in class_dirs:
    images = [f for f in cls_dir.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS]
    print(f"  {cls_dir.name:<15}: {len(images):>5} images")
    total += len(images)
print(f"  {'TOTAL':<15}: {total:>5} images")

p1 = Path(r"c:\Users\Acer\OneDrive\Documents\AI\Animal classifier\sample_images.png")
p2 = Path(r"c:\Users\Acer\OneDrive\Documents\AI\Animal classifier\class_distribution.png")
print(f"sample_images.png exists: {p1.exists()}")
print(f"class_distribution.png exists: {p2.exists()}")
