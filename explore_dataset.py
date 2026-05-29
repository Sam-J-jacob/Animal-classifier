import os
import random
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

# ─── Config ───────────────────────────────────────────────────────────────────
DATASET_DIR = Path(r"c:\Users\Acer\OneDrive\Documents\AI\Animal classifier\dataset")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tiff"}
SAMPLES_PER_CLASS = 3
RANDOM_SEED = 42
random.seed(RANDOM_SEED)

# ─── 1. Count images per class ────────────────────────────────────────────────
print("=" * 60)
print("  ANIMAL CLASSIFIER — DATASET EXPLORATION")
print("=" * 60)

class_dirs = sorted([d for d in DATASET_DIR.iterdir() if d.is_dir()])
class_counts = {}
all_images = {}

for cls_dir in class_dirs:
    images = [
        f for f in cls_dir.iterdir()
        if f.suffix.lower() in IMAGE_EXTENSIONS
    ]
    class_counts[cls_dir.name] = len(images)
    all_images[cls_dir.name] = images

print("\n📊 IMAGE COUNT PER CLASS:")
print("-" * 35)
total = 0
for cls, count in class_counts.items():
    print(f"  {cls:<15} : {count:>5} images")
    total += count
print("-" * 35)
print(f"  {'TOTAL':<15} : {total:>5} images")
print(f"  {'CLASSES':<15} : {len(class_counts):>5}")

# ─── 2. Check for corrupted images ───────────────────────────────────────────
print("\n🔍 CHECKING FOR CORRUPTED IMAGES...")
print("-" * 40)

corrupted = []
valid_count = 0

for cls, images in all_images.items():
    for img_path in images:
        try:
            with Image.open(img_path) as img:
                img.verify()   # verify integrity
            valid_count += 1
        except Exception as e:
            corrupted.append((cls, img_path.name, str(e)))

if corrupted:
    print(f"  ⚠️  Found {len(corrupted)} corrupted image(s):")
    for cls, fname, err in corrupted:
        print(f"    [{cls}] {fname} → {err}")
else:
    print(f"  ✅ No corrupted images found! All {valid_count} images are valid.")

print()

# ─── 3. Sample images grid (3 per class) ──────────────────────────────────────
n_classes = len(class_dirs)
fig_samples, axes = plt.subplots(
    n_classes, SAMPLES_PER_CLASS,
    figsize=(SAMPLES_PER_CLASS * 3, n_classes * 3)
)
fig_samples.suptitle("Sample Images — 3 per Class", fontsize=16, fontweight="bold", y=1.005)

for row, cls in enumerate(class_counts.keys()):
    imgs = all_images[cls]
    samples = random.sample(imgs, min(SAMPLES_PER_CLASS, len(imgs)))
    for col in range(SAMPLES_PER_CLASS):
        ax = axes[row][col]
        if col < len(samples):
            try:
                img = Image.open(samples[col]).convert("RGB")
                ax.imshow(img)
            except Exception:
                ax.text(0.5, 0.5, "Error", ha="center", va="center", color="red")
        else:
            ax.axis("off")
        if col == 0:
            ax.set_ylabel(cls, fontsize=11, fontweight="bold", rotation=0,
                          labelpad=60, va="center")
        ax.set_xticks([])
        ax.set_yticks([])

plt.tight_layout()
sample_path = DATASET_DIR.parent / "sample_images.png"
plt.savefig(sample_path, dpi=120, bbox_inches="tight")
print(f"  📸 Sample images saved → {sample_path}")
plt.show()

# ─── 4. Class distribution bar chart ─────────────────────────────────────────
classes = list(class_counts.keys())
counts  = list(class_counts.values())

cmap = plt.get_cmap("tab20")
colors = [cmap(i / len(classes)) for i in range(len(classes))]

fig_dist, ax = plt.subplots(figsize=(14, 6))

bars = ax.bar(classes, counts, color=colors, edgecolor="white", linewidth=0.8, zorder=3)

# Value labels on bars
for bar, count in zip(bars, counts):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + max(counts) * 0.01,
        str(count),
        ha="center", va="bottom", fontsize=10, fontweight="bold"
    )

# Mean line
mean_val = np.mean(counts)
ax.axhline(mean_val, color="crimson", linestyle="--", linewidth=1.5,
           label=f"Mean: {mean_val:.0f}")

ax.set_title("Class Distribution — Animal Classifier Dataset",
             fontsize=15, fontweight="bold", pad=15)
ax.set_xlabel("Animal Class", fontsize=12)
ax.set_ylabel("Number of Images", fontsize=12)
ax.set_ylim(0, max(counts) * 1.15)
ax.tick_params(axis="x", rotation=30)
ax.yaxis.grid(True, linestyle="--", alpha=0.6, zorder=0)
ax.set_axisbelow(True)
ax.legend(fontsize=11)

plt.tight_layout()
dist_path = DATASET_DIR.parent / "class_distribution.png"
plt.savefig(dist_path, dpi=120, bbox_inches="tight")
print(f"  📊 Class distribution saved → {dist_path}")
plt.show()

print("\n✅ Exploration complete!")
