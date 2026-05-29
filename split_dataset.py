"""
split_dataset.py
----------------
Splits the raw dataset into train (80%) and val (20%) subsets using a
stratified split so every class keeps the same proportion of images.

Output layout
-------------
dataset/
  train/
    Bear/  Bird/  Cat/ ... (80 % of each class)
  val/
    Bear/  Bird/  Cat/ ... (20 % of each class)

The original dataset/ class folders are left untouched.
Re-running the script is safe: existing train/ and val/ trees are removed
first so you always get a fresh, reproducible split.
"""

import random
import shutil
from pathlib import Path

# ── Configuration ────────────────────────────────────────────────────────────
DATASET_DIR   = Path(r"c:\Users\Acer\OneDrive\Documents\AI\Animal classifier\dataset")
TRAIN_DIR     = DATASET_DIR / "train"
VAL_DIR       = DATASET_DIR / "val"
VAL_SPLIT     = 0.20          # fraction of images going to validation
RANDOM_SEED   = 42            # for reproducibility
IMAGE_EXTS    = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tiff"}
# ─────────────────────────────────────────────────────────────────────────────


def collect_classes(dataset_dir: Path) -> list[Path]:
    """Return sorted list of class sub-directories (skip train/ and val/)."""
    skip = {"train", "val"}
    return sorted(
        d for d in dataset_dir.iterdir()
        if d.is_dir() and d.name not in skip
    )


def split_class(
    cls_dir: Path,
    train_out: Path,
    val_out: Path,
    val_fraction: float,
    rng: random.Random,
) -> tuple[int, int]:
    """Copy one class's images into train_out / val_out. Returns (n_train, n_val)."""
    images = sorted(f for f in cls_dir.iterdir() if f.suffix.lower() in IMAGE_EXTS)

    if not images:
        return 0, 0

    rng.shuffle(images)
    n_val   = max(1, round(len(images) * val_fraction))  # at least 1 val image
    n_train = len(images) - n_val

    val_imgs   = images[:n_val]
    train_imgs = images[n_val:]

    for img in train_imgs:
        dest = train_out / img.name
        shutil.copy2(img, dest)

    for img in val_imgs:
        dest = val_out / img.name
        shutil.copy2(img, dest)

    return len(train_imgs), len(val_imgs)


def main() -> None:
    rng = random.Random(RANDOM_SEED)

    # ── Wipe existing splits so re-runs are idempotent ────────────────────
    for split_root in (TRAIN_DIR, VAL_DIR):
        if split_root.exists():
            shutil.rmtree(split_root)
            print(f"  Removed existing {split_root.name}/")

    class_dirs = collect_classes(DATASET_DIR)
    if not class_dirs:
        print("No class directories found. Check DATASET_DIR.")
        return

    print(f"\nFound {len(class_dirs)} classes. Splitting {1 - VAL_SPLIT:.0%} train / {VAL_SPLIT:.0%} val …\n")
    print(f"  {'Class':<15} {'Total':>6} {'Train':>6} {'Val':>6}")
    print(f"  {'-'*15} {'-----':>6} {'-----':>6} {'---':>6}")

    total_train = total_val = 0

    for cls_dir in class_dirs:
        train_out = TRAIN_DIR / cls_dir.name
        val_out   = VAL_DIR   / cls_dir.name
        train_out.mkdir(parents=True, exist_ok=True)
        val_out.mkdir(parents=True,   exist_ok=True)

        n_train, n_val = split_class(cls_dir, train_out, val_out, VAL_SPLIT, rng)

        total_train += n_train
        total_val   += n_val

        print(f"  {cls_dir.name:<15} {n_train + n_val:>6} {n_train:>6} {n_val:>6}")

    total = total_train + total_val
    print(f"\n  {'TOTAL':<15} {total:>6} {total_train:>6} {total_val:>6}")
    print(f"\n✓ Done!  Train → {TRAIN_DIR}\n         Val   → {VAL_DIR}")


if __name__ == "__main__":
    main()
