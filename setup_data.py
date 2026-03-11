# setup_data.py
# =============
# Extracts ONLY the 10 selected plant disease classes from the
# Kaggle PlantVillage ZIP file. Everything else is skipped.
#
# Usage (Windows PowerShell):
#   python setup_data.py --zip "C:/Users/YourName/Downloads/archive.zip"
#   python setup_data.py --zip "C:/Users/YourName/Downloads/archive.zip" --out "data"
#
# Kaggle dataset: https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset

import sys
import zipfile
import argparse
from pathlib import Path

# ─────────────────────────────────────────────────────────────
#  The 10 classes we want (must match folder names in the ZIP)
# ─────────────────────────────────────────────────────────────
SELECTED_CLASSES = [
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___healthy",
    "Potato___Early_Blight",
    "Potato___Late_blight",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___healthy",
    "Apple___Black_rot",
    "Apple___healthy",
    "Grape___Black_rot",
]


def bytes_to_mb(b):
    return b / (1024 * 1024)


def find_split_roots(zip_file):
    """Auto-detect the train/ and valid/ folder paths inside the ZIP."""
    train_root = None
    valid_root = None
    with zipfile.ZipFile(zip_file, "r") as z:
        for name in z.namelist():
            parts = Path(name).parts
            for i, part in enumerate(parts):
                if part.lower() in ("train", "training") and train_root is None:
                    train_root = "/".join(parts[: i + 1])
                if part.lower() in ("valid", "val", "validation", "test") and valid_root is None:
                    valid_root = "/".join(parts[: i + 1])
    return train_root, valid_root


def inspect_zip(zip_path):
    """Print first 60 entries of the ZIP so the user can see the structure."""
    print("\nFirst 60 entries in ZIP:")
    with zipfile.ZipFile(zip_path, "r") as z:
        for name in z.namelist()[:60]:
            print(" ", name)
    print()


def extract_selected(zip_path: str, out_dir: str):
    zip_path = Path(zip_path)
    out_dir = Path(out_dir)

    if not zip_path.exists():
        print(f"[ERROR] ZIP not found: {zip_path}")
        print("  Check the path and try again.")
        sys.exit(1)

    print(f"\nZIP file  : {zip_path}")
    print(f"Output dir: {out_dir.resolve()}\n")

    # ── Auto-detect train/val roots inside ZIP ─────────────
    print("Scanning ZIP structure...")
    train_root, valid_root = find_split_roots(zip_path)

    if not train_root:
        print("[ERROR] Could not find a 'train' folder inside the ZIP.")
        inspect_zip(zip_path)
        print("If you see the correct folder name above, edit SELECTED_CLASSES manually.")
        sys.exit(1)

    print(f"  train root : {train_root}/")
    print(f"  valid root : {valid_root}/\n")

    # ── Build allowed path prefixes ────────────────────────
    allowed_prefixes = set()
    for cls in SELECTED_CLASSES:
        allowed_prefixes.add(f"{train_root}/{cls}/")
        if valid_root:
            allowed_prefixes.add(f"{valid_root}/{cls}/")

    # ── Extract matching files only ────────────────────────
    extracted_files = 0
    extracted_bytes = 0
    skipped_files = 0

    with zipfile.ZipFile(zip_path, "r") as z:
        all_entries = z.namelist()
        total = len(all_entries)
        print(f"Total entries in ZIP : {total:,}")
        print(f"Extracting 10 classes only...\n")

        for i, entry in enumerate(all_entries, 1):
            # Progress update every 2000 files
            if i % 2000 == 0:
                pct = (i / total) * 100
                print(
                    f"  Progress: {i:,}/{total:,} ({pct:.1f}%) | "
                    f"Extracted: {extracted_files:,} ({bytes_to_mb(extracted_bytes):.1f} MB)",
                    end="\r",
                )

            # Skip directories and non-matching files
            if entry.endswith("/"):
                continue

            matched = any(entry.startswith(p) for p in allowed_prefixes)
            if not matched:
                skipped_files += 1
                continue

            # Determine output split and class name
            parts = Path(entry).parts
            split = None
            class_name = None
            filename = parts[-1]

            for j, part in enumerate(parts):
                if part.lower() in ("train", "training"):
                    split = "train"
                    class_name = parts[j + 1] if j + 1 < len(parts) - 1 else None
                    break
                elif part.lower() in ("valid", "val", "validation", "test"):
                    split = "val"
                    class_name = parts[j + 1] if j + 1 < len(parts) - 1 else None
                    break

            if not split or not class_name or class_name not in SELECTED_CLASSES:
                skipped_files += 1
                continue

            # Write to destination
            dest_path = out_dir / split / class_name / filename
            dest_path.parent.mkdir(parents=True, exist_ok=True)

            with z.open(entry) as src, open(dest_path, "wb") as dst:
                data = src.read()
                dst.write(data)
                extracted_bytes += len(data)
                extracted_files += 1

    # ── Summary ────────────────────────────────────────────
    print(f"\n\n{'='*55}")
    print("  DONE!")
    print(f"{'='*55}")
    print(f"  Files extracted : {extracted_files:,}")
    print(f"  Files skipped   : {skipped_files:,}")
    print(f"  Disk used       : {bytes_to_mb(extracted_bytes):.1f} MB")
    print(f"  Output location : {out_dir.resolve()}")
    print(f"{'='*55}\n")

    # ── Per-class count ────────────────────────────────────
    print(f"  {'Class':<45} {'Train':>6}  {'Val':>6}")
    print(f"  {'-'*45}  {'------'}  {'------'}")
    total_train = 0
    total_val = 0
    for cls in SELECTED_CLASSES:
        tr = out_dir / "train" / cls
        vl = out_dir / "val" / cls
        tc = len(list(tr.glob("*"))) if tr.exists() else 0
        vc = len(list(vl.glob("*"))) if vl.exists() else 0
        total_train += tc
        total_val += vc
        print(f"  {cls:<45} {tc:>6}  {vc:>6}")
    print(f"  {'TOTAL':<45} {total_train:>6}  {total_val:>6}\n")

    if extracted_files == 0:
        print("WARNING: No files were extracted.")
        print("The folder names inside your ZIP might differ.")
        inspect_zip(zip_path)
    else:
        print("Ready!  Next step: python src/train.py --data_dir data/\n")


def main():
    parser = argparse.ArgumentParser(
        description="Extract 10 plant disease classes from Kaggle PlantVillage ZIP"
    )
    parser.add_argument(
        "--zip", required=True, help="Path to the downloaded archive.zip from Kaggle"
    )
    parser.add_argument(
        "--out", default="data", help="Output directory for extracted data (default: data/)"
    )
    args = parser.parse_args()
    extract_selected(args.zip, args.out)


if __name__ == "__main__":
    main()
