# src/evaluate.py
# Evaluate trained model on validation set and save metrics report
# Run: python src/evaluate.py

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score
)
import numpy as np

from src.dataset import get_data_loaders, load_class_names
from src.model import load_checkpoint


def evaluate(data_dir="data/", model_dir="models/", batch_size=16, img_size=160):
    model_dir = Path(model_dir)
    ckpt_path  = model_dir / "best_model.pth"
    class_path = model_dir / "class_names.json"

    if not ckpt_path.exists():
        print(f"[ERROR] Checkpoint not found: {ckpt_path}")
        print("  Run training first: python src/train.py")
        return

    print("\n" + "="*55)
    print("  PLANT DISEASE MODEL — EVALUATION")
    print("="*55 + "\n")

    # Load classes & data
    class_names = load_class_names(str(class_path))
    num_classes = len(class_names)
    _, val_loader, _ = get_data_loaders(
        data_dir=data_dir,
        img_size=img_size,
        batch_size=batch_size,
        num_workers=0,
    )

    # Load model
    model = load_checkpoint(str(ckpt_path), num_classes=num_classes)
    model.eval()

    all_preds  = []
    all_labels = []

    print("Running inference on validation set...")
    with torch.no_grad():
        for images, labels in val_loader:
            outputs  = model(images)
            _, preds = outputs.max(1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)

    # ── Overall metrics ─────────────────────────────────────
    overall_acc = accuracy_score(all_labels, all_preds)
    macro_f1    = f1_score(all_labels, all_preds, average="macro", zero_division=0)

    print(f"\n  Overall Accuracy : {overall_acc*100:.2f}%")
    print(f"  Macro F1 Score   : {macro_f1*100:.2f}%\n")

    # ── Per-class report ────────────────────────────────────
    report = classification_report(
        all_labels, all_preds,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    print("  Per-class results:")
    print(f"  {'Class':<45} {'Acc':>6}  {'F1':>6}  {'Support':>7}")
    print(f"  {'-'*45}  {'-'*6}  {'-'*6}  {'-'*7}")
    per_class_dict = {}
    for cls in class_names:
        if cls in report:
            r = report[cls]
            # Per-class accuracy from confusion matrix
            mask = all_labels == class_names.index(cls)
            cls_acc = accuracy_score(all_labels[mask], all_preds[mask]) if mask.sum() > 0 else 0.0
            per_class_dict[cls] = {
                "accuracy": round(float(cls_acc), 4),
                "f1":       round(float(r["f1-score"]), 4),
                "support":  int(r["support"]),
            }
            print(f"  {cls:<45} {cls_acc*100:>5.1f}%  {r['f1-score']*100:>5.1f}%  {int(r['support']):>7}")

    # ── Save report ─────────────────────────────────────────
    eval_report = {
        "overall_accuracy": round(float(overall_acc), 4),
        "macro_f1":         round(float(macro_f1), 4),
        "num_classes":      num_classes,
        "per_class":        per_class_dict,
    }
    report_path = model_dir / "eval_report.json"
    with open(report_path, "w") as f:
        json.dump(eval_report, f, indent=2)

    print(f"\n  Report saved to: {report_path}")
    print("\n  Done! Start the server: serve.bat\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate plant disease model")
    parser.add_argument("--data_dir",   default="data/")
    parser.add_argument("--model_dir",  default="models/")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--img_size",   type=int, default=160)
    args = parser.parse_args()
    evaluate(args.data_dir, args.model_dir, args.batch_size, args.img_size)
