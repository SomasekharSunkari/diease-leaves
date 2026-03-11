# src/train.py
# Training script for Plant Disease Classification
# Run from project root: python src/train.py --data_dir data/ --epochs 20

import os
import sys
import json
import time
import argparse
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

from src.dataset import get_data_loaders, save_class_names
from src.model import get_model, export_to_onnx


def format_time(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def train_one_epoch(model, loader, criterion, optimizer, device, epoch, total_epochs):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    t0 = time.time()

    for batch_idx, (images, labels) in enumerate(loader):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += images.size(0)

        # Print progress every 20 batches
        if (batch_idx + 1) % 20 == 0 or (batch_idx + 1) == len(loader):
            elapsed = time.time() - t0
            pct = (batch_idx + 1) / len(loader) * 100
            eta = elapsed / (batch_idx + 1) * (len(loader) - batch_idx - 1)
            acc = correct / total * 100
            print(
                f"  Epoch {epoch}/{total_epochs} | "
                f"Batch {batch_idx+1}/{len(loader)} ({pct:.0f}%) | "
                f"Loss: {total_loss/total:.4f} | "
                f"Acc: {acc:.2f}% | "
                f"ETA: {format_time(eta)}",
                end="\r",
            )

    print()  # newline after \r
    avg_loss = total_loss / total
    accuracy = correct / total
    return avg_loss, accuracy


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += images.size(0)

    return total_loss / total, correct / total


def save_checkpoint(model, optimizer, epoch, best_val_acc, path):
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_val_acc": best_val_acc,
    }, path)


def main():
    parser = argparse.ArgumentParser(description="Train Plant Disease Model (CPU-optimized)")
    parser.add_argument("--data_dir",   default="data/",  help="Dataset root directory")
    parser.add_argument("--model_dir",  default="models/",help="Where to save checkpoints")
    parser.add_argument("--epochs",     type=int, default=20, help="Training epochs (default: 20)")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size (default: 16)")
    parser.add_argument("--img_size",   type=int, default=160, help="Image size (default: 160)")
    parser.add_argument("--lr",         type=float, default=1e-3, help="Learning rate (default: 0.001)")
    args = parser.parse_args()

    # ── Setup ──────────────────────────────────────────────
    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\n" + "="*60)
    print("  PLANT DISEASE DETECTION — TRAINING")
    print("="*60)
    print(f"  Device     : {device}")
    print(f"  Epochs     : {args.epochs}")
    print(f"  Batch size : {args.batch_size}")
    print(f"  Image size : {args.img_size}x{args.img_size}")
    print(f"  Data dir   : {args.data_dir}")
    print("="*60 + "\n")

    # ── Data ───────────────────────────────────────────────
    print("Loading data...")
    train_loader, val_loader, class_names = get_data_loaders(
        data_dir=args.data_dir,
        img_size=args.img_size,
        batch_size=args.batch_size,
        num_workers=0,  # 0 = safest on Windows
    )
    num_classes = len(class_names)

    # Save class names for inference
    save_class_names(class_names, str(model_dir / "class_names.json"))

    # ── Model ──────────────────────────────────────────────
    print("\nCreating model...")
    model = get_model(num_classes=num_classes, pretrained=True)
    model = model.to(device)

    # ── Training setup ─────────────────────────────────────
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )

    best_val_acc = 0.0
    history = {"train_loss": [], "train_acc": [],
               "val_loss": [], "val_acc": [], "lr": []}
    checkpoint_path = str(model_dir / "best_model.pth")

    # ── Training loop ──────────────────────────────────────
    print("\nStarting training...\n")
    total_start = time.time()

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        current_lr = optimizer.param_groups[0]["lr"]

        print(f"[Epoch {epoch}/{args.epochs}] LR={current_lr:.6f}")

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch, args.epochs
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        scheduler.step(val_acc)

        # Log history
        history["train_loss"].append(round(train_loss, 4))
        history["train_acc"].append(round(train_acc * 100, 2))
        history["val_loss"].append(round(val_loss, 4))
        history["val_acc"].append(round(val_acc * 100, 2))
        history["lr"].append(current_lr)

        epoch_time = time.time() - epoch_start
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}%")
        print(f"  Val   Loss: {val_loss:.4f} | Val   Acc: {val_acc*100:.2f}%")
        print(f"  Epoch time: {format_time(epoch_time)}")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(model, optimizer, epoch, best_val_acc, checkpoint_path)
            print(f"  *** New best model saved! Val Acc: {best_val_acc*100:.2f}% ***")
        print()

    # ── Save training log ──────────────────────────────────
    training_log = {
        "epochs_trained": args.epochs,
        "best_val_acc": round(best_val_acc * 100, 2),
        "num_classes": num_classes,
        "class_names": class_names,
        "img_size": args.img_size,
        "batch_size": args.batch_size,
        "history": history,
    }
    log_path = str(model_dir / "training_log.json")
    with open(log_path, "w") as f:
        json.dump(training_log, f, indent=2)
    print(f"Training log saved to: {log_path}")

    # ── Export ONNX ────────────────────────────────────────
    print("\nExporting ONNX model for fast CPU inference...")
    # Load best weights before exporting
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    onnx_path = str(model_dir / "model.onnx")
    try:
        export_to_onnx(model, onnx_path, img_size=args.img_size)
    except Exception as e:
        print(f"  ONNX export failed (non-critical): {e}")
        print("  You can still use the .pth checkpoint for inference.")

    # ── Final summary ──────────────────────────────────────
    total_time = time.time() - total_start
    print("\n" + "="*60)
    print("  TRAINING COMPLETE!")
    print("="*60)
    print(f"  Best Val Accuracy : {best_val_acc*100:.2f}%")
    print(f"  Total Time        : {format_time(total_time)}")
    print(f"  Checkpoint        : {checkpoint_path}")
    print(f"  ONNX Model        : {onnx_path}")
    print("\n  Next step: python src/evaluate.py")
    print("  Or start the server: serve.bat\n")


if __name__ == "__main__":
    main()
