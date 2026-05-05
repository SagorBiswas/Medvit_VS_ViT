

import os
import sys
import argparse
import json
import time
import datetime
import math
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
import torchvision.transforms as transforms

from tqdm import tqdm
import medmnist
from medmnist import INFO, Evaluator

# Add MedViT to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "MedViT"))
from MedViT import MedViT_base


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

MEDMNIST_DATASETS = [
    "tissuemnist", "pathmnist", "chestmnist", "dermamnist", "octmnist",
    "pneumoniamnist", "retinamnist", "breastmnist", "bloodmnist",
    "organamnist", "organcmnist", "organsmnist",
]


# ──────────────────────────────────────────────
# Args
# ──────────────────────────────────────────────
def get_args():
    parser = argparse.ArgumentParser(description="Fine-tune pretrained MedViT_base on MedMNIST")
    parser.add_argument("--data_flag", type=str, required=True,
                        choices=MEDMNIST_DATASETS,
                        help="MedMNIST dataset name")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--checkpoint", type=str, default="base_ckpt/MedViT_base_im1k.pth")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=None)
    parser.add_argument("--warmup_epochs", type=int, default=3)
    parser.add_argument("--label_smoothing", type=float, default=0.1)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--output_dir", type=str, default="results_finetune_mdmnist")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_config():
    config_path = os.path.join(SCRIPT_DIR, "medmnist_medvit_configs.json")
    with open(config_path) as f:
        return json.load(f)


# ──────────────────────────────────────────────
# Transforms
# ──────────────────────────────────────────────
def build_transforms():
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Lambda(lambda img: img.convert("RGB")),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.AugMix(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Lambda(lambda img: img.convert("RGB")),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return train_transform, test_transform


# ──────────────────────────────────────────────
# Pretrained weight loading
# ──────────────────────────────────────────────
def load_pretrained_weights(model, checkpoint_path, n_classes):
    print(f"Loading pretrained checkpoint from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    if "model" in checkpoint:
        state_dict = checkpoint["model"]
    else:
        state_dict = checkpoint

    keys_to_skip = []
    model_state = model.state_dict()
    for k in ["proj_head.0.weight", "proj_head.0.bias"]:
        if k in state_dict and state_dict[k].shape != model_state[k].shape:
            print(f"  Skipping '{k}': pretrained {state_dict[k].shape} vs model {model_state[k].shape}")
            keys_to_skip.append(k)

    for k in keys_to_skip:
        del state_dict[k]

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"  Missing keys (randomly initialized): {missing}")
    if unexpected:
        print(f"  Unexpected keys (ignored): {unexpected}")
    print("Pretrained weights loaded successfully.")
    return model


# ──────────────────────────────────────────────
# Evaluation (using MedMNIST Evaluator)
# ──────────────────────────────────────────────
def evaluate_model(model, data_loader, data_flag, split, device):
    model.eval()
    y_score = torch.tensor([])

    with torch.no_grad():
        for inputs, _ in data_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            outputs = outputs.softmax(dim=-1)
            y_score = torch.cat((y_score, outputs.cpu()), 0)

    y_score = y_score.numpy()
    evaluator = Evaluator(data_flag, split, size=224)
    metrics = evaluator.evaluate(y_score)
    return metrics  # (auc, acc)


# ──────────────────────────────────────────────
# Cosine LR with warmup
# ──────────────────────────────────────────────
def cosine_lr_with_warmup(optimizer, epoch, total_epochs, warmup_epochs, base_lr):
    if epoch <= warmup_epochs:
        lr = base_lr * epoch / max(warmup_epochs, 1)
    else:
        progress = (epoch - warmup_epochs) / max(total_epochs - warmup_epochs, 1)
        lr = base_lr * 0.5 * (1 + math.cos(math.pi * progress))
    for pg in optimizer.param_groups:
        lr_scale = pg.get("lr_scale", 1.0)
        pg["lr"] = lr * lr_scale
    return lr


# ──────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────
def log_and_print(*args, log_file=None, sep=" ", end="\n"):
    message = sep.join(str(a) for a in args)
    print(message, end=end, flush=True)
    if log_file:
        with open(log_file, "a") as f:
            f.write(message + end)


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
def main():
    args = get_args()
    config = load_config()
    ds_config = config[args.data_flag]
    common = config["common"]

    # Merge config with CLI overrides
    epochs = args.epochs or ds_config["epochs"]
    batch_size = args.batch_size or ds_config["batch_size"]
    lr = args.lr or ds_config["lr"]
    weight_decay = args.weight_decay or ds_config.get("weight_decay", common.get("weight_decay", 0.01))
    warmup_epochs = args.warmup_epochs

    # Seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device)

    # Check checkpoint
    if not os.path.isfile(args.checkpoint):
        print(f"ERROR: Checkpoint not found: {args.checkpoint}")
        sys.exit(1)

    # Dataset info from MedMNIST
    info = INFO[args.data_flag]
    task = info["task"]
    n_channels = info["n_channels"]
    n_classes = len(info["label"])
    DataClass = getattr(medmnist, info["python_class"])

    # Output
    save_dir = os.path.join(args.output_dir, args.data_flag)
    os.makedirs(save_dir, exist_ok=True)
    log_file = os.path.join(save_dir,
        f"finetune_{args.data_flag}_{epochs}ep_{batch_size}bs_{lr}lr_{args.seed}.log")

    log_and_print(f"{'='*60}", log_file=log_file)
    log_and_print(f"Fine-tuning MedViT_base on {args.data_flag}", log_file=log_file)
    log_and_print(f"{'='*60}", log_file=log_file)
    log_and_print(f"Device: {device}", log_file=log_file)
    log_and_print(f"Task: {task} | Classes: {n_classes} | Channels: {n_channels}", log_file=log_file)
    log_and_print(f"Epochs: {epochs} | Batch: {batch_size} | LR: {lr} | WD: {weight_decay}", log_file=log_file)
    log_and_print(f"Warmup: {warmup_epochs} | Label Smoothing: {args.label_smoothing}", log_file=log_file)
    log_and_print(f"Checkpoint: {args.checkpoint}", log_file=log_file)

    # Transforms and data loaders
    train_transform, test_transform = build_transforms()

    train_dataset = DataClass(split="train", transform=train_transform, download=True, size=224)
    val_dataset = DataClass(split="val", transform=test_transform, download=True, size=224)
    test_dataset = DataClass(split="test", transform=test_transform, download=True, size=224)

    train_loader = data.DataLoader(train_dataset, batch_size=batch_size,
                                   shuffle=True, num_workers=args.num_workers,
                                   pin_memory=True, drop_last=True)
    val_loader = data.DataLoader(val_dataset, batch_size=batch_size * 2,
                                 shuffle=False, num_workers=args.num_workers,
                                 pin_memory=True)
    test_loader = data.DataLoader(test_dataset, batch_size=batch_size * 2,
                                  shuffle=False, num_workers=args.num_workers,
                                  pin_memory=True)

    log_and_print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}", log_file=log_file)

    # Model
    model = MedViT_base(num_classes=n_classes)
    model = load_pretrained_weights(model, args.checkpoint, n_classes)
    model = model.to(device)

    # Differential LR: backbone 10x smaller than head
    head_params = []
    backbone_params = []
    for name, param in model.named_parameters():
        if "proj_head" in name:
            head_params.append(param)
        else:
            backbone_params.append(param)

    optimizer = optim.AdamW([
        {"params": backbone_params, "lr": lr * 0.1, "lr_scale": 0.1},
        {"params": head_params, "lr": lr, "lr_scale": 1.0},
    ], weight_decay=weight_decay)

    # Loss
    if task == "multi-label, binary-class":
        criterion = nn.BCEWithLogitsLoss()
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    log_and_print(f"Optimizer: AdamW (backbone_lr={lr*0.1:.1e}, head_lr={lr:.1e})", log_file=log_file)
    log_and_print(f"Scheduler: Cosine with {warmup_epochs} warmup epochs", log_file=log_file)
    log_and_print("", log_file=log_file)

    # Training loop
    best_val_auc = 0.0
    best_val_acc = 0.0
    log_entries = []
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        current_lr = cosine_lr_with_warmup(optimizer, epoch, epochs, warmup_epochs, lr)

        pbar = tqdm(train_loader, desc=f"Epoch [{epoch}/{epochs}]", leave=False)
        for inputs, targets in pbar:
            inputs = inputs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)

            if task == "multi-label, binary-class":
                targets = targets.to(torch.float32)
                loss = criterion(outputs, targets)
            else:
                targets = targets.squeeze().long()
                loss = criterion(outputs, targets)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            if task != "multi-label, binary-class":
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()

            pbar.set_postfix(loss=f"{loss.item():.4f}")

        epoch_loss = running_loss / len(train_dataset)
        epoch_acc = 100.0 * correct / max(total, 1)

        # Validation
        val_auc, val_acc = evaluate_model(model, val_loader, args.data_flag, "val", device)

        log_and_print(
            f"Epoch [{epoch}/{epochs}]  "
            f"Loss: {epoch_loss:.4f}  Train Acc: {epoch_acc:.2f}%  "
            f"Val AUC: {val_auc:.4f}  Val Acc: {val_acc:.4f}  "
            f"LR: {current_lr:.2e}",
            log_file=log_file)

        # Intermediate test every 5 epochs
        if epoch % 5 == 0:
            test_auc, test_acc = evaluate_model(model, test_loader, args.data_flag, "test", device)
            log_and_print(
                f"  [Checkpoint] Epoch {epoch} Test AUC: {test_auc:.4f}  Test Acc: {100*test_acc:.2f}%",
                log_file=log_file)

        # Save best model
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_val_acc = val_acc
            torch.save({
                "model": model.state_dict(),
                "epoch": epoch,
                "val_auc": val_auc,
                "val_acc": val_acc,
                "data_flag": args.data_flag,
                "args": vars(args),
            }, os.path.join(save_dir, "checkpoint_best.pth"))
            log_and_print(f"  -> Saved best model (Val AUC: {val_auc:.4f})", log_file=log_file)

        # Save latest
        torch.save({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "val_auc": val_auc,
            "val_acc": val_acc,
            "data_flag": args.data_flag,
            "args": vars(args),
        }, os.path.join(save_dir, "checkpoint_latest.pth"))

        log_entries.append({
            "epoch": epoch,
            "train_loss": epoch_loss,
            "train_acc": epoch_acc,
            "val_auc": val_auc,
            "val_acc": val_acc,
            "lr": current_lr,
        })

    total_time = str(datetime.timedelta(seconds=int(time.time() - start_time)))
    log_and_print(f"\nFine-tuning complete in {total_time}", log_file=log_file)
    log_and_print(f"Best Val AUC: {best_val_auc:.4f}  Best Val Acc: {best_val_acc:.4f}", log_file=log_file)

    # Final test evaluation with best checkpoint
    best_ckpt = torch.load(os.path.join(save_dir, "checkpoint_best.pth"), map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model"])
    test_auc, test_acc = evaluate_model(model, test_loader, args.data_flag, "test", device)
    log_and_print(f"FINAL TEST => AUC: {test_auc:.4f}  Acc: {100*test_acc:.2f}%", log_file=log_file)

    log_entries.append({
        "test_auc": test_auc,
        "test_acc": test_acc,
        "best_val_auc": best_val_auc,
        "training_time": total_time,
    })
    log_path = os.path.join(save_dir, f"log_{args.data_flag}_{epochs}ep_{lr}lr.json")
    with open(log_path, "w") as f:
        json.dump(log_entries, f, indent=2)
    log_and_print(f"Log saved to: {log_path}", log_file=log_file)


if __name__ == "__main__":
    main()
