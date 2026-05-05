

import os
import sys
import argparse
import json
import time
import datetime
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


MEDMNIST_DATASETS = [
    "tissuemnist", "pathmnist", "chestmnist", "dermamnist", "octmnist",
    "pneumoniamnist", "retinamnist", "breastmnist", "bloodmnist",
    "organamnist", "organcmnist", "organsmnist",
]


def get_args():
    parser = argparse.ArgumentParser(description="Train MedViT_base from scratch on MedMNIST")
    parser.add_argument("--device", type=str, default="cuda:0",
                        help="Device to use, e.g. cuda:0, cuda:1, cpu")
    parser.add_argument("--data_flag", type=str, default="retinamnist",
                        choices=MEDMNIST_DATASETS,
                        help="MedMNIST dataset name")
    parser.add_argument("--epochs", type=int, default=100,
                        help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Training batch size")
    parser.add_argument("--lr", type=float, default=0.005,
                        help="Learning rate")
    parser.add_argument("--momentum", type=float, default=0.9,
                        help="SGD momentum")
    parser.add_argument("--num_workers", type=int, default=4,
                        help="DataLoader workers")
    parser.add_argument("--output_dir", type=str, default="results_scratch",
                        help="Directory to save checkpoints and logs")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    return parser.parse_args()



def build_transforms():
    train_transform = transforms.Compose([
        transforms.Resize(224),
        transforms.Lambda(lambda image: image.convert("RGB")),
        transforms.AugMix(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])
    test_transform = transforms.Compose([
        transforms.Resize(224),
        transforms.Lambda(lambda image: image.convert("RGB")),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])
    return train_transform, test_transform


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




def log_and_print(*args, sep=' ', end='\n', log_file=None):

    message = sep.join(str(arg) for arg in args)

    # 1. Print to console
    print(*args, sep=sep, end=end, file=None, flush=True)   # file=None means print to console

    if log_file is None:
        return
    # 2. Append to log file
    with open(log_file, "a") as f:
        f.write(message + end)



def main():
    args = get_args()

    log_file_name = f"Medvit_{args.data_flag}_{args.epochs}_{args.batch_size}_{args.seed}.log"

    # Seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device)
    log_and_print(f"Using device: {device}", log_file=log_file_name)

    # Dataset info
    info = INFO[args.data_flag]
    task = info["task"]
    n_channels = info["n_channels"]
    n_classes = len(info["label"])
    DataClass = getattr(medmnist, info["python_class"])

    print(f"Dataset: {args.data_flag}")
    log_and_print(f"Task: {task}, Channels: {n_channels}, Classes: {n_classes}", log_file=log_file_name)

    # Transforms and data loaders
    train_transform, test_transform = build_transforms()

    train_dataset = DataClass(split="train", transform=train_transform, download=True)
    val_dataset = DataClass(split="val", transform=test_transform, download=True)
    test_dataset = DataClass(split="test", transform=test_transform, download=True)

    train_loader = data.DataLoader(train_dataset, batch_size=args.batch_size,
                                   shuffle=True, num_workers=args.num_workers,
                                   pin_memory=True)
    val_loader = data.DataLoader(val_dataset, batch_size=args.batch_size * 2,
                                 shuffle=False, num_workers=args.num_workers,
                                 pin_memory=True)
    test_loader = data.DataLoader(test_dataset, batch_size=args.batch_size * 2,
                                  shuffle=False, num_workers=args.num_workers,
                                  pin_memory=True)

    log_and_print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}", log_file=log_file_name)

    # Model
    model = MedViT_base(num_classes=n_classes).to(device)

    # Loss and optimizer
    if task == "multi-label, binary-class":
        criterion = nn.BCEWithLogitsLoss()
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum)

    # Output directory
    save_dir = os.path.join(args.output_dir, args.data_flag)
    os.makedirs(save_dir, exist_ok=True)

    # Training loop
    best_val_auc = 0.0
    log_entries = []
    start_time = time.time()

    log_and_print(f"\nStarting training for {args.epochs} epochs...", log_file=log_file_name)
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(train_loader, desc=f"Epoch [{epoch}/{args.epochs}]", leave=False)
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
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            if task != "multi-label, binary-class":
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()

            pbar.set_postfix(loss=f"{loss.item():.4f}")

        epoch_loss = running_loss / len(train_dataset)
        epoch_acc = 100.0 * correct / total if total > 0 else 0.0

        # Validation
        val_auc, val_acc = evaluate_model(model, val_loader, args.data_flag, "val", device)

        log_and_print(f"Epoch [{epoch}/{args.epochs}]  "
              f"Train Loss: {epoch_loss:.4f}  Train Acc: {epoch_acc:.2f}%  "
              f"Val AUC: {val_auc:.4f}  Val Acc: {val_acc:.4f}", log_file=log_file_name)
        
        if epoch % 5 == 0:
            test_auc, test_acc = evaluate_model(model, test_loader, args.data_flag, "test", device)
            log_and_print(f"Intermediate-Checkpoint : Epoch [{epoch}/{args.epochs}] "
                f"Test AUC: {test_auc:.4f}  Test Acc: {100*test_acc:.2f}%  ", log_file=log_file_name)

        # Save best model
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save({
                "model": model.state_dict(),
                "epoch": epoch,
                "val_auc": val_auc,
                "val_acc": val_acc,
                "args": vars(args),
            }, os.path.join(save_dir, "checkpoint_best.pth"))
            log_and_print(f"  -> Saved best model (Val AUC: {val_auc:.4f})", log_file=log_file_name)

        # Save latest checkpoint
        torch.save({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "val_auc": val_auc,
            "val_acc": val_acc,
            "args": vars(args),
        }, os.path.join(save_dir, "checkpoint_latest.pth"))

        log_entries.append({
            "epoch": epoch,
            "train_loss": epoch_loss,
            "train_acc": epoch_acc,
            "val_auc": val_auc,
            "val_acc": val_acc,
        })

    total_time = str(datetime.timedelta(seconds=int(time.time() - start_time)))
    log_and_print(f"\nTraining complete in {total_time}", log_file=log_file_name)
    log_and_print(f"Best Val AUC: {best_val_auc:.4f}", log_file=log_file_name)

    # Final test evaluation
    best_ckpt = torch.load(os.path.join(save_dir, "checkpoint_best.pth"), map_location=device)
    model.load_state_dict(best_ckpt["model"])
    test_auc, test_acc = evaluate_model(model, test_loader, args.data_flag, "test", device)
    log_and_print(f"Test AUC: {test_auc:.4f}  Test Acc: {test_acc:.4f}", log_file=log_file_name)

    log_entries.append({"test_auc": test_auc, "test_acc": test_acc, "training_time": total_time})
    with open(os.path.join(save_dir, "log.json"), "w") as f:
        json.dump(log_entries, f, indent=2)


if __name__ == "__main__":
    main()
