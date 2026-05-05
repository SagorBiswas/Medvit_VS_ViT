

import os
import sys
import argparse
import json
import time
import datetime
import math
import re
import numpy as np
from collections import Counter

import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import Subset, Dataset
from PIL import Image
from sklearn.metrics import roc_auc_score, accuracy_score
from tqdm import tqdm

# Add MedViT to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "MedViT"))
from MedViT import MedViT_base


# ──────────────────────────────────────────────
# Dataset root paths (relative to this script)
# ──────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)

DATASET_ROOTS = {
    "isic": os.path.join(PROJECT_DIR, "datasets", "isic", "skin-cancer9-classesisic",
                         "versions", "1", "Skin cancer ISIC The International Skin Imaging Collaboration"),
    "oasis": os.path.join(PROJECT_DIR, "datasets", "oasis", "oasis-dataset",
                          "versions", "1", "input"),
    "kits19": os.path.join(PROJECT_DIR, "datasets", "kits19",
                           "kits-19-kidney-and-tumor-segmentation-dataset",
                           "versions", "1", "data"),
    "mimic_cxr": os.path.join(PROJECT_DIR, "datasets", "mimic_cxr", "mimic-cxr-dataset"),
}

DATASET_INFO = {
    "isic":      {"num_classes": 9,  "task": "multi-class"},
    "oasis":     {"num_classes": 4,  "task": "multi-class"},
    "kits19":    {"num_classes": 3,  "task": "multi-class"},
    "mimic_cxr": {"num_classes": 2,  "task": "binary"},
}


# ──────────────────────────────────────────────
# Args
# ──────────────────────────────────────────────
def get_args():
    parser = argparse.ArgumentParser(description="Fine-tune pretrained MedViT_base on real-world datasets")
    parser.add_argument("--dataset", type=str, required=True,
                        choices=["isic", "oasis", "kits19", "mimic_cxr"],
                        help="Dataset to fine-tune on")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--checkpoint", type=str, default="base_ckpt/MedViT_base_im1k.pth")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override epochs (default: from config)")
    parser.add_argument("--batch_size", type=int, default=None,
                        help="Override batch size (default: from config)")
    parser.add_argument("--lr", type=float, default=None,
                        help="Override learning rate (default: from config)")
    parser.add_argument("--weight_decay", type=float, default=None)
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--label_smoothing", type=float, default=0.1)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--output_dir", type=str, default="results_finetune")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_config():
    config_path = os.path.join(SCRIPT_DIR, "finetune_config.json")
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
# Grouped split utilities (prevent data leak)
# ──────────────────────────────────────────────
def grouped_split_indices(group_ids, train_ratio=0.8, val_ratio=0.1, seed=42):
    """
    Split sample indices by group so no group appears in more than one split.
    Returns train_idx, val_idx, test_idx.
    """
    rng = np.random.RandomState(seed)
    group_to_indices = {}
    for idx, group_id in enumerate(group_ids):
        group_to_indices.setdefault(group_id, []).append(idx)

    groups = np.array(list(group_to_indices.keys()))
    rng.shuffle(groups)

    train_end = int(train_ratio * len(groups))
    val_end = int((train_ratio + val_ratio) * len(groups))

    train_groups = groups[:train_end]
    val_groups = groups[train_end:val_end]
    test_groups = groups[val_end:]

    train_idx = [idx for group in train_groups for idx in group_to_indices[group]]
    val_idx = [idx for group in val_groups for idx in group_to_indices[group]]
    test_idx = [idx for group in test_groups for idx in group_to_indices[group]]

    return train_idx, val_idx, test_idx, len(train_groups), len(val_groups), len(test_groups)


def extract_oasis_group_id(path, class_name=None):
    """
    Heuristically extract a patient/scan identifier from an OASIS slice path.
    This is used to keep slices from the same study together in one split.
    """
    parent_dir = os.path.basename(os.path.dirname(path))
    if class_name and parent_dir != class_name:
        return parent_dir

    stem = os.path.splitext(os.path.basename(path))[0]

    # Common OASIS-style patterns such as OAS1_0001_MR1 or OAS2_0001_MR2
    match = re.search(r"(OAS\d+_[^_]+_MR\d+)", stem, flags=re.IGNORECASE)
    if match:
        return match.group(1)

    # Fallback: drop trailing slice/image index tokens.
    tokens = stem.split("_")
    while len(tokens) > 1:
        last = tokens[-1].lower()
        if last.isdigit() or last.startswith("slice") or last.startswith("img") or last.startswith("image"):
            tokens.pop()
        else:
            break

    if len(tokens) >= 2:
        return "_".join(tokens)
    return stem


# ──────────────────────────────────────────────
# KiTS19 Dataset: extract 2D slices from NIfTI
# ──────────────────────────────────────────────
class KiTS19SliceDataset(Dataset):
    """
    Reads 3D NIfTI segmentation masks from KiTS19.
    Extracts axial slices and classifies each slice:
        0 = background-only, 1 = contains kidney, 2 = contains tumor
    We keep the highest-priority label per slice (tumor > kidney > background).
    Slices are rendered as grayscale from the mask values, normalized to [0,255].
    """
    def __init__(self, root_dir, transform=None, max_cases=None):
        import nibabel as nib
        self.transform = transform
        self.samples = []  # list of (slice_array, label, case_id)

        cases = sorted([d for d in os.listdir(root_dir) if d.startswith("case_")])
        if max_cases:
            cases = cases[:max_cases]

        print(f"  KiTS19: Loading slices from {len(cases)} cases...")
        for case in tqdm(cases, desc="  Extracting slices", leave=False):
            seg_path = os.path.join(root_dir, case, "segmentation.nii")
            if not os.path.isfile(seg_path):
                continue
            seg = nib.load(seg_path).get_fdata()
            for s in range(seg.shape[2]):
                sl = seg[:, :, s]
                unique_vals = np.unique(sl)
                if 2 in unique_vals:
                    label = 2  # tumor
                elif 1 in unique_vals:
                    label = 1  # kidney
                else:
                    label = 0  # background
                self.samples.append((sl.astype(np.float32), label, case))

        # Balance: subsample background to avoid huge class imbalance
        bg = [i for i, (_, l, _) in enumerate(self.samples) if l == 0]
        kidney = [i for i, (_, l, _) in enumerate(self.samples) if l == 1]
        tumor = [i for i, (_, l, _) in enumerate(self.samples) if l == 2]
        max_non_bg = max(len(kidney), len(tumor), 1)
        keep_bg = np.random.choice(bg, size=min(len(bg), max_non_bg * 2), replace=False).tolist()
        keep_indices = sorted(keep_bg + kidney + tumor)
        self.samples = [self.samples[i] for i in keep_indices]

        counts = Counter(l for _, l, _ in self.samples)
        print(f"  KiTS19 slices: bg={counts.get(0,0)}, kidney={counts.get(1,0)}, tumor={counts.get(2,0)}, total={len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sl, label, _ = self.samples[idx]
        # Normalize slice to 0-255 and convert to PIL
        sl_norm = sl - sl.min()
        mx = sl_norm.max()
        if mx > 0:
            sl_norm = (sl_norm / mx * 255).astype(np.uint8)
        else:
            sl_norm = sl_norm.astype(np.uint8)
        img = Image.fromarray(sl_norm, mode="L")
        if self.transform:
            img = self.transform(img)
        return img, label


# ──────────────────────────────────────────────
# MIMIC-CXR Dataset: CSV-based with text labels
# ──────────────────────────────────────────────
class MIMICCXRDataset(Dataset):
    """
    Reads MIMIC-CXR dataset with the official MIMIC file layout:
      - Images:  official_data_iccv_final/files/p1X/p{subject_id}/s{study_id}/{dicom_id}.jpg
      - Reports: mimic-cxr-reports/files/p1X/p{subject_id}/s{study_id}.txt
      - Metadata: metadata.csv  (dicom_id, subject_id, study_id, ...)

    Derives binary labels from radiology report text:
      Label 0 = normal, Label 1 = abnormal.
    """
    ABNORMAL_KEYWORDS = [
        "pneumonia", "effusion", "consolidation", "atelectasis", "edema",
        "cardiomegaly", "pneumothorax", "fracture", "mass", "nodule",
        "opacity", "tumor", "infiltrate", "lesion", "abnormal",
    ]

    def __init__(self, root_dir, transform=None, max_samples=None):
        import pandas as pd
        self.transform = transform
        self.samples = []

        metadata_path = os.path.join(root_dir, "metadata.csv")
        img_base = os.path.join(root_dir, "official_data_iccv_final", "files")
        report_base = os.path.join(root_dir, "mimic-cxr-reports", "files")

        df = pd.read_csv(metadata_path)
        print(f"  MIMIC-CXR: {len(df)} entries in metadata.csv")

        # Cache: study_id -> (report_text, label) to avoid re-reading reports
        report_cache = {}

        for _, row in tqdm(df.iterrows(), total=len(df), desc="  Parsing MIMIC", leave=False):
            dicom_id = str(row["dicom_id"])
            subject_id = str(row["subject_id"])
            study_id = str(row["study_id"])
            prefix = f"p{subject_id[:2]}"  # e.g. "p10" from subject_id "10000032"

            # Build image path
            img_path = os.path.join(img_base, prefix, f"p{subject_id}",
                                    f"s{study_id}", f"{dicom_id}.jpg")
            if not os.path.isfile(img_path):
                continue

            # Get label from report (cached per study)
            cache_key = f"{subject_id}_{study_id}"
            if cache_key in report_cache:
                label = report_cache[cache_key]
            else:
                report_path = os.path.join(report_base, prefix, f"p{subject_id}",
                                           f"s{study_id}.txt")
                label = 0  # default normal
                if os.path.isfile(report_path):
                    try:
                        with open(report_path, "r") as f:
                            text = f.read().lower()
                        for kw in self.ABNORMAL_KEYWORDS:
                            if kw in text:
                                label = 1
                                break
                    except Exception:
                        pass
                report_cache[cache_key] = label

            self.samples.append((img_path, label, subject_id, study_id))
            if max_samples and len(self.samples) >= max_samples:
                break

        counts = Counter(l for _, l, _, _ in self.samples)
        print(f"  MIMIC-CXR loaded: normal={counts.get(0,0)}, abnormal={counts.get(1,0)}, total={len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label, _, _ = self.samples[idx]
        img = Image.open(img_path)
        if self.transform:
            img = self.transform(img)
        return img, label


# ──────────────────────────────────────────────
# Dataset loading
# ──────────────────────────────────────────────
def load_dataset(dataset_name, train_transform, test_transform, seed=42):
    """Returns (train_dataset, val_dataset, test_dataset, num_classes)."""
    root = DATASET_ROOTS[dataset_name]
    info = DATASET_INFO[dataset_name]
    num_classes = info["num_classes"]
    rng = np.random.RandomState(seed)

    if dataset_name == "isic":
        train_dir = os.path.join(root, "Train")
        test_dir = os.path.join(root, "Test")
        full_train = ImageFolder(train_dir, transform=train_transform)
        test_dataset = ImageFolder(test_dir, transform=test_transform)
        # Split train into train/val (85/15)
        n = len(full_train)
        indices = rng.permutation(n)
        split = int(0.85 * n)
        train_idx, val_idx = indices[:split], indices[split:]
        train_dataset = Subset(full_train, train_idx)
        # Val needs test transform (no augmentation)
        full_val = ImageFolder(train_dir, transform=test_transform)
        val_dataset = Subset(full_val, val_idx)
        print(f"ISIC: train={len(train_dataset)}, val={len(val_dataset)}, test={len(test_dataset)}, classes={num_classes}")
        return train_dataset, val_dataset, test_dataset, num_classes

    elif dataset_name == "oasis":
        full_dataset = ImageFolder(root, transform=None)
        group_ids = []
        for path, label in full_dataset.samples:
            class_name = full_dataset.classes[label]
            group_ids.append(extract_oasis_group_id(path, class_name=class_name))

        train_idx, val_idx, test_idx, n_train_groups, n_val_groups, n_test_groups = grouped_split_indices(
            group_ids, train_ratio=0.8, val_ratio=0.1, seed=seed
        )

        full_train = ImageFolder(root, transform=train_transform)
        full_eval = ImageFolder(root, transform=test_transform)
        train_dataset = Subset(full_train, train_idx)
        val_dataset = Subset(full_eval, val_idx)
        test_dataset = Subset(full_eval, test_idx)
        print(f"  OASIS grouped split: train_groups={n_train_groups}, val_groups={n_val_groups}, test_groups={n_test_groups}")
        print(f"OASIS: train={len(train_dataset)}, val={len(val_dataset)}, test={len(test_dataset)}, classes={num_classes}")
        return train_dataset, val_dataset, test_dataset, num_classes

    elif dataset_name == "kits19":
        full_dataset = KiTS19SliceDataset(root, transform=None)
        group_ids = [case_id for _, _, case_id in full_dataset.samples]
        train_idx, val_idx, test_idx, n_train_cases, n_val_cases, n_test_cases = grouped_split_indices(
            group_ids, train_ratio=0.8, val_ratio=0.1, seed=seed
        )

        class TransformedSubset(Dataset):
            def __init__(self, base_dataset, idxs, tfm):
                self.base = base_dataset
                self.idxs = idxs
                self.tfm = tfm
            def __len__(self):
                return len(self.idxs)
            def __getitem__(self, i):
                sl, label, _ = self.base.samples[self.idxs[i]]
                sl_norm = sl - sl.min()
                mx = sl_norm.max()
                if mx > 0:
                    sl_norm = (sl_norm / mx * 255).astype(np.uint8)
                else:
                    sl_norm = sl_norm.astype(np.uint8)
                img = Image.fromarray(sl_norm, mode="L")
                if self.tfm:
                    img = self.tfm(img)
                return img, label

        train_dataset = TransformedSubset(full_dataset, train_idx, train_transform)
        val_dataset = TransformedSubset(full_dataset, val_idx, test_transform)
        test_dataset = TransformedSubset(full_dataset, test_idx, test_transform)
        print(f"  KiTS19 grouped split by case: train_cases={n_train_cases}, val_cases={n_val_cases}, test_cases={n_test_cases}")
        print(f"KiTS19: train={len(train_dataset)}, val={len(val_dataset)}, test={len(test_dataset)}, classes={num_classes}")
        return train_dataset, val_dataset, test_dataset, num_classes

    elif dataset_name == "mimic_cxr":
        full_dataset = MIMICCXRDataset(root, transform=None)

        if len(full_dataset) == 0:
            print("ERROR: No MIMIC-CXR images found. Check dataset directory structure.")
            sys.exit(1)

        # Split by subject_id to avoid patient leakage across train/val/test.
        group_ids = [subject_id for _, _, subject_id, _ in full_dataset.samples]
        train_idx, val_idx, test_idx, n_train_subjects, n_val_subjects, n_test_subjects = grouped_split_indices(
            group_ids, train_ratio=0.8, val_ratio=0.1, seed=seed
        )

        class TransformedMIMIC(Dataset):
            def __init__(self, base_dataset, idxs, tfm):
                self.base = base_dataset
                self.idxs = idxs
                self.tfm = tfm
            def __len__(self):
                return len(self.idxs)
            def __getitem__(self, i):
                img_path, label, _, _ = self.base.samples[self.idxs[i]]
                img = Image.open(img_path)
                if self.tfm:
                    img = self.tfm(img)
                return img, label

        train_dataset = TransformedMIMIC(full_dataset, train_idx, train_transform)
        val_dataset = TransformedMIMIC(full_dataset, val_idx, test_transform)
        test_dataset = TransformedMIMIC(full_dataset, test_idx, test_transform)
        print(f"  MIMIC-CXR grouped split by subject: train_subjects={n_train_subjects}, val_subjects={n_val_subjects}, test_subjects={n_test_subjects}")
        print(f"MIMIC-CXR: train={len(train_dataset)}, val={len(val_dataset)}, test={len(test_dataset)}, classes={num_classes}")
        return train_dataset, val_dataset, test_dataset, num_classes

    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")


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

    # Remove classification head weights (ImageNet 1000 -> n_classes)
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
# Evaluation
# ──────────────────────────────────────────────
def evaluate(model, loader, num_classes, device):
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            probs = outputs.softmax(dim=-1).cpu().numpy()
            preds = outputs.argmax(dim=-1).cpu().numpy()
            if isinstance(targets, torch.Tensor):
                targets = targets.numpy()
            else:
                targets = np.array(targets)
            targets = targets.squeeze()
            all_probs.append(probs)
            all_preds.append(preds)
            all_labels.append(targets)

    all_probs = np.concatenate(all_probs)
    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)

    acc = accuracy_score(all_labels, all_preds)

    # AUC
    try:
        if num_classes == 2:
            auc = roc_auc_score(all_labels, all_probs[:, 1])
        else:
            auc = roc_auc_score(all_labels, all_probs, multi_class="ovr", average="macro")
    except ValueError:
        auc = 0.0

    return auc, acc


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
    ds_config = config[args.dataset]
    common = config["common"]

    # Merge config with CLI overrides
    epochs = args.epochs or ds_config["epochs"]
    batch_size = args.batch_size or ds_config["batch_size"]
    lr = args.lr or ds_config["lr"]
    weight_decay = args.weight_decay or ds_config.get("weight_decay", common["weight_decay"])
    warmup_epochs = args.warmup_epochs
    num_classes = ds_config["num_classes"]

    # Seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device)

    # Output
    save_dir = os.path.join(args.output_dir, args.dataset)
    os.makedirs(save_dir, exist_ok=True)
    log_file = os.path.join(save_dir,
        f"finetune_{args.dataset}_{epochs}ep_{batch_size}bs_{lr}lr_{args.seed}.log")

    log_and_print(f"{'='*60}", log_file=log_file)
    log_and_print(f"Fine-tuning MedViT_base on {args.dataset.upper()}", log_file=log_file)
    log_and_print(f"{'='*60}", log_file=log_file)
    log_and_print(f"Device: {device}", log_file=log_file)
    log_and_print(f"Epochs: {epochs} | Batch: {batch_size} | LR: {lr} | WD: {weight_decay}", log_file=log_file)
    log_and_print(f"Warmup: {warmup_epochs} | Label Smoothing: {args.label_smoothing}", log_file=log_file)
    log_and_print(f"Classes: {num_classes} | Checkpoint: {args.checkpoint}", log_file=log_file)

    # Check checkpoint
    if not os.path.isfile(args.checkpoint):
        log_and_print(f"ERROR: Checkpoint not found: {args.checkpoint}", log_file=log_file)
        sys.exit(1)

    # Data
    train_transform, test_transform = build_transforms()
    train_dataset, val_dataset, test_dataset, num_classes = load_dataset(
        args.dataset, train_transform, test_transform, seed=args.seed)

    train_loader = data.DataLoader(train_dataset, batch_size=batch_size,
                                   shuffle=True, num_workers=args.num_workers,
                                   pin_memory=True, drop_last=True)
    val_loader = data.DataLoader(val_dataset, batch_size=batch_size * 2,
                                 shuffle=False, num_workers=args.num_workers,
                                 pin_memory=True)
    test_loader = data.DataLoader(test_dataset, batch_size=batch_size * 2,
                                  shuffle=False, num_workers=args.num_workers,
                                  pin_memory=True)

    # Model
    model = MedViT_base(num_classes=num_classes)
    model = load_pretrained_weights(model, args.checkpoint, num_classes)
    model = model.to(device)

    # Freeze backbone for first few epochs, only train head
    # (optional strategy - we use differential LR instead)
    head_params = []
    backbone_params = []
    for name, param in model.named_parameters():
        if "proj_head" in name:
            head_params.append(param)
        else:
            backbone_params.append(param)

    optimizer = optim.AdamW([
        {"params": backbone_params, "lr": lr * 0.1, "lr_scale": 0.1},   # backbone: 10x smaller LR
        {"params": head_params, "lr": lr, "lr_scale": 1.0},             # head: full LR
    ], weight_decay=weight_decay)

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    log_and_print(f"Optimizer: AdamW (backbone_lr={lr*0.1:.1e}, head_lr={lr:.1e})", log_file=log_file)
    log_and_print(f"Scheduler: Cosine with {warmup_epochs} warmup epochs", log_file=log_file)
    log_and_print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}", log_file=log_file)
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
            if isinstance(targets, list):
                targets = torch.tensor(targets)
            targets = targets.squeeze().long().to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        epoch_loss = running_loss / max(total, 1)
        epoch_acc = 100.0 * correct / max(total, 1)

        # Validation
        val_auc, val_acc = evaluate(model, val_loader, num_classes, device)

        log_and_print(
            f"Epoch [{epoch}/{epochs}]  "
            f"Loss: {epoch_loss:.4f}  Train Acc: {epoch_acc:.2f}%  "
            f"Val AUC: {val_auc:.4f}  Val Acc: {100*val_acc:.2f}%  "
            f"LR: {current_lr:.2e}",
            log_file=log_file)

        # Intermediate test every 5 epochs
        if epoch % 5 == 0:
            test_auc, test_acc = evaluate(model, test_loader, num_classes, device)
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
                "dataset": args.dataset,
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
            "dataset": args.dataset,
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
    log_and_print(f"Best Val AUC: {best_val_auc:.4f}  Best Val Acc: {100*best_val_acc:.2f}%", log_file=log_file)

    # Final test evaluation with best checkpoint
    best_ckpt = torch.load(os.path.join(save_dir, "checkpoint_best.pth"), map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model"])
    test_auc, test_acc = evaluate(model, test_loader, num_classes, device)
    log_and_print(f"FINAL TEST => AUC: {test_auc:.4f}  Acc: {100*test_acc:.2f}%", log_file=log_file)

    log_entries.append({
        "test_auc": test_auc,
        "test_acc": test_acc,
        "best_val_auc": best_val_auc,
        "training_time": total_time,
    })
    log_path = os.path.join(save_dir, f"log_{args.dataset}_{epochs}ep_{lr}lr.json")
    with open(log_path, "w") as f:
        json.dump(log_entries, f, indent=2)
    log_and_print(f"Log saved to: {log_path}", log_file=log_file)


if __name__ == "__main__":
    main()
