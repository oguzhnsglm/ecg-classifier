import os
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset

DATA_DIR = Path("outdir3")
SEED = 42
BATCH_SIZE = int(os.getenv("ECG_BATCH_SIZE", "64"))
EPOCHS = int(os.getenv("ECG_EPOCHS", "50"))
PATIENCE = int(os.getenv("ECG_PATIENCE", "10"))
LR = float(os.getenv("ECG_LR", "5e-4"))
WEIGHT_DECAY = float(os.getenv("ECG_WEIGHT_DECAY", "1e-2"))
LABEL_SMOOTHING = float(os.getenv("ECG_LABEL_SMOOTHING", "0.05"))
USE_SAMPLER = os.getenv("ECG_USE_SAMPLER", "1") != "0"
RUN_TAG = os.getenv("ECG_RUN")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def random_shift(x: np.ndarray, max_shift: int) -> np.ndarray:
    shift = np.random.randint(-max_shift, max_shift + 1)
    if shift == 0:
        return x
    length = x.shape[0]
    if shift > 0:
        padded = np.pad(x, ((shift, 0), (0, 0)), mode="constant")
        return padded[:length, :]
    shift = -shift
    padded = np.pad(x, ((0, shift), (0, 0)), mode="constant")
    return padded[shift : shift + length, :]


def augment_signal(x: np.ndarray) -> np.ndarray:
    # Slightly lighter augmentation for smaller filtered dataset.
    if np.random.rand() < 0.4:
        x = random_shift(x, max_shift=150)
    if np.random.rand() < 0.4:
        scale = np.random.uniform(0.95, 1.05)
        x = x * scale
    if np.random.rand() < 0.25:
        noise = np.random.normal(0.0, 0.008, size=x.shape).astype(np.float32)
        x = x + noise
    if np.random.rand() < 0.15:
        drop = np.random.choice(12, size=1, replace=False)
        x[:, drop] = 0.0
    if np.random.rand() < 0.1:
        width = np.random.randint(40, 120)
        start = np.random.randint(0, x.shape[0] - width)
        x[start : start + width, :] = 0.0
    return x


class ECGDataset(Dataset):
    def __init__(self, X, y, indices, train: bool):
        self.X = X
        self.y = y
        self.indices = indices
        self.train = train

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]
        x = np.asarray(self.X[idx], dtype=np.float32).copy()
        if self.train:
            x = augment_signal(x)
        x = torch.from_numpy(x).permute(1, 0)
        return x, int(self.y[idx])


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _ = x.shape
        y = self.pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1)
        return x * y


class ResBlock1D(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, use_se=True):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=7, stride=stride, padding=3)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=5, stride=1, padding=2)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.se = SEBlock(out_ch) if use_se else nn.Identity()
        self.downsample = None
        if stride != 1 or in_ch != out_ch:
            self.downsample = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride),
                nn.BatchNorm1d(out_ch),
            )

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out = self.relu(out + identity)
        return out


class ECGResNet(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(12, 32, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )
        self.layer1 = nn.Sequential(
            ResBlock1D(32, 64, stride=2),
            ResBlock1D(64, 64, stride=1),
        )
        self.layer2 = nn.Sequential(
            ResBlock1D(64, 128, stride=2),
            ResBlock1D(128, 128, stride=1),
        )
        self.layer3 = nn.Sequential(
            ResBlock1D(128, 256, stride=2),
            ResBlock1D(256, 256, stride=1),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(0.4)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.pool(x).squeeze(-1)
        x = self.dropout(x)
        return self.fc(x)


def run_epoch(model, loader, criterion, device, train: bool, optimizer=None):
    model.train(train)
    total, correct, loss_sum = 0, 0, 0.0
    y_true, y_pred = [], []
    for xb, yb in loader:
        xb, yb = xb.to(device, non_blocking=True), yb.to(device)
        if train:
            optimizer.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = criterion(logits, yb)
        if train:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        loss_sum += loss.item() * yb.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == yb).sum().item()
        total += yb.size(0)
        y_true.append(yb.detach().cpu().numpy())
        y_pred.append(preds.detach().cpu().numpy())
    y_true = np.concatenate(y_true)
    y_pred = np.concatenate(y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")
    return loss_sum / total, correct / total, f1


if __name__ == "__main__":
    set_seed(SEED)

    X = np.load(DATA_DIR / "X.npy", mmap_mode="r")
    y = np.load(DATA_DIR / "y.npy")
    train_idx = np.load(DATA_DIR / "train_idx.npy")
    val_idx = np.load(DATA_DIR / "val_idx.npy")

    train_ds = ECGDataset(X, y, train_idx, train=True)
    val_ds = ECGDataset(X, y, val_idx, train=False)

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")

    class_counts = np.bincount(y[train_idx], minlength=3)
    train_sampler = None
    if USE_SAMPLER:
        class_weights = class_counts.sum() / np.maximum(class_counts, 1)
        sample_weights = class_weights[y[train_idx]]
        sample_weights = torch.as_tensor(sample_weights, dtype=torch.double)
        train_sampler = torch.utils.data.WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(train_idx),
            replacement=True,
        )

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=0,
        pin_memory=use_cuda,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=use_cuda,
    )

    model = ECGResNet(num_classes=3).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2, verbose=False)

    best_f1 = -1.0
    bad_epochs = 0
    run_tag = RUN_TAG or f"lr{LR:.0e}".replace("+", "")
    run_tag = run_tag.replace(".", "p")
    save_path = DATA_DIR / f"best_model_resnet_{run_tag}.pth"

    for epoch in range(1, EPOCHS + 1):
        tr_loss, tr_acc, tr_f1 = run_epoch(
            model, train_loader, criterion, device, train=True, optimizer=optimizer
        )
        va_loss, va_acc, va_f1 = run_epoch(model, val_loader, criterion, device, train=False)
        scheduler.step(va_f1)

        if va_f1 > best_f1:
            best_f1 = va_f1
            bad_epochs = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "best_f1": best_f1,
                    "class_counts": class_counts.tolist() if USE_SAMPLER else None,
                },
                save_path,
            )
        else:
            bad_epochs += 1

        print(
            f"Epoch {epoch:02d} | "
            f"train loss {tr_loss:.4f} acc {tr_acc:.3f} f1 {tr_f1:.3f} | "
            f"val loss {va_loss:.4f} acc {va_acc:.3f} f1 {va_f1:.3f} | "
            f"best_f1 {best_f1:.3f}"
        )

        if bad_epochs >= PATIENCE:
            print(f"Early stopping at epoch {epoch} (patience={PATIENCE})")
            break

    print(f"Best model saved to {save_path} (f1_macro={best_f1:.3f})")

    results_path = DATA_DIR / "resnet_lr_results.csv"
    header = "run_tag,lr,epochs,patience,best_f1\n"
    line = f"{run_tag},{LR},{EPOCHS},{PATIENCE},{best_f1:.6f}\n"
    if not results_path.exists():
        results_path.write_text(header, encoding="utf-8")
    with results_path.open("a", encoding="utf-8") as f:
        f.write(line)
