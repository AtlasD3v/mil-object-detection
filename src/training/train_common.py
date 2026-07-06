import os
import time

import torch
from torch.utils.data import DataLoader

from src.dataset.dataset import MyCustomDataset
from src.dataset.collate import collate_fn_torchvision


def build_loaders(batch_size=4, num_workers=4):
    train_dataset = MyCustomDataset(split="train", model_type="torchvision")
    val_dataset = MyCustomDataset(split="val", model_type="torchvision")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn_torchvision,
        num_workers=num_workers,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn_torchvision,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader


def train_one_epoch(model, loader, optimizer, device, epoch, print_freq=20):
    model.train()
    total_loss = 0.0
    loss_components = {}

    start_time = time.time()

    for step, (images, targets) in enumerate(loader):
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        loss = sum(l for l in loss_dict.values())

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        for k, v in loss_dict.items():
            loss_components[k] = loss_components.get(k, 0.0) + v.item()

        if step % print_freq == 0:
            print(f"  Epoch {epoch} | step {step}/{len(loader)} | loss={loss.item():.4f}")

    avg_loss = total_loss / len(loader)
    elapsed = time.time() - start_time

    print(f"Epoch {epoch} завершена за {elapsed:.1f}с, средний loss: {avg_loss:.4f}")
    print("  Компоненты лосса (среднее за эпоху):")
    for k, v in loss_components.items():
        print(f"    {k}: {v / len(loader):.4f}")

    return avg_loss


def save_checkpoint(model, optimizer, epoch, checkpoint_dir, model_name, is_best=False):
    os.makedirs(checkpoint_dir, exist_ok=True)

    state = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }

    filename = f"{model_name}_epoch_{epoch}.pth"
    path = os.path.join(checkpoint_dir, filename)
    torch.save(state, path)

    if is_best:
        best_path = os.path.join(checkpoint_dir, f"{model_name}_best.pth")
        torch.save(state, best_path)
        print(f"  [Сохранён лучший чекпоинт] {best_path}")

    return path


def run_training(
    model,
    model_name,
    num_epochs=20,
    batch_size=4,
    lr=0.005,
    checkpoint_dir="checkpoints",
    device=None,
):
    """
    Общая функция обучения, используемая всеми 4 torchvision-моделями.
    Валидационная mAP считается отдельно — см. evaluation/*.py — этот файл
    отвечает только за минимизацию train loss и сохранение чекпоинтов.
    Периодически (например, раз в N эпох) стоит запускать eval-скрипт
    на сохранённом чекпоинте, чтобы отслеживать переобучение.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Обучение на устройстве: {device}")

    model.to(device)

    train_loader, val_loader = build_loaders(batch_size=batch_size)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=0.0005)

    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=8, gamma=0.1)

    best_loss = float("inf")

    for epoch in range(1, num_epochs + 1):
        avg_loss = train_one_epoch(model, train_loader, optimizer, device, epoch)
        lr_scheduler.step()

        is_best = avg_loss < best_loss
        if is_best:
            best_loss = avg_loss

        save_checkpoint(model, optimizer, epoch, checkpoint_dir, model_name, is_best=is_best)

    print(f"Обучение {model_name} завершено. Лучший train loss: {best_loss:.4f}")
    return model
