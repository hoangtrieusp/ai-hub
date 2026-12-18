# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0
"""Extended computer vision engine (classification, detection, segmentation, OCR, depth, restoration)."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

from engines.base import EngineSpec, TrainCallbacks, TrainResult, atomic_write_json, missing_dep_error

SUPPORTED_TASKS: tuple[str, ...] = (
    "vision_cls",
    "vision_det",
    "vision_seg",
    "vision_ocr",
    "vision_depth",
    "vision_restore",
)


def _normalize_spec(spec: EngineSpec | dict[str, Any]) -> EngineSpec:
    return spec if isinstance(spec, EngineSpec) else EngineSpec.from_dict(spec)


def validate_config(spec: EngineSpec) -> None:
    if spec.task_type not in SUPPORTED_TASKS:
        raise ValueError(f"Unsupported task_type {spec.task_type!r} for vision_ext")


def _select_device() -> Any:
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _create_cls_model(model_id: str, num_classes: int, pretrained: bool) -> Any:
    try:
        import timm

        return timm.create_model(model_id or "resnet18", pretrained=pretrained, num_classes=num_classes)
    except ImportError:
        import torch.nn as nn
        import torchvision.models as tv_models

        arch = (model_id or "resnet18").split("/")[-1].lower()
        weights = "DEFAULT" if pretrained else None
        if hasattr(tv_models, arch):
            model = getattr(tv_models, arch)(weights=weights)
        else:
            model = tv_models.resnet18(weights=weights)

        if hasattr(model, "fc") and isinstance(model.fc, nn.Linear):
            model.fc = nn.Linear(model.fc.in_features, num_classes)
        elif hasattr(model, "classifier"):
            if isinstance(model.classifier, nn.Linear):
                model.classifier = nn.Linear(model.classifier.in_features, num_classes)
            elif isinstance(model.classifier, nn.Sequential) and isinstance(model.classifier[-1], nn.Linear):
                model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
        return model


def _train_vision_cls(
    cfg: EngineSpec,
    out_dir: Path,
    final_dir: Path,
    cb: TrainCallbacks,
) -> TrainResult:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, random_split
    from torchvision import datasets, transforms

    if not cfg.dataset_path:
        raise ValueError("dataset_path is required for vision_cls")

    hp = dict(cfg.hyperparams or {})
    epochs = int(hp.get("epochs", 5))
    batch_size = int(hp.get("batch_size", 32))
    lr = float(hp.get("learning_rate", 3e-4))
    weight_decay = float(hp.get("weight_decay", 1e-2))
    image_size = int(hp.get("image_size", 224))
    val_ratio = float(hp.get("val_ratio", 0.2))
    num_workers = int(hp.get("num_workers", 2))
    pretrained = bool(hp.get("pretrained", True))

    torch.manual_seed(cfg.seed)
    device = _select_device()
    use_amp = device.type == "cuda"

    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    val_tf = transforms.Compose(
        [
            transforms.Resize(int(image_size * 1.14)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    root = Path(cfg.dataset_path)
    if (root / "train").is_dir() and (root / "val").is_dir():
        train_ds = datasets.ImageFolder(root / "train", transform=train_tf)
        val_ds = datasets.ImageFolder(root / "val", transform=val_tf)
        class_to_idx = dict(train_ds.class_to_idx)
    else:
        full_ds = datasets.ImageFolder(root, transform=train_tf)
        class_to_idx = dict(full_ds.class_to_idx)
        n_total = len(full_ds)
        n_val = max(1, min(n_total - 1, int(round(n_total * val_ratio))))
        n_train = n_total - n_val
        gen = torch.Generator().manual_seed(cfg.seed)
        train_ds, val_ds = random_split(full_ds, [n_train, n_val], generator=gen)

    num_classes = len(class_to_idx)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=use_amp)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=use_amp)

    model = _create_cls_model(cfg.model_id, num_classes=num_classes, pretrained=pretrained).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=float(hp.get("label_smoothing", 0.0)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_acc = -1.0
    best_path = final_dir / "best_model.pt"
    t0 = time.monotonic()
    total_images = 0
    completed_epochs = 0
    preempted = False
    last_metrics: dict[str, Any] = {}

    for epoch in range(1, epochs + 1):
        if cb.should_stop():
            preempted = True
            break

        model.train()
        train_loss_sum = 0.0
        train_correct = 0
        train_count = 0
        for images, labels in train_loader:
            if cb.should_stop():
                preempted = True
                break
            images = images.to(device, non_blocking=use_amp)
            labels = labels.to(device, non_blocking=use_amp)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            bs = int(labels.size(0))
            train_loss_sum += float(loss.item()) * bs
            train_correct += int((logits.argmax(dim=-1) == labels).sum().item())
            train_count += bs
            total_images += bs

        scheduler.step()
        if preempted:
            break

        model.eval()
        val_loss_sum = 0.0
        val_correct = 0
        val_count = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device, non_blocking=use_amp)
                labels = labels.to(device, non_blocking=use_amp)
                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    logits = model(images)
                    loss = criterion(logits, labels)
                bs = int(labels.size(0))
                val_loss_sum += float(loss.item()) * bs
                val_correct += int((logits.argmax(dim=-1) == labels).sum().item())
                val_count += bs

        train_loss = train_loss_sum / max(1, train_count)
        train_acc = train_correct / max(1, train_count)
        val_loss = val_loss_sum / max(1, val_count)
        val_acc = val_correct / max(1, val_count)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "class_to_idx": class_to_idx,
                    "model_id": cfg.model_id or "resnet18",
                    "image_size": image_size,
                    "val_acc": val_acc,
                    "epoch": epoch,
                },
                best_path,
            )

        completed_epochs = epoch
        last_metrics = {
            "task_type": cfg.task_type,
            "model_id": cfg.model_id or "resnet18",
            "epoch": epoch,
            "epochs": epochs,
            "train_loss": round(train_loss, 6),
            "train_acc": round(train_acc, 6),
            "val_loss": round(val_loss, 6),
            "val_acc": round(val_acc, 6),
            "best_val_acc": round(best_val_acc, 6),
            "lr": round(float(optimizer.param_groups[0]["lr"]), 8),
        }
        cb.report_step(epoch, epochs, loss=round(train_loss, 6), metrics=last_metrics)

    elapsed_sec = max(time.monotonic() - t0, 1e-6)
    imgs_per_sec = round(total_images / elapsed_sec, 2)
    final_model_path = final_dir / "final_model.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "class_to_idx": class_to_idx,
            "model_id": cfg.model_id or "resnet18",
            "image_size": image_size,
        },
        final_model_path,
    )
    classes_path = atomic_write_json(final_dir / "class_to_idx.json", class_to_idx)
    metrics = {
        **last_metrics,
        "task_type": cfg.task_type,
        "num_classes": num_classes,
        "elapsed_sec": round(elapsed_sec, 4),
        "images_per_sec": imgs_per_sec,
    }
    atomic_write_json(out_dir / "metrics.json", metrics)
    cb.save_checkpoint(final_dir, completed_epochs, metrics)
    cb.log_metrics(metrics)

    artifacts = [str(final_model_path), str(classes_path)]
    if best_path.exists():
        artifacts.insert(0, str(best_path))
    return TrainResult(
        status="preempted" if preempted else "completed",
        final_step=completed_epochs,
        metrics=metrics,
        checkpoint_dir=str(final_dir),
        artifact_paths=artifacts,
        throughput=imgs_per_sec,
        throughput_unit="images/sec",
    )


def _train_vision_det(
    cfg: EngineSpec,
    out_dir: Path,
    final_dir: Path,
    cb: TrainCallbacks,
) -> TrainResult:
    import torch
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = min(Image.MAX_IMAGE_PIXELS or 89_478_485, 89_478_485)
    from torch.utils.data import DataLoader, Dataset
    from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.transforms import functional as TF

    if not cfg.dataset_path:
        raise ValueError("dataset_path is required for vision_det (directory with annotations.json + images/)")

    hp = dict(cfg.hyperparams or {})
    epochs = int(hp.get("epochs", 5))
    batch_size = int(hp.get("batch_size", 4))
    lr = float(hp.get("learning_rate", 1e-4))
    root = Path(cfg.dataset_path)
    ann_file = root / str(hp.get("annotations_file", "annotations.json"))
    if not ann_file.is_file():
        raise FileNotFoundError(f"COCO detection annotations file not found: {ann_file}")

    coco = json.loads(ann_file.read_text(encoding="utf-8"))
    images_by_id = {img["id"]: img for img in coco.get("images", [])}
    anns_by_img: dict[int, list[dict[str, Any]]] = {img_id: [] for img_id in images_by_id}
    cat_ids = sorted({int(c["id"]) for c in coco.get("categories", [])})
    cat_to_label = {cid: idx + 1 for idx, cid in enumerate(cat_ids)}
    for ann in coco.get("annotations", []):
        img_id = ann.get("image_id")
        if img_id in anns_by_img and ann.get("bbox"):
            anns_by_img[img_id].append(ann)

    img_ids = [iid for iid, anns in anns_by_img.items() if anns]
    if not img_ids:
        raise ValueError("No annotated images found in detection dataset")
    num_classes = max(2, len(cat_to_label) + 1)
    img_root = root / "images" if (root / "images").is_dir() else root

    class _CocoDetDataset(Dataset):
        def __len__(self) -> int:
            return len(img_ids)

        def __getitem__(self, idx: int) -> tuple[Any, dict[str, Any]]:
            iid = img_ids[idx]
            info = images_by_id[iid]
            img = Image.open(img_root / info["file_name"]).convert("RGB")
            boxes: list[list[float]] = []
            labels: list[int] = []
            for a in anns_by_img[iid]:
                x, y, w, h = a["bbox"]
                if w > 0 and h > 0:
                    boxes.append([float(x), float(y), float(x + w), float(y + h)])
                    labels.append(cat_to_label.get(int(a["category_id"]), 1))
            target = {
                "boxes": torch.tensor(boxes, dtype=torch.float32),
                "labels": torch.tensor(labels, dtype=torch.int64),
                "image_id": torch.tensor([iid]),
            }
            return TF.to_tensor(img), target

    loader = DataLoader(
        _CocoDetDataset(),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda batch: tuple(zip(*batch)),
    )

    device = _select_device()
    use_amp = device.type == "cuda"
    model = fasterrcnn_resnet50_fpn_v2(weights="DEFAULT" if bool(hp.get("pretrained", True)) else None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(hp.get("weight_decay", 1e-4)))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    t0 = time.monotonic()
    completed_epochs = 0
    preempted = False
    last_loss = 0.0
    for epoch in range(1, epochs + 1):
        if cb.should_stop():
            preempted = True
            break
        model.train()
        loss_sum = 0.0
        steps = 0
        for imgs, targets in loader:
            if cb.should_stop():
                preempted = True
                break
            imgs = [im.to(device) for im in imgs]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                loss_dict = model(imgs, targets)
                loss = sum(loss_dict.values())
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.item())
            steps += 1
        scheduler.step()
        if preempted:
            break
        last_loss = loss_sum / max(1, steps)
        completed_epochs = epoch
        cb.report_step(epoch, epochs, loss=round(last_loss, 6), metrics={"epoch": epoch})

    model_path = final_dir / "detector.pt"
    torch.save({"state_dict": model.state_dict(), "num_classes": num_classes, "cat_to_label": cat_to_label}, model_path)
    metrics = {
        "task_type": cfg.task_type,
        "model_id": cfg.model_id or "fasterrcnn_resnet50_fpn_v2",
        "num_classes": num_classes,
        "epochs": completed_epochs,
        "train_loss": round(last_loss, 6),
        "elapsed_sec": round(time.monotonic() - t0, 4),
    }
    atomic_write_json(out_dir / "metrics.json", metrics)
    cb.save_checkpoint(final_dir, completed_epochs, metrics)
    cb.log_metrics(metrics)
    return TrainResult(
        status="preempted" if preempted else "completed",
        final_step=completed_epochs,
        metrics=metrics,
        checkpoint_dir=str(final_dir),
        artifact_paths=[str(model_path)],
    )


def _train_vision_seg(
    cfg: EngineSpec,
    out_dir: Path,
    final_dir: Path,
    cb: TrainCallbacks,
) -> TrainResult:
    import numpy as np
    import torch
    import torch.nn as nn
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = min(Image.MAX_IMAGE_PIXELS or 89_478_485, 89_478_485)
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms
    from torchvision.models.segmentation import deeplabv3_resnet50

    if not cfg.dataset_path:
        raise ValueError("dataset_path is required for vision_seg (directory with images/ and masks/)")

    hp = dict(cfg.hyperparams or {})
    epochs = int(hp.get("epochs", 5))
    batch_size = int(hp.get("batch_size", 4))
    lr = float(hp.get("learning_rate", 1e-4))
    image_size = int(hp.get("image_size", 256))
    num_classes = int(hp.get("num_classes", 2))

    root = Path(cfg.dataset_path)
    img_dir = root / "images"
    mask_dir = root / "masks"
    if not img_dir.is_dir() or not mask_dir.is_dir():
        raise FileNotFoundError(f"Expected images/ and masks/ subdirectories under {root}")

    pairs: list[tuple[Path, Path]] = []
    for img_p in sorted(img_dir.iterdir()):
        if img_p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
            continue
        mask_p = mask_dir / f"{img_p.stem}.png"
        if not mask_p.exists():
            mask_p = mask_dir / img_p.name
        if mask_p.exists():
            pairs.append((img_p, mask_p))
    if not pairs:
        raise ValueError(f"No matching image/mask pairs found in {root}")

    img_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    class _SegDataset(Dataset):
        def __len__(self) -> int:
            return len(pairs)

        def __getitem__(self, idx: int) -> tuple[Any, Any]:
            ip, mp = pairs[idx]
            img = img_tf(Image.open(ip).convert("RGB"))
            mask = Image.open(mp).resize((image_size, image_size), resample=Image.NEAREST)
            mask_t = torch.from_numpy(np.asarray(mask, dtype=np.int64))
            if mask_t.ndim == 3:
                mask_t = mask_t[:, :, 0]
            return img, mask_t

    loader = DataLoader(_SegDataset(), batch_size=batch_size, shuffle=True, drop_last=len(pairs) > batch_size)
    device = _select_device()
    use_amp = device.type == "cuda"

    model = deeplabv3_resnet50(weights="DEFAULT" if bool(hp.get("pretrained", True)) else None)
    model.classifier[4] = nn.Conv2d(256, num_classes, kernel_size=1)
    model.to(device)

    criterion = nn.CrossEntropyLoss(ignore_index=255)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(hp.get("weight_decay", 1e-4)))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    t0 = time.monotonic()
    completed_epochs = 0
    preempted = False
    last_loss = 0.0
    last_pix_acc = 0.0
    for epoch in range(1, epochs + 1):
        if cb.should_stop():
            preempted = True
            break
        model.train()
        loss_sum = 0.0
        correct = 0
        total_px = 0
        steps = 0
        for imgs, masks in loader:
            if cb.should_stop():
                preempted = True
                break
            imgs = imgs.to(device)
            masks = masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                out = model(imgs)["out"]
                loss = criterion(out, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            valid = masks != 255
            preds = out.argmax(dim=1)
            correct += int(((preds == masks) & valid).sum().item())
            total_px += int(valid.sum().item())
            loss_sum += float(loss.item())
            steps += 1
        scheduler.step()
        if preempted:
            break
        last_loss = loss_sum / max(1, steps)
        last_pix_acc = correct / max(1, total_px)
        completed_epochs = epoch
        cb.report_step(
            epoch,
            epochs,
            loss=round(last_loss, 6),
            metrics={"pixel_acc": round(last_pix_acc, 6)},
        )

    model_path = final_dir / "segmenter.pt"
    torch.save({"state_dict": model.state_dict(), "num_classes": num_classes, "image_size": image_size}, model_path)
    metrics = {
        "task_type": cfg.task_type,
        "model_id": cfg.model_id or "deeplabv3_resnet50",
        "num_classes": num_classes,
        "epochs": completed_epochs,
        "train_loss": round(last_loss, 6),
        "pixel_acc": round(last_pix_acc, 6),
        "elapsed_sec": round(time.monotonic() - t0, 4),
    }
    atomic_write_json(out_dir / "metrics.json", metrics)
    cb.save_checkpoint(final_dir, completed_epochs, metrics)
    cb.log_metrics(metrics)
    return TrainResult(
        status="preempted" if preempted else "completed",
        final_step=completed_epochs,
        metrics=metrics,
        checkpoint_dir=str(final_dir),
        artifact_paths=[str(model_path)],
    )


def _train_vision_ocr(
    cfg: EngineSpec,
    out_dir: Path,
    final_dir: Path,
    cb: TrainCallbacks,
) -> TrainResult:
    import torch
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = min(Image.MAX_IMAGE_PIXELS or 89_478_485, 89_478_485)
    from torch.utils.data import DataLoader, Dataset

    try:
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    except ImportError as exc:
        raise missing_dep_error(exc.name or "transformers", "vision") from None

    if not cfg.dataset_path:
        raise ValueError("dataset_path is required for vision_ocr (JSONL with image_path and text)")

    hp = dict(cfg.hyperparams or {})
    model_id = cfg.model_id or "microsoft/trocr-small-printed"
    epochs = int(hp.get("epochs", 3))
    batch_size = int(hp.get("batch_size", 4))
    lr = float(hp.get("learning_rate", 5e-5))
    max_target_len = int(hp.get("max_target_length", 128))

    manifest_path = Path(cfg.dataset_path)
    records = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not records:
        raise ValueError(f"No OCR records found in {manifest_path}")

    processor = TrOCRProcessor.from_pretrained(model_id)
    model = VisionEncoderDecoderModel.from_pretrained(model_id)
    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id

    base_dir = manifest_path.parent

    class _OcrDataset(Dataset):
        def __len__(self) -> int:
            return len(records)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            rec = records[idx]
            img_p = Path(rec.get("image_path") or rec["image"])
            if not img_p.is_absolute():
                img_p = base_dir / img_p
            img = Image.open(img_p).convert("RGB")
            pixel_values = processor(images=img, return_tensors="pt").pixel_values.squeeze(0)
            labels = processor.tokenizer(
                str(rec["text"]),
                padding="max_length",
                max_length=max_target_len,
                truncation=True,
                return_tensors="pt",
            ).input_ids.squeeze(0)
            labels[labels == processor.tokenizer.pad_token_id] = -100
            return {"pixel_values": pixel_values, "labels": labels}

    loader = DataLoader(_OcrDataset(), batch_size=batch_size, shuffle=True)
    device = _select_device()
    use_amp = device.type == "cuda"
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    t0 = time.monotonic()
    completed_epochs = 0
    preempted = False
    last_loss = 0.0
    for epoch in range(1, epochs + 1):
        if cb.should_stop():
            preempted = True
            break
        model.train()
        loss_sum = 0.0
        steps = 0
        for batch in loader:
            if cb.should_stop():
                preempted = True
                break
            pv = batch["pixel_values"].to(device)
            labels = batch["labels"].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                loss = model(pixel_values=pv, labels=labels).loss
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.item())
            steps += 1
        if preempted:
            break
        last_loss = loss_sum / max(1, steps)
        completed_epochs = epoch
        cb.report_step(epoch, epochs, loss=round(last_loss, 6), metrics={"epoch": epoch})

    model.save_pretrained(final_dir)
    processor.save_pretrained(final_dir)
    metrics = {
        "task_type": cfg.task_type,
        "model_id": model_id,
        "epochs": completed_epochs,
        "train_loss": round(last_loss, 6),
        "elapsed_sec": round(time.monotonic() - t0, 4),
    }
    atomic_write_json(out_dir / "metrics.json", metrics)
    cb.save_checkpoint(final_dir, completed_epochs, metrics)
    cb.log_metrics(metrics)
    return TrainResult(
        status="preempted" if preempted else "completed",
        final_step=completed_epochs,
        metrics=metrics,
        checkpoint_dir=str(final_dir),
        artifact_paths=[str(final_dir)],
    )


def _train_vision_depth(
    cfg: EngineSpec,
    out_dir: Path,
    final_dir: Path,
    cb: TrainCallbacks,
) -> TrainResult:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = min(Image.MAX_IMAGE_PIXELS or 89_478_485, 89_478_485)
    from torch.utils.data import DataLoader, Dataset

    try:
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    except ImportError as exc:
        raise missing_dep_error(exc.name or "transformers", "vision") from None

    if not cfg.dataset_path:
        raise ValueError("dataset_path is required for vision_depth (directory with images/ and depths/)")

    hp = dict(cfg.hyperparams or {})
    model_id = cfg.model_id or "Intel/dpt-hybrid-midas"
    epochs = int(hp.get("epochs", 3))
    batch_size = int(hp.get("batch_size", 4))
    lr = float(hp.get("learning_rate", 5e-5))

    root = Path(cfg.dataset_path)
    img_dir = root / "images"
    depth_dir = root / "depths"
    if not img_dir.is_dir() or not depth_dir.is_dir():
        raise FileNotFoundError(f"Expected images/ and depths/ subdirectories under {root}")

    pairs = [
        (p, depth_dir / f"{p.stem}.png")
        for p in sorted(img_dir.iterdir())
        if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp") and (depth_dir / f"{p.stem}.png").exists()
    ]
    if not pairs:
        raise ValueError(f"No matching image/depth pairs found under {root}")

    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForDepthEstimation.from_pretrained(model_id)

    class _DepthDataset(Dataset):
        def __len__(self) -> int:
            return len(pairs)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            ip, dp = pairs[idx]
            img = Image.open(ip).convert("RGB")
            pv = processor(images=img, return_tensors="pt").pixel_values.squeeze(0)
            depth_arr = np.asarray(Image.open(dp).convert("F"), dtype=np.float32)
            return {"pixel_values": pv, "depth": torch.from_numpy(depth_arr)}

    loader = DataLoader(_DepthDataset(), batch_size=batch_size, shuffle=True)
    device = _select_device()
    use_amp = device.type == "cuda"
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    t0 = time.monotonic()
    completed_epochs = 0
    preempted = False
    last_loss = 0.0
    for epoch in range(1, epochs + 1):
        if cb.should_stop():
            preempted = True
            break
        model.train()
        loss_sum = 0.0
        steps = 0
        for batch in loader:
            if cb.should_stop():
                preempted = True
                break
            pv = batch["pixel_values"].to(device)
            target_depth = batch["depth"].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                pred = model(pixel_values=pv).predicted_depth
                pred_resized = F.interpolate(
                    pred.unsqueeze(1),
                    size=target_depth.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(1)
                loss = F.l1_loss(pred_resized, target_depth)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.item())
            steps += 1
        if preempted:
            break
        last_loss = loss_sum / max(1, steps)
        completed_epochs = epoch
        cb.report_step(epoch, epochs, loss=round(last_loss, 6), metrics={"l1_depth_loss": round(last_loss, 6)})

    model.save_pretrained(final_dir)
    processor.save_pretrained(final_dir)
    metrics = {
        "task_type": cfg.task_type,
        "model_id": model_id,
        "epochs": completed_epochs,
        "l1_depth_loss": round(last_loss, 6),
        "elapsed_sec": round(time.monotonic() - t0, 4),
    }
    atomic_write_json(out_dir / "metrics.json", metrics)
    cb.save_checkpoint(final_dir, completed_epochs, metrics)
    cb.log_metrics(metrics)
    return TrainResult(
        status="preempted" if preempted else "completed",
        final_step=completed_epochs,
        metrics=metrics,
        checkpoint_dir=str(final_dir),
        artifact_paths=[str(final_dir)],
    )


def _train_vision_restore(
    cfg: EngineSpec,
    out_dir: Path,
    final_dir: Path,
    cb: TrainCallbacks,
) -> TrainResult:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = min(Image.MAX_IMAGE_PIXELS or 89_478_485, 89_478_485)
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms

    if not cfg.dataset_path:
        raise ValueError("dataset_path is required for vision_restore (directory with lq/ and hq/)")

    hp = dict(cfg.hyperparams or {})
    epochs = int(hp.get("epochs", 5))
    batch_size = int(hp.get("batch_size", 8))
    lr = float(hp.get("learning_rate", 2e-4))
    image_size = int(hp.get("image_size", 256))

    root = Path(cfg.dataset_path)
    lq_dir = root / "lq"
    hq_dir = root / "hq"
    if not lq_dir.is_dir() or not hq_dir.is_dir():
        raise FileNotFoundError(f"Expected lq/ and hq/ subdirectories under {root}")

    pairs = [
        (p, hq_dir / p.name)
        for p in sorted(lq_dir.iterdir())
        if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp") and (hq_dir / p.name).exists()
    ]
    if not pairs:
        raise ValueError(f"No matching lq/hq image pairs found under {root}")

    tf = transforms.Compose([transforms.Resize((image_size, image_size)), transforms.ToTensor()])

    class _RestoreDataset(Dataset):
        def __len__(self) -> int:
            return len(pairs)

        def __getitem__(self, idx: int) -> tuple[Any, Any]:
            lp, hp_path = pairs[idx]
            return tf(Image.open(lp).convert("RGB")), tf(Image.open(hp_path).convert("RGB"))

    class _ResidualRestoreNet(nn.Module):
        def __init__(self, channels: int = 64) -> None:
            super().__init__()
            self.head = nn.Conv2d(3, channels, kernel_size=3, padding=1)
            self.body = nn.Sequential(
                nn.Conv2d(channels, channels, 3, padding=1),
                nn.GELU(),
                nn.Conv2d(channels, channels, 3, padding=1),
                nn.GELU(),
                nn.Conv2d(channels, channels, 3, padding=1),
            )
            self.tail = nn.Conv2d(channels, 3, kernel_size=3, padding=1)

        def forward(self, x: Any) -> Any:
            feat = self.head(x)
            out = self.tail(feat + self.body(feat))
            return torch.clamp(x + out, 0.0, 1.0)

    loader = DataLoader(_RestoreDataset(), batch_size=batch_size, shuffle=True)
    device = _select_device()
    use_amp = device.type == "cuda"
    model = _ResidualRestoreNet(channels=int(hp.get("channels", 64))).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    t0 = time.monotonic()
    completed_epochs = 0
    preempted = False
    last_loss = 0.0
    last_psnr = 0.0
    for epoch in range(1, epochs + 1):
        if cb.should_stop():
            preempted = True
            break
        model.train()
        loss_sum = 0.0
        mse_sum = 0.0
        steps = 0
        for lq, hq in loader:
            if cb.should_stop():
                preempted = True
                break
            lq = lq.to(device)
            hq = hq.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                pred = model(lq)
                l1 = F.l1_loss(pred, hq)
                mse = F.mse_loss(pred, hq)
                loss = l1 + 0.1 * mse
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.item())
            mse_sum += float(mse.item())
            steps += 1
        scheduler.step()
        if preempted:
            break
        last_loss = loss_sum / max(1, steps)
        avg_mse = max(mse_sum / max(1, steps), 1e-10)
        last_psnr = 10.0 * math.log10(1.0 / avg_mse)
        completed_epochs = epoch
        cb.report_step(
            epoch,
            epochs,
            loss=round(last_loss, 6),
            metrics={"psnr_db": round(last_psnr, 3)},
        )

    model_path = final_dir / "restore_model.pt"
    torch.save({"state_dict": model.state_dict(), "image_size": image_size}, model_path)
    metrics = {
        "task_type": cfg.task_type,
        "model_id": cfg.model_id or "residual_restore_net",
        "epochs": completed_epochs,
        "train_loss": round(last_loss, 6),
        "psnr_db": round(last_psnr, 3),
        "elapsed_sec": round(time.monotonic() - t0, 4),
    }
    atomic_write_json(out_dir / "metrics.json", metrics)
    cb.save_checkpoint(final_dir, completed_epochs, metrics)
    cb.log_metrics(metrics)
    return TrainResult(
        status="preempted" if preempted else "completed",
        final_step=completed_epochs,
        metrics=metrics,
        checkpoint_dir=str(final_dir),
        artifact_paths=[str(model_path)],
    )


def train(
    spec: EngineSpec | dict[str, Any],
    work_dir: Path | str,
    callbacks: TrainCallbacks | None = None,
) -> TrainResult:
    cfg = _normalize_spec(spec)
    validate_config(cfg)
    cb = callbacks or TrainCallbacks()
    out_dir = Path(work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401
        from PIL import Image

        Image.MAX_IMAGE_PIXELS = min(Image.MAX_IMAGE_PIXELS or 89_478_485, 89_478_485)  # noqa: F401
    except ImportError as exc:
        raise missing_dep_error(exc.name or "torchvision", "vision") from None

    if cb.should_stop():
        return TrainResult(status="preempted", final_step=0, checkpoint_dir=str(out_dir))

    final_dir = out_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)

    dispatch = {
        "vision_cls": _train_vision_cls,
        "vision_det": _train_vision_det,
        "vision_seg": _train_vision_seg,
        "vision_ocr": _train_vision_ocr,
        "vision_depth": _train_vision_depth,
        "vision_restore": _train_vision_restore,
    }
    return dispatch[cfg.task_type](cfg, out_dir, final_dir, cb)
