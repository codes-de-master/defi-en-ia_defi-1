"""Classification, checkpoints portables et évaluation sans fuite de test."""

import csv
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger, WandbLogger
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from .data import CLASSES, load_manifest, row_path, save_json

ARCHITECTURES = ["resnet18", "vgg16", "efficientnet_b0", "efficientnet_v2_s", "convnext_tiny", "convnextv2_tiny", "vit_b_16"]
PREPROCESS = {"img_size": 224, "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}
DEFAULTS = dict(model="resnet18", pretrained=True, freeze_backbone=True, img_size=224,
                batch_size=16, epochs=10, lr=0.001, optimizer="Adam", weight_decay=0.0001,
                dropout=0.0, patience=3, seed=42, num_workers=2, accelerator="auto", wandb=False,
                project="defi1-feux", cpu_threads=2)


def config_from(path=None):
    config = dict(DEFAULTS)
    if path:
        config.update(json.loads(Path(path).read_text(encoding="utf-8")))
    return config


def build_model(name, pretrained=False, freeze=False, dropout=0.0):
    if name not in ARCHITECTURES or not 0 <= dropout < 1:
        raise ValueError("Architecture ou dropout invalide.")
    if name == "convnextv2_tiny":
        import timm
        model = timm.create_model("convnextv2_tiny.fcmae_ft_in1k", pretrained=pretrained,
                                  num_classes=len(CLASSES), drop_rate=dropout)
        if freeze:
            for parameter in model.parameters():
                parameter.requires_grad_(False)
            for parameter in model.get_classifier().parameters():
                parameter.requires_grad_(True)
        return model
    weights = models.get_model_weights(name).DEFAULT if pretrained else None
    model = models.get_model(name, weights=weights)
    if freeze:
        for p in model.parameters():
            p.requires_grad_(False)
    if name == "resnet18":
        old = model.fc
        model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(old.in_features, len(CLASSES)))
    elif name == "vit_b_16":
        old = model.heads.head
        model.heads.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(old.in_features, len(CLASSES)))
    else:
        old = model.classifier[-1]
        model.classifier[-1] = nn.Sequential(nn.Dropout(dropout), nn.Linear(old.in_features, len(CLASSES)))
    return model


def preprocessing(spec, training=False):
    size = spec["img_size"]
    ops = [transforms.RandomResizedCrop(size), transforms.RandomHorizontalFlip()] if training else [transforms.Resize((size, size))]
    return transforms.Compose(ops + [transforms.ToTensor(), transforms.Normalize(spec["mean"], spec["std"])])


def open_rgb(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


class ManifestDataset(Dataset):
    def __init__(self, manifest, split, spec, training=False):
        self.manifest = manifest
        self.rows = [r for r in manifest["rows"] if r["split"] == split]
        if not self.rows:
            raise ValueError(f"Ensemble vide : {split}")
        self.transform = preprocessing(spec, training)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        return self.transform(open_rgb(row_path(self.manifest, row))), CLASSES.index(row["label"])


def loader(dataset, config, shuffle=False):
    return DataLoader(dataset, batch_size=config["batch_size"], shuffle=shuffle,
                      num_workers=config["num_workers"], persistent_workers=config["num_workers"] > 0,
                      generator=torch.Generator().manual_seed(config["seed"]))


class FireClassifier(pl.LightningModule):
    def __init__(self, config, initialize_weights=True):
        super().__init__()
        self.save_hyperparameters({"config": config})
        self.config = config
        self.model = build_model(config["model"], config["pretrained"] and initialize_weights,
                                 config["freeze_backbone"], config["dropout"])
        self.loss = nn.CrossEntropyLoss()

    def train(self, mode=True):
        super().train(mode)
        if mode and self.config["freeze_backbone"]:
            # Geler aussi les statistiques BatchNorm et les dropouts du backbone.
            self.model.eval()
            if self.config["model"] == "resnet18":
                self.model.fc.train()
            elif self.config["model"] == "convnextv2_tiny":
                self.model.head.train()
            elif self.config["model"] == "vit_b_16":
                self.model.heads.head.train()
            else:
                self.model.classifier[-1].train()
        return self

    def forward(self, x):
        return self.model(x)

    def step(self, batch, prefix):
        x, y = batch
        logits = self(x)
        loss = self.loss(logits, y)
        acc = (logits.argmax(1) == y).float().mean()
        self.log_dict({f"{prefix}_loss": loss, f"{prefix}_acc": acc}, on_step=False,
                      on_epoch=True, batch_size=len(y), prog_bar=True)
        return loss

    def training_step(self, batch, batch_idx):
        return self.step(batch, "train")

    def validation_step(self, batch, batch_idx):
        self.step(batch, "val")

    def configure_optimizers(self):
        params = [p for p in self.parameters() if p.requires_grad]
        options = dict(lr=self.config["lr"], weight_decay=self.config["weight_decay"])
        if self.config["optimizer"] == "SGD":
            return torch.optim.SGD(params, momentum=0.9, **options)
        if self.config["optimizer"] == "Adam":
            return torch.optim.Adam(params, **options)
        raise ValueError("optimizer doit être Adam ou SGD")


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def choose_device(name="auto"):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(name)


def metrics_from_confusion(matrix):
    result = {}
    for i, label in enumerate(CLASSES):
        tp = int(matrix[i, i])
        support, predicted = int(matrix[i].sum()), int(matrix[:, i].sum())
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        result[label] = {"precision": precision, "recall": recall,
                         "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
                         "support": support}
    return result


def evaluate_model(model, dataset, config, device, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    model = model.to(device).eval()
    confusion = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int64)
    records, total_loss, elapsed, offset = [], 0.0, 0.0, 0
    with torch.inference_mode():
        # Échauffement exclu de la mesure de forward.
        model(dataset[0][0].unsqueeze(0).to(device))
        sync(device)
        for x, y in loader(dataset, config):
            x, y = x.to(device), y.to(device)
            sync(device)
            start = time.perf_counter()
            logits = model(x)
            sync(device)
            elapsed += time.perf_counter() - start
            total_loss += nn.functional.cross_entropy(logits, y, reduction="sum").item()
            probs = logits.softmax(1).cpu()
            for k, (target, p) in enumerate(zip(y.cpu().tolist(), probs)):
                pred = int(p.argmax())
                confusion[target, pred] += 1
                row = dataset.rows[offset + k]
                records.append({"path": row["path"], "true": CLASSES[target], "predicted": CLASSES[pred],
                                "correct": pred == target, **{f"p_{c}": float(p[j]) for j, c in enumerate(CLASSES)}})
            offset += len(y)
    result = {"loss": total_loss / len(dataset), "accuracy": float(confusion.trace() / confusion.sum()),
              "n": len(dataset), "classes": CLASSES, "confusion_matrix": confusion.tolist(),
              "per_class": metrics_from_confusion(confusion), "forward_ms_per_image": 1000 * elapsed / len(dataset),
              "timing_note": "Forward seul, batch configuré, après échauffement ; exclut lecture et prétraitement.",
              "batch_size": config["batch_size"], "device": str(device)}
    result["macro_f1"] = float(np.mean([v["f1"] for v in result["per_class"].values()]))
    result["balanced_accuracy"] = float(np.mean([v["recall"] for v in result["per_class"].values()]))
    save_json(output / "metrics.json", result)
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(confusion, cmap="Blues")
    ax.set(xticks=range(3), yticks=range(3), xticklabels=CLASSES, yticklabels=CLASSES,
           xlabel="Prédiction", ylabel="Vraie classe")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(confusion[i, j]), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(output / "confusion.png")
    plt.close(fig)
    return result


def plot_history(path, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with Path(path).open(newline="") as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, suffix in zip(axes, ["loss", "acc"]):
        for prefix in ["train", "val"]:
            key = f"{prefix}_{suffix}"
            points = [(float(r["epoch"]), float(r[key])) for r in rows if r.get(key) and r.get("epoch")]
            if points:
                ax.plot(*zip(*points), label=prefix)
        ax.set(xlabel="Époque", ylabel=suffix)
        ax.legend()
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)


def train(config, run, manifest_path, train_root=None, test_root=None):
    run = Path(run)
    if run.exists() and any(run.iterdir()):
        raise FileExistsError(f"Run non vide : {run}. Choisir un nouveau nom.")
    if config["img_size"] != 224 and config["model"] == "vit_b_16":
        raise ValueError("vit_b_16 préconfiguré exige des images 224×224.")
    if config["freeze_backbone"] and not config["pretrained"] and not config.get("smoke", False):
        raise ValueError("Geler un backbone aléatoire n'est pas une expérience utile. Désactiver freeze_backbone.")
    manifest = load_manifest(manifest_path, train_root, test_root)
    torch.set_num_threads(config.get("cpu_threads", 2))
    run.mkdir(parents=True, exist_ok=True)
    pl.seed_everything(config["seed"], workers=True)
    spec = dict(PREPROCESS, img_size=config["img_size"])
    train_ds = ManifestDataset(manifest, "train", spec, training=True)
    val_ds = ManifestDataset(manifest, "val", spec)
    save_json(run / "config.json", config)
    save_json(run / "manifest.json", manifest)
    (run / "environment.txt").write_text(subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True), encoding="utf-8")
    save_json(run / "hardware.json", {"platform": platform.platform(), "torch": str(torch.__version__),
              "cuda": torch.cuda.is_available(), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None})
    checkpoint = ModelCheckpoint(dirpath=str(run / "checkpoints"), monitor="val_loss", mode="min",
                                 save_top_k=1, filename="best-{epoch:02d}-{val_loss:.4f}")
    csv_logger = CSVLogger(str(run), name="logs", version="csv")
    loggers = [csv_logger]
    if config["wandb"]:
        loggers.append(WandbLogger(project=config["project"], name=run.name, save_dir=str(run), config=config))
    initialization = config.get("initialize_from")
    model = FireClassifier(config, initialize_weights=not initialization)
    trained_hashes = {row["sha256"] for row in manifest["rows"] if row["split"] == "train"}
    if initialization:
        from .data import sha256
        donor, artifact = load_artifact(initialization, "cpu")
        if artifact["model_name"] != config["model"] or artifact["preprocessing"] != spec:
            raise ValueError("Architecture ou prétraitement incompatibles avec les poids initiaux.")
        held_out = {row["sha256"] for row in manifest["rows"] if row["split"] in {"val", "test"}}
        if held_out.intersection(artifact["trained_sha256"]):
            raise ValueError("Les poids initiaux ont vu des images de validation ou de test.")
        trained_hashes.update(artifact["trained_sha256"])
        model.model.load_state_dict(donor.state_dict())
        save_json(run / "initialization.json", {"path": str(initialization), "sha256": sha256(initialization),
                                               "manifest_id": artifact["manifest_id"]})
        del donor, artifact
    trainer = pl.Trainer(max_epochs=config["epochs"], accelerator=config["accelerator"], devices=1,
                         callbacks=[checkpoint, EarlyStopping(monitor="val_loss", mode="min", patience=config["patience"])],
                         logger=loggers, deterministic=True, log_every_n_steps=1,
                         enable_progress_bar=not config.get("smoke", False), num_sanity_val_steps=0)
    start = time.perf_counter()
    try:
        trainer.fit(model, loader(train_ds, config, True), loader(val_ds, config))
    finally:
        if config["wandb"]:
            import wandb
            wandb.finish()
    training_seconds = time.perf_counter() - start
    best = torch.load(checkpoint.best_model_path, map_location="cpu", weights_only=True)
    model.load_state_dict(best["state_dict"])
    model.eval().cpu()
    artifact = {"format_version": 1, "model_name": config["model"], "classes": CLASSES,
                "preprocessing": spec, "config": config, "manifest_id": manifest["id"],
                "state_dict": model.model.state_dict(),
                "trained_sha256": sorted(trained_hashes)}
    torch.save(artifact, run / "model.pth")
    # Recharge réellement l'artefact autonome avant l'évaluation.
    restored, artifact = load_artifact(run / "model.pth", "cpu")
    metrics = evaluate_model(restored, val_ds, config, choose_device(), run / "validation")
    with (Path(csv_logger.log_dir) / "metrics.csv").open(newline="") as f:
        epoch_rows = [r for r in csv.DictReader(f) if r.get("epoch") and int(float(r["epoch"])) == best["epoch"]]
    best_epoch_metrics = {key: float(r[key]) for r in epoch_rows for key in ["train_loss", "train_acc", "val_loss", "val_acc"] if r.get(key)}
    save_json(run / "summary.json", {"model": config["model"], "manifest_id": manifest["id"],
              "validation": metrics, "validation_id": manifest.get("validation_id", manifest["id"]),
              "training_seconds": training_seconds,
              "model_mb": (run / "model.pth").stat().st_size / 1024 ** 2,
              "best_epoch": best["epoch"], "best_checkpoint": str(checkpoint.best_model_path),
              "best_epoch_metrics": best_epoch_metrics,
              "last_epoch_metrics": {k: float(v) for k, v in trainer.callback_metrics.items()}})
    plot_history(Path(csv_logger.log_dir) / "metrics.csv", run / "curves.png")
    print(f"Meilleur modèle exporté : {run / 'model.pth'} ; validation accuracy={metrics['accuracy']:.3f}")
    return metrics["loss"]


def load_artifact(path, device="auto"):
    device = choose_device(device)
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    if artifact["format_version"] != 1 or artifact["classes"] != CLASSES:
        raise ValueError("Format ou classes de l'artefact incompatibles.")
    torch.set_num_threads(artifact["config"].get("cpu_threads", 2))
    model = build_model(artifact["model_name"], dropout=artifact["config"]["dropout"])
    model.load_state_dict(artifact["state_dict"])
    return model.to(device).eval(), artifact


def evaluate(artifact_path, manifest_path, split, output, device="auto", train_root=None, test_root=None):
    manifest = load_manifest(manifest_path, train_root, test_root)
    model, artifact = load_artifact(artifact_path, device)
    if artifact["manifest_id"] != manifest["id"]:
        raise ValueError("Ce modèle n'a pas été entraîné avec ce manifeste.")
    dataset = ManifestDataset(manifest, split, artifact["preprocessing"])
    result = evaluate_model(model, dataset, artifact["config"], next(model.parameters()).device, output)
    result.update(manifest_id=manifest["id"], model=artifact["model_name"], split=split)
    save_json(Path(output) / "metrics.json", result)
    return result


def predict(model, artifact, path):
    device = next(model.parameters()).device
    x = preprocessing(artifact["preprocessing"])(open_rgb(path)).unsqueeze(0).to(device)
    with torch.inference_mode():
        probabilities = model(x).softmax(1)[0].cpu().tolist()
    return {"label": CLASSES[int(np.argmax(probabilities))], "probabilities": dict(zip(CLASSES, probabilities))}


def submission(artifact_path, folder, output, expected=400, device="auto"):
    from .data import EXTENSIONS
    images = sorted(p for p in Path(folder).rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS)
    ids = [p.stem for p in images]
    if not images or len(images) != expected or len(set(ids)) != len(ids):
        raise ValueError(f"Soumission invalide : {len(images)} images, {expected} attendues, IDs uniques={len(set(ids))}.")
    model, artifact = load_artifact(artifact_path, device)
    device = next(model.parameters()).device
    transform = preprocessing(artifact["preprocessing"])
    records = []
    batch_size = artifact["config"]["batch_size"]
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            paths = images[start:start + batch_size]
            x = torch.stack([transform(open_rgb(p)) for p in paths]).to(device)
            predictions = model(x).argmax(1).cpu().tolist()
            records.extend({"id": p.stem, "label": CLASSES[pred]} for p, pred in zip(paths, predictions))
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "label"])
        writer.writeheader()
        writer.writerows(records)
    return records


def compare(folder, output):
    rows = []
    for path in sorted(Path(folder).rglob("summary.json")):
        s = json.loads(path.read_text())
        row = {"run": str(path.parent), "model": s["model"], "manifest_id": s["manifest_id"],
               "validation_id": s.get("validation_id", s["manifest_id"]),
               "val_macro_f1": s["validation"].get("macro_f1", sum(m["f1"] for m in s["validation"]["per_class"].values()) / len(CLASSES)),
               "val_loss": s["validation"]["loss"], "val_accuracy": s["validation"]["accuracy"],
               "training_seconds": s["training_seconds"], "model_mb": s["model_mb"],
               "forward_ms_per_image": s["validation"]["forward_ms_per_image"]}
        for key in ["train_loss", "train_acc"]:
            row[key] = s.get("best_epoch_metrics", {}).get(key, "")
        test_path = path.parent / "test/metrics.json"
        test_metrics = json.loads(test_path.read_text()) if test_path.exists() else {}
        row["test_loss"] = test_metrics.get("loss", "")
        row["test_accuracy"] = test_metrics.get("accuracy", "")
        for label, m in s["validation"]["per_class"].items():
            row[f"val_recall_{label}"] = m["recall"]
        rows.append(row)
    if not rows:
        raise ValueError("Aucun entraînement terminé.")
    rows.sort(key=lambda r: (r["validation_id"], -r["val_macro_f1"], r["val_loss"]))
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def optimize(config, manifest, output, trials):
    import optuna
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=config["seed"]),
                                storage=f"sqlite:///{output.resolve() / 'study.db'}", study_name="firelab", load_if_exists=False)

    def objective(trial):
        candidate = dict(config, lr=trial.suggest_float("lr", 1e-5, 1e-2, log=True),
                         batch_size=trial.suggest_categorical("batch_size", [8, 16, 32]),
                         optimizer=trial.suggest_categorical("optimizer", ["Adam", "SGD"]),
                         dropout=trial.suggest_float("dropout", 0, 0.5))
        return train(candidate, output / f"trial_{trial.number:03d}", manifest)

    study.optimize(objective, n_trials=trials)
    save_json(output / "best.json", {"trial": study.best_trial.number, "val_loss": study.best_value,
                                     "params": study.best_params, "config": dict(config, **study.best_params)})
