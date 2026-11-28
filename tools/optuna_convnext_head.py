"""Tune a new ConvNeXt V2 classification head on the frozen image features."""

import argparse
import csv
from contextlib import nullcontext
from pathlib import Path

import optuna
import torch
from torch import nn

from firelab.data import CLASSES, load_manifest, row_path, save_json, sha256
from firelab.learning import ManifestDataset, load_artifact, loader, metrics_from_confusion


BASELINE = dict(lr=1e-3, batch_size=16, optimizer="Adam", dropout=0.0)
CONTROLS = {
    "reference": BASELINE,
    "lr_bas": dict(BASELINE, lr=3e-4),
    "lr_haut": dict(BASELINE, lr=3e-3),
    "batch_8": dict(BASELINE, batch_size=8),
    "batch_32": dict(BASELINE, batch_size=32),
    "sgd": dict(BASELINE, optimizer="SGD"),
    "dropout": dict(BASELINE, dropout=0.2),
}
SEED = 42
EPOCHS = 10


def extract(model, artifact, manifest, split):
    dataset = ManifestDataset(manifest, split, artifact["preprocessing"])
    for row in dataset.rows:
        if sha256(row_path(manifest, row)) != row["sha256"]:
            raise ValueError(f"Image modifiée : {row['path']}")
    config = dict(artifact["config"], batch_size=32, num_workers=0)
    device = next(model.parameters()).device
    features, labels = [], []
    with torch.inference_mode():
        for images, targets in loader(dataset, config):
            maps = model.forward_features(images.to(device))
            features.append(model.forward_head(maps, pre_logits=True).cpu())
            labels.append(targets)
    return torch.cat(features), torch.cat(labels)


def train_head(training, validation, params):
    train_x, train_y = training
    val_x, val_y = validation
    torch.manual_seed(SEED)
    order = torch.Generator().manual_seed(SEED)
    linear = nn.Linear(train_x.shape[1], len(CLASSES))
    model = nn.Sequential(nn.Dropout(params["dropout"]), linear)
    options = dict(lr=params["lr"], weight_decay=1e-4)
    if params["optimizer"] == "SGD":
        optimizer = torch.optim.SGD(model.parameters(), momentum=0.9, **options)
    else:
        optimizer = torch.optim.Adam(model.parameters(), **options)
    criterion = nn.CrossEntropyLoss()
    history, best_state = [], None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for batch in torch.randperm(len(train_x), generator=order).split(params["batch_size"]):
            optimizer.zero_grad()
            criterion(model(train_x[batch]), train_y[batch]).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            logits = model(val_x)
            predictions = logits.argmax(1)
            matrix = torch.bincount(val_y * len(CLASSES) + predictions,
                                    minlength=len(CLASSES) ** 2).reshape(len(CLASSES), -1)
            per_class = metrics_from_confusion(matrix.numpy())
            epoch_metrics = {
                "epoch": epoch,
                "loss": criterion(logits, val_y).item(),
                "accuracy": (predictions == val_y).float().mean().item(),
                "macro_f1": sum(metrics["f1"] for metrics in per_class.values()) / len(CLASSES),
            }
        if not history or epoch_metrics["loss"] < min(row["loss"] for row in history):
            best_state = {key: value.detach().clone() for key, value in linear.state_dict().items()}
        history.append(epoch_metrics)
    return min(history, key=lambda row: row["loss"]), history, best_state


def run(weight_path, manifest_path, output, device, trials, tracker=None):
    if trials < 1:
        raise ValueError("Au moins un essai Optuna est nécessaire.")
    output.mkdir(parents=True, exist_ok=False)
    manifest = load_manifest(manifest_path, verify=False)
    model, artifact = load_artifact(weight_path, device)
    trained = set(artifact["trained_sha256"])
    if (artifact["model_name"] != "convnextv2_tiny" or not artifact["config"]["freeze_backbone"]
            or artifact["manifest_id"] != manifest["id"]
            or any(row["sha256"] in trained for row in manifest["rows"] if row["split"] == "val")):
        raise ValueError("Utiliser l’artefact ConvNeXt V2 à extracteur gelé et son manifeste.")
    training = extract(model, artifact, manifest, "train")
    validation = extract(model, artifact, manifest, "val")
    resolved_device = str(next(model.parameters()).device)
    del model, artifact

    controls = []
    epochs = []
    for name, params in CONTROLS.items():
        metrics, history, _ = train_head(training, validation, params)
        controls.append(dict(name=name, **params, **metrics))
        epochs.extend(dict(series=name, **row) for row in history)
        print(name, metrics, flush=True)

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.enqueue_trial(BASELINE)
    trial_rows = []
    best_state = None

    def objective(trial):
        nonlocal best_state
        params = dict(lr=trial.suggest_float("lr", 3e-4, 1e-2, log=True),
                      batch_size=trial.suggest_categorical("batch_size", [8, 16, 32]),
                      optimizer=trial.suggest_categorical("optimizer", ["Adam", "SGD"]),
                      dropout=trial.suggest_categorical("dropout", [0.0, 0.1, 0.2, 0.3]))
        metrics, history, state = train_head(training, validation, params)
        if not trial_rows or metrics["loss"] < min(row["loss"] for row in trial_rows):
            best_state = state
        trial_rows.append(dict(trial=trial.number, **params, **metrics))
        epochs.extend(dict(series=f"trial_{trial.number:02d}", **row) for row in history)
        if tracker is not None:
            tracker.log({"optuna/trial": trial.number, "optuna/val_loss": metrics["loss"],
                         "optuna/val_accuracy": metrics["accuracy"], "optuna/val_macro_f1": metrics["macro_f1"],
                         "optuna/best_val_loss": min(row["loss"] for row in trial_rows)})
        return metrics["loss"]

    study.optimize(objective, n_trials=trials)
    for filename, rows in (("controles.csv", controls), ("essais.csv", trial_rows), ("epoques.csv", epochs)):
        with (output / filename).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    source_hash = sha256(weight_path)
    winner = trial_rows[study.best_trial.number]
    torch.save(dict(parent_sha256=source_hash, params=study.best_params, epoch=winner["epoch"], state_dict=best_state),
               output / "tete-optimisee.pth")
    reference = [row for row in epochs if row["series"] == "reference"]
    save_json(output / "summary.json", dict(optuna=optuna.__version__, torch=torch.__version__, seed=SEED,
              manifest_id=manifest["id"], source_sha256=source_hash, feature_device=resolved_device, head_device="cpu",
              train_images=len(training[0]), validation_images=len(validation[0]), epochs=EPOCHS, trials=trials,
              wandb="offline" if tracker is not None else "disabled",
              features="single deterministic ImageNet-normalized 224px view, frozen extractor",
              winner=winner, controls=controls, reference_up_to_four=min(reference[:4], key=lambda row: row["loss"])))


def export(weight_path, head_path, output):
    _, artifact = load_artifact(weight_path, "cpu")
    head = torch.load(head_path, map_location="cpu", weights_only=True)
    if sha256(weight_path) != head["parent_sha256"]:
        raise ValueError("La tête doit être associée à l’artefact d’origine.")
    artifact["config"].update(head["params"], epochs=head["epoch"])
    for name, value in head["state_dict"].items():
        artifact["state_dict"][f"head.fc.{name}"] = value
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        torch.save(artifact, stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("runs/defi1-convnextv2-tiny-A-selected.pth"))
    commands = parser.add_subparsers(dest="command", required=True)
    search = commands.add_parser("search")
    search.add_argument("--manifest", type=Path, default=Path("results/experiments-20261115/manifests/manifest-A.json"))
    search.add_argument("--output", type=Path, required=True)
    search.add_argument("--device", default="auto")
    search.add_argument("--trials", type=int, default=16)
    search.add_argument("--wandb-offline", type=Path)
    restore = commands.add_parser("export")
    restore.add_argument("--head", type=Path, required=True)
    restore.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "search":
        tracking = nullcontext()
        if args.wandb_offline is not None:
            import wandb

            args.wandb_offline.mkdir(parents=True, exist_ok=True)
            tracking = wandb.init(project="defi1-feux", name="Optuna-ConvNeXtV2", mode="offline",
                                  dir=str(args.wandb_offline),
                                  settings=wandb.Settings(console="off", save_code=False, x_disable_stats=True,
                                                          x_disable_meta=True))
        with tracking as tracker:
            run(args.model, args.manifest, args.output, args.device, args.trials, tracker)
    else:
        export(args.model, args.head, args.output)
