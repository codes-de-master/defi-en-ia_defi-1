"""Display intermediate ConvNeXt feature maps for the documented XAI examples."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch

from firelab.data import CLASSES, load_manifest, row_path, save_json, sha256
from firelab.learning import load_artifact, open_rgb, preprocessing


EXAMPLES = ("002_fire_correct.png", "006_no_fire_correct.png", "010_start_fire_correct.png", "000_fire_error.png")


def capture(model, image):
    activations = []

    def collect(module, inputs, output):
        features = output[0].detach().cpu()
        channel = int(features.flatten(1).std(dim=1).argmax())
        activations.append((channel, features[channel].numpy(), list(features.shape)))

    handles = [stage.register_forward_hook(collect) for stage in model.stages]
    try:
        with torch.inference_mode():
            probabilities = model(image).softmax(dim=1)[0].cpu()
    finally:
        for handle in handles:
            handle.remove()
    index = int(probabilities.argmax())
    return CLASSES[index], float(probabilities[index]), activations


def visualize(weights, manifest_path, examples_path, output, device):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model, artifact = load_artifact(weights, device)
    manifest = load_manifest(manifest_path, verify=False)
    recorded = json.loads(examples_path.read_text(encoding="utf-8"))
    if artifact["model_name"] != "convnextv2_tiny" or artifact["manifest_id"] != manifest["id"]:
        raise ValueError("Utiliser un ConvNeXt V2 Tiny et le manifeste de son entraînement.")
    examples = {record["figure"]: record for record in recorded["examples"]}
    held_out = {row["sha256"]: row for row in manifest["rows"] if row["split"] == "test"}
    trained = set(artifact["trained_sha256"])
    spec = artifact["preprocessing"]
    transform = preprocessing(spec)
    records = []
    output.mkdir(parents=True, exist_ok=False)
    fig, axes = plt.subplots(len(EXAMPLES), 5, figsize=(11, 8.5), layout="constrained")
    for columns, name in zip(axes, EXAMPLES):
        example = examples[name]
        row = held_out[example["sha256"]]
        path = row_path(manifest, row)
        if row["sha256"] in trained or sha256(path) != row["sha256"]:
            raise ValueError(f"Image invalide pour l’explicabilité : {path}")
        image = open_rgb(path)
        x = transform(image).unsqueeze(0).to(next(model.parameters()).device)
        prediction, score, activations = capture(model, x)
        columns[0].imshow(image.resize((spec["img_size"], spec["img_size"])))
        columns[0].set_title(f"{row['label']} → {prediction}\n{score:.1%}", fontsize=9)
        maps = []
        for index, (axis, (channel, array, shape)) in enumerate(zip(columns[1:], activations), start=1):
            limit = max(float(np.abs(array).max()), 1e-8)
            axis.imshow(array, cmap="RdBu_r", vmin=-limit, vmax=limit, interpolation="nearest")
            axis.set_title(f"Étage {index} · canal {channel}\n{shape[1]} × {shape[2]}", fontsize=9)
            maps.append(dict(stage=index, channel=channel, tensor_shape=shape, scale_min=-limit, scale_max=limit))
        for axis in columns:
            axis.set_axis_off()
        records.append(dict(path=row["path"], sha256=row["sha256"], true=row["label"],
                            prediction=prediction, confidence=score, maps=maps))
    fig.savefig(output / "activations.png", dpi=160)
    plt.close(fig)
    save_json(output / "activations.json", dict(checkpoint_sha256=sha256(weights), manifest_id=manifest["id"],
              selection="same held-out images as the named Grad-CAM panels; no tuning", examples=records,
              channel_selection="maximum spatial standard deviation in each stage",
              scale="symmetric per channel; red positive, blue negative; scales differ between maps"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--examples", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    visualize(args.model, args.manifest, args.examples, args.output, args.device)
