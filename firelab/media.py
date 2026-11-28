"""Grad-CAM, annotation vidéo et descriptions Qwen3-VL."""

import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .data import CLASSES, load_manifest, row_path, save_json, sha256
from .learning import (ManifestDataset, load_artifact, loader, open_rgb,
                       preprocessing, sync)


def gradcam(model, x, target=None):
    """Explique les logits prédits ; compatible avec les CNN proposés, pas ViT."""
    from torch import nn
    layers = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
    if not layers:
        raise ValueError("Pas de couche de convolution utilisable.")
    activation = []
    handle = layers[-1].register_forward_hook(lambda module, inputs, output: activation.append(output))
    try:
        x = x.detach().requires_grad_(True)
        with torch.enable_grad():
            logits = model(x)
            predicted = int(logits.argmax(1)[0])
            target = predicted if target is None else target
            gradient = torch.autograd.grad(logits[0, target], activation[0])[0]
            weights = gradient.mean(dim=(2, 3), keepdim=True)
            heatmap = (weights * activation[0]).sum(1, keepdim=True).relu()
            heatmap = nn.functional.interpolate(heatmap, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
            maximum = float(heatmap.max().detach())
            heatmap = heatmap / max(maximum, 1e-8)
        return heatmap.detach().cpu().numpy(), predicted, float(logits.softmax(1)[0, predicted].detach()), maximum <= 1e-8
    finally:
        handle.remove()


def explain(artifact_path, manifest_path, output, split="test", per_group=2, device="auto", train_root=None, test_root=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    manifest = load_manifest(manifest_path, train_root, test_root)
    model, artifact = load_artifact(artifact_path, device)
    if artifact["model_name"] == "vit_b_16":
        raise ValueError("Utiliser un CNN pour ce Grad-CAM : ResNet18, VGG16, EfficientNet ou ConvNeXt.")
    if manifest["id"] != artifact["manifest_id"]:
        raise ValueError("Manifeste différent de celui de l'entraînement.")
    if split not in {"val", "test"}:
        raise ValueError("La XAI doit porter sur validation ou test.")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    dataset = ManifestDataset(manifest, split, artifact["preprocessing"])
    device = next(model.parameters()).device
    # Sélection déterministe de succès et erreurs pour chaque vraie classe.
    buckets = defaultdict(list)
    trained = set(artifact["trained_sha256"])
    for row in dataset.rows:
        if row["sha256"] in trained:
            raise ValueError("Une image XAI a servi à l'entraînement.")
    offset = 0
    with torch.inference_mode():
        for x, labels in loader(dataset, artifact["config"]):
            predictions = model(x.to(device)).argmax(1).cpu().tolist()
            for k, (label, pred) in enumerate(zip(labels.tolist(), predictions)):
                buckets[(CLASSES[label], pred == label)].append(offset + k)
            offset += len(labels)
    rng = np.random.default_rng(42)
    records, coverage = [], []
    for (label, correct), indices in sorted(buckets.items()):
        selected = rng.choice(indices, size=min(per_group, len(indices)), replace=False)
        coverage.append({"label": label, "correct": correct, "available": len(indices), "selected": len(selected)})
        for index in selected:
            row = dataset.rows[int(index)]
            x, _ = dataset[int(index)]
            heat, pred, score, empty = gradcam(model, x.unsqueeze(0).to(device))
            size = artifact["preprocessing"]["img_size"]
            original = open_rgb(row_path(manifest, row)).resize((size, size))
            fig, axes = plt.subplots(1, 3, figsize=(12, 4))
            axes[0].imshow(original)
            axes[1].imshow(heat, cmap="jet", vmin=0, vmax=1)
            axes[2].imshow(original)
            axes[2].imshow(heat, cmap="jet", vmin=0, vmax=1, alpha=0.45)
            for ax, title in zip(axes, ["Image", "Grad-CAM", "Superposition"]):
                ax.set_title(title)
                ax.axis("off")
            fig.suptitle(f"Vrai : {label} | Prédit : {CLASSES[pred]} ({score:.1%}) | {'correct' if correct else 'erreur'}")
            filename = f"{len(records):03d}_{label}_{'correct' if correct else 'error'}.png"
            fig.tight_layout()
            fig.savefig(output / filename)
            plt.close(fig)
            records.append({"path": row["path"], "sha256": row["sha256"], "true": label,
                            "predicted": CLASSES[pred], "probability": score, "correct": correct,
                            "figure": filename, "empty_heatmap": empty})
    save_json(output / "xai.json", {"manifest_id": manifest["id"], "split": split, "coverage": coverage,
              "examples": records, "note": "Classe prédite expliquée ; cartes qualitatives, pas des boîtes ni des segmentations. Les groupes sans exemple ne sont pas inventés."})
    return records


def frame_batches(capture, batch_size):
    while True:
        started = time.perf_counter()
        frames = []
        for _ in range(batch_size):
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(frame)
        if not frames:
            return
        yield started, frames


def video(artifact_path, source, output, device="auto", max_width=None, batch_size=1):
    import cv2
    from PIL import Image
    source, output = Path(source), Path(output)
    if source.resolve() == output.resolve():
        raise ValueError("La vidéo de sortie doit être distincte de l'entrée.")
    if max_width is not None and max_width < 2:
        raise ValueError("La largeur maximale doit être d’au moins deux pixels.")
    if not 1 <= batch_size <= 32:
        raise ValueError("La taille des lots vidéo doit être comprise entre 1 et 32.")
    model, artifact = load_artifact(artifact_path, device)
    device = next(model.parameters()).device
    transform = preprocessing(artifact["preprocessing"])
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise ValueError(f"Vidéo illisible : {source}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0 or width <= 0 or height <= 0:
        cap.release()
        raise ValueError("Métadonnées vidéo invalides.")
    source_size = (width, height)
    if max_width is not None and width > max_width:
        height = max(2, int(height * max_width / width) // 2 * 2)
        width = max_width // 2 * 2
    output_size = (width, height)
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Codec mp4v indisponible.")
    records, forwards, batch_seconds = [], 0.0, []
    # Échauffement hors mesure.
    size = artifact["preprocessing"]["img_size"]
    with torch.inference_mode():
        model(torch.zeros(batch_size, 3, size, size, device=device))
    sync(device)
    started = time.perf_counter()
    try:
        with torch.inference_mode():
            for batch_started, frames in frame_batches(cap, batch_size):
                x = torch.stack([transform(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                                 for frame in frames]).to(device)
                sync(device)
                tick = time.perf_counter()
                probabilities = model(x).softmax(1)
                sync(device)
                forwards += time.perf_counter() - tick
                for frame, scores in zip(frames, probabilities.cpu().tolist()):
                    pred = int(np.argmax(scores))
                    color = (0, 180, 0) if CLASSES[pred] == "no_fire" else (0, 0, 255)
                    if output_size != source_size:
                        frame = cv2.resize(frame, output_size, interpolation=cv2.INTER_AREA)
                    cv2.putText(frame, f"{CLASSES[pred]} {scores[pred]:.1%}", (12, min(35, height - 5)),
                                cv2.FONT_HERSHEY_SIMPLEX, max(0.4, width / 900), color, 2)
                    writer.write(frame)
                    records.append({"frame": len(records), "time_s": len(records) / fps,
                                    "label": CLASSES[pred], **{f"p_{c}": scores[i] for i, c in enumerate(CLASSES)}})
                batch_seconds.append(time.perf_counter() - batch_started)
    finally:
        cap.release()
        writer.release()
    elapsed = time.perf_counter() - started
    if not records:
        raise ValueError("Vidéo sans image décodable.")
    with output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    result = {"source": str(source), "source_sha256": sha256(source), "frames": len(records), "input_fps": fps,
              "processing_fps": len(records) / elapsed, "forward_fps": len(records) / forwards,
              "source_size": list(source_size), "output_size": list(output_size),
              "batch_size": batch_size, "batch_p95_ms": float(np.percentile(batch_seconds, 95) * 1000),
              "wall_seconds": elapsed, "real_time_on_this_hardware": len(records) / elapsed >= fps,
              "prediction_changes": sum(a["label"] != b["label"] for a, b in zip(records, records[1:])),
              "device": str(device), "note": "Vidéo annotée sans audio ; aucun saut d'image. FPS global inclut décodage, prétraitement, annotation et écriture."}
    save_json(output.with_suffix(".json"), result)
    return result


VLM_PROMPT = ("Décris en français uniquement ce qui est visible dans cet extrait forestier. "
              "Indique séparément : flammes visibles, fumée visible, contexte de la scène, évolution temporelle. "
              "Pour chaque point incertain, dis explicitement que tu ne peux pas conclure. "
              "N'invente ni cause, ni lieu, ni événement hors champ.")


def extract_clip(source, target, start=0.0, seconds=8.0):
    import cv2
    if start < 0 or not 0 < seconds <= 15:
        raise ValueError("Début positif et durée entre 0 et 15 secondes requis.")
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise ValueError("Vidéo VLM illisible.")
    fps = cap.get(cv2.CAP_PROP_FPS)
    width, height = int(cap.get(3)), int(cap.get(4))
    if fps <= 0 or width <= 0 or height <= 0:
        cap.release()
        raise ValueError("Métadonnées vidéo invalides.")
    scale = min(1.0, 640 / max(width, height))
    size = (max(2, int(width * scale) // 2 * 2), max(2, int(height * scale) // 2 * 2))
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    count = 0
    try:
        if not writer.isOpened():
            raise RuntimeError("Impossible de créer l'extrait VLM.")
        for _ in range(max(1, int(seconds * fps))):
            ok, frame = cap.read()
            if not ok:
                break
            writer.write(cv2.resize(frame, size))
            count += 1
    finally:
        cap.release()
        writer.release()
    if count < 2:
        raise ValueError("Extrait trop court ou début hors vidéo.")
    return {"start_s": start, "duration_s": count / fps, "frames": count, "size": size}


def prepare_vlm_video(clip):
    """Décode via OpenCV et conserve les vrais timestamps sans API vidéo Torchvision."""
    import cv2
    from PIL import Image
    from qwen_vl_utils import process_vision_info
    cap = cv2.VideoCapture(str(clip))
    fps, total = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not cap.isOpened() or fps <= 0 or total < 2:
        cap.release()
        raise ValueError("Extrait VLM illisible ou trop court.")
    count = min(16, max(2, int(total / fps)))
    # Qwen groupe temporellement les frames par deux.
    count = min(total, count - count % 2)
    indices = np.linspace(0, total - 1, count).round().astype(int).tolist()
    frames = []
    try:
        for index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Frame VLM indécodable : {index}")
            frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    finally:
        cap.release()
    messages = [{"role": "user", "content": [
        {"type": "video", "video": frames, "sample_fps": (count - 1) * fps / (total - 1),
         "min_pixels": 128 * 32 * 32, "max_pixels": 256 * 32 * 32},
        {"type": "text", "text": VLM_PROMPT}]}]
    images, videos, kwargs = process_vision_info(messages, image_patch_size=16,
                                               return_video_kwargs=True, return_video_metadata=True)
    tensors, metadatas = zip(*videos)
    # La branche liste d'images du helper fabrique des indices 0..n : les remplacer
    # par ceux de la vidéo décodée pour conserver les timestamps réels de Qwen3.
    metadata = dict(metadatas[0], fps=fps, frames_indices=indices, total_num_frames=total, video_backend="opencv")
    return {"messages": messages, "images": images, "videos": list(tensors), "metadata": [metadata],
            "kwargs": kwargs, "sampling": {"frame_indices": indices, "source_fps": fps,
                                             "timestamps_s": [i / fps for i in indices], "n_frames": count}}


def describe(source, output, start=0.0, seconds=8.0, model_id="Qwen/Qwen3-VL-4B-Instruct", max_new_tokens=512):
    """Branche facultative ; modèle téléchargé seulement à l'appel explicite."""
    if not 1 <= max_new_tokens <= 4096:
        raise ValueError("max_new_tokens doit être compris entre 1 et 4096.")
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    if not torch.cuda.is_available():
        raise RuntimeError("Utiliser une session Colab avec GPU CUDA pour cette branche VLM.")
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Choisir un nouveau dossier VLM pour conserver les descriptions.")
    output.mkdir(parents=True, exist_ok=True)
    clip = output / "clip.mp4"
    clip_info = extract_clip(source, clip, start, seconds)
    prepared = prepare_vlm_video(clip)
    load_start = time.perf_counter()
    # Éviter BF16 émulé sur les T4 : choisir BF16 seulement s'il est natif.
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    model = Qwen3VLForConditionalGeneration.from_pretrained(model_id, dtype=dtype, device_map="auto")
    processor = AutoProcessor.from_pretrained(model_id)
    load_seconds = time.perf_counter() - load_start
    text = processor.apply_chat_template(prepared["messages"], tokenize=False, add_generation_prompt=True)
    inputs = processor(text=text, images=prepared["images"], videos=prepared["videos"], video_metadata=prepared["metadata"],
                       return_tensors="pt", do_resize=False, **prepared["kwargs"]).to(model.device)
    torch.cuda.synchronize()
    tick = time.perf_counter()
    with torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    torch.cuda.synchronize()
    seconds_generation = time.perf_counter() - tick
    answer = processor.batch_decode(generated[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
    result = {"model": model_id, "revision": getattr(model.config, "_commit_hash", None),
              "source": str(source), "source_sha256": sha256(source), "clip": clip_info,
              "prompt": VLM_PROMPT, "description": answer, "load_seconds": load_seconds,
              "generation_seconds": seconds_generation, "sampling": prepared["sampling"], "max_frames": 16,
              "max_new_tokens": max_new_tokens,
              "generated_tokens": int(generated.shape[-1] - inputs.input_ids.shape[-1]),
              "hit_token_limit": bool(generated.shape[-1] - inputs.input_ids.shape[-1] >= max_new_tokens),
              "do_sample": False, "dtype": str(dtype), "gpu": torch.cuda.get_device_name(0),
              "review_status": "à évaluer manuellement"}
    save_json(output / "description.json", result)
    (output / "description.txt").write_text(answer, encoding="utf-8")
    with (output / "evaluation_manuelle.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["critere", "observation_humaine", "description_correcte", "commentaire"])
        for criterion in ["flammes", "fumee", "contexte", "evolution", "omissions", "hallucinations"]:
            w.writerow([criterion, "", "", ""])
    return result
