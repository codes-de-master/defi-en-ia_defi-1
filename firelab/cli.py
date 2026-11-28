"""Commandes explicites : aucune soumission ni communication automatique."""

import argparse
import json


def main():
    parser = argparse.ArgumentParser(description="Défi 1 — feux, vidéo, XAI, VLM")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("fetch", help="Télécharger et extraire une base fournie")
    from .data import SOURCES
    p.add_argument("name", choices=SOURCES)
    p.add_argument("--destination", default="data/raw")
    p = sub.add_parser("audit", help="Inventaire et recherche de similarités entre bases")
    p.add_argument("--base", action="append", required=True, help="NOM=chemin, répétable")
    p.add_argument("--output", default="data/audit")
    p.add_argument("--threshold", type=int, default=4)
    p = sub.add_parser("prepare", help="Créer un manifeste de découpage figé")
    p.add_argument("--train-root", required=True)
    p.add_argument("--test-root", required=True)
    p.add_argument("--output", default="data/manifest.json")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--threshold", type=int, default=4)
    p.add_argument("--groups-csv")
    p = sub.add_parser("train", help="Entraîner ; test non évalué")
    p.add_argument("--config", default="configs/baseline.json")
    p.add_argument("--manifest", default="data/manifest.json")
    p.add_argument("--run", required=True)
    p.add_argument("--train-root")
    p.add_argument("--test-root")
    p = sub.add_parser("compare")
    p.add_argument("--runs", default="runs")
    p.add_argument("--output", default="runs/comparison.csv")
    p = sub.add_parser("optimize")
    p.add_argument("--config", default="configs/baseline.json")
    p.add_argument("--manifest", default="data/manifest.json")
    p.add_argument("--output", required=True)
    p.add_argument("--trials", type=int, default=10)
    for command in ["evaluate", "xai"]:
        p = sub.add_parser(command)
        p.add_argument("--model", required=True)
        p.add_argument("--manifest", default="data/manifest.json")
        p.add_argument("--split", choices=["val", "test"], default="test")
        p.add_argument("--output", required=True)
        p.add_argument("--device", default="auto")
        p.add_argument("--train-root")
        p.add_argument("--test-root")
        if command == "xai":
            p.add_argument("--per-group", type=int, default=2)
    p = sub.add_parser("predict")
    p.add_argument("--model", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--device", default="auto")
    p = sub.add_parser("submit", help="Générer le CSV ; aucun envoi à Kaggle")
    p.add_argument("--model", required=True)
    p.add_argument("--folder", required=True)
    p.add_argument("--output", default="runs/submission.csv")
    p.add_argument("--expected", type=int, default=400)
    p.add_argument("--device", default="auto")
    p = sub.add_parser("video")
    p.add_argument("--model", required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--max-width", type=int, help="Largeur maximale de la vidéo annotée")
    p.add_argument("--batch-size", type=int, default=1, help="Nombre d’images traitées ensemble")
    p = sub.add_parser("vlm")
    p.add_argument("--source", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--start", type=float, default=0)
    p.add_argument("--seconds", type=float, default=8)
    p.add_argument("--model-id", default="Qwen/Qwen3-VL-4B-Instruct")
    p.add_argument("--max-new-tokens", type=int, default=512)
    args = parser.parse_args()
    cmd = args.command
    try:
        if cmd == "fetch":
            from .data import fetch
            fetch(args.name, args.destination)
        elif cmd == "audit":
            from .data import audit
            bases = dict(item.split("=", 1) for item in args.base)
            audit(bases, args.output, args.threshold)
        elif cmd == "prepare":
            from .data import prepare
            prepare(args.train_root, args.test_root, args.output, args.seed, args.val_fraction, args.threshold, args.groups_csv)
        elif cmd == "train":
            from .learning import config_from, train
            train(config_from(args.config), args.run, args.manifest, args.train_root, args.test_root)
        elif cmd == "compare":
            from .learning import compare
            compare(args.runs, args.output)
        elif cmd == "optimize":
            from .learning import config_from, optimize
            optimize(config_from(args.config), args.manifest, args.output, args.trials)
        elif cmd == "evaluate":
            from .learning import evaluate
            print(json.dumps(evaluate(args.model, args.manifest, args.split, args.output, args.device, args.train_root, args.test_root), indent=2))
        elif cmd == "xai":
            from .media import explain
            explain(args.model, args.manifest, args.output, args.split, args.per_group, args.device, args.train_root, args.test_root)
        elif cmd == "predict":
            from .learning import load_artifact, predict
            model, artifact = load_artifact(args.model, args.device)
            print(json.dumps(predict(model, artifact, args.image), indent=2))
        elif cmd == "submit":
            from .learning import submission
            submission(args.model, args.folder, args.output, args.expected, args.device)
        elif cmd == "video":
            from .media import video
            print(json.dumps(video(args.model, args.source, args.output, args.device, args.max_width, args.batch_size), indent=2))
        elif cmd == "vlm":
            from .media import describe
            print(json.dumps(describe(args.source, args.output, args.start, args.seconds, args.model_id, args.max_new_tokens), indent=2, ensure_ascii=False))
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        parser.exit(2, f"Erreur : {error}\n")


if __name__ == "__main__":
    main()
