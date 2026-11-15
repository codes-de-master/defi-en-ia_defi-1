"""Importe les sorties Colab vérifiées, avec contrôle des images et chemins portables."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def portable(value):
    if isinstance(value, dict):
        return {k: Path(v).name if k == "source" and isinstance(v, str) else portable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [portable(v) for v in value]
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results/vlm")
    args = parser.parse_args()
    with zipfile.ZipFile(args.archive) as archive:
        if archive.testzip() is not None:
            raise ValueError("Archive endommagée.")
        final = json.loads(archive.read("complet_768/results.json"))
        if len(final) != 3 or len({r["source"] for r in final}) != 3:
            raise ValueError("Trois sources distinctes attendues.")
        for r in final:
            if r["hit_token_limit"] or not r["ended_by_eos"]:
                raise ValueError("Une description n'est pas terminée naturellement.")
            if r["dtype"] != "torch.float16":
                raise ValueError("Précision incohérente avec le runner Colab exécuté.")
            source = ROOT / "data/vlm_inputs" / Path(r["source"]).name
            if source.exists() and hashlib.sha256(source.read_bytes()).hexdigest() != r["source_sha256"]:
                raise ValueError(f"Extrait différent de celui du calcul Colab : {source.name}")
        base = args.output.resolve()
        for name in archive.namelist():
            target = (base / name).resolve()
            if not target.is_relative_to(base):
                raise ValueError("Chemin externe dans l'archive.")
            if name.endswith("/"):
                continue
            raw = archive.read(name)
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.suffix == ".json":
                target.write_text(json.dumps(portable(json.loads(raw)), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            elif target.name == "environment.txt":
                lines = ["-e ." if line.startswith("-e /content/drive/") else line for line in raw.decode().splitlines()]
                target.write_text("\n".join(lines) + "\n", encoding="utf-8")
            else:
                target.write_bytes(raw.replace(b"\r\n", b"\n") if target.suffix == ".csv" else raw)
    provenance = {"archive": args.archive.name, "sha256": hashlib.sha256(args.archive.read_bytes()).hexdigest(),
                  "complete_descriptions": 3, "source_hashes_verified_when_available": True,
                  "raw_archive_kept_in": "runs/", "note": "Les sorties initiales et finales sont distinctes. Les deux passes diffèrent aussi par la précision BF16 émulée / FP16 native."}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
