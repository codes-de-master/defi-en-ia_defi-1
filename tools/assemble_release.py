"""Reconstituer et vérifier les deux archives téléchargées depuis GitHub."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def assemble(directory, manifest):
    parts = {part["fichier"]: part for part in manifest["parties"]}
    for archive in manifest["archives"]:
        target = directory / archive["fichier"]
        if target.exists():
            with target.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != archive["sha256"]:
                    raise ValueError(f"L’archive déjà présente a une empreinte différente : {target}")
            print(f"Vérifié : {target.name}")
            continue

        missing = [file for file in archive["parties"] if not (directory / file).is_file()]
        if missing:
            raise FileNotFoundError(f"Fragments absents : {', '.join(missing)}")

        combined = hashlib.sha256()
        with NamedTemporaryFile(prefix=f".{target.name}.", dir=directory, delete=False) as output:
            temporary = Path(output.name)
            try:
                for name in archive["parties"]:
                    checksum = hashlib.sha256()
                    source = directory / name
                    if source.stat().st_size != parts[name]["octets"]:
                        raise ValueError(f"Taille du fragment incorrecte : {name}")
                    with source.open("rb") as stream:
                        while block := stream.read(4 * 1024**2):
                            output.write(block)
                            checksum.update(block)
                            combined.update(block)
                    if checksum.hexdigest() != parts[name]["sha256"]:
                        raise ValueError(f"Empreinte du fragment incorrecte : {name}")
                if combined.hexdigest() != archive["sha256"]:
                    raise ValueError(f"Empreinte de l’archive incorrecte : {target.name}")
                output.close()
                temporary.replace(target)
            finally:
                output.close()
                temporary.unlink(missing_ok=True)
        print(f"Reconstitué et vérifié : {target.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Dossier où les fragments ont été téléchargés")
    args = parser.parse_args()
    manifest_file = Path(__file__).resolve().parents[1] / "ressources/fragments.json"
    assemble(args.directory, json.loads(manifest_file.read_text(encoding="utf-8")))
