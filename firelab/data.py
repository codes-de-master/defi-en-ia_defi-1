"""Téléchargement, audit et découpage figé, sans dépendance à PyTorch."""

import csv
import hashlib
import json
import random
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

CLASSES = ["fire", "no_fire", "start_fire"]
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SOURCES = {
    "small": "https://nextcloud.ig.umons.ac.be/s/QwcEbKEfKmaPrJG/download",
    "medium": "https://nextcloud.ig.umons.ac.be/s/igARWCzqz8Remoq/download",
    "big": "https://nextcloud.ig.umons.ac.be/s/tRY46QM6rtHN2ye/download",
    "test": "https://nextcloud.ig.umons.ac.be/s/GTf7wcpCFraPzxB/download/test.zip",
    "kaggle": "https://nextcloud.ig.umons.ac.be/s/WZkFNoqLGcgXmE9/download",
    "A": "https://nextcloud.ig.umons.ac.be/s/q526MWdjEkSCAqE/download",
    "B": "https://nextcloud.ig.umons.ac.be/s/NgtNnPorCKy284w/download",
    "C": "https://nextcloud.ig.umons.ac.be/s/ewyofHrYqJGXA6t/download",
    "D": "https://nextcloud.ig.umons.ac.be/s/cjYmYD7Nyd5dqjq/download",
}


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fetch(name, destination):
    """Archive conservée et hashée ; refus d'écraser une extraction existante."""
    destination = Path(destination)
    target = destination / name
    if target.exists():
        raise FileExistsError(f"{target} existe déjà : téléchargement non relancé.")
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / f"{name}.zip"
    partial = destination / f"{name}.zip.part"
    try:
        with urllib.request.urlopen(SOURCES[name], timeout=90) as response, partial.open("wb") as f:
            import shutil
            shutil.copyfileobj(response, f)
        with zipfile.ZipFile(partial) as z:
            base = target.resolve()
            for entry in z.infolist():
                resolved = (base / entry.filename).resolve()
                if not resolved.is_relative_to(base) or (entry.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError("Archive avec chemin externe ou lien symbolique.")
            target.mkdir()
            z.extractall(target)
        partial.replace(archive)
    finally:
        partial.unlink(missing_ok=True)
    save_json(destination / f"{name}.source.json", {
        "url": SOURCES[name], "archive_sha256": sha256(archive), "extraction": str(target),
        "note": "La correspondance small/medium/big et BD1–BD4 n'est pas supposée.",
    })
    print(f"Extrait dans {target}. Repérer le dossier contenant fire/, no_fire/, start_fire/.")


def dhash(image):
    from PIL import Image
    resized = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = list(resized.get_flattened_data() if hasattr(resized, "get_flattened_data") else resized.getdata())
    value = 0
    for y in range(8):
        for x in range(8):
            value = (value << 1) | (pixels[y * 9 + x] > pixels[y * 9 + x + 1])
    return f"{value:016x}"


def inventory(root):
    from PIL import Image, ImageOps
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError(f"Dossier absent : {root}")
    folders = sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
    if folders != CLASSES:
        raise ValueError(f"{root} doit contenir exactement {CLASSES}, trouvé {folders}")
    rows, invalid = [], []
    for label in CLASSES:
        for path in sorted((root / label).rglob("*")):
            if path.suffix.lower() not in EXTENSIONS or not path.is_file():
                continue
            try:
                with Image.open(path) as image:
                    image = ImageOps.exif_transpose(image).convert("RGB")
                    image.load()
                    rows.append({"path": path.relative_to(root).as_posix(), "label": label,
                                 "sha256": sha256(path), "dhash": dhash(image),
                                 "width": image.width, "height": image.height})
            except Exception as e:
                invalid.append({"path": str(path), "error": str(e)})
    counts = Counter(r["label"] for r in rows)
    if any(counts[c] == 0 for c in CLASSES):
        raise ValueError(f"Classe vide ou illisible : {dict(counts)}")
    return rows, invalid


class HashTree:
    """BK-tree pour rechercher les dHash voisins sans matrice quadratique."""

    def __init__(self):
        self.root = None

    def add(self, value, index):
        if self.root is None:
            self.root = (value, [index], {})
            return
        node = self.root
        while True:
            distance = (value ^ node[0]).bit_count()
            if distance == 0:
                node[1].append(index)
                return
            if distance not in node[2]:
                node[2][distance] = (value, [index], {})
                return
            node = node[2][distance]

    def nearby(self, value, radius):
        stack = [self.root] if self.root else []
        while stack:
            node = stack.pop()
            distance = (value ^ node[0]).bit_count()
            if distance <= radius:
                yield from node[1]
            stack.extend(child for d, child in node[2].items() if distance - radius <= d <= distance + radius)


def cluster(rows, threshold=4, groups=None):
    """Groupe les SHA identiques, dHash proches et groupes vidéo explicitement fournis."""
    parent = list(range(len(rows)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        parent[find(a)] = find(b)

    tree, hashes, group_first = HashTree(), {}, {}
    for i, row in enumerate(rows):
        value = int(row["dhash"], 16)
        if row["sha256"] in hashes:
            union(i, hashes[row["sha256"]])
        hashes[row["sha256"]] = i
        for j in tree.nearby(value, threshold):
            union(i, j)
        tree.add(value, i)
        # Les groupes sont globaux (vidéo/source) même si les labels changent.
        group = (groups or {}).get(f'{row["root"]}/{row["path"]}')
        if group:
            if group in group_first:
                union(i, group_first[group])
            group_first[group] = i
    return [find(i) for i in range(len(rows))]


def audit(roots, output, threshold=4):
    from PIL import Image, ImageDraw, ImageOps
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    all_rows, summary = [], {}
    for name, root in roots.items():
        rows, invalid = inventory(root)
        summary[name] = {"root": str(Path(root).resolve()), "counts": dict(Counter(r["label"] for r in rows)),
                         "invalid": invalid, "min_width": min(r["width"] for r in rows),
                         "min_height": min(r["height"] for r in rows)}
        all_rows.extend(dict(r, root=name) for r in rows)
        sheet = Image.new("RGB", (640, 3 * 160), "white")
        draw = ImageDraw.Draw(sheet)
        for c, label in enumerate(CLASSES):
            selected = [r for r in rows if r["label"] == label][:4]
            for j, r in enumerate(selected):
                with Image.open(Path(root) / r["path"]) as im:
                    tile = ImageOps.contain(ImageOps.exif_transpose(im).convert("RGB"), (154, 132))
                sheet.paste(tile, (j * 160, c * 160 + 20))
            draw.text((2, c * 160 + 2), label, fill="black")
        sheet.save(output / f"{name}_examples.jpg")
    clusters = cluster(all_rows, threshold)
    buckets = defaultdict(list)
    for key, row in zip(clusters, all_rows):
        buckets[key].append(row)
    duplicate_groups = [v for v in buckets.values() if len(v) > 1]
    save_json(output / "audit.json", {"bases": summary, "dhash_threshold": threshold,
              "duplicate_or_similar_groups": duplicate_groups,
              "note": "Les dHash signalent des candidats à examiner, pas une preuve de doublon. Vérifier les annotations manuellement."})
    save_json(output / "inventory.json", all_rows)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def prepare(train_root, test_root, output, seed=42, fraction=0.2, threshold=4, groups_csv=None):
    if Path(output).exists():
        raise FileExistsError(f"Découpage déjà présent : {output}. Utiliser un autre nom pour une nouvelle étude.")
    if not 0 < fraction < 1 or not 0 <= threshold <= 64:
        raise ValueError("Fraction ou seuil dHash invalide.")
    rows, invalid = [], []
    for name, root in [("train", train_root), ("test", test_root)]:
        records, bad = inventory(root)
        rows.extend(dict(r, root=name) for r in records)
        invalid.extend(bad)
    if invalid:
        raise ValueError(f"Images illisibles à corriger avant découpage : {invalid[:10]}")
    groups = {}
    if groups_csv:
        with open(groups_csv, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["path"] in groups:
                    raise ValueError("Chemin répété dans le fichier de groupes.")
                groups[row["path"]] = row["group"]
        unknown = set(groups) - {f'{r["root"]}/{r["path"]}' for r in rows}
        if unknown:
            raise ValueError(f"Chemins de groupes inconnus : {sorted(unknown)[:5]}")
    # Des copies exactes avec labels contradictoires demandent une correction humaine.
    labels = defaultdict(set)
    for row in rows:
        labels[row["sha256"]].add(row["label"])
    if any(len(v) > 1 for v in labels.values()):
        raise ValueError("Images identiques portant des labels contradictoires : revoir les annotations.")
    buckets = defaultdict(list)
    for key, row in zip(cluster(rows, threshold, groups), rows):
        buckets[key].append(row)
    eligible, excluded, test = [], [], []
    for key, bucket in buckets.items():
        for r in bucket:
            r["group"] = str(key)
        if any(r["root"] == "test" for r in bucket):
            test.extend(dict(r, split="test") for r in bucket if r["root"] == "test")
            excluded.extend(dict(r, reason="same_group_as_test") for r in bucket if r["root"] == "train")
        else:
            eligible.append(bucket)
    # Plusieurs candidats groupés : minimise l'écart de proportion par classe.
    totals = Counter(r["label"] for b in eligible for r in b)
    best = None
    rng = random.Random(seed)
    for _ in range(500):
        shuffled = list(eligible)
        rng.shuffle(shuffled)
        val_counts, val_groups = Counter(), set()
        for b in shuffled:
            before = sum((val_counts[c] - fraction * totals[c]) ** 2 / max(totals[c], 1) for c in CLASSES)
            proposed = val_counts + Counter(r["label"] for r in b)
            after = sum((proposed[c] - fraction * totals[c]) ** 2 / max(totals[c], 1) for c in CLASSES)
            if after < before:
                val_counts = proposed
                val_groups.add(b[0]["group"])
        if any(val_counts[c] == 0 or val_counts[c] >= totals[c] for c in CLASSES):
            continue
        score = sum(abs(val_counts[c] / totals[c] - fraction) for c in CLASSES)
        if best is None or score < best[0]:
            best = score, val_groups
    if best is None:
        raise ValueError("Impossible de séparer les groupes en conservant chaque classe. Examiner l'audit et ajouter des sources indépendantes.")
    selected = [dict(r, split="val" if b[0]["group"] in best[1] else "train") for b in eligible for r in b] + test
    selected.sort(key=lambda r: (r["split"], r["path"]))
    body = {"version": 1, "classes": CLASSES, "seed": seed, "val_fraction": fraction,
            "dhash_threshold": threshold, "roots": {"train": str(Path(train_root).resolve()), "test": str(Path(test_root).resolve())},
            "rows": selected, "excluded": excluded,
            "groups_csv": groups_csv, "group_note": "Sans groupes vidéo fournis, les similarités visuelles ne garantissent pas l'indépendance des séquences."}
    # Identité indépendante de l'emplacement des données et de leur ordre sur disque.
    body["id"] = digest({k: v for k, v in body.items() if k not in {"roots", "groups_csv"}})
    save_json(output, body)
    print(f"Découpage {body['id'][:12]} : {dict(Counter(r['split'] for r in selected))}, exclus={len(excluded)}")
    return body


def load_manifest(path, train_root=None, test_root=None, verify=True):
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = digest({k: v for k, v in manifest.items() if k not in {"roots", "groups_csv", "id"}})
    if manifest["id"] != expected:
        raise ValueError("Manifeste modifié depuis sa création.")
    roots = dict(manifest["roots"])
    if train_root:
        roots["train"] = str(train_root)
    if test_root:
        roots["test"] = str(test_root)
    for row in manifest["rows"]:
        base = Path(roots[row["root"]]).resolve()
        target = (base / row["path"]).resolve()
        if not target.is_relative_to(base):
            raise ValueError("Chemin de manifeste externe au dossier des données.")
        if verify and sha256(target) != row["sha256"]:
            raise ValueError(f"Donnée modifiée : {target}")
    manifest["roots"] = roots
    return manifest


def row_path(manifest, row):
    return Path(manifest["roots"][row["root"]]) / row["path"]
