"""ZIP à déposer dans Drive : code et supports, sans données ni environnement."""

import zipfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
target = root.parent / "defi1-feux-colab.zip"
excluded = {".venv", "data", "runs", "__pycache__", ".git", "wandb", "dist"}
with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if any(part in excluded or part.endswith(".egg-info") for part in relative.parts):
            continue
        if path.is_file() and path.name != ".DS_Store" and path.suffix != ".pyc":
            z.write(path, Path(root.name) / relative)
print(target)
