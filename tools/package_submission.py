"""Prépare un dossier local de remise, sans publication ni envoi Moodle."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'dist/defi1-remise'


def zip_files(destination, files):
    if destination.exists():
        raise FileExistsError(destination)
    with zipfile.ZipFile(destination,'w',zipfile.ZIP_STORED) as archive:
        for path,name in files:
            archive.write(path,name)
    with zipfile.ZipFile(destination) as archive:
        assert archive.testzip() is None


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    OUT.mkdir(parents=True)
    subprocess.run([sys.executable,str(ROOT/'tools/package_project.py')],check=True)
    shutil.copyfile(ROOT.parent/'defi1-feux-colab.zip',OUT/'code-et-resultats.zip')
    for source,name in [
        (ROOT/'rapport/Rapport_Defi1_Theau_Pauwels.docx','Rapport_Defi1_Theau_Pauwels.docx'),
        (ROOT/'MANUEL.md','MANUEL.md'),
        (ROOT/'results/experiments-20261115/final/submission.csv','submission.csv')]:
        shutil.copyfile(source,OUT/name)
    # Même disque : un lien physique évite une seconde copie du paquet de 1,48 Go.
    os.link(ROOT/'runs/defi1-modeles-20261115.zip',OUT/'modeles-entraines.zip')
    os.link(ROOT/'runs/defi1-convnextv2-tiny-A-selected.pth',OUT/'modele-final.pth')
    videos=list((ROOT/'runs/video-final-convnextv2').glob('*'))
    zip_files(OUT/'videos-annotees.zip',[(p,p.name) for p in sorted(videos) if p.is_file()])
    data=[]
    for base in ['A','B','C','D','test','kaggle']:
        for suffix in ['.zip','.source.json']:
            p=ROOT/'data/raw'/f'{base}{suffix}'
            assert p.is_file(),p
            data.append((p,Path('raw')/p.name))
    for p in sorted((ROOT/'data/videos').glob('*.mp4')):
        data.append((p,Path('videos')/p.name))
    zip_files(OUT/'donnees-et-videos-sources.zip',data)
    (OUT/'LIRE_AVANT_REMISE.md').write_text('''# Dossier de remise du Défi 1

Théau Pauwels et Alexis Michel, travail en binôme. Rapport à relire et déposer sur Moodle avant le 29 novembre 2026 à 00 h 05, selon Moodle.

- Rapport Word : canevas rempli, résultats et annexes.
- code-et-resultats.zip : dépôt source, configurations, manifestes, métriques, figures et analyses.
- MANUEL.md : commandes pour reproduire les sorties.
- modele-final.pth : modèle sélectionné autonome. Après extraction du code, le placer dans `defi1-feux/runs/defi1-convnextv2-tiny-A-selected.pth`.
- modeles-entraines.zip : onze artefacts ; les extraire sous `defi1-feux/runs/modeles-colab-20261115/`.
- videos-annotees.zip : trois vidéos annotées et prédictions image par image.
- donnees-et-videos-sources.zip : archives publiques A–D/test/Kaggle et vidéos sources. Extraire ce paquet sous `defi1-feux/data/` ; les ZIP de bases doivent ensuite être décompressés dans les sous-dossiers portant leur nom pour obtenir `data/raw/A/DB_A/`, etc. Le manuel propose aussi un téléchargement automatique des bases.
- submission.csv : Soumission Kaggle validée le 27 novembre 2026 sous C-Pixel : score public 0,810 (81 %), rang 24 sur 24 équipes lors de la consultation. Ce classement est provisoire ; le leaderboard public utilise environ 50 % du test du challenge.

Les fichiers lourds restent locaux et sont aussi disponibles pour les modèles dans le dossier de travail Colab sur Drive. Ils ne sont pas dans le dépôt Git. Si Moodle limite la taille, utiliser le canal de partage prévu par le cours et vérifier l’accès de l’encadrement. Aucun partage public n’a été activé automatiquement.

Les analyses visuelles ont été préparées avec une assistance IA ; elles doivent être relues par l’étudiant. Aucune annotation humaine exhaustive des vidéos n’est revendiquée.
''',encoding='utf-8')
    inventory=[{'file':p.name,'bytes':p.stat().st_size} for p in sorted(OUT.iterdir()) if p.is_file()]
    (OUT/'inventaire.json').write_text(json.dumps(inventory,indent=2,ensure_ascii=False)+'\n')
    print(OUT)


if __name__=='__main__':main()
