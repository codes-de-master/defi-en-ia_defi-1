"""Remplit une copie du canevas et ajoute les résultats en annexes.

À exécuter avec le Python fourni par le runtime Documents, après le marqueur
et les vérifications de rendu décrits par le skill Documents.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import textwrap
from zipfile import ZipFile, ZIP_DEFLATED

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from lxml import etree as E

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / 'results/experiments-20261115'
QA = Path('/private/tmp/defi1-report-qa')
NS = {'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
W = '{'+NS['w']+'}'
R = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}'


def read(path):
    return json.loads(path.read_text())


def text_nodes(element, text):
    nodes = element.findall('.//w:t', NS)
    if not nodes:
        container = element if element.tag == W+'p' else element.find('.//w:p', NS)
        if container is None:
            container = E.SubElement(element, W+'p')
        run = E.SubElement(container, W+'r')
        if element.tag == W+'tc':
            pr=E.SubElement(run,W+'rPr');size=E.SubElement(pr,W+'sz');size.set(W+'val','20')
            ppr=container.find('w:pPr',NS)
            if ppr is None: ppr=E.SubElement(container,W+'pPr')
            jc=ppr.find('w:jc',NS)
            if jc is None: jc=E.SubElement(ppr,W+'jc')
            jc.set(W+'val','center')
        nodes = [E.SubElement(run, W+'t')]
    for node in nodes:
        node.text = ''
    nodes[0].text = text
    nodes[0].set('{http://www.w3.org/XML/1998/namespace}space','preserve')


def fill_control(control, text):
    # Contrôles source de texte simple multilignes : propriétés conservées.
    assert control.find('w:sdtPr/w:text',NS) is not None
    p = control.find('w:sdtContent/w:p',NS)
    for t in p.findall('.//w:t',NS):
        t.text = ''
    runs = [r for r in p.findall('w:r',NS) if r.find('w:br',NS) is not None]
    chunks = textwrap.wrap(text, width=100, break_long_words=False)
    if len(chunks)>len(runs):
        raise ValueError(f'Réponse trop longue pour le contrôle : {len(chunks)} > {len(runs)}')
    for run, chunk in zip(runs,chunks):
        t = E.Element(W+'t');t.text=chunk;t.set('{http://www.w3.org/XML/1998/namespace}space','preserve')
        run.insert(list(run).index(run.find('w:br',NS)),t)


def main():
    QA.mkdir(parents=True,exist_ok=True)
    selected = read(STUDY/'final-selection.json')
    val = read(STUDY/'architectures/convnextv2_tiny-A/validation/metrics.json')
    test = read(STUDY/'final/test/metrics.json')
    assert selected['model']=='convnextv2_tiny' and Path(selected['selected_run']).name=='convnextv2_tiny-A'
    architectures = ['vgg16','efficientnet_v2_s','vit_b_16','convnextv2_tiny','resnet18']
    runs = [STUDY/('bases' if m=='resnet18' else 'architectures')/f'{m}-A' for m in architectures]
    summaries = [read(p/'summary.json') for p in runs]
    ref = ROOT/'references/canevas_original.docx'
    assert hashlib.sha256(ref.read_bytes()).hexdigest()=='196e14376fdef531157c8d77e7572724c5d0b4985f699b90d8fa0e84dcf28f06'
    with ZipFile(ref) as z:
        parts={n:z.read(n) for n in z.namelist()}
    tree=E.fromstring(parts['word/document.xml']);body=tree.find('w:body',NS)
    text_nodes(body[2],'Étudiant 1 : Théau Pauwels')
    text_nodes(body[3],'Étudiant 2 : Alexis Michel')
    controls=body.findall('w:sdt',NS)
    answers=[
      'Ce travail classe les images en fire, no_fire et start_fire, applique le réseau à trois vidéos et explique ses décisions par Grad-CAM. L’option Qwen3-VL-4B-Instruct décrit des extraits sans réentraînement. La localisation par boîtes n’est pas retenue. ConvNeXt V2 Tiny sur A est sélectionné sur validation : macro-F1 95,36 %. Son accuracy sur le test fourni atteint 76,11 %, avec des erreurs de feu et de fumée qui limitent son usage. Les annexes détaillent le protocole, les mesures et les limites.',
      'A, B et C contiennent chacune 500 images par classe. D contient 80 fire, 1 380 no_fire et 40 start_fire : une accuracy brute élevée peut y masquer des feux manqués. Aucune image illisible n’a été trouvée. B et C partagent exactement 1 000 images. Les groupes SHA256/dHash sont construits globalement ; les groupes du test et de la validation sont exclus de tous les entraînements. La validation commune contient 100 images par classe. Les entraînements A, B, C et D conservent respectivement 1 354, 1 356, 1 356 et 1 376 images. ResNet18 obtient des macro-F1 de 91,71 %, 88,60 %, 91,04 % et 68,85 % : A est retenue. D ne rappelle que 27 % des start_fire. Le dHash ne garantit pas la séparation des vidéos sources inconnues. Les planches révèlent des scènes ambiguës et des marques blanches dans certains exemples de B ; ces indices parasites restent des hypothèses à examiner.',
      'Configuration de référence : ImageNet, tête seule entraînée, Adam, LR 0,001, batch 16, maximum dix époques et patience trois. Le checkpoint minimise la perte de validation ; les configurations sont comparées par macro-F1 puis perte. Avec ConvNeXt V2 sur A, le LR 0,0001 donne 94,70 % de macro-F1, le LR 0,003 donne 95,35595 %, contre 95,35685 % pour 0,001. Cet écart minuscule ne démontre pas une supériorité robuste. Le fine-tuning complet avec LR 0,00001 et batch 8 donne 94,03 %. Comme plusieurs paramètres changent ensemble, l’effet du batch ou du dégel seul n’est pas isolé. Le meilleur checkpoint de référence est à l’époque 7. Adam et le dropout supplémentaire nul ne font pas l’objet d’une ablation : leur optimalité n’est pas établie. Le recadrage et le miroir sont réservés à l’entraînement ; normalisation ImageNet et taille 224 sont partagées à l’inférence. Les courbes et configurations complètes sont jointes.',
      'ConvNeXt V2 Tiny est un CNN hiérarchique préentraîné, avec convolutions spatiales, transformations des canaux et normalisation GRN. La tête linéaire est remplacée par trois sorties. Le backbone reste gelé dans le modèle retenu ; seules les nouvelles sorties sont apprises. Une softmax fournit les scores de classe, qui ne sont pas calibrés. VGG16, EfficientNetV2-S, ViT-B/16 et ResNet18 sont comparés sur le même manifeste A. Les recettes de préentraînement diffèrent ; la taille commune 224 ne reproduit notamment pas la recette d’évaluation 384 d’EfficientNetV2-S. Cette comparaison porte donc sur les systèmes expérimentés et non sur l’architecture seule.',
      'Les trois vidéos comportent 495, 387 et 601 images, toutes conservées et vérifiées. Sur Apple MPS, les FPS globaux sont 34,56, 23,84 et 18,64 ; seule la première tient sa cadence source. Le modèle émet toujours start_fire sur la première malgré des flammes visibles, alterne feu/fumée sur la deuxième et prédit majoritairement fumée sur la troisième sans combustion visible aux instants inspectés. Il n’y a pas d’accuracy vidéo sans annotation exhaustive. Sorties : runs/video-final-convnextv2 ; CSV, provenance et planches sont joints.',
      'Le transfert permet une bonne validation, mais le macro-F1 tombe à 67,59 % sur le test : la généralisation reste limitée. Les rappels du modèle final sont 66,67 % pour fire et 67,07 % pour start_fire. Grad-CAM révèle des zones pertinentes et des indices de contexte ; les scores élevés peuvent accompagner des erreurs. Qwen décrit les phénomènes des trois extraits, avec des détails non confirmés et une analyse temporelle fragile. Les données plus représentatives, les cas difficiles et la séparation des sources sont prioritaires. Kaggle : 0,810 seul ; 0,880 avec l’ensemble, rang 23/24 le 27 novembre 2026. Code, poids, configurations, figures et manuel accompagnent ce rapport.'
    ]
    for control,answer in zip(controls,answers):fill_control(control,answer)
    heading_pr=body[14].find('w:pPr',NS)
    if heading_pr is None:
        heading_pr=E.SubElement(body[14],W+'pPr')
    keep=heading_pr.find('w:keepNext',NS)
    if keep is None: keep=E.SubElement(heading_pr,W+'keepNext')
    keep.set(W+'val','1')
    table=body.find('w:tbl',NS);rows=table.findall('w:tr',NS)
    text_nodes(rows[2].findall('w:tc',NS)[0],'Taille du modèle en MiB')
    text_nodes(rows[0].findall('w:tc',NS)[5],'ResNet18')
    for col,(run,s) in enumerate(zip(runs,summaries),1):
        t=read(run/'test/metrics.json');metrics=s['best_epoch_metrics']
        values={2:f"{s['model_mb']:.1f}",3:f"{metrics['train_loss']:.4f}",4:f"{metrics['train_acc']:.2%}",
          5:f"{s['validation']['loss']:.4f}",6:f"{s['validation']['accuracy']:.2%}",7:f"{s['training_seconds']:.1f} s",
          9:f"{t['loss']:.4f}",10:f"{t['accuracy']:.2%}",12:'24 / 24' if col==4 else 'Non soumis',13:'0,810' if col==4 else 'Non soumis'}
        for row,value in values.items():text_nodes(rows[row].findall('w:tc',NS)[col],value)
    # Annexe autonome utilisée seulement comme générateur des nouveaux composants.
    annex=Document();sec=annex.sections[0];sec.page_width=Inches(8.5);sec.page_height=Inches(11)
    sec.left_margin=sec.right_margin=sec.top_margin=sec.bottom_margin=Inches(.5)
    normal=annex.styles['Normal'];normal.font.name='Calibri';normal.font.size=Pt(11)
    for style in ['Title','Heading 1','Heading 2']:
        annex.styles[style].font.color.rgb=RGBColor(0,0,0)
    def para(text):
        p=annex.add_paragraph(text);p.paragraph_format.space_after=Pt(6);p.paragraph_format.line_spacing=1.05
        for r in p.runs:r.font.name='Calibri';r.font.size=Pt(11)
        return p
    def heading(text):
        p=annex.add_heading(text,level=1)
        for r in p.runs:r.font.color.rgb=RGBColor(0,0,0);r.font.size=Pt(14)
    def figure(path,caption,width=7.25):
        p=annex.add_paragraph();p.paragraph_format.keep_with_next=True
        picture=p.add_run().add_picture(str(path),width=Inches(width))
        picture._inline.docPr.set('descr',caption)
        para(caption)
    def grid(headers,records,widths=None):
        t=annex.add_table(rows=1,cols=len(headers));t.autofit=False
        widths=widths or [7.45/len(headers)]*len(headers)
        for c,w in zip(t.columns,widths):c.width=Inches(w)
        for cell,label in zip(t.rows[0].cells,headers):cell.text=label
        for record in records:
            for cell,value in zip(t.add_row().cells,record):cell.text=str(value)
        for i,row in enumerate(t.rows):
            for j,cell in enumerate(row.cells):
                cell.width=Inches(widths[j]);cell.vertical_alignment=1
                tcpr=cell._tc.get_or_add_tcPr();b=OxmlElement('w:tcBorders')
                for edge in ['top','left','bottom','right']:
                    e=OxmlElement('w:'+edge);e.set(qn('w:val'),'single');e.set(qn('w:sz'),'4');e.set(qn('w:color'),'D9D9D9');b.append(e)
                tcpr.append(b)
                if i==0:
                    fill=OxmlElement('w:shd');fill.set(qn('w:fill'),'DCE6F1');tcpr.append(fill)
                for p in cell.paragraphs:
                    p.alignment = 0 if j == 0 else 1
                    p.paragraph_format.space_after=Pt(4);p.paragraph_format.space_before=Pt(4)
                    for r in p.runs:r.font.name='Calibri';r.font.size=Pt(10);r.bold=i==0
        head=OxmlElement('w:tblHeader');t.rows[0]._tr.get_or_add_trPr().append(head)
    heading('Annexes techniques et résultats')
    para('Défi 1 — Théau Pauwels et Alexis Michel — travail en binôme — remise du rapport le 28 novembre 2026 sur Moodle. Les tableaux de synthèse précédents concernent cinq systèmes entraînés sur A. Les tailles sont en MiB (octets divisés par 1 048 576), les temps d’entraînement sont mesurés sur Tesla T4. Le prototype antérieur sur la petite base est conservé séparément.')
    heading('Données et protocole expérimental')
    para('Les ensembles ont chacun 1 500 images. A, B et C sont équilibrés ; D contient 92 % de no_fire. B et C partagent 1 000 SHA identiques, et des recouvrements existent entre toutes les paires. Le test a 226 images : 18 fire, 126 no_fire et 82 start_fire. Aucun SHA identique n’y a été retrouvé avec A–D ; les groupes visuels proches sont néanmoins exclus de l’entraînement.')
    grid(['Base','Train fire','Train no_fire','Train start_fire','Macro-F1 val'],[(b,*[read(STUDY/'protocol.json')['bases'][b]['train_counts'][c] for c in ['fire','no_fire','start_fire']],f"{-sum(-m['f1'] for m in read(STUDY/'bases'/f'resnet18-{b}'/'validation/metrics.json')['per_class'].values())/3:.2%}") for b in 'ABCD'],[.6,1.2,1.5,1.7,1.5])
    para('La validation commune de 300 images est équilibrée, dédupliquée par SHA et isolée globalement par dHash (distance au plus quatre) avant entraînement. Identifiant : 8a134ac47d48… ; manifeste A : 557de188c66a… . Les identifiants complets et chemins figurent dans les manifestes joints. Une graine unique (42) est utilisée. Les sources vidéo ne sont pas connues : cette heuristique ne garantit pas leur indépendance. La validation provient de l’union A–D et ne simule pas une source de déploiement entièrement nouvelle.')
    para('Les planches d’exemples montrent notamment des flammes plus ou moins petites, du brouillard ou des panaches ambigus et des scènes sans feu avec des couleurs chaudes. De petits rectangles blancs apparaissent dans les exemples start_fire de B : leur usage par le modèle n’est pas démontré. Les labels sont conservés sans correction automatique. L’analyse détaillée et les résolutions sont dans DONNEES.md.')
    heading('Influence des réglages et sélection')
    opt=[]
    for tag in ['A','lr-low','lr-high','finetune']:
        run=STUDY/('architectures' if tag=='A' else 'optimization')/f'convnextv2_tiny-{tag}'
        s=read(run/'summary.json');c=read(run/'config.json');v=s['validation']
        opt.append((tag,c['lr'],c['batch_size'],'gelé' if c['freeze_backbone'] else 'entier',s['best_epoch']+1,f"{v['macro_f1']:.6%}",f"{v['loss']:.4f}"))
    grid(['Essai','LR','Batch','Backbone','Époque','Macro-F1','Perte'],opt,[1.2,1.0,.6,1.0,.65,1.45,1.05])
    para('Les deux LR élevés sont quasiment ex æquo ; le critère fixé conserve le macro-F1 légèrement supérieur de LR 0,001, même si LR 0,003 a une perte marginalement plus faible. Une graine et 300 images ne permettent pas de conclure à une différence robuste. Le LR faible reste en amélioration à la limite de dix époques ; son budget peut être insuffisant. Le fine-tuning complet ne gagne pas ici, sans prouver qu’il serait inutile avec un autre budget. Adam et le dropout supplémentaire nul restent fixes : aucune conclusion comparative sur ces choix n’est possible.')
    para('EfficientNetV2-S présente une perte élevée dès la première époque (8,90), puis croissante malgré l’amélioration de l’accuracy. Le checkpoint à l’époque 1 est conservé selon la perte. Les valeurs après rechargement concordent avec celles du trainer : cet écart n’est pas un défaut constaté de l’export. La taille 224 diffère de l’évaluation officielle 384 de ces poids ; le recadrage d’entraînement peut aussi supprimer de petits feux. Ces facteurs limitent l’interprétation, sans expliquer causalement l’instabilité de ce run.')
    figure(STUDY/'architectures/convnextv2_tiny-A/curves.png','Courbes du modèle retenu ; pertes et accuracy d’entraînement sur images augmentées, validation déterministe. Le checkpoint est sélectionné par perte de validation.')
    heading('Test local et généralisation')
    para('La sélection finale est enregistrée avant le test de cette étude. Le test avait cependant déjà servi à évaluer le prototype sur la petite base : il ne constitue plus une première estimation aveugle. ViT atteint 77,43 % d’accuracy de test, contre 76,11 % pour le modèle sélectionné ; ce classement ne modifie pas rétroactivement la sélection sur validation.')
    grid(['Classe','Précision','Rappel','F1','Support'],[(c,f"{m['precision']:.2%}",f"{m['recall']:.2%}",f"{m['f1']:.2%}",m['support']) for c,m in test['per_class'].items()],[1.65,1.5,1.4,1.4,1.45])
    figure(STUDY/'final/test/confusion.png','Matrice du modèle final sur le test : 172 décisions correctes sur 226. Macro-F1 67,59 %, balanced accuracy 72,36 %. Les erreurs et la distribution différente rendent l’accuracy seule insuffisante.',width=4.5)
    para('Les 36 prédictions fire n’en contiennent que 12 étiquetées fire : la précision feu est de 33,33 %. Six des 18 feux et 27 des 82 start_fire sont manqués comme classe exacte. L’écart avec la validation invite à renforcer les sources, les scènes difficiles et la qualité des annotations plutôt qu’à interpréter les 95 % de validation comme une fiabilité opérationnelle.')
    heading('Application aux vidéos')
    grid(['Vidéo','Images','FPS source','FPS global','Transitions'],[(p.stem.replace('_annotee',''),v['frames'],f"{v['input_fps']:.2f}",f"{v['processing_fps']:.2f}",v['prediction_changes']) for p in sorted((ROOT/'results/video-final-convnextv2').glob('*.json')) for v in [read(p)]],[2.8,.7,1.2,1.25,1.45])
    para('Les vidéos annotées sont dans runs/video-final-convnextv2. Les nombres d’images écrites sont vérifiés. Seule la première séquence tient sa cadence native sur Apple MPS. La première contient toujours la prédiction start_fire malgré des flammes visibles ; la deuxième alterne entre 67 fire et 320 start_fire ; la troisième compte 533 start_fire et 68 no_fire malgré l’absence de combustion discernable aux instants inspectés. Les 25 et 30 transitions des deux dernières révèlent une instabilité temporelle. Aucun lissage n’est appliqué.')
    para('Les FPS globaux incluent lecture, prétraitement, inférence, annotation et écriture, après échauffement. Ils ne sont pas comparables au forward seul de 46 à 50 FPS. Six instants par vidéo ont fait l’objet d’une lecture visuelle assistée ; aucune accuracy vidéo n’est revendiquée sans annotation indépendante et exhaustive. Les nuages, l’éclairage et le terrain dégradé sont des difficultés à explorer.')
    figure(ROOT/'results/video-final-convnextv2/8934-215871562_medium_annotee_echantillons.jpg','Six instants de la troisième vidéo et prédictions du modèle final : aucune fumée discernable sur ces images, malgré une majorité de prédictions start_fire.',width=6.5)
    heading('Explicabilité des décisions')
    para('Grad-CAM utilise les gradients du logit prédit sur la dernière convolution. Les douze exemples sont répartis en deux succès et deux erreurs de chaque classe réelle ; ils ne représentent pas leur fréquence dans le test. Aucune carte n’est nulle. Les images sont exclues de l’entraînement. Les cartes interpolées montrent des contributions relatives et ne constituent ni des contours d’objets ni une preuve causale. Les scores softmax ne sont pas calibrés.')
    captions={
      '000_fire_error.png':'Label fire, prédiction no_fire à 98,8 %. La carte souligne forêt et ciel ; les flammes ne sont pas discernables à cette résolution, ce qui invite aussi à examiner le label.',
      '002_fire_correct.png':'Fire correct à 92,7 %. La carte recouvre une partie lumineuse du panache, mais aussi l’eau au premier plan ; un succès peut utiliser du contexte.',
      '004_no_fire_error.png':'No_fire prédit fire à 47,2 %. La carte souligne le panneau coloré d’une chambre, compatible avec un indice parasite de texture ou de couleur.',
      '006_no_fire_correct.png':'No_fire correct à 99,7 %. Les rochers et la végétation contribuent à la décision ; la carte ne prouve pas l’absence de feu dans toute la scène.',
      '008_start_fire_error.png':'Start_fire prédit no_fire à 91,8 %. Les arbres du premier plan sont saillants, tandis que le voile supérieur est peu souligné.',
      '011_start_fire_correct.png':'Start_fire correct à 98,2 %. La carte recouvre une partie du panache sans en délimiter le contour. Les douze commentaires figurent dans XAI_FINAL.md.'}
    for name,caption in captions.items():figure(STUDY/'final/xai'/name,caption)
    heading('Descriptions par Qwen3 VL')
    para('Qwen3-VL-4B-Instruct, sans réentraînement, décrit trois extraits de huit secondes à partir de 3 s, préparés en 640 × 360. Six, huit et six images horodatées sont fournies, sans audio. Un prompt fixe demande flammes, fumée, contexte et évolution temporelle en signalant les incertitudes. La génération gloutonne utilise FP16 sur T4 et un plafond de 768 tokens ; les trois sorties atteignent naturellement EOS. Révision des poids : ebb281ec70b05090aa6165b016eac8ec08e71b17.')
    grid(['Extrait','Images','Tokens','Génération s'],[(Path(r['source']).stem,r['sampling']['n_frames'],r['generated_tokens'],f"{r['generation_seconds']:.2f}") for r in read(ROOT/'results/vlm/complet_768/results.json')],[3.6,1.0,1.1,1.75])
    para('Le chargement partagé dure 44,90 s, hors téléchargement. Les durées du tableau excluent lecture, prétraitement, chargement et écriture ; elles ne mesurent pas un traitement vidéo en temps réel. Une première passe à 256 tokens a tronqué la première description. La précision a aussi changé entre les deux passes (BF16 émulé puis FP16), ce qui empêche d’attribuer les différences au seul plafond de tokens.')
    para('Le premier extrait est décrit avec flammes et fumée, correctement visibles ; les éoliennes et étincelles ne sont pas confirmées, et l’évolution temporelle comporte des contradictions. Le deuxième décrit un panache sans flammes distinctes ; les bâtiments et la vitesse de la fumée ne sont pas établis. Le troisième indique sans feu ni fumée, conformément aux images examinées, mais ajoute un bâtiment et des causes passées non vérifiés et néglige le mouvement de caméra. Le modèle final CNN donne au contraire de nombreuses alertes fumée sur cette troisième vidéo.')
    para('Ces trois cas montrent l’intérêt d’une description plus riche et le risque d’hallucinations. Ils ne permettent pas de mesurer une accuracy VLM ou sa supériorité sur le CNN. L’absence de phénomène sur quelques images ne prouve pas son absence dans toute la vidéo. Les descriptions complètes, prompts et hashes sont joints ; la lecture qualitative est assistée par IA et reste distincte d’une annotation humaine indépendante.')
    heading('Reproductibilité et remise')
    para('Le manuel détaille installation, téléchargement des données, rechargement, prédiction image, vidéo, XAI et reproduction des expériences. Les 300 décisions de validation ont été reproduites à l’identique en local après rechargement MPS ; les pertes ne diffèrent que numériquement. Six tests d’intégration sont passés. Les poids sélectionnés ont le SHA256 c326131a8e16515eb3eb144c78bac5bbb39d0b0be823b658dd8f2b1b5d2887b6. Les versions de Colab sont conservées dans pip-freeze.txt et les artefacts incluent classe, prétraitement et manifeste.')
    para('Le CSV contient 400 identifiants uniques : 143 fire, 143 no_fire et 114 start_fire. Soumis le 27 novembre 2026 sous C-Pixel : score public 0,810, rang provisoire 24/24. Le public utilise environ 50 % du test du challenge ; le score privé reste inconnu. La remise Moodle du 29 novembre 2026 à 00 h 05 reste à effectuer après affectation à un groupe, avec rapport relu, code, manuel, poids, données et vidéos ou leurs accès. Aucun changement d’accès public aux fichiers n’a été réalisé.')
    heading('Amélioration du challenge par ensemble')
    para('Après le premier dépôt, six moyennes de probabilités sont comparées sur la validation commune. ConvNeXt V2 sur A, ViT sur A et ResNet18 sur B et C, à poids égaux, atteignent 98,34 % de macro-F1 (295/300 images). Les quatre rechargements reproduisent chacun les 300 décisions archivées. Le second CSV obtient 0,880 et le rang provisoire 23/24 sur Kaggle le 27 novembre à 23 h 33, contre 0,810 et 24/24 initialement. Le score privé reste inconnu. Cette exploration réutilise la validation après consultation du premier score public : le gain n’est pas une estimation indépendante. Vidéos et Grad-CAM restent ceux du CNN seul. Les quatre poids, le script, les six comparaisons et les vérifications sont joints ; voir ENSEMBLE.md.')
    heading('Références')
    for text in ['Protocole et canevas du Défi 1 UMONS 2026–2027, copies originales jointes dans references/.',
      'Woo et al. ConvNeXt V2, CVPR 2023 : https://arxiv.org/abs/2301.00808 ; poids timm : https://huggingface.co/timm/convnextv2_tiny.fcmae_ft_in1k',
      'Selvaraju et al. Grad-CAM : https://arxiv.org/abs/1610.02391',
      'Torchvision, poids et prétraitements : https://docs.pytorch.org/vision/stable/models.html',
      'Qwen3-VL-4B-Instruct : https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct',
      'Challenge Kaggle : https://www.kaggle.com/competitions/hands-on-ai-umons-2026-2027']:
        para(text)
    annex_path=QA/'annex-components.docx';annex.save(annex_path)
    # Copier les composants uniquement ; les styles et parties source restent inchangés.
    rels=E.fromstring(parts['word/_rels/document.xml.rels']);ct=E.fromstring(parts['[Content_Types].xml'])
    ids={x.get('Id') for x in rels};next_id=100
    with ZipFile(annex_path) as z:
        ar=E.fromstring(z.read('word/_rels/document.xml.rels'));mapping={}
        for rel in ar:
            if not rel.get('Type','').endswith('/image'):continue
            while f'rId{next_id}' in ids:next_id+=1
            new_id=f'rId{next_id}';ids.add(new_id);next_id+=1
            target='media/defi1-'+Path(rel.get('Target')).name
            parts['word/'+target]=z.read('word/'+rel.get('Target'))
            mapping[rel.get('Id')]=new_id
            new=deepcopy(rel);new.set('Id',new_id);new.set('Target',target);rels.append(new)
            ext=Path(target).suffix[1:]
            if not any(x.get('Extension')==ext for x in ct):
                x=E.SubElement(ct,'{http://schemas.openxmlformats.org/package/2006/content-types}Default');x.set('Extension',ext);x.set('ContentType','image/png' if ext=='png' else 'image/jpeg')
        at=E.fromstring(z.read('word/document.xml'))
        # Début d'annexes sur une nouvelle page, même section et même géométrie.
        page=E.Element(W+'p');run=E.SubElement(page,W+'r');br=E.SubElement(run,W+'br');br.set(W+'type','page');body.insert(len(body)-1,page)
        for child in at.find('w:body',NS):
            if child.tag==W+'sectPr':continue
            node=deepcopy(child)
            for element in node.iter():
                for attr,value in list(element.attrib.items()):
                    if attr.startswith(R) and value in mapping:element.set(attr,mapping[value])
            body.insert(len(body)-1,node)
    for name,node in [('word/document.xml',tree),('word/_rels/document.xml.rels',rels),('[Content_Types].xml',ct)]:
        parts[name]=E.tostring(node,xml_declaration=True,encoding='UTF-8',standalone=True)
    settings=E.fromstring(parts['word/settings.xml'])
    update=settings.find('w:updateFields',NS)
    if update is None: update=E.SubElement(settings,W+'updateFields')
    update.set(W+'val','true')
    parts['word/settings.xml']=E.tostring(settings,xml_declaration=True,encoding='UTF-8',standalone=True)
    output=ROOT/'rapport/Rapport_Defi1_Theau_Pauwels.docx'
    with ZipFile(output,'w',ZIP_DEFLATED) as z:
        for name,value in parts.items():z.writestr(name,value)
    with ZipFile(ref) as z:
        changed=[n for n in z.namelist() if z.read(n)!=parts[n]]
    assert set(changed)=={'word/document.xml','word/_rels/document.xml.rels','[Content_Types].xml','word/settings.xml'},changed
    (QA/'package-verification.json').write_text(json.dumps({'changed_parts':changed,'reference_sha256':hashlib.sha256(ref.read_bytes()).hexdigest(),'preserved_source_controls':6},indent=2))
    print(output)


if __name__=='__main__':main()
