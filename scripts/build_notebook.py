import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'notebook' / 'galerie_poissons.ipynb'

CELLS = [
('md', '''# Galerie de poissons en langage naturel
Projet NLP & Computer Vision : retrouver des photos de poissons en tapant une phrase (nom commun, nom scientifique, genre, famille, couleurs, description, critères de fiche, négation, fautes de frappe).

**Approche** : modèle texte-image pré-entraîné **SigLIP 2** (Google, multilingue) affiné par **LoRA** sur 30 espèces, avec des textes générés automatiquement (fiches Aquarius + descriptions détaillées produites par le modèle open source **Qwen2.5-VL**). La recherche finale est **hybride** : similarité visuelle + correspondance des noms + critères extraits de la requête.

Exécution : Colab, GPU T4 gratuit (*Exécution → Modifier le type d'exécution → T4 GPU*). Le code et les images sont récupérés en clonant le dépôt GitHub. Dépôt privé : ajouter un secret Colab `GITHUB_TOKEN` (icône 🔑), ou envoyer `photo_ai_colab.zip` quand la première cellule le demande. Sans GPU disponible, le notebook tourne aussi sur CPU (sans les descriptions Qwen).'''),

('md', '## 0. Installation'),
('code', '''!pip -q install "transformers==5.26.0" "peft==0.22.0" "gradio==6.33.0" accelerate scikit-learn'''),
('code', '''import os, sys, json, zipfile, random, subprocess
from pathlib import Path

REPO = 'https://github.com/TheGreatArthur/photo_ai.git'
USE_DRIVE = False

IN_COLAB = 'google.colab' in sys.modules
if IN_COLAB:
    ROOT = Path('/content/photo_ai')
    if not (ROOT / 'fishsearch').exists():
        token = None
        try:
            from google.colab import userdata
            token = userdata.get('GITHUB_TOKEN')
        except Exception:
            pass
        url = REPO.replace('https://', f'https://{token}@') if token else REPO
        cloned = subprocess.run(['git', 'clone', '-q', '--depth', '1', url, str(ROOT)], env={**os.environ, 'GIT_TERMINAL_PROMPT': '0'}).returncode == 0
        if not cloned:
            from google.colab import files
            print('Clone GitHub impossible (dépôt privé sans jeton GITHUB_TOKEN) : sélectionnez photo_ai_colab.zip')
            uploaded = files.upload()
            zipfile.ZipFile(next(iter(uploaded))).extractall(ROOT)
    if USE_DRIVE:
        from google.colab import drive
        drive.mount('/content/drive')
        OUT = Path('/content/drive/MyDrive/photo_ai_outputs')
    else:
        OUT = Path('/content/photo_ai_outputs')
else:
    ROOT = Path.cwd().parent
    OUT = ROOT / 'models'
OUT.mkdir(parents=True, exist_ok=True)
DATA = ROOT / 'data'
sys.path.insert(0, str(ROOT))
print('données :', DATA, '| sorties :', OUT)'''),
('code', '''SEED = 0
EPOCHS = 12
BATCH_SIZE = 32
LR = 2e-4
LORA_RANK = 16
MAX_STEPS = None
PATIENCE = 3
MAX_MINUTES = 20
GENERATE_DESCRIPTIONS = True
DESCRIPTION_BATCH = 8'''),
('code', '''import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from PIL import Image
from tqdm.auto import tqdm

from fishsearch import load_species, gallery, split, load_extra, CaptionPool, Encoder, SearchEngine, parse, build_queries, evaluate, MODEL_ID, pick_device

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
DEVICE = pick_device()
print('device :', DEVICE, '| modèle :', MODEL_ID)
if DEVICE == 'cpu':
    print('Pas de GPU : les descriptions Qwen2.5-VL sont sautées et l\\'entraînement sera plus lent (≈ 15 min).')'''),

('md', '## 1. Les données\n30 espèces variées tirées au hasard dans la base Aquarius (une par famille, en commençant par le cardinalis), 3 photos chacune, plus des photos iNaturalist sous licence libre.'),
('code', '''species = load_species(DATA)
extra = load_extra(DATA)
table = pd.DataFrame([{
    'nom commun': s['nom_commun']['fr'], 'english': s['nom_commun']['en'], 'nom scientifique': s['nom_scientifique'],
    'genre': s['genre'], 'famille': s['famille'], 'zone': s['zone_geo'], 'taille (cm)': s['taille_cm'],
    'régime': s['regime'], 'comportement': s['comportement'], 'photos supp.': len(extra.get(s['slug'], [])),
} for s in species])
print(len(species), 'espèces |', sum(len(s['photos']) for s in species), 'photos Aquarius |', table['photos supp.'].sum(), 'photos supplémentaires (iNaturalist + Wikimedia)')
table'''),
('code', '''fig, axes = plt.subplots(5, 6, figsize=(18, 12))
for ax, s in zip(axes.ravel(), species):
    ax.imshow(Image.open(DATA / 'images' / s['photos'][0]['fichier']))
    ax.set_title(f"{s['nom_commun']['fr']}\\n{s['nom_scientifique']}", fontsize=8)
    ax.axis('off')
plt.tight_layout()'''),

('md', '## 2. Découpage entraînement / validation / test\n- **Test** : 1 photo Aquarius par espèce, jamais vue pendant l\'entraînement.\n- **Validation** : 1 photo supplémentaire (iNaturalist ou Wikimedia) par espèce (quand il y en a au moins 3) pour choisir la meilleure époque.\n- **Entraînement** : le reste (2 photos Aquarius + photos supplémentaires).'),
('code', '''train, test = split(species, DATA, seed=SEED)
val, seen = [], set()
counts = {i: sum(p.species == i and p.source == 'extra' for p in train) for i in range(len(species))}
for p in train:
    if p.source == 'extra' and counts[p.species] >= 3 and p.species not in seen:
        val.append(p); seen.add(p.species)
train = [p for p in train if p not in val]
print(f'entraînement : {len(train)} photos | validation : {len(val)} | test : {len(test)}')'''),

('md', '## 3. Descriptions détaillées des 90 photos (Qwen2.5-VL, open source)\nUn modèle vision-langage décrit chaque photo (couleurs, motifs, forme). Personne n\'écrit de description à la main : ces textes servent à apprendre au modèle à relier une description à une photo. Environ 10 minutes sur T4 ; résultat sauvé dans `descriptions_vlm.json` (relu depuis `data/` s\'il y est déjà).'),
('code', '''from fishsearch.captions import VLM_MODEL, VLM_PROMPT

desc_path = OUT / 'descriptions_vlm.json'
if not desc_path.exists() and (DATA / 'descriptions_vlm.json').exists():
    desc_path.write_text((DATA / 'descriptions_vlm.json').read_text())
descriptions = json.loads(desc_path.read_text()) if desc_path.exists() else {}
todo = [p for p in gallery(species, DATA) if p.fichier not in descriptions]

if GENERATE_DESCRIPTIONS and todo and torch.cuda.is_available():
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor as VLProcessor
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(VLM_MODEL, dtype=dtype, device_map='cuda')
    visual = getattr(vlm, 'visual', None) or vlm.model.visual
    if dtype == torch.float16:
        visual.to(torch.float32)
    vlp = VLProcessor.from_pretrained(VLM_MODEL)
    vlp.tokenizer.padding_side = 'left'
    prompt = vlp.apply_chat_template([{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': VLM_PROMPT}]}], add_generation_prompt=True)

    def describe(chunk):
        images = [Image.open(p.path).convert('RGB') for p in chunk]
        inputs = vlp(text=[prompt] * len(chunk), images=images, return_tensors='pt', padding=True).to('cuda')
        with torch.no_grad():
            out = vlm.generate(**inputs, max_new_tokens=220, do_sample=False, repetition_penalty=1.05)
        return vlp.batch_decode(out[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)

    for i in tqdm(range(0, len(todo), DESCRIPTION_BATCH)):
        chunk = todo[i:i + DESCRIPTION_BATCH]
        try:
            texts = describe(chunk)
        except RuntimeError as e:
            if next(visual.parameters()).dtype != torch.float32:
                raise
            print('encodeur visuel en float32 refusé, passage en float16 :', str(e)[:120])
            visual.to(torch.float16)
            texts = describe(chunk)
        for p, text in zip(chunk, texts):
            if sum(c.isalpha() for c in text) > 40:
                descriptions[p.fichier] = text.strip()
            else:
                print('description vide ou illisible pour', p.fichier, repr(text[:60]))
        desc_path.write_text(json.dumps(descriptions, ensure_ascii=False, indent=2))
    del vlm, visual
    torch.cuda.empty_cache()
print(len(descriptions), 'descriptions disponibles')'''),
('code', '''examples = [p for p in gallery(species, DATA) if p.fichier in descriptions][::15][:6]
if examples:
    fig, axes = plt.subplots(len(examples), 1, figsize=(14, 4 * len(examples)))
    for ax, p in zip(np.atleast_1d(axes), examples):
        ax.imshow(Image.open(p.path)); ax.axis('off')
        ax.set_title(species[p.species]['nom_commun']['fr'], fontsize=11, loc='left')
        ax.text(1.02, 0.5, descriptions[p.fichier], transform=ax.transAxes, fontsize=9, va='center', wrap=True)
    plt.tight_layout()'''),
('code', '''pd.set_option('display.max_colwidth', None)
pd.DataFrame([{'espèce': species[p.species]['nom_commun']['fr'], 'photo': p.fichier, 'description': descriptions.get(p.fichier)} for p in gallery(species, DATA)])'''),

('md', '## 4. Les textes d\'entraînement\nPour chaque photo, on tire au hasard un texte parmi 3 sources générées automatiquement : la **fiche** (noms FR/EN, nom scientifique, genre, famille, zone), les phrases **visuelles du profil** Aquarius, et la **description** Qwen2.5-VL de la photo.'),
('code', '''pool = CaptionPool(species, descriptions, seed=SEED)
p = train[0]
for kind, texts in pool.options(p.species, p.fichier).items():
    print(f'--- {kind} ({len(texts)})')
    for t in texts[:5]:
        print('  ', t)'''),

('md', '## 5. Référence : SigLIP 2 sans entraînement (zero-shot)'),
('code', '''from transformers import AutoModel, AutoProcessor
processor = AutoProcessor.from_pretrained(MODEL_ID)
model = AutoModel.from_pretrained(MODEL_ID).to(DEVICE)
base = Encoder(model.eval(), processor)
queries = build_queries(species, descriptions, test, seed=SEED)
print({k: len(v) for k, v in queries.items()})

def report(encoder, label):
    engine = SearchEngine(species, encoder, test)
    rows = []
    for mode in ('visuel', 'hybride'):
        for name, m in evaluate(engine, queries, mode=mode).items():
            rows.append({'modèle': label, 'mode': mode, 'requêtes': name, **m})
    return pd.DataFrame(rows)

results_base = report(base, 'SigLIP 2 de base')
results_base.pivot_table(index='requêtes', columns='mode', values=['R@1', 'R@5']).round(2)'''),

('md', '## 6. Fine-tuning LoRA\nOn gèle SigLIP 2 et on n\'entraîne que de petites matrices LoRA dans les couches d\'attention des deux encodeurs (image et texte). Perte **sigmoïde** de SigLIP : chaque paire (photo, texte) du lot est classée « même espèce » ou non, ce qui gère naturellement plusieurs photos d\'une même espèce dans un lot.'),
('code', '''from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from fishsearch.model import tokenize, features

mean, std = processor.image_processor.image_mean, processor.image_processor.image_std
augment = T.Compose([
    T.RandomResizedCrop(224, scale=(0.5, 1.0), ratio=(0.75, 1.33)),
    T.RandomHorizontalFlip(),
    T.ColorJitter(brightness=0.2, contrast=0.2),
    T.ToTensor(),
    T.Normalize(mean, std),
])

class FishPairs(Dataset):
    def __init__(self, photos, pool):
        self.photos, self.pool = photos, pool
    def __len__(self):
        return len(self.photos)
    def __getitem__(self, i):
        p = self.photos[i]
        return augment(Image.open(p.path).convert('RGB')), self.pool.sample(p.species, p.fichier), p.species

def collate(batch):
    images, texts, labels = zip(*batch)
    return torch.stack(images), list(texts), torch.tensor(labels)

loader = DataLoader(FishPairs(train, pool), batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate, num_workers=2 if IN_COLAB else 0, drop_last=True)'''),
('md', '### Exemple d\'entraînement : un lot de paires (photo, texte)'),
('code', '''images, texts, labels = next(iter(loader))
fig, axes = plt.subplots(2, 4, figsize=(18, 9))
for ax, img, text, label in zip(axes.ravel(), images, texts, labels):
    ax.imshow((img.permute(1, 2, 0) * torch.tensor(std) + torch.tensor(mean)).clamp(0, 1))
    ax.set_title(f"{species[label]['nom_commun']['fr']}\\n« {text[:90]}{'…' if len(text) > 90 else ''} »", fontsize=8, wrap=True)
    ax.axis('off')
plt.tight_layout()'''),
('code', '''def sigmoid_loss(model, images, texts, labels):
    tokens = tokenize(processor, texts)
    img = torch.nn.functional.normalize(features(model.get_image_features(pixel_values=images.to(DEVICE))), dim=-1)
    txt = torch.nn.functional.normalize(features(model.get_text_features(input_ids=tokens['input_ids'].to(DEVICE))), dim=-1)
    logits = img @ txt.T * model.logit_scale.exp() + model.logit_bias
    target = 2 * (labels[:, None] == labels[None, :]).float().to(DEVICE) - 1
    return -torch.nn.functional.logsigmoid(target * logits).sum() / len(labels), logits

with torch.no_grad():
    loss, logits = sigmoid_loss(model, images[:8], texts[:8], labels[:8])
plt.figure(figsize=(6, 5))
plt.imshow(torch.sigmoid(logits).float().cpu(), vmin=0, vmax=1, cmap='viridis')
plt.colorbar(label='P(même espèce)'); plt.xlabel('textes'); plt.ylabel('photos')
plt.title(f'Avant entraînement : perte = {loss.item():.2f}')'''),
('code', '''import time
from peft import LoraConfig, get_peft_model

model = get_peft_model(model, LoraConfig(r=LORA_RANK, lora_alpha=2 * LORA_RANK, lora_dropout=0.1, target_modules=['q_proj', 'v_proj']))
model.print_trainable_parameters()

def val_accuracy():
    model.eval()
    enc = Encoder(model, processor)
    txt = enc.encode_texts([f"une photo de {s['nom_commun']['fr']}" for s in species])
    img = enc.encode_images([p.path for p in val])
    model.train()
    return float(np.mean((img @ txt.T).argmax(1) == np.array([p.species for p in val])))

steps = EPOCHS * len(loader) if MAX_STEPS is None else MAX_STEPS
optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.01)
scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=LR, total_steps=steps, pct_start=0.1)
scaler = torch.amp.GradScaler(enabled=DEVICE == 'cuda')
history, val_history, best, step, stale = [], [], (-1, None), 0, 0
if DEVICE == 'cpu':
    print('Attention : pas de GPU, chaque époque prend plusieurs minutes (Exécution → Modifier le type d\\'exécution → T4 GPU)')
print('validation avant :', val_accuracy())
start = time.time()

model.train()
for epoch in range(EPOCHS):
    for images, texts, labels in tqdm(loader, desc=f'époque {epoch + 1}/{EPOCHS}', leave=False):
        with torch.autocast('cuda', dtype=torch.float16, enabled=DEVICE == 'cuda'):
            loss, _ = sigmoid_loss(model, images, texts, labels)
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer); scaler.update(); scheduler.step()
        history.append(loss.item()); step += 1
        if step >= steps:
            break
    acc = val_accuracy()
    val_history.append(acc)
    stale = 0 if acc > best[0] else stale + 1
    if acc >= best[0]:
        best = (acc, {k: v.detach().clone() for k, v in model.state_dict().items() if 'lora' in k})
    minutes = (time.time() - start) / 60
    print(f'époque {epoch + 1} : perte {np.mean(history[-len(loader):]):.3f} | validation R@1 {acc:.2f} | {minutes:.1f} min')
    if stale >= PATIENCE:
        print(f'early stopping : pas de progrès depuis {PATIENCE} époques')
        break
    if minutes > MAX_MINUTES:
        print(f'arrêt : limite de {MAX_MINUTES} minutes atteinte')
        break
    if step >= steps:
        break

model.load_state_dict(best[1], strict=False)
model.eval()
model.save_pretrained(OUT / 'lora')
print('meilleure validation :', best[0], '→ adaptateur LoRA sauvegardé dans', OUT / 'lora')'''),
('code', '''fig, (a, b) = plt.subplots(1, 2, figsize=(14, 4))
a.plot(history, alpha=.4); a.plot(pd.Series(history).rolling(10, min_periods=1).mean()); a.set_title('perte (par lot)'); a.set_xlabel('pas')
b.plot(range(1, len(val_history) + 1), val_history, marker='o'); b.set_title('validation R@1 (photo → nom)'); b.set_xlabel('époque')'''),

('md', '## 7. Évaluation sur les photos de test : avant / après'),
('code', '''tuned = Encoder(model, processor)
results_tuned = report(tuned, 'SigLIP 2 + LoRA')
results = pd.concat([results_base, results_tuned])
summary = results.pivot_table(index='requêtes', columns=['modèle', 'mode'], values='R@1').round(2)
summary'''),
('code', '''results.pivot_table(index='requêtes', columns=['modèle', 'mode'], values=['R@5', 'MRR']).round(2)'''),
('code', '''summary.plot.barh(figsize=(12, 7)); plt.xlabel('Recall@1'); plt.title('Recall@1 par type de requête'); plt.tight_layout()
(OUT / 'metrics.json').write_text(results.to_json(orient='records', force_ascii=False, indent=1))'''),
('code', '''engine_base, engine_tuned = SearchEngine(species, base_encoder := Encoder(AutoModel.from_pretrained(MODEL_ID).to(DEVICE).eval(), processor), test), SearchEngine(species, tuned, test)
for q in ['cardinalis', 'poisson jaune vif', 'poisson transparent', 'combattant', 'poisson noir avec la queue rouge', 'pleco']:
    b = [species[i]['nom_commun']['fr'] for i in engine_base.rank(q, 'visuel')[:3]]
    t = [species[i]['nom_commun']['fr'] for i in engine_tuned.rank(q, 'visuel')[:3]]
    h = [species[i]['nom_commun']['fr'] for i in engine_tuned.rank(q, 'hybride')[:3]]
    print(f'{q:<34} base visuel : {b}\\n{"":<34} LoRA visuel : {t}\\n{"":<34} LoRA hybride : {h}\\n')
del base_encoder, engine_base'''),

('md', '## 8. Comprendre la requête (partie NLP)\nAvant la recherche, la requête est analysée : négation (*pas, sans, not…*), critères de fiche (zone, taille, régime, comportement, maintenance, statut UICN), noms (correspondance approximative tolérante aux fautes) et texte visuel restant envoyé à SigLIP.'),
('code', '''for q in ["petit poisson d'Amazonie pas agressif", 'poisson rouge mais pas bleu', 'grand poisson herbivore', 'coridoras', 'a peaceful yellow fish from Africa', 'poisson de moins de 4 cm qui vit en banc']:
    print(q, '→', parse(q).summary())'''),

('md', '## 9. Démo Gradio\nGalerie complète (90 photos), une fiche par espèce, recherche par texte ou par image.'),
('code', '''from fishsearch.ui import build_demo
from fishsearch import gallery as full_gallery
engine = SearchEngine(species, tuned, full_gallery(species, DATA))
demo = build_demo(engine, DATA)
demo.launch(share=IN_COLAB, debug=False)'''),

('md', '## 10. Export pour le site local\nTélécharger `photo_ai_model.zip` puis le dézipper dans le dossier `models/` du projet. Pour ne pas regénérer les descriptions la prochaine fois, copier `descriptions_vlm.json` dans `data/` et le pousser sur GitHub.'),
('code', '''import shutil
archive = shutil.make_archive(str(ROOT / 'photo_ai_model'), 'zip', root_dir=OUT, base_dir='.')
print(archive)
if IN_COLAB:
    from google.colab import files
    files.download(archive)'''),
]


def source(text: str) -> list[str]:
    lines = text.split('\n')
    return [l + '\n' for l in lines[:-1]] + [lines[-1]]


def main() -> None:
    nb = {
        'cells': [
            {'cell_type': 'markdown', 'metadata': {}, 'source': source(text)} if kind == 'md' else
            {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': source(text)}
            for kind, text in CELLS
        ],
        'metadata': {
            'accelerator': 'GPU',
            'colab': {'provenance': [], 'gpuType': 'T4'},
            'kernelspec': {'display_name': 'Python 3', 'name': 'python3'},
            'language_info': {'name': 'python'},
        },
        'nbformat': 4,
        'nbformat_minor': 0,
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding='utf-8')
    print(OUT)


if __name__ == '__main__':
    main()
