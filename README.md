# Galerie de poissons en langage naturel

Projet NLP & Computer Vision : retrouver des photos de poissons en tapant une phrase en français ou en anglais.
On peut chercher par nom commun, nom scientifique, genre, famille, couleurs, description ou critères de fiche
(« poisson d'Afrique pas agressif »), avec la négation et les fautes de frappe.

- **Données** : 30 espèces tirées de la base Aquarius, avec 3 photos chacune (90 photos), plus 116 photos iNaturalist sous licence libre.
- **Modèle** : SigLIP 2 (`google/siglip2-base-patch16-224`, multilingue), affiné par LoRA sur des paires photo + texte générées automatiquement :
  - les fiches (noms, genre, famille, zone) ;
  - les phrases visuelles des profils Aquarius ;
  - des descriptions détaillées produites par Qwen2.5-VL-3B (open source).
- **Recherche hybride** : similarité visuelle SigLIP, noms en correspondance approximative, et critères de fiche extraits de la requête (zone, taille, régime, comportement, maintenance, UICN, négation).

## Arborescence

| Chemin | Rôle |
| --- | --- |
| `data/` | `species.json` (fiches), `images/` (90 photos Aquarius en 512 px), `extra/` et `extra.json` (photos iNaturalist et leurs crédits) |
| `fishsearch/` | Bibliothèque commune au notebook et au site : données, textes d'entraînement, modèle, moteur hybride, évaluation, interface Gradio |
| `notebook/galerie_poissons.ipynb` | Notebook Colab : descriptions Qwen2.5-VL, modèle de base, fine-tuning LoRA, évaluation, démo Gradio, export |
| `backend/app.py` | API FastAPI (`/api/search`, `/api/search-image`, `/api/species`) |
| `frontend/` | Page HTML/JS du site local |
| `scripts/` | Préparation des données, génération du notebook, zip pour Colab |
| `models/` | Résultats de Colab : `lora/` (adaptateur), `descriptions_vlm.json`, `metrics.json` |

## 1. Entraîner sur Google Colab

1. Déposer `photo_ai_colab.zip` à la racine de **Mon Drive**.
2. Ouvrir `notebook/galerie_poissons.ipynb` dans Colab (*Fichier → Importer un notebook*).
3. Choisir *Exécution → Modifier le type d'exécution → T4 GPU*, puis *Exécution → Tout exécuter*.
4. Autoriser l'accès au Drive. Le notebook prend environ 25 minutes, dont 10 pour les descriptions et quelques minutes pour l'entraînement.
5. La dernière cellule télécharge `photo_ai_model.zip`. Le même contenu se trouve dans `Mon Drive/photo_ai_outputs/`.

Si une exécution est relancée, les descriptions déjà générées sont relues depuis le Drive au lieu d'être recalculées.

## 2. Lancer le site local

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
unzip photo_ai_model.zip -d models
.venv/bin/uvicorn backend.app:app --port 8000
```

Ouvrir ensuite http://localhost:8000.

- Sans `models/lora/`, le site tourne avec SigLIP 2 de base, et l'en-tête indique « modèle de base ».
- Au premier lancement, SigLIP 2 (1,5 Go) est téléchargé depuis Hugging Face, sauf s'il est déjà dans `models/siglip2/`.

## Refaire les données

```bash
python3 scripts/prepare_dataset.py
python3 scripts/fetch_inaturalist.py
python3 scripts/make_colab_zip.py
```

- `prepare_dataset.py` lit `aquarius.db` (Aquarius doit se trouver dans `~/Projects/aquarius_projet_next/aquariusproject`). Il tire une espèce par famille avec la graine 42, en partant du cardinalis, puis remplace 5 espèces trop ambiguës par des espèces connues : Combattant, Corydoras panda, Scalaire, Guppy, Labidochromis jaune.
- `fetch_inaturalist.py` télécharge jusqu'à 10 photos par espèce : observations de poissons captifs dont l'espèce est confirmée par la communauté, puis observations vérifiées, sous licence CC0, CC BY ou CC BY-SA. Les photos inutilisables retirées à la main sont listées dans `data/extra_exclusions.json`.

## Crédits photos

Les photos Aquarius viennent de Wikimedia Commons, les photos supplémentaires d'iNaturalist. Auteur, licence et lien de chaque photo sont dans `data/species.json` et `data/extra.json`, et le site les affiche sous chaque photo.
