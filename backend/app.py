import io
import threading
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image

from fishsearch import MODEL_ID, Encoder, SearchEngine, gallery, load_species, load_vlm

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'
MODELS = ROOT / 'models'
ADAPTER = MODELS / 'lora'

species = load_species(DATA)
photos = gallery(species, DATA)
descriptions = load_vlm(MODELS / 'descriptions_vlm.json') or load_vlm(DATA / 'descriptions_vlm.json')
fine_tuned = (ADAPTER / 'adapter_config.json').exists()
encoder = Encoder.load(MODEL_ID, ADAPTER if fine_tuned else None)

cache = MODELS / f"embeddings-{'lora' if fine_tuned else 'base'}.npy"
fresh = cache.exists() and (not fine_tuned or cache.stat().st_mtime > (ADAPTER / 'adapter_config.json').stat().st_mtime)
engine = SearchEngine(species, encoder, photos, np.load(cache) if fresh else None)
MODELS.mkdir(exist_ok=True)
np.save(cache, engine.embeddings)
lock = threading.Lock()

app = FastAPI(title='Galerie de poissons en langage naturel')


def card(i: int, result: dict | None = None) -> dict:
    s = species[i]
    photo = result['photo'] if result else s['photos'][0]['fichier']
    return {
        'nom': s['nom_commun']['fr'],
        'nom_en': s['nom_commun'].get('en'),
        'nom_scientifique': s['nom_scientifique'],
        'genre': s['genre'],
        'famille': s['famille'],
        'zone': s['zone_geo'],
        'taille_cm': s['taille_cm'],
        'regime': s['regime'],
        'comportement': s['comportement'],
        'mode_vie': s['mode_vie'],
        'uicn': s['uicn'],
        'photo': f'/images/{photo}',
        'photos': [f"/images/{p['fichier']}" for p in s['photos']],
        'credits': [{k: p.get(k) for k in ('auteur', 'licence', 'source')} for p in s['photos']],
        'description': descriptions.get(photo),
        'score': result['score'] if result else None,
        'raisons': result['reasons'] if result else [],
    }


@app.get('/api/status')
def status():
    return {'modele': MODEL_ID, 'fine_tune': fine_tuned, 'especes': len(species), 'photos': len(photos)}


@app.get('/api/species')
def all_species():
    return [card(i) for i in range(len(species))]


@app.get('/api/search')
def search(q: str = Query(..., min_length=1), k: int = 6, mode: str = 'hybride'):
    if mode not in ('hybride', 'visuel'):
        raise HTTPException(400, 'mode: hybride ou visuel')
    with lock:
        results = engine.search(q, k=k, mode=mode)
    return {'requete': q, 'comprise': results[0]['parsed'] if results else None, 'resultats': [card(r['index'], r) for r in results]}


@app.post('/api/search-image')
async def search_image(file: UploadFile = File(...), k: int = 6):
    try:
        image = Image.open(io.BytesIO(await file.read())).convert('RGB')
    except Exception:
        raise HTTPException(400, 'image illisible')
    with lock:
        results = engine.search_image(image, k=k)
    return {'resultats': [card(r['index'], r) for r in results]}


app.mount('/images', StaticFiles(directory=DATA / 'images'), name='images')
app.mount('/', StaticFiles(directory=ROOT / 'frontend', html=True), name='frontend')
