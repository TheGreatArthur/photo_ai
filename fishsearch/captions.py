import json
import random
import re
from pathlib import Path

VLM_MODEL = 'Qwen/Qwen2.5-VL-3B-Instruct'
VLM_PROMPT = (
    "Décris en détail le poisson principal de cette photo, en français, en 3 ou 4 phrases : "
    "couleurs du corps et des nageoires, motifs (rayures, bandes, taches, points, reflets), "
    "forme du corps, de la tête et des nageoires, transparence éventuelle. "
    "Ne donne pas le nom de l'espèce et ne décris pas le décor."
)

VISUAL_FR = (
    'rouge', 'bleu', 'jaune', 'vert', 'noir', 'blanc', 'orange', 'doré', 'dorée', 'argent', 'cuivr', 'rose',
    'violet', 'brun', 'gris', 'transparent', 'translucide', 'fluo', 'iris', 'reflet', 'rayure', 'rayé', 'bande',
    'tache', 'taché', 'point', 'ponctu', 'marbr', 'mouchet', 'ocell', 'zébr', 'nageoire', 'caudale', 'dorsale',
    'anale', 'queue', 'corps', 'écaille', 'museau', 'barbillon', 'velout', 'voile', 'trompe', 'ventre', 'œil',
    'yeux', 'couleur', 'livrée', 'motif',
)
VISUAL_EN = (
    'red', 'blue', 'yellow', 'green', 'black', 'white', 'orange', 'gold', 'silver', 'copper', 'pink', 'purple',
    'brown', 'grey', 'gray', 'transparent', 'translucent', 'iridescent', 'stripe', 'band', 'spot', 'speckl',
    'marbl', 'fin', 'tail', 'body', 'scale', 'snout', 'barbel', 'belly', 'eye', 'colour', 'color', 'pattern',
)

TEMPLATES_FR = (
    'une photo de {fr}',
    '{fr}, un poisson d\'aquarium',
    'photo d\'un {fr} ({sci})',
    '{sci}',
    '{fr}',
    'un poisson du genre {genre}',
    'un poisson de la famille des {famille}',
    '{fr}, poisson originaire de : {zone}',
)
TEMPLATES_EN = (
    'a photo of a {en}, a type of aquarium fish',
    '{en} ({sci})',
    '{en}',
    'a fish of the genus {genre}',
)


def clean(text: str) -> str:
    return re.sub(r'\s+', ' ', text.replace('*', '')).strip()


def sentences(text: str | None) -> list[str]:
    if not text:
        return []
    parts = re.split(r'(?<=[.!?;])\s+|;;', clean(text))
    return [p.strip(' ;') for p in parts if len(p.strip()) > 20]


def template_captions(s: dict) -> list[str]:
    values = {
        'fr': s['nom_commun']['fr'],
        'en': s['nom_commun'].get('en') or s['nom_commun']['fr'],
        'sci': s['nom_scientifique'],
        'genre': s['genre'],
        'famille': s['famille'],
        'zone': s['zone_geo'],
    }
    return [t.format(**values) for t in TEMPLATES_FR + TEMPLATES_EN]


def profile_captions(s: dict) -> list[str]:
    out = []
    for lang, words in (('fr', VISUAL_FR), ('en', VISUAL_EN)):
        for field in ('presentation', 'comportement'):
            for sentence in sentences(s['profil'][lang].get(field)):
                low = sentence.lower()
                if sum(w in low for w in words) >= 2:
                    out.append(sentence)
    return out


def load_vlm(path: Path) -> dict[str, str]:
    path = Path(path)
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}


def vlm_captions(description: str | None, name: str) -> list[str]:
    if not description:
        return []
    parts = sentences(description)
    return [clean(description)] + parts + [f'{name} : {p}' for p in parts[:2]]


class CaptionPool:
    def __init__(self, species: list[dict], vlm: dict[str, str], seed: int = 0):
        self.species = species
        self.vlm = vlm
        self.templates = [template_captions(s) for s in species]
        self.profiles = [profile_captions(s) for s in species]
        self.rng = random.Random(seed)

    def options(self, species: int, fichier: str) -> dict[str, list[str]]:
        s = self.species[species]
        return {
            'fiche': self.templates[species],
            'profil': self.profiles[species],
            'description': vlm_captions(self.vlm.get(fichier), s['nom_commun']['fr']),
        }

    def sample(self, species: int, fichier: str) -> str:
        opts = {k: v for k, v in self.options(species, fichier).items() if v}
        weights = {'fiche': 0.45, 'profil': 0.2, 'description': 0.35}
        kind = self.rng.choices(list(opts), weights=[weights[k] for k in opts])[0]
        return self.rng.choice(opts[kind])
