import re
import unicodedata
from dataclasses import dataclass, field
from difflib import SequenceMatcher

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .data import Photo

STOP = {
    'poisson', 'poissons', 'fish', 'fishes', 'le', 'la', 'les', 'l', 'un', 'une', 'des', 'de', 'du', 'd', 'a', 'au',
    'aux', 'en', 'et', 'avec', 'qui', 'est', 'sont', 'pour', 'tres', 'plutot', 'je', 'cherche', 'veux', 'voudrais',
    'montre', 'moi', 'trouve', 'photo', 'photos', 'image', 'the', 'of', 'an', 'and', 'with', 'very', 'show', 'me',
    'find', 'that', 'is', 'has', 'il', 'elle', 'ou', 'or', 'ses', 'son', 'sa', 'its', 'qu', 'y', 'ont', 'avoir',
}
MIN_PROBABILITY = 1e-4
NEGATIONS = r'\b(?:pas|sans|non|ni|not|no|without|sauf|except|excepte)\b'
SEPARATORS = r',|;|\bmais\b|\bbut\b|\bet\b|\band\b'
VISUAL_WORDS = {
    'rouge', 'rouges', 'bleu', 'bleus', 'bleue', 'bleues', 'jaune', 'jaunes', 'vert', 'verte', 'verts', 'noir',
    'noire', 'noirs', 'noires', 'blanc', 'blanche', 'blancs', 'orange', 'dore', 'doree', 'argente', 'argentee',
    'rose', 'violet', 'brun', 'gris', 'transparent', 'transparente', 'fluo', 'raye', 'rayures', 'rayure', 'bandes',
    'bande', 'taches', 'tache', 'tachete', 'points', 'point', 'red', 'blue', 'yellow', 'green', 'black', 'white',
    'silver', 'gold', 'golden', 'striped', 'stripes', 'spots', 'spotted', 'nageoire', 'nageoires', 'queue', 'corps',
}


def norm(text: str) -> str:
    text = text.lower().replace('œ', 'oe').replace('æ', 'ae').replace('’', "'")
    text = unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode()
    return re.sub(r'[^a-z0-9<>]+', ' ', text).strip()


def words(text: str) -> list[str]:
    return [w for w in norm(text).split() if w not in STOP]


def similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def name_score(query: list[str], name: str | None) -> float:
    target = words(name or '')
    best = 0.0
    for k in range(1, len(target) + 1):
        head = ' '.join(target[:k])
        if k < len(target) and len(head) < 4:
            continue
        factor = 1.0 if k == len(target) else 0.9
        for i in range(len(query) - k + 1):
            best = max(best, similarity(' '.join(query[i:i + k]), head) * factor)
    return best


def zone(name: str):
    return lambda s: name in (s['zone_geo'] or '')


def in_values(key: str, values: set[str]):
    return lambda s: (s[key] or '') in values


CRITERIA = (
    (r'amerique du sud|amazon\w*|south america\w*|bresil|brazil|perou|colombi\w*|venezuela', 'Amérique du Sud', zone('Amérique du Sud')),
    (r'amerique centrale|central america\w*|mexique|mexico', 'Amérique centrale', zone('Amérique centrale')),
    (r'amerique du nord|north america\w*', 'Amérique du Nord', zone('Amérique du Nord')),
    (r'\bamerique\b|\bamericain\w*|\bamerica\w*', 'Amérique', zone('Amérique')),
    (r'\basie\b|\basiati\w*|\basia\w*|thailande|thailand|inde\b|india\w*|indonesie|chine|china|japon|japan', 'Asie', zone('Asie')),
    (r'afrique|africain\w*|\bafrica\w*|malawi|tanganyika|congo', 'Afrique', zone('Afrique')),
    (r'oceanie|oceania|australi\w*|nouvelle guinee|new guinea|pacifique sud', 'Océanie', zone('Océanie')),
    (r'herbivor\w*|vegetari\w*', 'régime herbivore', lambda s: 'herbivore' in (s['regime'] or '')),
    (r'carnivor\w*|predat\w*', 'régime carnivore', lambda s: 'carnivore' in (s['regime'] or '')),
    (r'omnivor\w*', 'régime omnivore', lambda s: 'omnivore' in (s['regime'] or '')),
    (r'(?:moins de|less than|<)\s*(\d+)\s*cm', 'moins de {0} cm', lambda s, n: (s['taille_cm'] or 0) < float(n)),
    (r'(?:plus de|more than|>)\s*(\d+)\s*cm', 'plus de {0} cm', lambda s, n: (s['taille_cm'] or 0) > float(n)),
    (r'\bpetits? poissons?\b|\bpetites? especes?\b|\bnano\w*|minuscule\w*|\bsmall fish\w*|\btiny fish\w*', 'petite taille (≤ 4 cm)', lambda s: (s['taille_cm'] or 99) <= 4),
    (r'\bgrands? poissons?\b|\bgros poissons?\b|\bgrandes? especes?\b|\bbig fish\w*|\blarge fish\w*|enorme\w*', 'grande taille (≥ 12 cm)', lambda s: (s['taille_cm'] or 0) >= 12),
    (r'pacifique\w*|paisible\w*|\bcalme\w*|peaceful|gentil\w*', 'comportement pacifique', in_values('comportement', {'pacifique', 'peu agressif'})),
    (r'agressi\w*|aggressi\w*|territori\w*|mechant\w*', 'comportement agressif', in_values('comportement', {'agressif', 'moyennement agressif', 'territorial', 'prédateur'})),
    (r'\ben banc\b|\bbancs?\b|en groupe|school\w*|shoal\w*', 'vit en banc / groupe', in_values('mode_vie', {'banc', 'petit groupe'})),
    (r'solitaire\w*|\bseul\b|solitary|alone', 'vit seul', in_values('mode_vie', {'solitaire'})),
    (r'debutant\w*|facile\w*|robuste\w*|resistant\w*|beginner\w*|\beasy\b|hardy', 'facile à maintenir', in_values('robustesse', {'robuste', 'très robuste', 'tolérant'})),
    (r'fragile\w*|difficile\w*|sensible\w*|expert\w*|delicat\w*', 'délicat à maintenir', in_values('robustesse', {'fragile', 'sensible'})),
    (r'menace\w*|en danger|endangered|threatened|protege\w*', 'espèce menacée (UICN)', lambda s: (s['uicn'] or '') in {'VU', 'EN', 'CR'}),
    (r'eau froide|cold water|sans chauffage|unheated', 'eau froide', lambda s: (s['temperature'][0] or 99) <= 18),
)


@dataclass
class Parsed:
    query: str
    positive: str
    negatives: list[str] = field(default_factory=list)
    criteria: list[tuple[str, bool, object]] = field(default_factory=list)
    visual: str = ''
    negative_visual: list[str] = field(default_factory=list)

    def summary(self) -> dict:
        return {
            'texte visuel': self.visual or None,
            'critères': [('NON ' if neg else '') + label for label, neg, _ in self.criteria],
            'à exclure (visuel)': self.negative_visual,
        }


def extract_criteria(text: str, negated: bool) -> tuple[str, list]:
    found = []
    for pattern, label, test in CRITERIA:
        match = re.search(pattern, text)
        if not match:
            continue
        if match.groups():
            value = match.group(1)
            found.append((label.format(value), negated, lambda s, t=test, v=value: t(s, v)))
        else:
            found.append((label, negated, test))
        text = re.sub(r'\s+', ' ', text[:match.start()] + ' ' + text[match.end():]).strip()
    return text, found


def parse(query: str) -> Parsed:
    text = norm(query)
    parsed = Parsed(query=query, positive='')
    positive = []
    for clause in re.split(SEPARATORS, text):
        parts = re.split(NEGATIONS, clause, maxsplit=1)
        positive.append(parts[0])
        if len(parts) > 1 and parts[1].strip():
            parsed.negatives.append(parts[1].strip())
    parsed.positive = ' '.join(p.strip() for p in positive if p.strip())
    rest, found = extract_criteria(parsed.positive, False)
    parsed.criteria += found
    parsed.visual = rest if words(rest) else ''
    for neg in parsed.negatives:
        neg_rest, neg_found = extract_criteria(neg, True)
        parsed.criteria += neg_found
        if words(neg_rest):
            parsed.negative_visual.append(neg_rest)
    return parsed


def fiche_text(s: dict) -> str:
    parts = [s['zone_geo'], s['regime'], s['comportement'], s['mode_vie'], s['robustesse'], s['classification']]
    for lang in ('fr', 'en'):
        parts += [s['profil'][lang].get('repartition'), s['profil'][lang].get('habitat')]
    return ' '.join(p for p in parts if p)


class SearchEngine:
    def __init__(self, species: list[dict], encoder, photos: list[Photo], embeddings: np.ndarray | None = None):
        self.species = species
        self.encoder = encoder
        self.photos = photos
        self.embeddings = embeddings if embeddings is not None else encoder.encode_images([p.path for p in photos])
        self.photo_species = np.array([p.species for p in photos])
        self.names = [
            [(s['nom_commun']['fr'], 1.0), (s['nom_commun'].get('en'), 1.0), (s['nom_scientifique'], 1.0),
             (s['genre'], 1.0), (s['famille'], 1.0)]
            for s in species
        ]
        model = getattr(encoder, 'model', None)
        self.scale = float(model.logit_scale.exp().item()) if model is not None and hasattr(model, 'logit_scale') else None
        self.bias = float(model.logit_bias.item()) if model is not None and hasattr(model, 'logit_bias') else 0.0
        self.tfidf = TfidfVectorizer(preprocessor=norm, stop_words=list(STOP))
        self.fiches = self.tfidf.fit_transform([fiche_text(s) for s in species])

    def visual_scores(self, text: str) -> tuple[np.ndarray, np.ndarray]:
        emb = self.encoder.encode_texts([text])[0]
        sims = self.embeddings @ emb
        per_species = np.full(len(self.species), -1.0)
        best_photo = np.zeros(len(self.species), dtype=int)
        for j, sp in enumerate(self.photo_species):
            if sims[j] > per_species[sp]:
                per_species[sp], best_photo[sp] = sims[j], j
        return per_species, best_photo

    def name_scores(self, text: str) -> tuple[np.ndarray, list[str]]:
        query = words(text)
        scores, matched = np.zeros(len(self.species)), [''] * len(self.species)
        if not query:
            return scores, matched
        for i, names in enumerate(self.names):
            for name, weight in names:
                score = name_score(query, name) * weight
                if score > scores[i]:
                    scores[i], matched[i] = score, name
        return scores, matched

    def fiche_scores(self, text: str) -> np.ndarray:
        rest = ' '.join(w for w in words(text) if w not in VISUAL_WORDS)
        if not rest or len(words(text)) > 8:
            return np.zeros(len(self.species))
        return (self.fiches @ self.tfidf.transform([rest]).T).toarray().ravel()

    def search(self, query: str, k: int = 6, mode: str = 'hybride') -> list[dict]:
        parsed = parse(query)
        n = len(self.species)
        score = np.zeros(n)
        reasons = [[] for _ in range(n)]
        best_photo = np.array([int(np.argmax(self.photo_species == i)) for i in range(n)])

        visual_text = parsed.visual if mode == 'hybride' else parsed.positive or norm(query)
        relevant = not visual_text
        if visual_text:
            visual, best_photo = self.visual_scores(visual_text)
            relevant = self.probability(visual.max()) >= MIN_PROBABILITY
            scaled = (visual - visual.min()) / (visual.max() - visual.min() + 1e-9)
            score += scaled if mode == 'hybride' else visual
            for i in range(n):
                reasons[i].append(f'visuel « {visual_text} » : {visual[i]:.3f}')
        for neg in parsed.negative_visual:
            visual, _ = self.visual_scores(neg)
            scaled = (visual - visual.min()) / (visual.max() - visual.min() + 1e-9)
            score -= 0.5 * (scaled if mode == 'hybride' else visual)
            for i in range(n):
                if scaled[i] > 0.7:
                    reasons[i].append(f'ressemble à « {neg} » (exclu)')
        if mode == 'visuel':
            return self._results(score, best_photo, reasons, k, parsed) if relevant else []

        names, matched = self.name_scores(parsed.positive)
        strong = np.clip((names - 0.75) / 0.2, 0, 1)
        score += 2.0 * strong
        for i in np.nonzero(strong)[0]:
            reasons[i].append(f'nom « {matched[i]} » ({names[i]:.2f})')
        for neg in parsed.negatives:
            neg_names, neg_matched = self.name_scores(neg)
            for i in np.nonzero(neg_names >= 0.8)[0]:
                score[i] -= 3.0
                reasons[i].append(f'nom exclu « {neg_matched[i]} »')

        if parsed.criteria:
            for label, negated, test in parsed.criteria:
                for i, s in enumerate(self.species):
                    ok = bool(test(s)) != negated
                    score[i] += 1.2 * ok / len(parsed.criteria)
                    reasons[i].append(f"{'✓' if ok else '✗'} {'pas ' if negated else ''}{label}")

        fiche = self.fiche_scores(parsed.positive)
        score += 3.0 * fiche
        for i in np.nonzero(fiche > 0.1)[0]:
            reasons[i].append(f'fiche ({fiche[i]:.2f})')
        if not (relevant or strong.any() or parsed.criteria or (fiche > 0.1).any()):
            return []
        return self._results(score, best_photo, reasons, k, parsed)

    def probability(self, cosine: float) -> float:
        if self.scale is None:
            return 1.0
        return float(1 / (1 + np.exp(-(cosine * self.scale + self.bias))))

    def search_image(self, image, k: int = 6) -> list[dict]:
        emb = self.encoder.encode_images([image])[0]
        sims = self.embeddings @ emb
        score = np.full(len(self.species), -1.0)
        best_photo = np.zeros(len(self.species), dtype=int)
        for j, sp in enumerate(self.photo_species):
            if sims[j] > score[sp]:
                score[sp], best_photo[sp] = sims[j], j
        reasons = [[f'similarité visuelle : {score[i]:.3f}'] for i in range(len(self.species))]
        return self._results(score, best_photo, reasons, k, None)

    def rank(self, query: str, mode: str = 'hybride') -> list[int]:
        found = [r['index'] for r in self.search(query, k=len(self.species), mode=mode)]
        return found + [i for i in range(len(self.species)) if i not in found]

    def _results(self, score, best_photo, reasons, k, parsed) -> list[dict]:
        order = np.argsort(-score)[:k]
        return [
            {
                'index': int(i),
                'score': float(score[i]),
                'photo': self.photos[best_photo[i]].fichier,
                'reasons': reasons[i],
                'parsed': parsed.summary() if parsed else None,
            }
            for i in order
        ]
