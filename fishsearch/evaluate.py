import random

import numpy as np

FREE_QUERIES = (
    ('poisson jaune vif', {'Labidochromis caeruleus'}),
    ('poisson rouge vif', {'Glossolepis incisus', 'Dario dario'}),
    ('poisson transparent', {'Kryptopterus vitreolus', 'Parambassis ranga'}),
    ('petit poisson avec une bande bleue fluo et le ventre rouge', {'Paracheirodon axelrodi'}),
    ('poisson noir avec la queue rouge', {'Epalzeorhynchos bicolor'}),
    ('poisson avec de grandes nageoires en voile', {'Betta splendens', 'Poecilia velifera', 'Poecilia reticulata', 'Pterophyllum scalare'}),
    ('poisson-chat de fond tacheté avec des barbillons', {'Pimelodus pictus', 'Pterygoplichthys gibbiceps', 'Corydoras panda', 'Platydoras armatulus'}),
    ('poisson rond et plat argenté', {'Metynnis luna'}),
    ('poisson avec un museau en forme de trompe', {'Gnathonemus petersii'}),
    ('poisson allongé comme un serpent avec des anneaux', {'Pangio kuhlii'}),
    ('petit poisson globe tacheté', {'Carinotetraodon travancoricus'}),
    ('poisson plat collé aux pierres comme une ventouse', {'Sewellia lineolata', 'Pterygoplichthys gibbiceps'}),
    ('poisson avec des bandes verticales noires', {'Pterophyllum scalare', 'Pseudepiplatys annulatus', 'Pangio kuhlii'}),
    ('poisson noir allongé en forme de couteau', {'Apteronotus albifrons'}),
    ('poisson en forme de hachette', {'Carnegiella strigata'}),
    ('poisson beige avec des taches noires autour des yeux', {'Corydoras panda'}),
    ('poisson aux nageoires jaunes et au corps bleuté', {'Telmatherina ladigesi', 'Pseudomugil signifer'}),
    ('a bright yellow fish', {'Labidochromis caeruleus'}),
    ('a transparent glass fish', {'Kryptopterus vitreolus', 'Parambassis ranga'}),
    ('poisson bleu mais pas rouge', {'Tyttocharax tambopatensis', 'Betta splendens', 'Pseudomugil signifer', 'Telmatherina ladigesi'}),
)

CRITERIA_QUERIES = (
    ('poisson d\'Afrique', lambda s: s['zone_geo'] == 'Afrique'),
    ('poisson d\'Asie', lambda s: s['zone_geo'] == 'Asie'),
    ('poisson d\'Amérique du Sud', lambda s: s['zone_geo'] == 'Amérique du Sud'),
    ('poisson d\'Océanie', lambda s: s['zone_geo'] == 'Océanie'),
    ('petit poisson pour nano-aquarium', lambda s: (s['taille_cm'] or 99) <= 4),
    ('grand poisson', lambda s: (s['taille_cm'] or 0) >= 12),
    ('poisson herbivore', lambda s: 'herbivore' in (s['regime'] or '')),
    ('poisson pacifique qui vit en banc', lambda s: s['comportement'] in {'pacifique', 'peu agressif'} and s['mode_vie'] in {'banc', 'petit groupe'}),
    ('poisson agressif', lambda s: s['comportement'] in {'agressif', 'moyennement agressif', 'territorial', 'prédateur'}),
    ('espèce menacée', lambda s: s['uicn'] in {'VU', 'EN', 'CR'}),
)


def typo(word: str, rng: random.Random) -> str:
    if len(word) < 5:
        return word
    i = rng.randrange(1, len(word) - 1)
    op = rng.choice(('drop', 'swap', 'double'))
    if op == 'drop':
        return word[:i] + word[i + 1:]
    if op == 'swap':
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    return word[:i] + word[i] + word[i:]


def build_queries(species: list[dict], vlm: dict[str, str] | None = None, test_photos=None, seed: int = 0) -> dict[str, list[tuple[str, set[int]]]]:
    rng = random.Random(seed)
    by_sci = {s['nom_scientifique']: i for i, s in enumerate(species)}
    sets = {
        'nom commun FR': [(s['nom_commun']['fr'], {i}) for i, s in enumerate(species)],
        'nom commun EN': [(s['nom_commun']['en'], {i}) for i, s in enumerate(species) if s['nom_commun'].get('en')],
        'nom scientifique': [(s['nom_scientifique'], {i}) for i, s in enumerate(species)],
        'genre': [(g, {i for i, s in enumerate(species) if s['genre'] == g}) for g in sorted({s['genre'] for s in species})],
        'famille': [(f, {i for i, s in enumerate(species) if s['famille'] == f}) for f in sorted({s['famille'] for s in species})],
        'fautes de frappe': [(' '.join(typo(w, rng) for w in s['nom_commun']['fr'].split()), {i}) for i, s in enumerate(species)],
        'descriptions libres': [(q, {by_sci[n] for n in names if n in by_sci}) for q, names in FREE_QUERIES],
        'critères de fiche': [(q, {i for i, s in enumerate(species) if test(s)}) for q, test in CRITERIA_QUERIES],
    }
    if vlm and test_photos:
        sets['description de la photo test'] = [(vlm[p.fichier], {p.species}) for p in test_photos if p.fichier in vlm]
    return {k: [(q, t) for q, t in v if t] for k, v in sets.items()}


def metrics(rankings: list[list[int]], targets: list[set[int]]) -> dict[str, float]:
    r1, r5, rr = [], [], []
    for ranking, target in zip(rankings, targets):
        pos = next((i for i, x in enumerate(ranking) if x in target), len(ranking))
        r1.append(pos == 0)
        r5.append(pos < 5)
        rr.append(1 / (pos + 1))
    return {'R@1': float(np.mean(r1)), 'R@5': float(np.mean(r5)), 'MRR': float(np.mean(rr))}


def evaluate(engine, queries: dict, mode: str = 'hybride') -> dict[str, dict[str, float]]:
    out = {}
    for name, items in queries.items():
        rankings = [engine.rank(q, mode=mode) for q, _ in items]
        out[name] = metrics(rankings, [t for _, t in items]) | {'n': len(items)}
    return out
