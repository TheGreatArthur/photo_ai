import argparse
import json
import random
import re
import shutil
import sqlite3
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_AQUARIUS = Path.home() / 'Projects/aquarius_projet_next/aquariusproject'
FIRST_SPECIES = 'Paracheirodon axelrodi'
REPLACEMENTS = {
    'Tanichthys albonubes': 'Betta splendens',
    'Gyrinocheilus aymonieri': 'Corydoras panda',
    'Aplocheilus panchax': 'Pterophyllum scalare',
    'Trigonostigma espei': 'Poecilia reticulata',
    'Arnoldichthys spilopterus': 'Labidochromis caeruleus',
}
LOOKUPS = {
    'famille': 'id_famille',
    'genre': 'id_genre',
    'zone_geo': 'id_zone_geo',
    'type_eau': 'id_type_eau',
    'mode_vie': 'id_mode_vie',
    'robustesse': 'id_robustesse',
    'comportement': 'id_comportement',
    'dispo': 'id_dispo',
    'courant': 'id_courant',
}
UNKNOWN_CREDIT = {'auteur': 'Collection Aquarius', 'licence': 'source non documentée', 'licence_url': None, 'source': None}
PROFILE_FIELDS = ('presentation', 'habitat', 'comportement', 'repartition')


def load_species(db: Path) -> list[dict]:
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    joins = ' '.join(f'left join {t} on {t}.id = p.{c}' for t, c in LOOKUPS.items())
    names = ', '.join(f'{t}.nom as {t}' for t in LOOKUPS)
    rows = con.execute(f'''
        select p.*, {names},
               r.classification, r.uicn, r.auteur,
               r.presentation, r.habitat, r.comportement as profil_comportement, r.repartition
        from poisson p {joins}
        left join profil r on r.id_poisson = p.id
        where json_array_length(p.images) = 3
        order by p.id
    ''').fetchall()
    return [dict(r) for r in rows]


def pick(species: list[dict], n: int, seed: int) -> list[dict]:
    first = next(s for s in species if s['nom_scientifique'] == FIRST_SPECIES)
    by_family: dict[str, list[dict]] = {}
    for s in species:
        if s['famille'] != first['famille']:
            by_family.setdefault(s['famille'], []).append(s)
    rng = random.Random(seed)
    families = rng.sample(sorted(by_family), n - 1)
    drawn = [first] + [rng.choice(by_family[f]) for f in families]
    by_name = {s['nom_scientifique']: s for s in species}
    return [by_name[REPLACEMENTS.get(s['nom_scientifique'], s['nom_scientifique'])] for s in drawn]


def record(s: dict, en: dict, credits: dict) -> dict:
    en_entry = en.get(s['nom_scientifique'], {})
    en_profile = en_entry.get('profil') or {}
    fr_profile = {
        'presentation': s['presentation'],
        'habitat': s['habitat'],
        'comportement': s['profil_comportement'],
        'repartition': s['repartition'],
    }
    photos = json.loads(s['images'])
    return {
        'id': s['id'],
        'slug': re.sub(r'[^a-z0-9]+', '-', s['nom_scientifique'].lower()).strip('-'),
        'nom_scientifique': s['nom_scientifique'],
        'nom_commun': {'fr': s['nom_commun'], 'en': en_entry.get('nom_commun')},
        'genre': s['genre'],
        'famille': s['famille'],
        'classification': s['classification'],
        'auteur': s['auteur'],
        'uicn': s['uicn'],
        'zone_geo': s['zone_geo'],
        'type_eau': s['type_eau'],
        'regime': s['regime'],
        'mode_vie': s['mode_vie'],
        'comportement': s['comportement'],
        'robustesse': s['robustesse'],
        'courant': s['courant'],
        'disponibilite': s['dispo'],
        'taille_cm': s['taille'],
        'longevite_ans': s['longevite'],
        'litrage_mini': s['litrage_mini'],
        'nb_individus_mini': s['nb_individus'],
        'temperature': [s['temp_mini'], s['temp_maxi']],
        'ph': [s['ph_mini'], s['ph_maxi']],
        'gh': [s['gh_mini'], s['gh_maxi']],
        'kh': s['kh'],
        'profil': {
            'fr': fr_profile,
            'en': {k: en_profile.get(k) for k in PROFILE_FIELDS},
        },
        'photos': [{'fichier': f, **credits.get(f, UNKNOWN_CREDIT)} for f in photos],
    }


def export_photo(src: Path, dst: Path, size: int) -> None:
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im).convert('RGB')
        im.thumbnail((size, size), Image.LANCZOS)
        im.save(dst, quality=90)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--aquarius', type=Path, default=DEFAULT_AQUARIUS)
    parser.add_argument('--out', type=Path, default=ROOT / 'data')
    parser.add_argument('-n', type=int, default=30)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--size', type=int, default=512)
    args = parser.parse_args()

    backend = args.aquarius / 'backend'
    species = pick(load_species(backend / 'aquarius.db'), args.n, args.seed)
    en = json.loads((backend / 'data/i18n/en/fish.json').read_text(encoding='utf-8'))
    credits = {
        c['fichier']: {k: c.get(k) for k in ('auteur', 'licence', 'licence_url', 'source')}
        for entries in json.loads((backend / 'data/fish_photos.json').read_text(encoding='utf-8')).values()
        for c in entries
    }

    images = args.out / 'images'
    if images.exists():
        shutil.rmtree(images)
    images.mkdir(parents=True)

    records = [record(s, en, credits) for s in species]
    for r in records:
        for p in r['photos']:
            export_photo(args.aquarius / 'frontend/public/images' / p['fichier'], images / p['fichier'], args.size)

    (args.out / 'species.json').write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding='utf-8')
    for r in records:
        print(f"{r['id']:>4}  {r['famille']:<22} {r['nom_scientifique']:<34} {r['nom_commun']['fr']}")
    print(f'{len(records)} espèces, {sum(len(r["photos"]) for r in records)} photos -> {args.out}')


if __name__ == '__main__':
    main()
