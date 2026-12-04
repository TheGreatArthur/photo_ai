import json
import random
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Photo:
    species: int
    fichier: str
    path: Path
    source: str


def load_species(data_dir: Path) -> list[dict]:
    return json.loads((Path(data_dir) / 'species.json').read_text(encoding='utf-8'))


def load_extra(data_dir: Path) -> dict[str, list[dict]]:
    path = Path(data_dir) / 'extra.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}


def gallery(species: list[dict], data_dir: Path) -> list[Photo]:
    return [
        Photo(i, p['fichier'], Path(data_dir) / 'images' / p['fichier'], 'aquarius')
        for i, s in enumerate(species)
        for p in s['photos']
    ]


def split(species: list[dict], data_dir: Path, seed: int = 0, use_extra: bool = True) -> tuple[list[Photo], list[Photo]]:
    rng = random.Random(seed)
    extra = load_extra(data_dir) if use_extra else {}
    train, test = [], []
    for i, s in enumerate(species):
        photos = [Photo(i, p['fichier'], Path(data_dir) / 'images' / p['fichier'], 'aquarius') for p in s['photos']]
        held = rng.randrange(len(photos))
        test.append(photos[held])
        train += [p for j, p in enumerate(photos) if j != held]
        train += [
            Photo(i, e['fichier'], Path(data_dir) / 'extra' / e['fichier'], 'inaturalist')
            for e in extra.get(s['slug'], [])
            if (Path(data_dir) / 'extra' / e['fichier']).exists()
        ]
    return train, test
