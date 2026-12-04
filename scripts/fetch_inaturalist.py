import argparse
import io
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
API = 'https://api.inaturalist.org/v1/observations'
HEADERS = {'User-Agent': 'photo-ai-course/1.0'}
QUERIES = (
    {'captive': 'true', 'identifications': 'most_agree'},
    {'quality_grade': 'research'},
    {'identifications': 'most_agree'},
)


def get(url: str) -> bytes:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


def observations(name: str, extra: dict) -> list[dict]:
    params = {
        'taxon_name': name,
        'photos': 'true',
        'photo_license': 'cc-by,cc-by-sa,cc0',
        'per_page': 30,
        'order_by': 'votes',
        **extra,
    }
    time.sleep(1)
    return json.loads(get(f'{API}?{urllib.parse.urlencode(params)}'))['results']


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=ROOT / 'data')
    parser.add_argument('-n', type=int, default=10)
    parser.add_argument('--size', type=int, default=512)
    args = parser.parse_args()

    species = json.loads((args.data / 'species.json').read_text(encoding='utf-8'))
    out = args.data / 'extra'
    out.mkdir(exist_ok=True)
    manifest = {}
    for s in species:
        picked, seen = [], set()
        for extra in QUERIES:
            for o in observations(s['nom_scientifique'], extra):
                if o['id'] in seen or not o.get('photos'):
                    continue
                seen.add(o['id'])
                picked.append(o)
            if len(picked) >= args.n:
                break
        entries = []
        for i, o in enumerate(picked[: args.n], 1):
            photo = o['photos'][0]
            name = f"{s['slug']}-inat-{i}.jpg"
            try:
                raw = get(photo['url'].replace('/square.', '/medium.'))
            except Exception as e:
                print('  skip', name, e)
                continue
            with Image.open(io.BytesIO(raw)) as im:
                im = ImageOps.exif_transpose(im).convert('RGB')
                im.thumbnail((args.size, args.size), Image.LANCZOS)
                im.save(out / name, quality=90)
            entries.append({
                'fichier': name,
                'auteur': photo.get('attribution'),
                'licence': (photo.get('license_code') or '').upper(),
                'source': o['uri'],
                'captif': bool(o.get('captive')),
            })
        manifest[s['slug']] = entries
        print(f"{s['nom_scientifique']:<34} {len(entries)}")
    (args.data / 'extra.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(sum(len(v) for v in manifest.values()), 'photos')


if __name__ == '__main__':
    main()
