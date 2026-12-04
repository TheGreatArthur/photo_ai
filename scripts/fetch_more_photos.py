import argparse
import io
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_AQUARIUS = Path.home() / 'Projects/aquarius_projet_next/aquariusproject'
HEADERS = {'User-Agent': 'photo-ai-course/1.0'}
INAT = 'https://api.inaturalist.org/v1/observations'
COMMONS = 'https://commons.wikimedia.org/w/api.php'
INAT_LICENSES = 'cc-by,cc-by-sa,cc0,cc-by-nc,cc-by-nc-sa'
INAT_QUERIES = (
    {'captive': 'true', 'identifications': 'most_agree'},
    {'quality_grade': 'research'},
    {'identifications': 'most_agree'},
)


def get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=40) as r:
        return r.read()


def get_json(url: str) -> dict:
    time.sleep(1)
    return json.loads(get(url))


def title_key(title: str) -> str:
    return re.sub(r'[^a-z0-9]', '', title.lower().removeprefix('file:'))


def inat_candidates(name: str, known: set[str]) -> list[dict]:
    out = []
    for extra in INAT_QUERIES:
        params = {'taxon_name': name, 'photos': 'true', 'photo_license': INAT_LICENSES, 'per_page': 50, 'order_by': 'votes', **extra}
        for o in get_json(f'{INAT}?{urllib.parse.urlencode(params)}')['results']:
            if o['uri'] in known or not o.get('photos'):
                continue
            known.add(o['uri'])
            photo = o['photos'][0]
            out.append({
                'url': photo['url'].replace('/square.', '/medium.'),
                'auteur': photo.get('attribution'),
                'licence': (photo.get('license_code') or '').upper(),
                'source': o['uri'],
                'origine': 'inaturalist',
            })
    return out


def commons_candidates(name: str, known: set[str], excluded: set[str]) -> list[dict]:
    genus, epithet = name.lower().split()[:2]
    params = {
        'action': 'query', 'format': 'json', 'generator': 'search', 'gsrsearch': name, 'gsrnamespace': 6,
        'gsrlimit': 40, 'prop': 'imageinfo', 'iiprop': 'url|extmetadata|mime', 'iiurlwidth': 640,
    }
    pages = get_json(f'{COMMONS}?{urllib.parse.urlencode(params)}').get('query', {}).get('pages', {})
    out = []
    for p in sorted(pages.values(), key=lambda p: p.get('index', 0)):
        title, info = p['title'], p['imageinfo'][0]
        key = title_key(title)
        if genus not in key or epithet not in key or key in excluded or info['descriptionurl'] in known:
            continue
        if info.get('mime') not in ('image/jpeg', 'image/png'):
            continue
        meta = info.get('extmetadata', {})
        licence = meta.get('LicenseShortName', {}).get('value', '')
        if not re.search(r'CC|Public domain|PD', licence, re.I):
            continue
        known.add(info['descriptionurl'])
        out.append({
            'url': info.get('thumburl') or info['url'],
            'auteur': re.sub(r'<[^>]+>', '', meta.get('Artist', {}).get('value', '')).strip() or None,
            'licence': licence,
            'source': info['descriptionurl'],
            'origine': 'wikimedia',
        })
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=ROOT / 'data')
    parser.add_argument('--aquarius', type=Path, default=DEFAULT_AQUARIUS)
    parser.add_argument('-n', type=int, default=12)
    parser.add_argument('--size', type=int, default=512)
    args = parser.parse_args()

    species = json.loads((args.data / 'species.json').read_text(encoding='utf-8'))
    extra = json.loads((args.data / 'extra.json').read_text(encoding='utf-8'))
    aquarius = json.loads((args.aquarius / 'backend/data/fish_photos.json').read_text(encoding='utf-8'))
    excluded = {title_key(urllib.parse.unquote(c['source'].rsplit('/', 1)[-1])) for v in aquarius.values() for c in v if c.get('source')}
    excluded |= {title_key(urllib.parse.unquote(p['source'].rsplit('/', 1)[-1])) for s in species for p in s['photos'] if p.get('source')}
    exclusions_path = args.data / 'extra_exclusions.json'
    rejected = set(json.loads(exclusions_path.read_text()).get('sources', [])) if exclusions_path.exists() else set()

    for s in species:
        entries = extra.setdefault(s['slug'], [])
        missing = args.n - len(entries)
        if missing <= 0:
            continue
        known = {e['source'] for e in entries} | rejected
        candidates = inat_candidates(s['nom_scientifique'], known) + commons_candidates(s['nom_scientifique'], known, excluded)
        counter = max([int(m.group(1)) for e in entries if (m := re.search(r'-(\d+)\.jpg$', e['fichier']))] + [0])
        added = 0
        for c in candidates:
            if added >= missing:
                break
            try:
                raw = get(c['url'])
                with Image.open(io.BytesIO(raw)) as im:
                    im = ImageOps.exif_transpose(im).convert('RGB')
                    im.thumbnail((args.size, args.size), Image.LANCZOS)
                    counter += 1
                    name = f"{s['slug']}-{'inat' if c['origine'] == 'inaturalist' else 'wiki'}-{counter}.jpg"
                    im.save(args.data / 'extra' / name, quality=90)
            except Exception as e:
                print('  skip', c['url'][:80], e)
                continue
            entries.append({'fichier': name, **{k: c[k] for k in ('auteur', 'licence', 'source', 'origine')}})
            added += 1
        print(f"{s['nom_scientifique']:<34} +{added} -> {len(entries)}", flush=True)
        (args.data / 'extra.json').write_text(json.dumps(extra, ensure_ascii=False, indent=2), encoding='utf-8')
    print(sum(len(v) for v in extra.values()), 'photos supplémentaires')


if __name__ == '__main__':
    main()
