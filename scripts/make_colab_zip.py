import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'photo_ai_colab.zip'
INCLUDE = ('data', 'fishsearch')


def main() -> None:
    with zipfile.ZipFile(OUT, 'w', zipfile.ZIP_DEFLATED) as z:
        for folder in INCLUDE:
            for path in sorted((ROOT / folder).rglob('*')):
                if path.is_file() and '__pycache__' not in path.parts and path.name != '.DS_Store':
                    z.write(path, path.relative_to(ROOT))
    print(OUT, f'{OUT.stat().st_size / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
