import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NB = ROOT / 'notebook' / 'galerie_poissons.ipynb'
OVERRIDES = '''
EPOCHS = 8
BATCH_SIZE = 16
GENERATE_DESCRIPTIONS = False
''' if '--full' in sys.argv else '''
EPOCHS = 2
BATCH_SIZE = 8
MAX_STEPS = 4
GENERATE_DESCRIPTIONS = False
'''

os.chdir(ROOT / 'notebook')
import matplotlib
matplotlib.use('Agg')
scope = {'__name__': '__main__'}
cells = [c for c in json.loads(NB.read_text())['cells'] if c['cell_type'] == 'code']
skip_launch = '--launch' not in sys.argv
for n, cell in enumerate(cells):
    src = ''.join(cell['source'])
    src = '\n'.join(l for l in src.split('\n') if not l.lstrip().startswith('!'))
    if 'make_archive' in src:
        continue
    if skip_launch:
        src = src.replace('demo.launch(share=IN_COLAB, debug=False)', 'print("demo ok", type(demo).__name__)')
    t = time.time()
    print(f'\n===== cellule {n} =====\n{src[:120]}...', flush=True)
    exec(compile(src, f'cell{n}', 'exec'), scope)
    if src.startswith('SEED = '):
        exec(OVERRIDES, scope)
    lines = src.strip().split('\n')
    last = lines[-1]
    if last and not last.startswith((' ', 'print', 'plt', 'for', 'del', 'if', 'model', '(', 'demo')) and '=' not in last:
        try:
            value = eval(last, scope)
            print(str(value)[:1500])
        except Exception:
            pass
    print(f'-- {time.time() - t:.1f}s', flush=True)
print('\nNOTEBOOK OK')
