#!/usr/bin/env python3
"""Build sequences.json from the best results/*.json, then verify with check.py."""
import glob
import json
import re
from pathlib import Path

RES = Path('results')
OUT = Path('submission')
OUT.mkdir(exist_ok=True)

# Collect best energy per allowed length.
best = {}
for f in glob.glob(str(RES / 'best_*.json')):
    try:
        j = json.loads(Path(f).read_text())
    except Exception:
        continue
    n = j.get('length')
    bits = j.get('bits', '')
    e = j.get('energy')
    if n not in (451, 455, 493, 527):
        continue
    if not bits or set(bits) - {'0', '1'} or len(bits) != n:
        continue
    if e is None:
        continue
    if n not in best or e < best[n][0]:
        best[n] = (e, bits, Path(f).name)

seqs = [{'length': n, 'bits': best[n][1]} for n in sorted(best)]
doc = {'version': 1, 'sequences': seqs}
text = json.dumps(doc, separators=(',', ':'))
(OUT / 'sequences.json').write_text(text)
print('bytes:', len(text.encode('utf-8')))
for n in sorted(best):
    e, bits, src = best[n]
    print(f'  n={n} E={e} from {src}')