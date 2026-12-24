"""Build a certification submission directory from refined candidates.

Reads refine_results.json, picks the best per-channel rational q, reconstructs
the rows in the record's export convention (full Y-basis state @ rotation(64).conj(),
rows stacked real/imag), and writes bb84.json + 2pauli.json into a target dir.
"""
import sys, json
from fractions import Fraction
from pathlib import Path
import numpy as np

REFS = Path(r'C:\Users\Alex\Desktop\physics\task12_bb84\refs\opb-p12-bb84-threshold-l3-main\src')
sys.path.insert(0, str(REFS))
from search import rotation  # noqa: E402

N = 64
HERE = Path(__file__).resolve().parent
OUTDIRS = Path(r'C:\Users\Alex\Desktop\physics\task12_bb84\work\campaign\out')


RESULTS_FILE = 'refine_results.json'


def load_best(channel):
    data = json.loads((HERE / RESULTS_FILE).read_text())
    best = data['best'][channel]
    # best['file'] is like bb84_B26_full.npy ; channel prefix already in name
    npy = OUTDIRS / best['file']
    q_str = best['q_frac']
    return npy, q_str, best


def build(channel, npy, q_str, dest_dir):
    vec = np.load(str(npy)).astype(float)          # flat (130,) C-order
    state = vec.reshape(2, N + 1)                   # Y-basis (2,65)
    transform = rotation(N)
    amplitudes = state @ transform.conj()
    rows = np.stack([amplitudes.real, amplitudes.imag], axis=-1)
    record = dict(n=N, q=q_str, rows=rows.tolist())
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f'{channel}.json').write_text(json.dumps(record))
    size = (dest / f'{channel}.json').stat().st_size
    print(f'{channel}: q={q_str} rows={len(rows)} file_bytes={size} -> {dest / (channel + ".json")}')
    return record


def main():
    global RESULTS_FILE
    dest = sys.argv[1] if len(sys.argv) > 1 else str(HERE / 'submission_candidate')
    if len(sys.argv) > 2:
        RESULTS_FILE = sys.argv[2]
    for channel in ('bb84', '2pauli'):
        npy, q_str, best = load_best(channel)
        print(f'{channel}: using {best["file"]} q={q_str} ic_at_frac={best["ic_at_frac"]:.3e} '
              f'above_record={best["above_record"]:+.3e}')
        build(channel, npy, q_str, dest)


if __name__ == '__main__':
    main()