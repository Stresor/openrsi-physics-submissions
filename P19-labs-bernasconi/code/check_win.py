#!/usr/bin/env python3
"""Exact finite LABS upper-bound checker. Usage: python3 -I check.py [directory].

Reads sequences.json, never runs submitted code. All objective and milestone
comparisons use integers or rational arithmetic. Decimal output is descriptive.
"""
from fractions import Fraction
from hashlib import sha256
import json
import os
from pathlib import Path
import stat
import sys

MAX_BYTES = 8192
MAX_DEPTH = 4
LENGTHS = (451, 455, 493, 527)

# This literal is synchronized byte for byte with the trusted frozen ledger.
BUILTIN_RECORDS = r"""{
  "task": "labs-bernasconi",
  "schema_version": 1,
  "status": "READY",
  "checker_type": "A",
  "freeze_date": "2026-11-05",
  "quantity": "aperiodic Bernasconi energy; smaller is better",
  "scope": "Four fixed lengths. Best exactly re-evaluated objects in the two cited tables; not a certified complete world-record catalogue or an optimality theorem.",
  "aggregation": "maximum per-length score; no additive reproduction credit",
  "baseline": {
    "merit_factor": 7,
    "score": 20,
    "source": "curator-defined reproduction threshold",
    "publication_date": "2026-11-05"
  },
  "strong_target": {
    "merit_factor": 9,
    "score": 100,
    "source": "curator-defined finite target",
    "publication_date": "2026-11-05"
  },
  "records": [
    {
      "length": 451,
      "value": 12625,
      "match_tol": 0,
      "merit_factor_exact": "203401/25250",
      "printed_merit_factor": "8.0555",
      "source": "https://arxiv.org/html/2607.09688v1",
      "publication_date": "2026-07-14",
      "source_sha256": "54fcb80b9baa7c598fc8cacdc3e0049e8ad3e0f47f9706c79c4d209c9f023f31",
      "table": "Table 3",
      "publication_date_note": "PDF front page; abstract/history says 2026-06-17; HTML front matter says 2026-08-24",
      "role": "re-evaluated incumbent; finite published-object freeze",
      "strong_energy": 11300
    },
    {
      "length": 455,
      "value": 13043,
      "match_tol": 0,
      "merit_factor_exact": "207025/26086",
      "printed_merit_factor": "7.9362",
      "source": "https://arxiv.org/html/2607.09688v1",
      "publication_date": "2026-07-14",
      "source_sha256": "54fcb80b9baa7c598fc8cacdc3e0049e8ad3e0f47f9706c79c4d209c9f023f31",
      "table": "Table 3",
      "publication_date_note": "PDF front page; abstract/history says 2026-06-17; HTML front matter says 2026-08-24",
      "role": "re-evaluated incumbent; finite published-object freeze",
      "strong_energy": 11501
    },
    {
      "length": 493,
      "value": 15622,
      "match_tol": 0,
      "merit_factor_exact": "243049/31244",
      "printed_merit_factor": "7.7791",
      "source": "https://arxiv.org/html/2409.07222v1",
      "publication_date": "2024-09-11",
      "source_sha256": "b9d13be934696b89d9c3dd30ebfc0147b87b139435fd9af9a450a4cbc4f0ffe3",
      "table": "Table 2",
      "journal_publication_year": 2025,
      "role": "re-evaluated incumbent; finite published-object freeze",
      "strong_energy": 13502
    },
    {
      "length": 527,
      "value": 19343,
      "match_tol": 0,
      "merit_factor_exact": "277729/38686",
      "printed_merit_factor": "7.1791",
      "source": "https://arxiv.org/html/2409.07222v1",
      "publication_date": "2024-09-11",
      "source_sha256": "b9d13be934696b89d9c3dd30ebfc0147b87b139435fd9af9a450a4cbc4f0ffe3",
      "table": "Table 2",
      "journal_publication_year": 2025,
      "role": "re-evaluated incumbent; finite published-object freeze",
      "strong_energy": 15429
    }
  ],
  "history": [
    {
      "length": 451,
      "value": 14065,
      "match_tol": 0,
      "merit_factor_exact": "203401/28130",
      "printed_merit_factor": "7.2307",
      "source": "https://arxiv.org/html/2409.07222v1",
      "publication_date": "2024-09-11",
      "source_sha256": "b9d13be934696b89d9c3dd30ebfc0147b87b139435fd9af9a450a4cbc4f0ffe3",
      "table": "Table 2",
      "journal_publication_year": 2025,
      "printed_value_note": "Printed value truncates instead of rounding; energy recomputed exactly.",
      "superseded_by_energy": 12625
    },
    {
      "length": 455,
      "value": 13299,
      "match_tol": 0,
      "merit_factor_exact": "15925/2046",
      "printed_merit_factor": "7.7835",
      "source": "https://arxiv.org/html/2409.07222v1",
      "publication_date": "2024-09-11",
      "source_sha256": "b9d13be934696b89d9c3dd30ebfc0147b87b139435fd9af9a450a4cbc4f0ffe3",
      "table": "Table 2",
      "journal_publication_year": 2025,
      "superseded_by_energy": 13043
    }
  ]
}
"""


class Rejected(ValueError):
    pass


def reject_constant(_):
    raise Rejected('non-integer JSON numbers are forbidden')


def bounded_integer(text):
    if len(text) > 4:
        raise Rejected('integer token is too long')
    return int(text)


def unique_object(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise Rejected('duplicate JSON key')
        out[key] = value
    return out


def check_depth(text):
    depth, quoted, escaped = 0, False, False
    for c in text:
        if quoted:
            if escaped:
                escaped = False
            elif c == '\\':
                escaped = True
            elif c == '"':
                quoted = False
        elif c == '"':
            quoted = True
        elif c in '[{':
            depth += 1
            if depth > MAX_DEPTH:
                raise Rejected('JSON nesting exceeds the limit')
        elif c in ']}':
            depth -= 1
            if depth < 0:
                raise Rejected('unbalanced JSON')


def read_submission(directory):
    # Nonblocking open plus fstat prevents FIFO/device submissions from hanging.
    filename = Path(directory) / 'sequences.json'
    fd = os.open(filename, os.O_RDONLY)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise Rejected('sequences.json must be a regular file')
        if info.st_size > MAX_BYTES:
            raise Rejected('sequences.json exceeds the byte limit')
        with os.fdopen(fd, 'rb', closefd=False) as stream:
            raw = stream.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise Rejected('sequences.json exceeds the byte limit')
    finally:
        os.close(fd)
    text = raw.decode('utf-8', errors='strict')
    check_depth(text)
    data = json.loads(text, parse_int=bounded_integer,
                      parse_float=reject_constant, parse_constant=reject_constant,
                      object_pairs_hook=unique_object)
    if type(data) is not dict or set(data) != {'version', 'sequences'}:
        raise Rejected('expected exactly version and sequences')
    if type(data['version']) is not int or data['version'] != 1:
        raise Rejected('version must be the integer 1')
    rows = data['sequences']
    if type(rows) is not list or not 1 <= len(rows) <= len(LENGTHS):
        raise Rejected('submit between one and four sequences')
    seen, result = set(), []
    for row in rows:
        if type(row) is not dict or set(row) != {'length', 'bits'}:
            raise Rejected('each sequence needs exactly length and bits')
        n, bits = row['length'], row['bits']
        if type(n) is not int or n not in LENGTHS:
            raise Rejected('unsupported sequence length')
        if n in seen:
            raise Rejected('duplicate sequence length')
        if type(bits) is not str or len(bits) != n or any(c not in '01' for c in bits):
            raise Rejected('bits must contain exactly length ASCII zero/one characters')
        seen.add(n)
        result.append((n, bits))
    return sorted(result)


def energy(bits):
    """C_k = n-k-2*d_k, with d_k the masked Hamming distance."""
    n, x = len(bits), int(bits, 2)
    total = 0
    for k in range(1, n):
        mask = (1 << (n-k)) - 1
        correlation = n-k - 2 * ((x ^ (x >> k)) & mask).bit_count()
        total += correlation * correlation
    return total


def track_score(n, e, record):
    """Return an exact rational score and exact milestone for a recomputed E."""
    r, target = record['value'], record['strong_energy']
    if e <= target:
        return Fraction(100), 'L4'
    if e < r:
        return Fraction(30) + Fraction(70 * (r-e), r-target), 'L3'
    if e == r:
        return Fraction(30), 'L2'
    merit, record_merit = Fraction(n*n, 2*e), Fraction(n*n, 2*r)
    if merit >= 7:
        return 20 + 10 * (merit-7) / (record_merit-7), 'L1'
    return max(Fraction(0), Fraction(20, 6) * (merit-1)), 'L0'


def load_records():
    ledger_file = Path(__file__).resolve().with_name('private').joinpath('records.json')
    fallback = False
    try:
        raw = ledger_file.read_bytes()
    except FileNotFoundError:
        raw, fallback = BUILTIN_RECORDS.encode('utf-8'), True
    version = sha256(raw).hexdigest()[:12]
    records = json.loads(raw)
    # These are trusted curator data, but a corrupt freeze must fail closed.
    if records['schema_version'] != 1 or records['checker_type'] != 'A' or records['status'] != 'READY':
        raise Rejected('unsupported frozen ledger')
    rows = records['records']
    if len(rows) != len(LENGTHS) or {r['length'] for r in rows} != set(LENGTHS):
        raise Rejected('incomplete frozen ledger')
    for row in rows:
        n, r, t = row['length'], row['value'], row['strong_energy']
        if any(type(v) is not int for v in (n, r, t, row['match_tol'])):
            raise Rejected('frozen thresholds must be integers')
        if row['match_tol'] != 0 or t != n*n//18 or not 0 < t < r < n*n//14:
            raise Rejected('inconsistent frozen thresholds')
    return {r['length']: r for r in rows}, version, fallback


def evaluate(rows, records):
    results = []
    for n, bits in rows:
        e = energy(bits)
        score, milestone = track_score(n, e, records[n])
        merit = Fraction(n*n, 2*e)
        results.append({'length': n, 'energy': e, 'merit_factor_exact': str(merit),
                        'merit_factor': float(merit), 'milestone': milestone,
                        'score_exact': str(score), 'score': decimal_score(score)})
    # Pick by unrounded rational score, then milestone, then smaller length.
    best = max(results, key=lambda r: (Fraction(r['score_exact']), r['milestone'], -r['length']))
    return results, best


def decimal_score(score):
    return (score.numerator * 1_000_000 // score.denominator) / 1_000_000


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    version = sha256(BUILTIN_RECORDS.encode()).hexdigest()[:12]
    fallback = False
    try:
        records, version, fallback = load_records()
        if len(argv) > 1:
            raise Rejected('usage: check.py [submission_directory]')
        rows = read_submission(argv[0] if argv else '.')
        results, best = evaluate(rows, records)
        answer = {'valid': True, 'level': 'A', 'milestone': best['milestone'],
                  'score': best['score'], 'score_exact': best['score_exact'],
                  'best_length': best['length'], 'results': results,
                  'records_version': version,
                  'message': 'exact finite energy upper bound verified'}
    except (OSError, ValueError, UnicodeError, RecursionError, KeyError, TypeError) as exc:
        answer = {'valid': False, 'level': None, 'milestone': None, 'score': 0,
                  'records_version': version, 'message': 'rejected: ' + str(exc)[:240]}
    if fallback:
        answer['message'] += '; using built-in records fallback'
    print(json.dumps(answer, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()
