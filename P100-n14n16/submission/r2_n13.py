import numpy as np, json
from cyclic import enumerate_codes
from qdist import polys, threshold
n = 13
for i, (lab, C) in enumerate(enumerate_codes(n)):
    if lab == "f1:L(0:1)|f3:L(1:0)|d1:0":
        d, F = polys(C, np.zeros(2 * n, dtype=int), n)
        th = threshold(d, F, grid=20000)
        print(lab, "direct C^perp threshold", th); assert abs(th - 0.2938327050683) < 1e-9
        rows = ["".join(map(str, r)) for r in C]
        json.dump({"n": n, "stabilizers": rows, "origin": "0" * (2 * n)}, open("best_n13_protocol.json", "w"), indent=1)
        break
