"""Find commuting-involution symmetries of the crown18 coupling table.

Reads the built submission (paper labels + integer couplings), builds the
18x18 weight table W (nonzero K on the 14 nonzero orbits, 0 elsewhere), and
computes Aut(W) by colour refinement + backtracking.  Then selects up to 3
independent, pairwise commuting involutions (with the spin flip this gives
|G| = 2^(k+1) = 16... no: k perms + flip; blocks ~48620/2^(k+1)).
Saves the chosen permutations to symmetries.json.
"""
import json
from collections import defaultdict
from itertools import product

N = 18


def build_W(path):
    sub = json.load(open(path, encoding="utf-8"))
    cl = sub["clusters"][0]
    assert cl["n"] == N
    W = [[0] * N for _ in range(N)]
    for a, b, k in cl["couplings"]:
        W[a][b] = W[b][a] = k
    nz = sum(1 for a in range(N) for b in range(a + 1, N) if W[a][b] != 0)
    print(f"nonzero pairs: {nz} (expect 123)")
    assert nz == 123
    return W


def refine(W):
    color = [0] * N
    for _ in range(N + 2):
        sig, newc = {}, []
        for v in range(N):
            key = (color[v], tuple(sorted(W[v])))
            sig.setdefault(key, len(sig))
            newc.append(sig[key])
        if newc == color:
            break
        color = newc
    return color


def all_automorphisms(W, color):
    bycolor = defaultdict(list)
    for v in range(N):
        bycolor[color[v]].append(v)
    autos = []
    img = [-1] * N
    used = [False] * N
    nodes = [0]

    def search():
        nodes[0] += 1
        assert nodes[0] < 5_000_000, "search blew up"
        # choose unassigned vertex with most assigned nonzero-weight neighbours
        best, bestcnt = -1, -1
        for v in range(N):
            if img[v] != -1:
                continue
            cnt = sum(1 for w in range(N) if img[w] != -1 and W[v][w] != 0)
            if cnt > bestcnt:
                best, bestcnt = v, cnt
        v = best
        if v == -1:
            autos.append(tuple(img))
            return
        for u in bycolor[color[v]]:
            if used[u]:
                continue
            ok = True
            for w in range(N):
                if img[w] != -1 and W[u][img[w]] != W[v][w]:
                    ok = False
                    break
            if ok:
                img[v], used[u] = u, True
                search()
                img[v], used[u] = -1, False

    search()
    return autos, nodes[0]


def main():
    W = build_W("submission/decomposition.json")
    color = refine(W)
    print("colour classes:", sorted(defaultdict(int, {c: sum(1 for x in color if x == c) for c in set(color)}).items()))
    autos, nodes = all_automorphisms(W, color)
    print(f"|Aut(W)| = {len(autos)}  (search nodes {nodes})")

    # vertex orbits under Aut
    seen = set()
    vorb = []
    for v in range(N):
        if v in seen:
            continue
        orb = {p[v] for p in autos}
        seen |= orb
        vorb.append(sorted(orb))
    print("vertex orbits:", vorb)

    # involutions
    def inv(p):
        return all(p[p[i]] == i for i in range(N))

    def comp(p, q):
        return tuple(p[q[i]] for i in range(N))

    idn = tuple(range(N))
    involutions = [p for p in autos if p != idn and inv(p)]
    print(f"involutions: {len(involutions)}")
    for p in involutions:
        cycles = []
        s = set()
        for i in range(N):
            if i in s:
                continue
            c = [i]
            j = p[i]
            while j != i:
                c.append(j)
                j = p[j]
            s |= set(c)
            cycles.append(c)
        print("  inv:", "".join(f"({','.join(map(str, c))})" for c in cycles if len(c) > 1))

    def commutes(p, q):
        return all(p[q[i]] == q[p[i]] for i in range(N))

    # greedily pick independent commuting involutions, maximise k (<= 4)
    def closure_size(ps):
        grp = {idn}
        frontier = {idn}
        while frontier:
            nxt = set()
            for g in frontier:
                for p in ps:
                    h = comp(p, g)
                    if h not in grp:
                        grp.add(h)
                        nxt.add(h)
            frontier = nxt
        return len(grp)

    chosen = []
    for p in involutions:
        if any(not commutes(p, q) for q in chosen):
            continue
        trial = chosen + [p]
        if closure_size(trial) == 2 ** len(trial):
            chosen = trial
        if len(chosen) == 4:
            break
    print(f"chosen {len(chosen)} commuting involutions:")
    for p in chosen:
        print(" ", list(p))
    print(f"group generated: order {closure_size(chosen)}")
    with open("symmetries.json", "w", encoding="utf-8") as f:
        json.dump({"perms": [list(p) for p in chosen]}, f)
    print("saved symmetries.json")


if __name__ == "__main__":
    main()