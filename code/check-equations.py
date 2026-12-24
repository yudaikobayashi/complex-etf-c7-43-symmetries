"""Checks for the reduction and the symmetry reduction (independent of the GPU programs).
(1) the 15 equations of z7pair.eq are exactly the distinct off-diagonal |<u,v>|^2 of the 15 vectors
    1, P^m y, P^m z (random angles); (2) the 24 maps (multiplier a, exchange, conjugation) preserve the system;
(3) the numbering of jobs is that of rootBox in gpu/bbgpu.cpp (box of job J contains the points mapped back to J);
(4) the orbits of the 24 maps on the 2^24 jobs, computed by mapping points of the boxes, agree with
    gpu/z7pair-reps.txt (written by gpu/symmetry-reps.py) if present, and every orbit has a finished job with
    0 boxes left in ../results/z7pair-l24.out.xz.
Usage: python check-equations.py   (NumPy; about 2 GB of memory)
"""
import numpy as np, itertools, sys, os, lzma
HERE = os.path.dirname(os.path.abspath(__file__))
t = open(os.path.join(HERE, "z7pair.eq")).read().split(); nv, ne, dd = map(int, t[:3]); p = 3; EQ = []
for q in range(ne):
    nt = int(t[p]); p += 1; e = []
    for i in range(nt):
        n = int(t[p]); p += 1; e.append([(int(t[p+2*j]), int(t[p+2*j+1])) for j in range(n)]); p += 2*n
    EQ.append(e)
def evalEq(th):
    return np.array([abs(sum(np.exp(1j*sum(s*th[a] for a, s in tm)) for tm in e))**2 for e in EQ])
def vecs(th):
    x1 = np.concatenate([[1], np.exp(1j*th[:6])]); x2 = np.concatenate([[1], np.exp(1j*th[6:])]); return x1, x2
P = np.roll(np.eye(7), 1, axis=0)  # (P v)[k+1] = v[k]
def direct(th):
    x0 = np.ones(7); x1, x2 = vecs(th); X = [x0] + [np.linalg.matrix_power(P, m) @ x for x in (x1, x2) for m in range(7)]
    G = np.array([[abs(np.vdot(a, b))**2 for b in X] for a in X]); return G
rng = np.random.default_rng(1)
# (1) every equation value is one of the Gram entries, and every off-diagonal Gram entry value equals one of the equations
for trial in range(20):
    th = rng.uniform(0, 2*np.pi, 12); v = evalEq(th); G = direct(th)
    off = G[~np.eye(15, dtype=bool)]
    assert all(np.min(abs(off - x)) < 1e-9 for x in v), 'eq not a gram entry'
    assert all(np.min(abs(v - x)) < 1e-9 for x in off), 'gram entry not covered'
print('(1) 15 equations = exactly the distinct off-diagonal |<.,.>|^2 of the 15 vectors x0, P^m x1, P^m x2: OK')
# (2) invariance: maps on theta
def gmap(th, a, sw, cj):
    x1, x2 = vecs(th)
    if sw: x1, x2 = x2, x1
    y1 = np.array([x1[(a*k) % 7] for k in range(7)]); y2 = np.array([x2[(a*k) % 7] for k in range(7)])
    if cj: y1, y2 = y1.conj(), y2.conj()
    return np.mod(np.concatenate([np.angle(y1[1:]), np.angle(y2[1:])]), 2*np.pi)
G24 = [(a, sw, cj) for a in range(1, 7) for sw in (0, 1) for cj in (0, 1)]
for trial in range(20):
    th = rng.uniform(0, 2*np.pi, 12); v = np.sort(evalEq(th))
    for g in G24:
        assert np.allclose(np.sort(evalEq(gmap(th, *g))), v), g
print('(2) value multiset of the 15 equations invariant under all 24 maps: OK')
# (3) job -> box: emulate rootBox (center pi, half-width pi, split var l%12 by bit l)
def jobbox(job):
    c = np.full(12, np.pi); h = np.full(12, np.pi)
    for l in range(24):
        j = l % 12; h[j] /= 2; c[j] += h[j] if (job >> l) & 1 else -h[j]
    return c, h
def boxjob(th):  # job whose box contains th (interior point)
    job = 0
    for j in range(12):
        qq = int(th[j] // (np.pi/2)); b1, b2 = qq >> 1, qq & 1
        job |= b1 << j; job |= b2 << (12 + j)
    return job
for trial in range(2000):
    job = int(rng.integers(0, 1 << 24)); c, h = jobbox(job)
    th = c + h*rng.uniform(-0.999, 0.999, 12); assert boxjob(th) == job
print('(3) job <-> box map consistent with rootBox: OK')
# (4) orbit cover: images of the box (by mapping its centre) for all jobs, vectorised
idx = np.arange(1 << 24, dtype=np.int64)
Q = np.stack([2*((idx >> j) & 1) + ((idx >> (12+j)) & 1) for j in range(12)])  # quarter index per var
# semantic image of the quarter: map the centre (q+1/2) pi/2 through gmap on a few samples to learn the permutation/flip
def learn(g):
    th = (np.arange(12) * 0.37 + 0.11) % (2*np.pi); img = gmap(th, *g)
    perm = []; flip = g[2]
    for j in range(12):
        val = img[j]; src = [i for i in range(12) if abs(np.mod((-th[i] if flip else th[i]) - val + np.pi, 2*np.pi) - np.pi) < 1e-9]
        assert len(src) == 1; perm.append(src[0])
    return perm, flip
best = idx.copy()
for g in G24:
    perm, flip = learn(g)
    QQ = Q[perm]; QQ = 3 - QQ if flip else QQ
    img = np.zeros_like(idx)
    for j in range(12): img |= ((QQ[j] >> 1) << j) | ((QQ[j] & 1) << (12 + j))
    # check semantic on random boxes
    for trial in range(200):
        job = int(rng.integers(0, 1 << 24)); c, h = jobbox(job); th = c + h*rng.uniform(-0.99, 0.99, 12)
        assert boxjob(gmap(th, *g)) == img[job], (g, job)
    best = np.minimum(best, img)
reps, cnt = np.unique(best, return_counts=True)
print('(4) orbits', len(reps), 'sum', cnt.sum())
rf = os.path.join(HERE, "gpu", "z7pair-reps.txt")
if os.path.exists(rf):
    F = np.loadtxt(rf, dtype=np.int64)
    print('    reps file rows', len(F), 'same reps', np.array_equal(F[:, 0], reps), 'same counts', np.array_equal(F[:, 1], cnt))
done = set()
for line in lzma.open(os.path.join(HERE, "..", "results", "z7pair-l24.out.xz"), "rt"):
    tt = line.split()
    if tt and tt[0] == 'job':
        assert tt[7] == '0' and not tt[5].startswith('>'); done.add(int(tt[1]))
print('    every orbit rep has a finished job line with left 0:', set(reps.tolist()) <= done, 'extra', len(done - set(reps.tolist())))
