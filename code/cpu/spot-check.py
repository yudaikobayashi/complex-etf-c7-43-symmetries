# CPU spot check: rerun a random sample of the jobs of the GPU production run with the independent
# directed-rounding program interval-bb (tests 1 and 2 only). Strata by the GPU cost of the job:
# A (<= 1e4 boxes), B and B2 (1e4..1e6 / 1e4..2e5), C (2e5..3e6), E (from the first 1408 jobs, run by an earlier
# build of the host program), U (uniform among jobs with <= 1e7 boxes). Two threads, idle priority (Windows).
# Usage: python spot-check.py   (needs interval-bb.exe and exp-table.bin here; output cpu-spot-check.txt, resumable)
import random, subprocess, sys, os, lzma, concurrent.futures as cf
here = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(here, '..', '..', 'results', 'z7pair-l24.out.xz')
EQ = os.path.join(here, '..', 'z7pair.eq')
LINES = lzma.open(OUT, 'rt').readlines()
gb = {}
for line in LINES:
    t = line.split()
    if t and t[0] == 'job': gb[int(t[1])] = int(t[5])
rng = random.Random(20261224)
def pick(lo, hi, n):
    c = sorted(j for j, b in gb.items() if lo < b <= hi); return rng.sample(c, n)
sample = [(j, 'A') for j in pick(0, 1e4, 100)] + [(j, 'B') for j in pick(1e4, 1e6, 100)[:5]]
sample += [(j, 'B2') for j in pick(1e4, 2e5, 140)] + [(j, 'C') for j in pick(2e5, 3e6, 15)]
first = [int(l.split()[1]) for l in LINES[:1408] if l.startswith('job ')]
sample += [(j, 'E') for j in rng.sample([j for j in first if 1e3 < gb[j] <= 2e5], 30)]
allj = sorted(gb); unif = []
while len(unif) < 4:
    j = rng.choice(allj)
    if gb[j] <= 1e7 and j not in unif: unif.append(j)
sample += [(j, 'U') for j in unif]
res = os.path.join(here, 'cpu-spot-check.txt')
done = set()
if os.path.exists(res):
    for line in open(res):
        if line.startswith('job '): done.add(int(line.split()[1]))
def run(jt):
    j, tag = jt
    r = subprocess.run([os.path.join(here, 'interval-bb.exe'), os.path.join(here, 'exp-table.bin'), EQ, '24', str(j)],
                       capture_output=True, text=True, creationflags=0x40)
    return f"{r.stdout.strip()} gpu {gb[j]} stratum {tag} rc {r.returncode} {r.stderr.strip()}"
order = {'A': 0, 'B': 1, 'B2': 2, 'E': 3, 'C': 4, 'U': 5}
todo = sorted([x for x in sample if x[0] not in done], key=lambda x: order[x[1]])
with cf.ThreadPoolExecutor(2) as ex, open(res, 'a') as f:
    for s in ex.map(run, todo):
        f.write(s + '\n'); f.flush()
print('finished', len(sample))
