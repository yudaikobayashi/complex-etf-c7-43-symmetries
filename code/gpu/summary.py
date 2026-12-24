# 本番の集計: 済みの job 数, 箱の総数, 残った箱 (left>0) や打ち切り (>=) の有無。全部済んで left=0 なら Z7 単独の対は実解なし。
import sys, os
here = os.path.dirname(os.path.abspath(__file__))
reps = {}
for line in open(os.path.join(here, 'z7pair-reps.txt')):
    j, c = line.split(); reps[int(j)] = int(c)
done = {}; left = 0; capped = 0
fn = os.path.join(here, 'z7pair-l24.out')
if os.path.exists(fn):
    for line in open(fn):
        if line.startswith('job '):
            t = line.split(); j = int(t[1]); b = t[5]
            if b.startswith('>='): capped += 1; b = b[2:]
            done[j] = int(b); left += int(t[7])
nd = sum(1 for j in reps if j in done)
tot = sum(done.values())
print(f'jobs done {nd}/{len(reps)} ({100*nd/len(reps):.2f}%), boxes {tot:.4e}, left {left}, capped {capped}')
if nd == len(reps) and left == 0 and capped == 0:
    print('ALL DONE, no box left: Z7 alone (x0 + 2 orbits) has no real solution')
