# z7pair (12 角度, 2 本 x 6) の L=24 の job (各変数を 4 等分した格子) を対称性の群 (位数 24) の軌道でまとめ、
import ctypes; ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x40)  # Idle
# 代表 (軌道で最小の job 番号) と軌道の大きさを出力する。
#   群: 共役 θ -> -θ (格子の番号 q -> 3-q), 乗数 a in Z7^* (θ'_{i,k} = θ_{i,ak}), 2 本の入れ替え。
#   根拠: 式の集合がこれらで不変 (LOG.md §3)。閉じた箱 g(B) は格子の箱なので、代表の箱を全部消せば全体が消える。
# 使い方: python symreps.py 出力ファイル
import numpy as np, sys
L = 24; NV = 12
idx = np.arange(1 << L, dtype=np.int64)
q = np.zeros((NV, 1 << L), dtype=np.int8)
for j in range(NV):
    q[j] = 2 * ((idx >> j) & 1) + ((idx >> (12 + j)) & 1)
def enc(qq):
    r = np.zeros(1 << L, dtype=np.int64)
    for j in range(NV):
        r |= ((qq[j] >> 1) & 1).astype(np.int64) << j
        r |= (qq[j] & 1).astype(np.int64) << (12 + j)
    return r
def var(i, k): return i * 6 + (k - 1)
best = idx.copy(); seen = []
for a in range(1, 7):
    for sw in (0, 1):
        for cj in (0, 1):
            perm = [0] * NV   # 新しい変数 var(i,k) <- 古い var(i', a k)
            for i in range(2):
                for k in range(1, 7):
                    perm[var(i, k)] = var(i ^ sw, (a * k) % 7)
            qq = q[perm]
            if cj: qq = (3 - qq).astype(np.int8)
            img = enc(qq)
            np.minimum(best, img, out=best)
            seen.append((a, sw, cj))
            print('element', a, sw, cj, flush=True)
reps, counts = np.unique(best, return_counts=True)
print('orbits', len(reps), 'check sum', counts.sum())
with open(sys.argv[1], 'w') as f:
    for r, c in zip(reps, counts): f.write(f'{r} {c}\n')
