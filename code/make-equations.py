# 区間分枝限定用の式ファイル: 各式 = |sum_terms e^{i phi}|^2 = d-1, phi = sum sg*th[var]
# 型: g21 (Z7:Z3 の 1 軌道), z14 (Z7x<K> の 1 軌道), z7pair, z3k (位数3 の k 軌道), ctrl3 (d=3 Z3 2 軌道)
import sys
typ=sys.argv[1]; out=sys.argv[2]
def var(i,j,d): return None if j==0 else i*(d-1)+j-1
eqs=[]; d=7; nv=6
def ip(i,l,perm,conj,d):
    # <x_i, g x_l>, g = perm (unitary) or perm∘K (conj=1).  (g v)[perm[j]] = v[j] (or conj v[j])
    ts=[]
    for j in range(d):
        t=[]
        a=var(i,perm[j],d)
        if a is not None: t.append((a,-1))
        b=var(l,j,d)
        if b is not None: t.append((b,-1 if conj else 1))
        ts.append(t)
    return ts
def sumx(i,d): return [[(var(i,j,d),1)] if j else [] for j in range(d)]
def comp(p,q): return [p[q[j]] for j in range(len(q))]
def group(gens,d):
    idp=tuple(range(d)); G={idp}; fr=[idp]
    while fr:
        nf=[]
        for p in fr:
            for g in gens:
                q=tuple(g[p[j]] for j in range(d))
                if q not in G: G.add(q); nf.append(q)
        fr=nf
    return sorted(G)
def inv(p): r=[0]*len(p); [r.__setitem__(p[j],j) for j in range(len(p))]; return tuple(r)
cyc7=[1,2,3,4,5,6,0]; mul2=[0,2,4,6,1,3,5]; idp=list(range(7))
if typ=='g21':
    G=group([cyc7,mul2],7); eqs.append(sumx(0,7)); seen=set()
    for p in G:
        if p==tuple(idp) or p in seen: continue
        seen.add(p); seen.add(inv(p)); eqs.append(ip(0,0,p,0,7))
elif typ=='z14':
    eqs.append(sumx(0,7)); P=[tuple(idp)]
    for m in range(6): P.append(tuple(comp(cyc7,list(P[-1]))))
    for m in (1,2,3): eqs.append(ip(0,0,P[m],0,7))
    for m in (0,1,2,3): eqs.append(ip(0,0,P[m],1,7))
elif typ=='z7pair':
    nv=12; P=[tuple(idp)]
    for m in range(6): P.append(tuple(comp(cyc7,list(P[-1]))))
    for i in range(2):
        eqs.append(sumx(i,7))
        for m in (1,2,3): eqs.append(ip(i,i,P[m],0,7))
    for m in range(7): eqs.append(ip(0,1,P[m],0,7))
elif typ=='z6d3':
    d=3; nv=2; P=[(0,1,2),(1,2,0),(2,0,1)]
    eqs.append(sumx(0,3)); eqs.append(ip(0,0,P[1],0,3))
    for m in range(3): eqs.append(ip(0,0,P[m],1,3))
elif typ=='ctrl3':
    d=3; nv=4; c=[1,2,0]; P=[(0,1,2),(1,2,0),(2,0,1)]
    for i in range(2):
        eqs.append(sumx(i,3)); eqs.append(ip(i,i,P[1],0,3))
    for m in range(3): eqs.append(ip(0,1,P[m],0,3))
with open(out,'w') as f:
    f.write(f'{nv} {len(eqs)} {d-1}\n')
    for e in eqs:
        f.write(str(len(e))+' '+' '.join(str(len(t))+' '+' '.join(f'{a} {s}' for a,s in t) for t in e)+'\n')
print(typ,nv,'vars',len(eqs),'eqs')
