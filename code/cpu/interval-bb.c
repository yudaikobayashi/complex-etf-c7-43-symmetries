/* Rigorous interval branch and bound (written from scratch, independent of bbgen.c).

   System: |h_q(theta)|^2 = D, h_q(theta) = sum_t exp(i phi_t(theta)), phi_t = sum_j a_tj theta_j (integers a_tj).
   Claim checked: no real solution with theta in [0,2pi]^NV.

   Coordinates: theta_j = 2 pi s_j, s_j in [0,1].  A box is s_j in [n_j 2^-30 - 2^-k_j, n_j 2^-30 + 2^-k_j]
   with integers n_j, k_j; boxes are split exactly (integer arithmetic), so the leaves cover [0,1]^NV.
   At the centre, phi_t / (2 pi) = (sum_j a_tj n_j) 2^-30 exactly, and exp(i phi_t) = T1[m >> 15] T2[m & 32767]
   (m = that integer mod 2^30) with table enclosures from make-table.py (verified in mpmath).
   Arithmetic: all floating point runs with rounding mode FE_UPWARD; a lower bound of x op y is computed as
   -((-x) op y) etc.  So every computed lower/upper bound is a true lower/upper bound.

   Exclusion test for one equation h on a box (centre c, half-widths r_j in theta, r_j <= TWOPI_UP 2^-k_j):
     w_t = sum_j |a_tj| r_j,   |phi_t(theta) - phi_t(c)| <= w_t.
     (1) | |h(theta)| - |h(c)| | <= S = sum_t w_t.
     (2) h(theta) = h(c) + sum_j g_j delta_j + R, g_j = sum_t i a_tj e^{i phi_t(c)}, |R| <= Rb = sum_t w_t^2 / 2.
         For any complex u != 0: |h| >= Re(u h)/|u| and |h| <= |u h|/|u|; u = conj(h(c))/|h(c)| approximately.
   Exclude if lower bound of |h|^2 > D or upper bound of |h|^2 < D for some equation.
   Leaves are split at the widest variable (lowest index on ties); a box with r_j < MINR for all j that is not
   excluded is reported as LEFT.

   usage: interval-bb table.bin eqfile L job      (the first L splits are fixed by the bits of job)
*/
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <fenv.h>
#include <stdint.h>
#pragma STDC FENV_ACCESS ON

#define MAXV 16
#define MAXT 32
#define MAXE 64
#define KM 30
#define MINR 1e-6
static const double TWOPI_UP = 6.283185307179587; /* > 2 pi; checked at start */

typedef struct { double lo, hi; } iv;
static inline double dn_add(double a, double b){ return -((-a) - b); }
static inline double dn_sub(double a, double b){ return -((-a) + b); }
static inline double dn_mul(double a, double b){ return -((-a) * b); }
static inline double dn_div(double a, double b){ return -((-a) / b); }  /* b > 0 */
static inline iv iadd(iv a, iv b){ iv r = { dn_add(a.lo, b.lo), a.hi + b.hi }; return r; }
static inline iv ineg(iv a){ iv r = { -a.hi, -a.lo }; return r; }
static inline iv imul(iv a, iv b){
  double p1 = a.lo*b.lo, p2 = a.lo*b.hi, p3 = a.hi*b.lo, p4 = a.hi*b.hi;
  double q1 = dn_mul(a.lo,b.lo), q2 = dn_mul(a.lo,b.hi), q3 = dn_mul(a.hi,b.lo), q4 = dn_mul(a.hi,b.hi);
  iv r; r.hi = fmax(fmax(p1,p2),fmax(p3,p4)); r.lo = fmin(fmin(q1,q2),fmin(q3,q4)); return r; }
static inline iv ismul(double s, iv a){ /* s exact */
  iv r; if (s >= 0){ r.lo = dn_mul(s, a.lo); r.hi = s * a.hi; } else { r.lo = dn_mul(s, a.hi); r.hi = s * a.lo; } return r; }
static inline double ivmaxabs(iv a){ return fmax(fabs(a.lo), fabs(a.hi)); }
static inline double ivminabs(iv a){ if (a.lo <= 0 && a.hi >= 0) return 0; return fmin(fabs(a.lo), fabs(a.hi)); }
static double sqrt_up(double x){ double y = sqrt(x); while (dn_mul(y, y) < x) y = nextafter(y, INFINITY); return y; }
static double sqrt_dn(double x){ if (x <= 0) return 0; double y = sqrt(x); while (y * y > x) y = nextafter(y, 0); return y; }

typedef struct { iv re, im; } ci;
static inline ci cmul(ci a, ci b){
  ci r; r.re = iadd(imul(a.re,b.re), ineg(imul(a.im,b.im))); r.im = iadd(imul(a.re,b.im), imul(a.im,b.re)); return r; }

typedef struct { int n; int var[4]; int cf[4]; } term;
typedef struct { int nt; term t[MAXT]; } eqn;
static eqn E[MAXE]; static int NE, NV; static double D;
static ci T1[1<<15], T2[1<<15];

static int exclude(const int64_t *n, const int *k){
  double r[MAXV];
  for (int j = 0; j < NV; j++) r[j] = ldexp(TWOPI_UP, -k[j]);   /* exact scaling */
  for (int q = 0; q < NE; q++){ eqn *e = &E[q];
    ci h = {{0,0},{0,0}}; ci g[MAXV]; for (int j = 0; j < NV; j++){ g[j].re.lo=g[j].re.hi=g[j].im.lo=g[j].im.hi=0; }
    double S = 0, Rb = 0;
    for (int i = 0; i < e->nt; i++){ term *t = &e->t[i];
      int64_t m = 0; double w = 0;
      for (int j = 0; j < t->n; j++){ m += (int64_t)t->cf[j] * n[t->var[j]]; w += fabs((double)t->cf[j]) * r[t->var[j]]; }
      m &= ((int64_t)1 << KM) - 1;
      ci z = cmul(T1[m >> 15], T2[m & 32767]);
      h.re = iadd(h.re, z.re); h.im = iadd(h.im, z.im);
      for (int j = 0; j < t->n; j++){ double a = t->cf[j]; int v = t->var[j];
        /* i a z = (-a z.im, a z.re) */
        g[v].re = iadd(g[v].re, ismul(-a, z.im)); g[v].im = iadd(g[v].im, ismul(a, z.re)); }
      S += w; Rb += w * w * 0.5;
    }
    /* (1) */
    double Hlo = sqrt_dn(dn_add(dn_mul(ivminabs(h.re), ivminabs(h.re)), dn_mul(ivminabs(h.im), ivminabs(h.im))));
    double Hhi = sqrt_up(ivmaxabs(h.re)*ivmaxabs(h.re) + ivmaxabs(h.im)*ivmaxabs(h.im));
    double lo = dn_sub(Hlo, S), hi = Hhi + S;
    /* (2) */
    double mr = 0.5*(h.re.lo + h.re.hi), mi = 0.5*(h.im.lo + h.im.hi), mm = sqrt(mr*mr + mi*mi);
    double ur = 1, ui = 0; if (mm > 1e-200){ ur = mr / mm; ui = -mi / mm; }
    double u2lo = dn_add(dn_mul(ur,ur), dn_mul(ui,ui)), u2hi = ur*ur + ui*ui;
    double ulo = sqrt_dn(u2lo), uhi = sqrt_up(u2hi);
    iv Pre = iadd(ismul(ur, h.re), ismul(-ui, h.im)), Pim = iadd(ismul(ur, h.im), ismul(ui, h.re));
    double sr = 0, si = 0;
    for (int j = 0; j < NV; j++){
      iv Qre = iadd(ismul(ur, g[j].re), ismul(-ui, g[j].im)), Qim = iadd(ismul(ur, g[j].im), ismul(ui, g[j].re));
      sr += ivmaxabs(Qre) * r[j]; si += ivmaxabs(Qim) * r[j]; }
    double uR = uhi * Rb;
    double num = dn_sub(dn_sub(Pre.lo, sr), uR);
    if (num > 0){ double l2 = dn_div(num, uhi); if (l2 > lo) lo = l2; }
    if (ulo > 0){
      double a1 = Pre.hi + sr + uR, a2 = -Pre.lo + sr + uR, b1 = Pim.hi + si + uR, b2 = -Pim.lo + si + uR;
      double am = fmax(a1, a2), bm = fmax(b1, b2);
      double h2 = sqrt_up(am*am + bm*bm) / ulo; if (h2 < hi) hi = h2; }
    if (lo > 0 && dn_mul(lo, lo) > D) return 1;
    if (hi * hi < D) return 1;
  }
  return 0;
}

typedef struct { int64_t n[MAXV]; int k[MAXV]; } box;
static int widest(const box *b){ int jm = 0; for (int j = 1; j < NV; j++) if (b->k[j] < b->k[jm]) jm = j; return jm; }

int main(int argc, char **argv){
  if (argc < 5){ fprintf(stderr, "usage: interval-bb table.bin eqfile L job\n"); return 2; }
  if (fesetround(FE_UPWARD) != 0){ fprintf(stderr, "fesetround failed\n"); return 3; }
  { volatile double one = 1.0, tiny = 0x1p-80; volatile double a = one + tiny, b = one - tiny;
    if (!(a > 1.0) || !(b == 1.0)){ fprintf(stderr, "rounding mode not upward\n"); return 3; }
    volatile double x = 2.0; volatile double s = sqrt_up(x), t = sqrt_dn(x);
    if (!(t < s)) { fprintf(stderr, "sqrt check\n"); return 3; } }
  /* TWOPI_UP > 2 pi: 2 pi < 6.28318530717958648 and TWOPI_UP's decimal value exceeds it */
  if (!(TWOPI_UP > 6.2831853071795864)){ fprintf(stderr, "twopi\n"); return 3; }
  FILE *tf = fopen(argv[1], "rb"); double buf[4];
  for (int K = 0; K < 2; K++) for (int a = 0; a < (1<<15); a++){
    if (fread(buf, sizeof(double), 4, tf) != 4) return 4;
    ci z; z.re.lo = buf[0]; z.re.hi = buf[1]; z.im.lo = buf[2]; z.im.hi = buf[3];
    if (K == 0) T1[a] = z; else T2[a] = z; }
  fclose(tf);
  FILE *f = fopen(argv[2], "r"); int Di;
  if (fscanf(f, "%d %d %d", &NV, &NE, &Di) != 3) return 2; D = Di;
  if (NV > MAXV || NE > MAXE) return 2;
  for (int q = 0; q < NE; q++){ if (fscanf(f, "%d", &E[q].nt) != 1 || E[q].nt > MAXT) return 2;
    for (int i = 0; i < E[q].nt; i++){ term *t = &E[q].t[i]; if (fscanf(f, "%d", &t->n) != 1 || t->n > 4) return 2;
      for (int j = 0; j < t->n; j++) if (fscanf(f, "%d %d", &t->var[j], &t->cf[j]) != 2) return 2; } }
  fclose(f);
  int L = atoi(argv[3]); long job = atol(argv[4]);
  box b; for (int j = 0; j < NV; j++){ b.n[j] = (int64_t)1 << (KM-1); b.k[j] = 1; }
  for (int l = 0; l < L; l++){ int j = widest(&b); int64_t hstep = (int64_t)1 << (KM - b.k[j] - 1);
    b.k[j]++; b.n[j] += ((job >> l) & 1) ? hstep : -hstep; }
  size_t cap = 1 << 12, sp = 0; box *st = malloc(cap * sizeof(box)); st[sp++] = b;
  long long nproc = 0, nleft = 0; int maxk = 0;
  while (sp){ box x = st[--sp]; nproc++;
    if (exclude(x.n, x.k)) continue;
    int j = widest(&x);
    if (ldexp(TWOPI_UP, -x.k[j]) < MINR){ nleft++;
      if (nleft <= 20){ printf("LEFT"); for (int i = 0; i < NV; i++) printf(" %.12f", 2*M_PI*ldexp((double)x.n[i], -KM)); printf("\n"); }
      continue; }
    if (x.k[j] >= KM - 1){ fprintf(stderr, "depth overflow\n"); return 5; }
    if (sp + 2 > cap){ cap *= 2; st = realloc(st, cap * sizeof(box)); }
    int64_t hstep = (int64_t)1 << (KM - x.k[j] - 1);
    box y = x; x.k[j]++; y.k[j]++; x.n[j] -= hstep; y.n[j] += hstep; if (x.k[j] > maxk) maxk = x.k[j];
    st[sp++] = x; st[sp++] = y;
  }
  printf("job %ld L %d boxes %lld left %lld maxk %d\n", job, L, nproc, nleft, maxk);
  return 0;
}
