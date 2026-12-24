"""Enclosures of exp(2 pi i a / 2^15) and exp(2 pi i b / 2^30), a,b < 2^15, as double intervals.

Each value v is computed with mpmath at 200 bits; x = nearest double, and [nextafter(x,-inf), nextafter(x,+inf)]
is checked (in mpmath) to contain v with margin larger than mpmath's error (2^-150).
Output: binary file of 2 * 32768 * 4 doubles (cos_lo, cos_hi, sin_lo, sin_hi), table 1 then table 2.
"""
import sys, math, struct
import mpmath as mp
mp.mp.prec = 200
eps = mp.mpf(2) ** -150

def enc(v):
    x = float(v); lo = math.nextafter(x, -math.inf); hi = math.nextafter(x, math.inf)
    lo = min(lo, x - 2.0 ** -100); hi = max(hi, x + 2.0 ** -100)
    assert mp.mpf(lo) < v - eps and mp.mpf(hi) > v + eps
    return lo, hi

out = bytearray()
for K in (15, 30):
    for a in range(1 << 15):
        ang = 2 * mp.pi * a / mp.mpf(2) ** K
        c0, c1 = enc(mp.cos(ang)); s0, s1 = enc(mp.sin(ang))
        out += struct.pack("<4d", c0, c1, s0, s1)
open(sys.argv[1], "wb").write(out)
print("written", len(out), "bytes")
