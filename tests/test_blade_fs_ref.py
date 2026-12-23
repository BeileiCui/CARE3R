#!/usr/bin/env python
"""Unit tests for BladeMonotonicLoss(ref='fs') -- the FS shape reference.

Run:  python tests/test_blade_fs_ref.py

What is checked, and why each one is a trap rather than a formality:

 1. A blade that matches FS exactly scores 0.
 2. TWO-SIDED: a tip ABOVE FS is penalised.  This is the whole point -- ref='line'
    cannot see it, and if this test passes under a one-sided relu the branch is broken.
 3. A tip BELOW FS is penalised too, symmetrically.
 4. TRANSLATION INVARIANCE: shifting the WHOLE predicted blade by a constant must not
    change the loss.  Without shaft-centring this is the 2026-09-18 runaway -- an
    unbounded free descent direction, since REL leaves the blade no depth anchor.
 5. SCALE-DISAGREEMENT ROBUSTNESS: shifting FS by a constant must not change it either.
 6. FS's INVALID pixels (z == 0) must not drag the reference.  A bin whose FS pixels are
    partly invalid must score the same as one where they are simply absent.
 7. Bins are cut on the FULL mask for BOTH profiles, so the comparison is per-bin.
 8. The tolerance is honoured: a deviation smaller than tol scores 0.
 9. `zbar` (the runaway guard) still reports the blade's UNCENTRED mean depth; a centred
    profile has mean 0 by construction and could not report a runaway.
10. Gradient flows to the prediction and NOT to the FS reference.
"""
import sys, os
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from care3r.models.loss import BladeMonotonicLoss

H = W = 64
NB = 12


def make(zprof_pred, zprof_fs, fs_invalid_frac=0.0):
    """A synthetic horizontal blade: column u indexes arc length, so bin(u) is linear.

    Both profiles are given as length-NB lists of per-bin depths.
    """
    m = torch.zeros(1, 1, H, W)
    m[0, 0, 28:36, 4:60] = 1.0                      # a horizontal bar, tip at large u
    def build(prof):
        z = torch.zeros(1, 1, H, W)
        for u in range(4, 60):
            b = min(int((u - 4) / 56.0 * NB), NB - 1)
            z[0, 0, 28:36, u] = prof[b]
        return z
    zp, zf = build(zprof_pred), build(zprof_fs)
    if fs_invalid_frac > 0:
        n = int(8 * fs_invalid_frac)
        zf[0, 0, 28:28 + n, :] = 0.0                # FS invalid rows -> z == 0
    def pts(z):
        p = torch.zeros(1, 1, H, W, 3)
        p[..., 2] = z[0]
        return p
    tip = torch.tensor([[[59.0, 32.0]]])
    return pts(zp), m.bool(), tip, pts(zf)


def run(pred_prof, fs_prof, tol=0.0, invalid=0.0, shaft_frac=0.75):
    lp, m, tip, gt = make(pred_prof, fs_prof, invalid)
    lp = lp.clone().requires_grad_(True)
    L = BladeMonotonicLoss(tol_mm=tol, n_bins=NB, min_px=4.0, min_blade_px=50.0,
                           ref='fs', shaft_frac=shaft_frac)
    loss, px, zbar = L(lp, m, tip, norm_factor=None, gt_local_pts=gt)
    return loss, px, zbar, lp


ok = 0
fail = []
def check(name, cond, extra=""):
    global ok
    if cond:
        ok += 1
        print(f"  PASS  {name}  {extra}")
    else:
        fail.append(name)
        print(f"  FAIL  {name}  {extra}")


flat = [10.0 + 0.5 * i for i in range(NB)]          # a straight rising blade

print("BladeMonotonicLoss(ref='fs')")

# 1 exact match
l, _, _, _ = run(flat, flat)
check("1 exact match -> 0", abs(float(l)) < 1e-5, f"loss={float(l):.2e}")

# 2 tip ABOVE FS  (the residual ref='line' cannot see)
up = flat.copy()
for i in range(NB - 3, NB):
    up[i] += 2.0
l_up, _, _, _ = run(up, flat)
check("2 tip above FS penalised (TWO-SIDED)", float(l_up) > 0.5, f"loss={float(l_up):.3f}")

# 3 tip BELOW FS
dn = flat.copy()
for i in range(NB - 3, NB):
    dn[i] -= 2.0
l_dn, _, _, _ = run(dn, flat)
check("3 tip below FS penalised", float(l_dn) > 0.5, f"loss={float(l_dn):.3f}")
check("3b symmetric", abs(float(l_up) - float(l_dn)) < 1e-4,
      f"up={float(l_up):.4f} dn={float(l_dn):.4f}")

# 4 translation invariance of the PREDICTION
l_a, _, _, _ = run(up, flat)
l_b, _, _, _ = run([z + 7.0 for z in up], flat)
check("4 prediction translation invariant", abs(float(l_a) - float(l_b)) < 1e-4,
      f"{float(l_a):.5f} vs {float(l_b):.5f}")

# 5 translation invariance of the FS REFERENCE
l_c, _, _, _ = run(up, [z + 5.0 for z in flat])
check("5 FS translation invariant", abs(float(l_a) - float(l_c)) < 1e-4,
      f"{float(l_a):.5f} vs {float(l_c):.5f}")

# 6 FS invalid pixels must not drag the reference
l_d, _, _, _ = run(up, flat, invalid=0.5)
check("6 FS invalid (z=0) pixels excluded", abs(float(l_a) - float(l_d)) < 1e-4,
      f"clean={float(l_a):.5f} half-invalid={float(l_d):.5f}")

# 7 per-bin: a bend in the MIDDLE of the scored region is caught, not just at the end
mid = flat.copy()
mid[NB - 2] += 3.0
l_m, _, _, _ = run(mid, flat)
check("7 mid-tip bin scored", float(l_m) > 0.2, f"loss={float(l_m):.3f}")

# 8 tolerance
sm = flat.copy()
for i in range(NB - 3, NB):
    sm[i] += 0.3
l_t, _, _, _ = run(sm, flat, tol=1.0)
check("8 within tolerance -> 0", abs(float(l_t)) < 1e-5, f"loss={float(l_t):.2e}")

# 9 zbar reports the UNCENTRED mean (the runaway guard)
_, _, zb1, _ = run(flat, flat)
_, _, zb2, _ = run([z + 100.0 for z in flat], flat)
check("9 zbar is uncentred (runaway visible)", float(zb2) - float(zb1) > 90.0,
      f"{float(zb1):.2f} -> {float(zb2):.2f}")

# 10 gradient reaches the prediction, not FS
lp, m, tip, gt = make(up, flat)
lp = lp.clone().requires_grad_(True)
gt = gt.clone().requires_grad_(True)
L = BladeMonotonicLoss(tol_mm=0.0, n_bins=NB, min_px=4.0, min_blade_px=50.0, ref='fs',
                       shaft_frac=0.75)
loss, _, _ = L(lp, m, tip, norm_factor=None, gt_local_pts=gt)
loss.backward()
check("10 grad on prediction", lp.grad is not None and float(lp.grad.abs().sum()) > 0,
      f"|g|={float(lp.grad.abs().sum()):.3f}")
check("10b no grad on FS reference", gt.grad is None or float(gt.grad.abs().sum()) == 0.0)

print(f"\n{ok} passed, {len(fail)} failed" + (f" -> {fail}" if fail else ""))
sys.exit(1 if fail else 0)
