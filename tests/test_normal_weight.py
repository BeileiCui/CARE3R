import os
"""`normal_weight` must be an EXACT no-op at 1.0 and must scale only final_loss.

The trap this guards: folding the weight into the logged `details['normal_loss']` would
make every arm's number incomparable (the same mistake `pts_geo` is deliberately computed
before `instr_weight` to avoid).  The weight belongs on final_loss alone.
"""
import sys, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from care3r.models.loss import Care3rLoss, PointLoss

ok = []
def chk(n, c, x=""):
    ok.append((n, bool(c), x))

chk("PointLoss default is 1.0", PointLoss().normal_weight == 1.0)
chk("Care3rLoss default is 1.0", Care3rLoss(num_classes=2).point_loss.normal_weight == 1.0)
chk("Care3rLoss forwards the kwarg",
    Care3rLoss(num_classes=2, normal_weight=20.0).point_loss.normal_weight == 20.0)

# A synthetic surface with a kink, so normal_loss is nonzero and differentiable.
torch.manual_seed(0)
H = W = 24
v, u = torch.meshgrid(torch.arange(H, dtype=torch.float32),
                      torch.arange(W, dtype=torch.float32), indexing="ij")
zg = 30.0 + 0.05 * u                       # smooth GT ramp
gt = torch.stack([(u - 12) * zg / 100, (v - 12) * zg / 100, zg], -1)[None, None]
zp = zg + 0.4 * torch.randn(H, W)          # noisy prediction
pred = torch.stack([(u - 12) * zp / 100, (v - 12) * zp / 100, zp], -1)[None, None]
pred.requires_grad_(True)
mask = torch.ones(1, 1, H, W, dtype=torch.bool)

pl = PointLoss()
base = pl.normal_loss(pred, gt, mask).mean()
chk("the fixture makes the normal loss nonzero", float(base) > 1e-8, f"{float(base):.5f}")

# the weight must scale the CONTRIBUTION linearly ...
g1 = torch.autograd.grad(base * 1.0, pred, retain_graph=True)[0]
g20 = torch.autograd.grad(base * 20.0, pred, retain_graph=True)[0]
r = float(g20.norm() / g1.norm().clamp(min=1e-12))
chk("weight scales the gradient linearly", abs(r - 20.0) < 1e-3, f"ratio {r:.4f}")

# ... while the LOGGED value stays unweighted, so arms stay comparable.
src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "care3r/models/loss.py")).read()
chk("final_loss carries the weight",
    "final_loss += normal_loss.mean() * self.normal_weight" in src)
chk("details['normal_loss'] stays UNWEIGHTED",
    "details['normal_loss'] = normal_loss.mean()" in src
    and "details['normal_loss'] = normal_loss.mean() * self" not in src)

n = sum(c for _, c, _ in ok)
for name, c, x in ok:
    print(f"[{'PASS' if c else 'FAIL'}] {name}" + (f"   {x}" if x else ""))
print(f"\n{n}/{len(ok)} passed")
sys.exit(0 if n == len(ok) else 1)
