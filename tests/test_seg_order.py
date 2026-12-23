"""seg gt/pred 顺序错配修复的验证（CPU, 不需要 GPU）。

T1 对应关系: pred 的每个 (b,n) 槽填唯一签名, 断言展平后第 k 项 == 帧优先索引 n*B+b
             对应的那个槽 —— 与 prepare_gt 的 `for view in gt for i in idx_seg` 一致。
T2 修复前是错的: 同一构造下, 旧的 .view() 在 B>1 且 N>1 时给出不同的配对。
T3 逐位无操作: B==1 或 N==1 时(即 max_img_per_gpu=2 的全部可达情形),
             新旧完全相等 -> 本机所有历史结果不受影响。
T4 真实 loss 端到端: 用可分辨的 GT 跑 MaskClassificationLoss, 正确配对的损失
             必须严格小于错误配对的损失。
"""
import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ok = lambda c, m: print(("  PASS  " if c else "  FAIL  ") + m) or c

def old_flat(x): return x.view(x.shape[0]*x.shape[1], *x.shape[2:])
def new_flat5(x): return x.permute(1,0,2,3,4).reshape(x.shape[1]*x.shape[0], *x.shape[2:])
def new_flat4(x): return x.permute(1,0,2,3).reshape(x.shape[1]*x.shape[0], *x.shape[2:])

print("T1/T2 对应关系 (签名 sig(b,n) = b*10 + n)")
allok = True
for B, N in [(2,2), (4,2), (2,3), (2,4), (3,5)]:
    m = torch.zeros(B, N, 1, 2, 2)
    for b in range(B):
        for n in range(N): m[b, n] = b*10 + n
    new = new_flat5(m); old = old_flat(m)
    # 帧优先: 第 k 项应当是 (b=k%B, n=k//B)
    exp_new = torch.tensor([ (k % B)*10 + (k // B) for k in range(B*N) ], dtype=torch.float)
    exp_old = torch.tensor([ (k // N)*10 + (k % N) for k in range(B*N) ], dtype=torch.float)
    c1 = torch.equal(new.flatten(1).mean(1), exp_new)
    c2 = torch.equal(old.flatten(1).mean(1), exp_old)
    c3 = not torch.equal(new, old)          # B>1 且 N>1 时必须不同
    allok &= ok(c1, f"B={B},N={N}  新代码 = 帧优先 n*B+b (与 prepare_gt 一致)")
    allok &= ok(c2 and c3, f"B={B},N={N}  旧代码 = 批优先 b*N+n, 与新代码确实不同 (bug 真实存在)")

print("\nT3 逐位无操作 (B==1 或 N==1 —— max_img_per_gpu=2 的全部可达情形)")
for B, N in [(1,1),(1,2),(1,4),(1,8),(2,1),(4,1),(8,1)]:
    m = torch.randn(B, N, 3, 4, 5); c = torch.randn(B, N, 3, 6)
    e5 = torch.equal(new_flat5(m), old_flat(m)); e4 = torch.equal(new_flat4(c), old_flat(c))
    allok &= ok(e5 and e4, f"B={B},N={N}  masks 与 classes 均逐位相等")

print("\nT4 真实 loss 端到端 (B=2,N=2): 正确配对的损失必须 < 错误配对")
from care3r.models.mask_classification_loss import MaskClassificationLoss
torch.manual_seed(0)
B, N, Q, H, W, C = 2, 2, 4, 8, 8, 2
# 每个 (b,n) 帧的 GT 前景放在不同象限 -> 错配一定被惩罚
gtm, big = [], -20.0
ml = torch.full((B, N, Q, H, W), big)
for n in range(N):
    for b in range(B):
        q = torch.zeros(1, H, W); r, cc = (b*4, n*4)
        q[0, r:r+4, cc:cc+4] = 1.0
        gtm.append(q)                                   # 帧优先: n*B+b
        ml[b, n, 0, r:r+4, cc:cc+4] = big + 40.0        # 预测与本槽 GT 一致
cl = torch.zeros(B, N, Q, C+1); cl[:, :, 0, 1] = 10.0
gt = {'batch_idxs': torch.arange(B), 'segmask': gtm,
      'segclass': [torch.tensor([1])]*(B*N), 'ignore_masks': None}
loss = MaskClassificationLoss(num_labels=C, num_points=256)   # 签名: num_labels, 不是 num_classes
def run(pred_m):
    out = loss({'mask_logits': pred_m, 'class_logits': cl}, gt)
    v = out[0] if isinstance(out, tuple) else out
    return float(sum(x for x in v.values()) if isinstance(v, dict) else v)
correct = run(ml)
shuffled = run(ml.flip(0))          # 交换 batch 维 -> 配对被打乱
allok &= ok(correct < shuffled, f"正确配对 {correct:.4f} < 错配 {shuffled:.4f}")
print("\n" + ("全部通过" if allok else "有失败项"))
sys.exit(0 if allok else 1)
