#!/usr/bin/env python3
"""快速验证 rot_uniform 是否真的和 uniform 不同."""
import torch, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_wsq_rot_vq_fakequant import _hadamard, _pad_group

gs = 128
torch.manual_seed(42)
w = torch.randn(64, 12288).float()

# Uniform
ww, o, i = _pad_group(w, gs)
wg = ww.reshape(o, -1, gs)
amax_u = wg.abs().amax(dim=2, keepdim=True)

# Rot + Uniform
H = _hadamard(12288, 0, w.device, w.dtype)
w_rot = w @ H.t()
ww2, o2, i2 = _pad_group(w_rot, gs)
wg2 = ww2.reshape(o2, -1, gs)
amax_r = wg2.abs().amax(dim=2, keepdim=True)

print("amax uniform (first 5):", amax_u[0, :5, 0].tolist())
print("amax rot_uni  (first 5):", amax_r[0, :5, 0].tolist())
print("amax same?", torch.allclose(amax_u, amax_r))
print("H is identity?", torch.allclose(H, torch.eye(12288)))
print("H[0,:5]:", [round(x, 4) for x in H[0, :5].tolist()])
print("H orth?", torch.allclose(H @ H.t(), torch.eye(12288), atol=1e-4))

# Full quant comparison
def uniform_quant(w, bits, gs):
    w = w.float()
    o0, i0 = w.shape
    ww, o, i = _pad_group(w, gs)
    wg = ww.reshape(o, -1, gs)
    amax = wg.abs().amax(dim=2, keepdim=True).clamp(min=1e-8)
    wn = wg / amax
    scale = (2**bits - 1) / 2.0
    q = torch.round(wn * scale).clamp(-scale, scale) / scale
    return (q * amax).reshape(o, -1)[:, :i0].contiguous()

def rot_uniform_quant(w, bits, gs, seed=0):
    w = w.float()
    o0, i0 = w.shape
    H = _hadamard(i0, seed, w.device, w.dtype)
    w = w @ H.t()
    ww, o, i = _pad_group(w, gs)
    wg = ww.reshape(o, -1, gs)
    amax = wg.abs().amax(dim=2, keepdim=True).clamp(min=1e-8)
    wn = wg / amax
    scale = (2**bits - 1) / 2.0
    q = torch.round(wn * scale).clamp(-scale, scale) / scale
    wn_q = (q * amax).reshape(o, -1)[:, :i]
    return (wn_q @ H).contiguous()

Q_u = uniform_quant(w, 2, gs)
Q_r = rot_uniform_quant(w, 2, gs, seed=0)

E_u = w - Q_u
E_r = w - Q_r

rel_u = E_u.norm().item() / w.norm().item()
rel_r = E_r.norm().item() / w.norm().item()

print(f"\nrel_err uniform:     {rel_u:.10f}")
print(f"rel_err rot_uniform: {rel_r:.10f}")
print(f"Q_u == Q_r? {torch.allclose(Q_u, Q_r)}")
print(f"E_u Frobenius: {E_u.norm().item():.6f}")
print(f"E_r Frobenius: {E_r.norm().item():.6f}")
