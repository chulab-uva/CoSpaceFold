"""The final CoSpaceFold network and its two-phase training (adapted from the benchmark's sdnet.py + warmup_fn.py, which carry skindepth/model.py::mlp; numerics unchanged).

Structure: encoder (2 per-unit coordinates + unit one-hot -> 1-D depth z), PURE shared decoder (z -> P target features; no unit label, no batch term), ReLU, a non-empty
hidden list builds skindepth's mlp (same layers, same initialisation order), the empty decoder [] is ONE Linear(1, P).

Training (train_two_phase): torch.manual_seed(seed) -> encoder, then decoder -> ONE Adam (lr, weight decay 0) for both phases ->
  Phase A (updates_a steps): loss = MSE(dec(zt), A) + MSE(enc(x), zt), the anchor zt fixed (warm-up: the decoder learns the feature profile along the anchor while the encoder learns the anchor)
  Phase B (updates_b steps): loss = MSE(dec(enc(x)), A)  (joint reconstruction; z is released)
The optimizer state carries over from Phase A to Phase B (never reset). Full batch, float32. Every fit starts from fresh random weights and a fresh optimizer; no initial
state can be passed in. The warm-up is mandatory: updates_a < 1 is rejected."""
import copy
import numpy as np, torch, torch.nn as nn


def mlp(din, hid, dout):
    L = [nn.Linear(din, hid[0]), nn.ReLU()]
    for i in range(len(hid) - 1): L += [nn.Linear(hid[i], hid[i + 1]), nn.ReLU()]
    L += [nn.Linear(hid[-1], dout)]
    return nn.Sequential(*L)


def build_mlp(din, hid, dout):
    hid = [int(x) for x in hid]
    if len(hid) == 0: return nn.Sequential(nn.Linear(din, dout))          # no hidden layer: a single linear map (not a constant model)
    return mlp(din, hid, dout)


class GU(nn.Module):
    """enc(coords + one-hot) -> depth; dec(depth) -> features. The encoder is constructed first, then the decoder (initialisation order)."""
    def __init__(self, nU, P_, enc, dec):
        super().__init__(); self.enc = build_mlp(2 + nU, enc, 1); self.dec = build_mlp(1, dec, P_)
    def forward(self, cc, b):
        zz = self.enc(torch.cat([cc, b], 1)); return self.dec(zz), zz


def make_model(nU, P_, enc, dec):
    if len(enc) < 1: raise ValueError("the encoder always has at least one hidden layer")
    return GU(int(nU), int(P_), [int(x) for x in enc], [int(x) for x in dec])


def n_params(nU, P_, enc, dec):
    """Analytic parameter count (total, encoder, decoder)."""
    def cnt(dims): return sum(dims[i] * dims[i + 1] + dims[i + 1] for i in range(len(dims) - 1))
    e = cnt([2 + nU] + list(enc) + [1]); d = cnt([1] + list(dec) + [P_]); return e + d, e, d


def set_precision():
    """TF32 off, highest float32 matmul precision, deterministic algorithms (CUDA additionally needs CUBLAS_WORKSPACE_CONFIG=:4096:8 in the environment before CUDA initialises)."""
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False; torch.set_float32_matmul_precision("highest"); torch.use_deterministic_algorithms(True)


def precision_flags():
    import os
    return dict(matmul_allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32), cudnn_allow_tf32=bool(torch.backends.cudnn.allow_tf32), float32_matmul_precision=torch.get_float32_matmul_precision(),
                deterministic_algorithms=bool(torch.are_deterministic_algorithms_enabled()), cublas_workspace_config_env=os.environ.get("CUBLAS_WORKSPACE_CONFIG"), torch_num_threads=torch.get_num_threads())


def forward_cpu(model_cpu, co, Bm):
    """CPU float32 forward pass on all rows -> (prediction N x P, depth N)."""
    model_cpu.eval()
    with torch.no_grad():
        pr, z = model_cpu(torch.tensor(co), torch.tensor(Bm)); return pr.numpy(), z.squeeze(1).numpy()


def mse64(pred, A):
    """The selection criterion: float64 mean of the squared error of a CPU float32 prediction over the given rows and all features."""
    return float(np.mean((pred.astype(np.float64) - A) ** 2))


def optimizer_snapshot(opt): return dict(n_state_entries=len(opt.state), state_dict_state_is_empty=bool(opt.state_dict()["state"] == {}), param_groups=[{k: v for k, v in g.items() if k != "params"} for g in opt.param_groups])


def train_two_phase(co, Bm, A, zt, nU, seed, enc, dec, updates_a, updates_b, lr, device="cuda"):
    """Returns dict(model_cpu, init_state, lossA, lossB, zA (depth after Phase A on the training rows), gpu_pred, gpu_z, optimizer_before_training, n_optimizer_steps, single_optimizer)."""
    updates_a = int(updates_a); updates_b = int(updates_b)
    if updates_a < 1: raise ValueError(f"CoSpaceFold always warms up on the anchor: updates_a must be >= 1 (got {updates_a}); there is no no-warm-up variant")
    if updates_b < 1: raise ValueError(f"updates_b must be >= 1 (got {updates_b})")
    set_precision(); P_ = A.shape[1]
    torch.manual_seed(int(seed)); m = make_model(nU, P_, enc, dec)
    init = {k: v.detach().clone().cpu() for k, v in m.state_dict().items()}
    m = m.to(device); opt = torch.optim.Adam(m.parameters(), lr); mse = nn.MSELoss(); opt_before = optimizer_snapshot(opt)
    St = torch.tensor(co, device=device); Bt = torch.tensor(Bm, device=device); At = torch.tensor(A, device=device); Zf = torch.tensor(np.asarray(zt, np.float32)[:, None], device=device)
    X = torch.cat([St, Bt], 1); lossA = np.zeros(updates_a); lossB = np.zeros(updates_b); n_steps = 0
    for e in range(updates_a):
        opt.zero_grad(); zp = m.enc(X); l = mse(m.dec(Zf), At) + mse(zp, Zf); l.backward(); opt.step(); lossA[e] = l.item(); n_steps += 1
    with torch.no_grad(): zA = m.enc(X).squeeze(1).cpu().numpy()
    for e in range(updates_b):
        opt.zero_grad(); pr, _ = m(St, Bt); l = mse(pr, At); l.backward(); opt.step(); lossB[e] = l.item(); n_steps += 1
    if device == "cuda": torch.cuda.synchronize()
    m_cpu = copy.deepcopy(m).cpu().eval(); m.eval()
    with torch.no_grad(): gpu_pred, gpu_z = m(St, Bt)
    return dict(model_cpu=m_cpu, init_state=init, lossA=lossA, lossB=lossB, zA=zA, gpu_pred=gpu_pred.cpu().numpy(), gpu_z=gpu_z.squeeze(1).cpu().numpy(), optimizer_before_training=opt_before, n_optimizer_steps=n_steps,
                single_optimizer=True, optimizer_state_entries_after=len(opt.state))
