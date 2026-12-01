"""Per-unit rough axis (adapted from the benchmark's fit_rough.py = skindepth.select.rough_z_unit with 10000 updates): one GASTON network per unit and seed on the CPU.

    gaston.neural_net.train(S, A, S_hidden_list=[20, 20], A_hidden_list=[10], activation_fn=nn.ReLU(), epochs=10000, optim='adam', lr=1e-3, seed=k, checkpoint=10000, device='cpu')

S = StandardScaler-standardised raw pixel coordinates of the unit (float32); A = first n_gene_pc gene PCs + first n_cell_pc cell-type PCs of the unit (float32).
Criterion = get_loss at the FINAL weights on the same training input. The exact gradient dz/dxy (autograd through the spatial embedding, divided by the scaler scale) feeds
the lateral coordinate of the feature selection. Seeds 0-2 per unit; best = lowest criterion, exact ties -> lowest seed (strict '<' in seed order). The GASTON code is
vendored verbatim in cospacefold/_vendor (BSD-3-Clause, Princeton University)."""
import numpy as np, torch, torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.optim.optimizer import register_optimizer_step_post_hook
from ._vendor import gaston_neural_net as neural_net

ROUGH_DEFAULTS = dict(epochs=10000, S_hidden_list=[20, 20], A_hidden_list=[10], lr=1e-3, optim="adam", device="cpu")


def rough_input(xy_raw, feat):
    """Standardised coordinates and the scaler (fit_unit: StandardScaler().fit(xy) -> transform -> float32)."""
    xy_raw = np.asarray(xy_raw, np.float64); scl = StandardScaler().fit(xy_raw); S = scl.transform(xy_raw).astype(np.float32)
    return S, scl, np.ascontiguousarray(feat, np.float32)


def fit_rough_unit(xy_raw, feat, seed, epochs=10000, S_hidden_list=(20, 20), A_hidden_list=(10,), lr=1e-3, threads=1):
    """One rough-axis fit of one unit for one seed (CPU). Returns a dict with z_raw (N), grad_xy (N x 2, per raw pixel), pred (N x G), loss_list (epochs), criterion, init_state, final_state,
    n_optimizer_steps (counted by a global optimizer hook), S, scaler, eligible (finite and non-constant axis), train_seconds."""
    import time
    torch.set_num_threads(int(threads)); E = int(epochs); S_hidden_list = [int(x) for x in S_hidden_list]; A_hidden_list = [int(x) for x in A_hidden_list]
    if E < 1: raise ValueError("epochs must be >= 1")
    S, scl, feat = rough_input(xy_raw, feat); St = torch.tensor(S); At = torch.tensor(feat)
    neural_net.set_seeds(int(seed)); m0 = neural_net.GASTON(feat.shape[1], list(S_hidden_list), list(A_hidden_list), activation_fn=nn.ReLU()); init = {k: v.detach().clone() for k, v in m0.state_dict().items()}; del m0   # the seed's initial weights (train() re-seeds and rebuilds the same model)
    cnt = {"n": 0}; hook = register_optimizer_step_post_hook(lambda *x: cnt.__setitem__("n", cnt["n"] + 1)); t0 = time.time()
    try: mod, loss_list = neural_net.train(St, At, S_hidden_list=list(S_hidden_list), A_hidden_list=list(A_hidden_list), activation_fn=nn.ReLU(), epochs=E, optim="adam", lr=lr, seed=int(seed), checkpoint=E, device="cpu")
    finally: hook.remove()
    secs = time.time() - t0; l = float(neural_net.get_loss(mod, St, At))
    with torch.no_grad(): pred = mod(St).numpy()
    Sg = torch.tensor(S, requires_grad=True); zt = mod.spatial_embedding(Sg); grad = torch.autograd.grad(zt.sum(), Sg)[0].numpy() / scl.scale_[None, :]; z_raw = zt.detach().numpy().flatten()
    loss_list = np.asarray(loss_list, np.float64); finite = bool(np.isfinite(z_raw).all() and np.isfinite(pred).all() and np.isfinite(loss_list).all() and np.isfinite(grad).all()); crit_finite = bool(np.isfinite(l))
    constant = bool(np.isfinite(z_raw).all() and z_raw.std() == 0)
    final = {k: v.detach().clone() for k, v in mod.state_dict().items()}
    return dict(z_raw=z_raw.astype(np.float32), grad_xy=grad.astype(np.float64), pred=pred.astype(np.float32), loss_list=loss_list, criterion=l, init_state=init, final_state=final, model=mod, n_optimizer_steps=int(cnt["n"]), S=S, scaler_mean=scl.mean_.astype(np.float64),
                scaler_scale=scl.scale_.astype(np.float64), finite=finite, criterion_finite=crit_finite, constant=constant, eligible=bool(finite and crit_finite and not constant), train_seconds=secs, n_params=int(sum(p.numel() for p in mod.parameters())))


def reload_rough(state_dict, G, S_hidden_list, A_hidden_list):
    m = neural_net.GASTON(int(G), [int(x) for x in S_hidden_list], [int(x) for x in A_hidden_list], activation_fn=nn.ReLU()); m.load_state_dict(state_dict); m.eval(); return m
