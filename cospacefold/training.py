"""One fit per process (adapted from the benchmark's fit_sd.py and fit_rough.py): the functions below are called by cospacefold._worker with a spec and write a complete record.

run_sd_fit   : one final-network fit (full: all rows; cv: the training rows of one fold only, validation rows used once after training for the CPU validation MSE).
               Random initial weights from torch.manual_seed(seed) (encoder, then decoder), regenerated and compared tensor by tensor with what the training function started from;
               no trained weight and no optimizer state is loaded. Real optimizer updates are counted by a global hook. Errors: CPU float32 forward pass of the saved final weights,
               float64 mean squared error. GPU: float32, TF32 off, deterministic algorithms, CUBLAS_WORKSPACE_CONFIG=:4096:8 (set by the worker before CUDA initialises).
run_rough_fit: one per-unit rough-axis fit (CPU, 1 thread), see rough.py."""
import os, time
import numpy as np, torch
from torch.optim.optimizer import register_optimizer_step_post_hook
from . import network as net, rough as rg
from .inputs import FinalInput
from .records import claim, finish, fail, meta_common, Refuse, SD_FILES, ROUGH_FILES
from ._util import md5_array, md5_state, jdump, sha256_file, fingerprint, as_str


class _KeyedNpz:
    def __init__(s, path): s._z = np.load(path, allow_pickle=True); s.read = []
    def __getitem__(s, k): s.read.append(k); return s._z[k]


def load_folds(path, sha256):
    import pandas as pd
    if sha256_file(path) != sha256: raise RuntimeError(f"fold file {path} differs from the sha256 recorded in the fit configuration")
    d = pd.read_csv(path); return d.barcode.values.astype(str), d.fold_id.values.astype(int)


def run_sd_fit(spec):
    cfg = spec["config"]; enc, dec = cfg["encoder"], cfg["decoder"]; kind = cfg["fit_kind"]; fold = cfg["fold"]; seed = int(cfg["seed"]); device = cfg["device"]; ua, ub = int(cfg["updates_a"]), int(cfg["updates_b"])
    try: rd, lock = claim(spec)
    except Refuse as r: print(r.msg, flush=True); return r.code
    meta = dict(meta_common(spec), arm="warmup", encoder_hidden=enc, decoder_hidden=dec, fit_kind=kind, fold=fold, seed=seed, activation="ReLU", optimizer="Adam", lr=cfg["lr"], weight_decay=0.0, batch="full batch", device=device)
    try:
        if ua < 1: raise ValueError("the warm-up phase must have at least one update (CoSpaceFold has no no-warm-up variant)")
        if device == "cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA not available in the fit process")
        if device not in ("cuda", "cpu"): raise ValueError(f"unknown device {device}")
        fi = FinalInput.from_npz(spec["input_file"])
        if fi.fingerprint() != spec["input_fingerprint"]: raise RuntimeError("the input file differs from the fingerprint of this fit")
        A, co, Bm, zt = fi.A, fi.co, fi.Bm, fi.zt; bc = fi.bc; unit = fi.unit; units = fi.unit_order; nU = len(units); N, Pn = A.shape
        if kind == "cv":
            fbc, fold_id = load_folds(cfg["folds_file"], cfg["folds_sha256"])
            if not np.array_equal(fbc, bc): raise RuntimeError("fold table is not in the row order of the inputs")
            tr = np.where(fold_id != fold)[0]; va = np.where(fold_id == fold)[0]
            if len(np.intersect1d(tr, va)) or len(tr) + len(va) != N or not all(((unit[tr] == u).any() and (unit[va] == u).any()) for u in units): raise RuntimeError("fold split inconsistent")
            sub = lambda x: np.ascontiguousarray(x[tr])
        else: tr = np.arange(N); va = np.zeros(0, int); sub = lambda x: x
        meta.update(units_in_input=[u for u in units if (unit == u).any()], unit_order=units, n_units=nU, n_spots=int(N), n_features=int(Pn), n_train_rows=int(len(tr)), n_val_rows=int(len(va)), train_rows_md5=md5_array(tr), val_rows_md5=md5_array(va),
                    validation_rows_in_gradient_updates=(False if kind == "cv" else None), inputs=dict(md5_A=md5_array(A), md5_co=md5_array(co), md5_Bm=md5_array(Bm), md5_bc=md5_array(bc), md5_zt=md5_array(zt)), input_provenance=fi.provenance)
        torch.manual_seed(seed); pre = {k: v.clone() for k, v in net.make_model(nU, Pn, enc, dec).state_dict().items()}; n_tot, n_enc, n_dec = net.n_params(nU, Pn, enc, dec)          # generated once for the audit (compared, never loaded)
        cnt = {"n": 0}; hook = register_optimizer_step_post_hook(lambda *x: cnt.__setitem__("n", cnt["n"] + 1)); t0 = time.time()
        try: res = net.train_two_phase(sub(co), sub(Bm), sub(A), sub(zt), nU=nU, seed=seed, enc=enc, dec=dec, updates_a=ua, updates_b=ub, lr=cfg["lr"], device=device)
        finally: hook.remove()
        secs = time.time() - t0; m = res["model_cpu"]; same_init = bool(list(res["init_state"]) == list(pre) and all(torch.equal(res["init_state"][k], pre[k]) for k in pre)); n_exp = ua + ub
        po = dict(param_dtype=str(next(m.parameters()).dtype), **net.precision_flags())
        pred, zz = net.forward_cpu(m, co, Bm); losses = np.concatenate([res["lossA"], res["lossB"]]); finite = bool(np.isfinite(zz).all() and np.isfinite(pred).all() and np.isfinite(losses).all())
        train_mse = net.mse64(pred[tr], A[tr]); val_mse = net.mse64(pred[va], A[va]) if kind == "cv" else None; gpu_train_mse = net.mse64(res["gpu_pred"], A[tr])
        torch.save(res["init_state"], os.path.join(rd, "init_state_dict.pt")); torch.save(m.state_dict(), os.path.join(rd, "final_state_dict.pt")); n_par = int(sum(p.numel() for p in m.parameters()))
        if n_par != n_tot: raise RuntimeError("parameter count differs from the analytic count")
        jdump(dict(nU=nU, P=int(Pn), encoder_hidden=enc, decoder_hidden=dec, n_params=n_par, n_params_encoder=n_enc, n_params_decoder=n_dec, unit_order=units, cls="cospacefold.network.make_model (GU: encoder, then decoder; mlp, or one Linear for the empty decoder)",
                   layers=[str(x) for x in m.enc] + ["-> depth (1-D) ->"] + [str(x) for x in m.dec]), os.path.join(rd, "model_def.json"))
        extra = dict(bc=bc, unit=unit, slide=fi.slide, pred=pred.astype(np.float32), zA_train=res["zA"].astype(np.float32)) if kind == "full" else {}
        np.savez_compressed(os.path.join(rd, "result.npz"), depth_raw=zz.astype(np.float32), is_train_row=np.isin(np.arange(N), tr), train_mse=np.float64(train_mse), val_mse=np.float64(np.nan if val_mse is None else val_mse), seed=np.int64(seed), fold=np.int64(-1 if fold is None else fold),
                            lossA=res["lossA"], lossB=res["lossB"], **extra)
        m2 = net.make_model(nU, Pn, enc, dec); m2.load_state_dict(torch.load(os.path.join(rd, "final_state_dict.pt"), map_location="cpu", weights_only=True)); p2, z2 = net.forward_cpu(m2, co, Bm); reload_ok = bool(np.array_equal(p2, pred, equal_nan=True) and np.array_equal(z2, zz, equal_nan=True))
        ob = res["optimizer_before_training"]; diverged = bool(not finite)
        good = bool(reload_ok and same_init and ob["n_state_entries"] == 0 and ob["state_dict_state_is_empty"] and res["n_optimizer_steps"] == n_exp == cnt["n"] and len(losses) == n_exp and (finite or kind == "cv") and po["deterministic_algorithms"] and not po["matmul_allow_tf32"])
        meta.update(updates_a=ua, updates_b=ub, loss="Phase A: MSE(dec(zt), A) + MSE(enc(x), zt); Phase B: MSE(dec(enc(x)), A)", anchor_used=True, single_optimizer_across_phases=bool(res["single_optimizer"]), optimizer_state_entries_after_training=res["optimizer_state_entries_after"],
                    reload_ok=reload_ok, finite_ok=finite, diverged=diverged, init_equals_regenerated_from_seed=same_init, optimizer_before_training=ob, n_optimizer_steps=int(res["n_optimizer_steps"]), n_optimizer_steps_hook=int(cnt["n"]), precision_observed=po, n_params=n_par, n_params_encoder=n_enc, n_params_decoder=n_dec,
                    train_mse=(train_mse if np.isfinite(train_mse) else None), gpu_train_mse=(gpu_train_mse if np.isfinite(gpu_train_mse) else None), val_mse=(val_mse if (val_mse is not None and np.isfinite(val_mse)) else None),
                    criterion="float(np.mean((pred.astype(np.float64) - A) ** 2)) over the rows of the set, from the CPU float32 forward pass of the saved final weights on all rows", loss_first=float(losses[0]), loss_last_pre_update=float(losses[-1]), depth_sd=float(zz.std()), depth_constant=bool(zz.std() == 0),
                    init_state_md5=md5_state(res["init_state"]), final_state_md5=md5_state(m.state_dict()), train_seconds=round(secs, 2))
        return finish(spec, rd, lock, meta, SD_FILES, good, f"train_mse={train_mse:.6f} val_mse={val_mse} updates={cnt['n']} diverged={diverged} reload_ok={reload_ok} {secs:.1f}s")
    except Exception as e: return fail(spec, rd, lock, meta, e)


def unit_fingerprint(Z, u):
    """Fingerprint of one unit's rough input (features, raw coordinates, barcodes)."""
    return fingerprint(dict(unit=str(u), feat=md5_array(np.ascontiguousarray(Z[f"{u}__feat"], np.float32)), xy_raw=md5_array(np.asarray(Z[f"{u}__xy_raw"], np.float64)), bc=md5_array(as_str(Z[f"{u}__bc"]))))


def run_rough_fit(spec):
    cfg = spec["config"]; u = cfg["unit"]; s = int(cfg["seed"]); E = int(cfg["epochs"])
    try: rd, lock = claim(spec)
    except Refuse as r: print(r.msg, flush=True); return r.code
    meta = dict(meta_common(spec), unit=u, seed=s, device="cpu", torch_threads=None, hyperparameters=dict(S_hidden_list=cfg["S_hidden_list"], A_hidden_list=cfg["A_hidden_list"], activation="ReLU", epochs=E, optim="adam", lr=cfg["lr"], weight_decay=0, momentum=0, batch_size=None, loss_reduction="mean", checkpoint=E, device="cpu", dtype="float32"))
    try:
        torch.set_num_threads(1); meta["torch_threads"] = int(torch.get_num_threads()); meta["cuda_available_in_process"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available(): raise RuntimeError("rough-axis fits run on the CPU (the worker hides CUDA)")
        Z = np.load(spec["input_file"], allow_pickle=True)
        if unit_fingerprint(Z, u) != spec["input_fingerprint"]: raise RuntimeError("the rough input of this unit differs from the fingerprint of this fit")
        xyu = np.asarray(Z[f"{u}__xy_raw"], np.float64); feat = np.ascontiguousarray(Z[f"{u}__feat"], np.float32); bc = as_str(Z[f"{u}__bc"]); rows = np.asarray(Z[f"{u}__rows"], np.int64); n = len(xyu); units_in = [str(x) for x in Z["units"]]
        res = rg.fit_rough_unit(xyu, feat, s, epochs=E, S_hidden_list=cfg["S_hidden_list"], A_hidden_list=cfg["A_hidden_list"], lr=cfg["lr"], threads=1)
        if f"{u}__S" in Z.files and not np.array_equal(res["S"], Z[f"{u}__S"]): raise RuntimeError("coordinate scaler differs from the stored rough inputs")
        meta.update(units_in_input=units_in, n_spots=int(n), G=int(feat.shape[1]), inputs=dict(md5_feat=md5_array(feat), md5_S=md5_array(res["S"]), md5_xy_raw=md5_array(xyu)))
        init, final, z_raw, grad, pred, loss_list, l = res["init_state"], res["final_state"], res["z_raw"], res["grad_xy"], res["pred"], res["loss_list"], res["criterion"]
        same_structure = bool(list(init) == list(final) and all(init[k].shape == final[k].shape for k in init)); torch.save(init, os.path.join(rd, "init_state_dict.pt")); torch.save(final, os.path.join(rd, "final_state_dict.pt"))
        np.savez_compressed(os.path.join(rd, "result.npz"), bc=bc, rows=rows, z_raw=z_raw.astype(np.float32), grad_xy=grad.astype(np.float64), pred=pred.astype(np.float32), loss_list=loss_list, mse_criterion=np.float64(l), seed=np.int64(s), epochs=np.int64(E))
        m2 = rg.reload_rough(torch.load(os.path.join(rd, "final_state_dict.pt"), map_location="cpu", weights_only=True), feat.shape[1], cfg["S_hidden_list"], cfg["A_hidden_list"])
        with torch.no_grad(): z2 = m2.spatial_embedding(torch.tensor(res["S"])).numpy().flatten(); l2 = float(rg.neural_net.get_loss(m2, torch.tensor(res["S"]), torch.tensor(feat)))
        reload_ok = bool(np.array_equal(z2, z_raw) and (l2 == l or not res["criterion_finite"])); good = bool(reload_ok and same_structure and res["n_optimizer_steps"] == E and len(loss_list) == E and any(not torch.equal(init[k], final[k]) for k in init))
        meta.update(reload_ok=reload_ok, finite_ok=res["finite"], criterion_finite=res["criterion_finite"], constant_axis=res["constant"], eligible_for_selection=res["eligible"], n_optimizer_steps=int(res["n_optimizer_steps"]), n_loss_values=int(len(loss_list)), mse_criterion=l, mse_criterion_reloaded=l2,
                    loss_first=float(loss_list[0]), loss_last_logged_pre_update=float(loss_list[-1]), z_raw_sd=(float(z_raw.std()) if res["finite"] else None), n_params=res["n_params"], init_state_md5=md5_state(init), final_state_md5=md5_state(final), init_structure_equals_trained=same_structure, train_seconds=round(res["train_seconds"], 2))
        return finish(spec, rd, lock, meta, ROUGH_FILES, good, f"criterion={l:.6f} updates={res['n_optimizer_steps']} eligible={res['eligible']} reload_ok={reload_ok} {res['train_seconds']:.1f}s")
    except Exception as e: return fail(spec, rd, lock, meta, e)
