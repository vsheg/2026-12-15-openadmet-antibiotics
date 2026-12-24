"""Wave-E Pure SMILES De-Memorized MoLFormer-XL + 8x TTA + Heteroscedastic Gaussian-CDF hERG (`wave_e_molformer_tta8`).

Pure SMILES Transformer (ZERO Boltz-2, ZERO OneADMET/RDKit tabular shortcuts -> lowest residual correlation r~0.87-0.90!):
- Warm-starts from 100% symmetric de-memorized `ext_adme_molformer_demem_bb.pt` (trained on `ext_adme_core_sym50.parquet`).
- Trains on `C2_UPGMA_d68_Full5F` (or canonical 7-fold) with fixed MDCK `-0.50` bound, `log1p(RPTEC)`, inside-fold
  outlier clipping, 8x randomized SMILES TTA, and heteroscedastic Gaussian-CDF `hERG_Tier` head!
"""

from __future__ import annotations

import argparse
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from sklearn.metrics import log_loss, matthews_corrcoef
from transformers import AutoModel, AutoTokenizer

from eval_leaderboard import bayes_expected_mcc_decode
from eval_utils import (
    CACHE_DIR,
    evaluate_novel_oof,
    format_metrics_line,
    load_canonical_data,
    save_model_preds,
)
from pretrain_ext_adme_tox import MF_DIR
from train_finetune_gnn import _cluster_inner_folds
from train_wave_e_e2e_pillars import _gauss_cdf_tier_probs
from upgma5f_utils import evaluate_upgma5f_triple, format_triple_line, load_upgma5f_data, save_upgma5f_preds

RDLogger.DisableLog("rdApp.*")


class WaveEMoLFormerHet(nn.Module):
    def __init__(self, bb: nn.Module, drop: float = 0.20):
        super().__init__()
        self.bb = bb
        d = bb.config.hidden_size
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(drop), nn.Linear(d, 512), nn.LayerNorm(512), nn.SiLU(), nn.Dropout(drop))
        self.reg_out = nn.Linear(512, 5)
        self.sig_out = nn.Linear(512, 1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        out = self.bb(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).float()
        g = (out * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        h = self.head(g.float())
        return self.reg_out(h), self.sig_out(h).squeeze(-1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--upgma5f", action="store_true")
    args = ap.parse_args()
    t0 = time.monotonic()
    dev = torch.device("cuda")
    data = load_upgma5f_data() if args.upgma5f else load_canonical_data()
    tr_smis = data["train_df"]["SMILES"].astype(str).tolist()
    te_smis = data["test_df"]["SMILES"].astype(str).tolist()
    tr_mols = [Chem.MolFromSmiles(s) for s in tr_smis]
    te_mols = [Chem.MolFromSmiles(s) for s in te_smis]
    tok = AutoTokenizer.from_pretrained(MF_DIR, trust_remote_code=True, local_files_only=True)

    demem_bb = CACHE_DIR / "ext_adme_molformer_demem_bb.pt"
    if args.upgma5f:
        assert demem_bb.exists(), f"--upgma5f requires strictly de-memorized {demem_bb}!"
        use_bb = demem_bb
    else:
        ext_bb = CACHE_DIR / "ext_adme_molformer_bb.pt"
        use_bb = demem_bb if demem_bb.exists() else ext_bb
    bb_sd = torch.load(use_bb, map_location="cpu", weights_only=True)
    print(f"Loaded MoLFormer backbone: {use_bb.name}", flush=True)

    n_tr, n_te = len(tr_smis), len(te_smis)
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)

    oof = np.full((n_tr, 5), np.nan, dtype=np.float32)
    te_reg = np.zeros((n_te, 5), dtype=np.float64)
    oof_pr = np.full((n_tr, 3), np.nan, dtype=np.float32)
    te_pr = np.zeros((n_te, 3), dtype=np.float64)
    tgt_w_t = torch.tensor([1.45, 1.25, 1.00, 1.45, 0.90], dtype=torch.float32, device=dev)

    epochs, bs, n_tta = 12, 64, 8

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)

        sub = _cluster_inner_folds(tr_idx, cluster_ids, n_sub=7, seed=9100 + k)
        in_tr, in_va = np.flatnonzero(sub != 0), np.flatnonzero(sub == 0)

        cnt = Counter(int(cluster_ids[i]) for i in tr_idx)
        cl_w = np.array([(1.0 / max(cnt[int(cluster_ids[i])], 1)) ** 0.45 for i in tr_idx], dtype=np.float32)
        cl_w /= np.mean(cl_w)
        lo_all, hi_all = data["L"][tr_idx].copy(), data["U"][tr_idx].copy()
        w_all = data["W"][tr_idx].copy() * cl_w[:, None]
        w_all[data["lt_mask"][tr_idx, 0], 0] *= 0.65
        w_all[data["lt_mask"][tr_idx, 3], 3] *= 0.35
        y_ev_orig = data["y_eval"][tr_idx].copy()
        y_ev_all = y_ev_orig.copy()
        for arr in (lo_all, hi_all, y_ev_all):
            f1 = np.isfinite(arr[:, 1])
            arr[f1, 1] = np.clip(arr[f1, 1], -1.6, 1.85)
            f3 = np.isfinite(arr[:, 3])
            arr[f3, 3] = np.log1p(np.clip(arr[f3, 3], 0.0, 99.0))
            f4 = np.isfinite(arr[:, 4])
            arr[f4, 4] = np.clip(arr[f4, 4], -10.0, 105.0)
        tier_all = np.where(np.isfinite(data["herg_tier"][tr_idx]), data["herg_tier"][tr_idx], -1).astype(np.int64)

        med_np = np.array([float(np.nanmedian(y_ev_all[in_tr, j])) for j in range(5)], dtype=np.float32)
        sc_np = np.array([max(float(np.nanmean(np.abs(y_ev_all[in_tr, j] - np.nanmean(y_ev_all[in_tr, j])))), 1e-4) for j in range(5)], dtype=np.float32)
        med_t, sc_t = torch.from_numpy(med_np).to(dev), torch.from_numpy(sc_np).to(dev)
        lo_t, hi_t, wt_t = torch.from_numpy(lo_all[in_tr]).to(dev), torch.from_numpy(hi_all[in_tr]).to(dev), torch.from_numpy(w_all[in_tr]).to(dev)
        hl_t, hh_t = torch.isfinite(lo_t), torch.isfinite(hi_t)
        lo_z = torch.where(hl_t, (lo_t - med_t) / sc_t, torch.zeros_like(lo_t))
        hi_z = torch.where(hh_t, (hi_t - med_t) / sc_t, torch.zeros_like(hi_t))
        yh_raw_t = torch.from_numpy(y_ev_all[in_tr, 4]).to(dev)
        ty_t = torch.from_numpy(tier_all[in_tr]).to(dev)

        torch.manual_seed(9142 + k)
        rng = np.random.default_rng(9142 + k)
        bb = AutoModel.from_pretrained(MF_DIR, trust_remote_code=True, local_files_only=True, use_kernels=False)
        bb.load_state_dict(bb_sd, strict=True)
        model = WaveEMoLFormerHet(bb, drop=0.20).to(dev)
        opt = torch.optim.AdamW([
            {"params": model.bb.parameters(), "lr": 5.5e-5, "weight_decay": 1e-2},
            {"params": [p for n_, p in model.named_parameters() if not n_.startswith("bb.")], "lr": 6.5e-4, "weight_decay": 1e-2},
        ])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-6)

        @torch.no_grad()
        def _pred_tta(mols_list, smis_list, n_t: int):
            model.eval()
            r_acc = np.zeros((len(smis_list), 5), dtype=np.float64)
            p_acc = np.zeros((len(smis_list), 3), dtype=np.float64)
            for ti in range(n_t):
                cur = smis_list if ti == 0 else [Chem.MolToSmiles(m, doRandom=True, canonical=False) if m is not None else s for m, s in zip(mols_list, smis_list, strict=True)]
                for st in range(0, len(cur), 256):
                    enc = tok(cur[st : st + 256], padding=True, truncation=True, max_length=202, return_tensors="pt")
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pz, sig_r = model(enc["input_ids"].to(dev), enc["attention_mask"].to(dev))
                    pf = pz.float()
                    out_r = pf * sc_t + med_t
                    mu_h = out_r[:, 4]
                    sig_h = F.softplus(sig_r.float()) * 15.0 + 8.0
                    out_r[:, 3] = torch.clamp(torch.expm1(torch.clamp(out_r[:, 3], -1.0, 5.0)), 0.0, 99.0)
                    r_acc[st : st + 256] += out_r.cpu().numpy() / n_t
                    p_acc[st : st + 256] += _gauss_cdf_tier_probs(mu_h, sig_h).cpu().numpy() / n_t
            return r_acc.astype(np.float32), p_acc.astype(np.float32)

        in_va_mols = [tr_mols[tr_idx[i]] for i in in_va]
        in_va_smis = [tr_smis[tr_idx[i]] for i in in_va]
        y_iv, t_iv = y_ev_orig[in_va], tier_all[in_va]
        best_sc, best_ce = np.inf, np.inf
        best_sd_r, best_sd_c = None, None

        for ep in range(1, epochs + 1):
            model.train()
            perm = rng.permutation(len(in_tr))
            for st in range(0, len(in_tr), bs):
                bi = perm[st : st + bs]
                g_rows = [tr_idx[in_tr[i]] for i in bi]
                # 50% randomized SMILES augmentation during training!
                b_smis = [
                    Chem.MolToSmiles(tr_mols[r], doRandom=True, canonical=False) if (tr_mols[r] is not None and rng.random() < 0.5) else tr_smis[r]
                    for r in g_rows
                ]
                enc = tok(b_smis, padding=True, truncation=True, max_length=202, return_tensors="pt")
                bi_t = torch.from_numpy(bi).to(dev)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pz, sig_r = model(enc["input_ids"].to(dev), enc["attention_mask"].to(dev))
                pz_f = pz.float()
                err = torch.where(hl_t[bi_t], F.relu(lo_z[bi_t] - pz_f), torch.zeros_like(pz_f)) + torch.where(hh_t[bi_t], F.relu(pz_f - hi_z[bi_t]), torch.zeros_like(pz_f))
                loss = (tgt_w_t * ((wt_t[bi_t] * err).sum(dim=0) / wt_t[bi_t].sum(dim=0).clamp(min=1e-4))).sum()
                mu_h = pz_f[:, 4] * sc_t[4] + med_t[4]
                sig_h = F.softplus(sig_r.float()) * 15.0 + 8.0
                yh = yh_raw_t[bi_t]
                mh_b = torch.isfinite(yh)
                if mh_b.any():
                    loss = loss + 0.08 * (0.5 * ((yh[mh_b] - mu_h[mh_b]) / sig_h[mh_b]) ** 2 + torch.log(sig_h[mh_b])).mean()
                mt = ty_t[bi_t] >= 0
                if mt.any():
                    probs_h = _gauss_cdf_tier_probs(mu_h[mt], sig_h[mt])
                    loss = loss + 0.25 * F.nll_loss(torch.log(probs_h.clamp(min=1e-6)), ty_t[bi_t][mt])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            if ep >= 5:
                iv_r, iv_p = _pred_tta(in_va_mols, in_va_smis, n_t=2)
                raes = []
                for j in range(4):
                    mj = np.isfinite(y_iv[:, j])
                    if mj.any():
                        yt = y_iv[mj, j]
                        raes.append(float(np.abs(yt - iv_r[mj, j]).sum() / max(np.abs(yt - yt.mean()).sum(), 1e-8)))
                sc_v = float(np.mean(raes))
                if sc_v < best_sc:
                    best_sc = sc_v
                    best_sd_r = {k_: v_.detach().cpu().clone() for k_, v_ in model.state_dict().items()}
                mt = t_iv >= 0
                if mt.any():
                    ce = float(-np.mean(np.log(np.clip(iv_p[mt, t_iv[mt]], 1e-6, 1.0))))
                    if ce < best_ce:
                        best_ce = ce
                        best_sd_c = {k_: v_.detach().cpu().clone() for k_, v_ in model.state_dict().items()}

        va_mols = [tr_mols[i] for i in va_idx]
        va_smis = [tr_smis[i] for i in va_idx]
        if best_sd_r is not None:
            model.load_state_dict(best_sd_r)
        vr, vp = _pred_tta(va_mols, va_smis, n_t=n_tta)
        tr_p, tp_p = _pred_tta(te_mols, te_smis, n_t=n_tta)
        if best_sd_c is not None:
            model.load_state_dict(best_sd_c)
            _, vp = _pred_tta(va_mols, va_smis, n_t=n_tta)
            _, tp_p = _pred_tta(te_mols, te_smis, n_t=n_tta)
        oof[va_idx] = vr
        te_reg += tr_p / n_folds
        oof_pr[va_idx] = vp
        te_pr += tp_p / n_folds
        print(f"  wave_e_molformer_tta8 fold {k}/{n_folds-1} done (iv_MARAE={best_sc:.4f}, ce={best_ce:.4f}, {time.monotonic()-tk:.1f}s)", flush=True)
        del model, bb, opt
        torch.cuda.empty_cache()

    if args.upgma5f:
        tr_m = evaluate_upgma5f_triple(oof, data, probs_all=oof_pr, tier_pred=bayes_expected_mcc_decode(oof_pr))
        print(format_triple_line("wave_e_molformer_tta8", tr_m, sec=time.monotonic() - t0), flush=True)
        save_upgma5f_preds("wave_e_molformer_tta8", oof, te_reg.astype(np.float32), herg_probs_all=oof_pr, herg_probs_test=te_pr.astype(np.float32))
    else:
        m = evaluate_novel_oof(oof[nov_idx], data)
        ht_n = data["herg_tier"][nov_idx]
        mhn = np.isfinite(ht_n)
        ll = float(log_loss(ht_n[mhn].astype(int), np.clip(oof_pr[nov_idx][mhn], 1e-6, 1.0)))
        bmcc = float(matthews_corrcoef(ht_n[mhn].astype(int), bayes_expected_mcc_decode(oof_pr[nov_idx][mhn])))
        print(format_metrics_line("wave_e_molformer_tta8", m, sec=time.monotonic() - t0) + f" | HetCDF LL={ll:.4f} BayesMCC={bmcc:.4f}", flush=True)
        save_model_preds("wave_e_molformer_tta8", oof[nov_idx], te_reg.astype(np.float32), herg_probs_novel=oof_pr[nov_idx], herg_probs_test=te_pr.astype(np.float32))


if __name__ == "__main__":
    main()
