"""Chai-1 In-Memory Protein-Ligand Trunk & Confidence Feature Extractor (Resumable, Zero Leakage).

Second completely independent all-atom protein-ligand co-folding foundation engine (Chai Discovery, ESM-2 3B backed),
orthogonal to Boltz-2! Reuses precomputed ESM-2 3B embeddings & cropped 140-residue pocket Chain ONCE per receptor,
then runs TorchScript CUDA `feature_embedding -> token_embedder -> trunk -> confidence_head` in memory for all 9,298 ligands.

Supports:
  - `--mode gnina_conf` (default): injects crystal pocket + top-1 GNINA 3D ligand coordinates directly into
    Chai-1's `confidence_head` (PAE, PDE, pLDDT, ipTM) + extracts PairFormer `s_lig` & `z_prot_lig` embeddings!
  - `--mode cofold`: runs Chai-1 induced-fit diffusion (`--diff-steps 12`) before `confidence_head`.
"""

from __future__ import annotations

import argparse
import os
import queue
import threading
import time
import warnings
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("DISABLE_PANDERA_IMPORT_WARNING", "True")

from src.config import GNINA_POSES_DIR, MODELS_DIR, RECEPTORS_DIR

CHAI_DIR = MODELS_DIR / "foundation" / "chai1"
os.environ["CHAI_DOWNLOADS_DIR"] = str(CHAI_DIR)

import antipickle.base as _apb
_orig_reg = _apb.TypeMatcher.register_adapter
def _idempotent_reg(self, adapter):
    if adapter.typestring not in self.adapters:
        _orig_reg(self, adapter)
_apb.TypeMatcher.register_adapter = _idempotent_reg

from collections import defaultdict
import gemmi
import numpy as np
import torch
from einops import rearrange, repeat
from rdkit import Chem, RDLogger

from chai_lab.chai1 import (
    AVAILABLE_MODEL_SIZES,
    DiffusionConfig,
    MAX_MSA_DEPTH,
    MAX_NUM_TEMPLATES,
    AllAtomFeatureContext,
    AllAtomStructureContext,
    Collate,
    EmbeddingContext,
    EntityType,
    MSAContext,
    RestraintContext,
    TemplateContext,
    TokenBondRestraint,
    _bin_centers,
    center_random_augmentation,
    feature_factory,
    load_chains_from_raw,
    load_exported,
    move_data_to_device,
    und_self,
)
from chai_lab.data.dataset.embeddings.esm import get_esm_embedding_context
from chai_lab.data.dataset.inference_dataset import Input
from chai_lab.data.sources.rdkit import RefConformerGenerator
from chai_lab.data.dataset.structure.all_atom_residue_tokenizer import AllAtomResidueTokenizer
from chai_lab.model.diffusion_schedules import InferenceNoiseSchedule

from eval_utils import CACHE_DIR, load_canonical_data

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "HID": "H", "HIE": "H", "HIP": "H", "CYX": "C", "MSE": "M",
}


def _crop_pocket_from_pdb(pdb_path: Path, pocket_center: np.ndarray, max_res: int = 140):
    """Extract closest `max_res` standard amino acid residues to `pocket_center` + their 3D heavy-atom coords."""
    st = gemmi.read_structure(str(pdb_path))
    model = st[0]
    res_records = []
    for ch in model:
        for res in ch:
            aa1 = AA3_TO_1.get(res.name.strip().upper())
            if aa1 is None:
                continue
            atoms = {}
            ca = None
            pts = []
            for a in res:
                if a.element.name == "H":
                    continue
                pos = np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float32)
                atoms[a.name.strip().upper()] = pos
                pts.append(pos)
                if a.name.strip().upper() == "CA":
                    ca = pos
            if not pts:
                continue
            ref = ca if ca is not None else np.mean(pts, axis=0)
            dist = float(np.linalg.norm(ref - pocket_center))
            res_records.append((dist, ch.name, int(res.seqid.num), aa1, atoms))
    res_records.sort(key=lambda x: x[0])
    chosen = res_records[:max_res]
    # Preserve N->C order within each chain and return per-chain sequences so multi-chain pockets (e.g. hERG tetramer A/B/C/D) stay distinct!
    chosen.sort(key=lambda x: (x[1], x[2]))
    by_ch: dict[str, list[tuple[str, dict[str, np.ndarray]]]] = {}
    for r in chosen:
        by_ch.setdefault(r[1], []).append((r[3], r[4]))
    chain_specs = [(ch_name, "".join(x[0] for x in recs), [x[1] for x in recs]) for ch_name, recs in by_ch.items()]
    return chain_specs


def _estimate_pocket_center(pocket: str, all_ids: list[str]) -> np.ndarray:
    pts = []
    pdir = GNINA_POSES_DIR / pocket
    for lid in all_ids[:200]:
        sdf = pdir / f"{lid}.sdf"
        if not sdf.exists():
            continue
        suppl = Chem.SDMolSupplier(str(sdf), removeHs=True, sanitize=False)
        for m in suppl:
            if m is not None and m.GetNumConformers() > 0:
                c = m.GetConformer().GetPositions()
                pts.append(c.mean(axis=0))
                break
        if len(pts) >= 30:
            break
    return np.mean(pts, axis=0).astype(np.float32)


def _load_gnina_mol_and_coords(sdf_path: Path) -> tuple[str, Chem.Mol, np.ndarray] | None:
    if not sdf_path.exists():
        return None
    mol = None
    for san in (True, False):
        try:
            suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=True, sanitize=san)
            for m in suppl:
                if m is not None and m.GetNumConformers() > 0:
                    if not san:
                        Chem.SanitizeMol(m)
                    mol = m
                    break
        except Exception:
            mol = None
        if mol is not None:
            break
    if mol is None:
        return None
    mol = Chem.RemoveAllHs(mol, sanitize=False)
    if mol.GetNumAtoms() == 0 or mol.GetNumConformers() == 0:
        return None
    smi = Chem.MolToSmiles(mol, canonical=True)
    pos = mol.GetConformer().GetPositions().astype(np.float32)
    # Center mol's RDKit conformer at (0,0,0) for Chai-1 ref_pos while returning world-frame `pos` for atom_coords!
    ctr = pos.mean(axis=0)
    conf = mol.GetConformer()
    elem_cnt: dict[str, int] = defaultdict(int)
    for i, atom in enumerate(mol.GetAtoms()):
        elem = atom.GetSymbol()
        elem_cnt[elem] += 1
        atom.SetProp("name", elem + str(elem_cnt[elem]))
        conf.SetAtomPosition(i, (float(pos[i, 0] - ctr[0]), float(pos[i, 1] - ctr[1]), float(pos[i, 2] - ctr[2])))
    return smi, mol, pos


def _load_chai_models(device: torch.device, need_diffusion: bool):
    mods = {
        "feature_embedding": load_exported("feature_embedding.pt", device),
        "bond_loss_input_proj": load_exported("bond_loss_input_proj.pt", device),
        "token_embedder": load_exported("token_embedder.pt", device),
        "trunk": load_exported("trunk.pt", device),
        "confidence_head": load_exported("confidence_head.pt", device),
    }
    if need_diffusion:
        mods["diffusion_module"] = load_exported("diffusion_module.pt", device)
    return mods


@torch.no_grad()
def run_pocket(
    pocket: str,
    mods: dict,
    data: dict,
    mode: str,
    num_recycles: int,
    diff_steps: int,
    max_prot_res: int,
    benchmark_n: int,
    device: torch.device,
) -> None:
    t0 = time.monotonic()
    all_ids = data["all_ids"]
    n_all = len(all_ids)
    pdb_path = RECEPTORS_DIR / pocket / "receptor.pdb"
    non_nov_mask = np.ones(len(data["train_ids"]), dtype=bool)
    non_nov_mask[data["novel_idx"]] = False
    center_ids = [data["train_ids"][i] for i in np.flatnonzero(non_nov_mask)[:200]]
    pcenter = _estimate_pocket_center(pocket, center_ids)
    chain_specs = _crop_pocket_from_pdb(pdb_path, pcenter, max_res=max_prot_res)
    tot_res = sum(len(s) for _, s, _ in chain_specs)
    print(f"\n=== Chai-1 [{pocket} | {mode}] chains={len(chain_specs)} prot_res={tot_res} center={np.round(pcenter, 1)} ===", flush=True)

    # Pre-tokenize protein chains & precompute ESM-2 3B embeddings ONCE per pocket!
    conf_gen = RefConformerGenerator()
    active_mol_box: list[Chem.Mol | None] = [None]

    def _fast_gnina_generate(smiles: str):
        m_cur = active_mol_box[0]
        assert m_cur is not None
        retval = conf_gen._load_ref_conformer_from_rdkit(m_cur)
        retval.atom_names = [a.upper() for a in retval.atom_names]
        return retval

    conf_gen.generate = _fast_gnina_generate
    tokenizer = AllAtomResidueTokenizer(conf_gen)
    prot_inputs = [Input(ch_seq, EntityType.PROTEIN.value, f"P_{ci}_{ch_name}") for ci, (ch_name, ch_seq, _) in enumerate(chain_specs)]
    prot_chains = load_chains_from_raw(prot_inputs, identifier=pocket, tokenizer=tokenizer)
    assert len(prot_chains) == len(chain_specs)
    prot_esm_ctx = get_esm_embedding_context(prot_chains, device=device)  # (N_prot_tok, 2560) on CPU
    prot_merged_sc = AllAtomStructureContext.merge([c.structure_context for c in prot_chains])
    n_prot_tok = prot_merged_sc.num_tokens
    n_prot_atoms = prot_merged_sc.num_atoms

    # Map crystal pocket heavy-atom 3D coords per chain onto Chai-1's protein atom slots
    prot_coords = np.zeros((n_prot_atoms, 3), dtype=np.float32)
    matched_p = 0
    atom_off = 0
    for pc, (_, _, ch_res_atoms) in zip(prot_chains, chain_specs, strict=True):
        p_sc = pc.structure_context
        na_c = p_sc.num_atoms
        p_ti = p_sc.atom_token_index.cpu().numpy()
        p_ri = p_sc.token_residue_index.cpu().numpy()
        p_rn = p_sc.atom_ref_name
        for ai in range(na_c):
            ti = int(p_ti[ai])
            ri = int(p_ri[ti])
            aname = str(p_rn[ai]).strip().upper()
            if 0 <= ri < len(ch_res_atoms):
                ad = ch_res_atoms[ri]
                if aname in ad:
                    prot_coords[atom_off + ai] = ad[aname]
                    matched_p += 1
                elif "CA" in ad:
                    prot_coords[atom_off + ai] = ad["CA"]
        atom_off += na_c
    print(f"  Precomputed ESM-2 & mapped {matched_p}/{n_prot_atoms} crystal pocket atoms across {len(prot_chains)} chains ({time.monotonic()-t0:.1f}s)", flush=True)

    out_path = None if benchmark_n > 0 else CACHE_DIR / f"chai1_{mode}_{pocket}.npz"
    if out_path is not None and out_path.exists():
        prev = np.load(out_path)
        scores = prev["scores"].astype(np.float32)
        embs = prev["emb"].astype(np.float16)
        done = prev["done"].astype(bool)
        if int(done.sum()) == n_all:
            print(f"  Already complete: {out_path} ({int(np.isfinite(scores[:,0]).sum())}/{n_all} ok)", flush=True)
            return
    else:
        scores = np.full((n_all, 12), np.nan, dtype=np.float32)
        embs = None
        done = np.zeros(n_all, dtype=bool)

    if benchmark_n > 0:
        non_nov = np.ones(len(data["train_ids"]), dtype=bool)
        non_nov[data["novel_idx"]] = False
        nn_idx = np.flatnonzero(non_nov & np.isfinite(data["y_eval"][: len(data["train_ids"]), 4]))
        rng = np.random.default_rng(42)
        target_indices = rng.choice(nn_idx, size=min(benchmark_n, len(nn_idx)), replace=False)
    else:
        target_indices = np.arange(n_all, dtype=np.int64)
    todo = [int(i) for i in target_indices if not done[i]]

    collator = Collate(feature_factory=feature_factory, num_key_atoms=128, num_query_atoms=32)
    bond_ft_gen = TokenBondRestraint()
    pae_bins = _bin_centers(0.0, 32.0, 64).to(device)
    pde_bins = _bin_centers(0.0, 32.0, 64).to(device)

    # Background CPU producer thread: overlaps GNINA SDF load + Chai-1 ligand tokenization + Collate with GPU trunk!
    q_batch: queue.Queue = queue.Queue(maxsize=16)

    def _producer() -> None:
        for idx in todo:
            lid = all_ids[idx]
            sdf = GNINA_POSES_DIR / pocket / f"{lid}.sdf"
            try:
                loaded = _load_gnina_mol_and_coords(sdf)
                if loaded is None:
                    raise RuntimeError("missing/invalid GNINA SDF")
                smi, lig_mol, lig_coords = loaded
                active_mol_box[0] = lig_mol
                lig_chains = load_chains_from_raw([Input(smi, EntityType.LIGAND.value, "L")], identifier=lid, tokenizer=tokenizer)
                if len(lig_chains) != 1:
                    raise RuntimeError("ligand tokenization failed")
                lig_chain = lig_chains[0]
                l_sc = lig_chain.structure_context
                n_lig_tok = l_sc.num_tokens
                n_lig_atoms = l_sc.num_atoms
                if n_prot_tok + n_lig_tok > 256:
                    raise RuntimeError(f"tokens={n_prot_tok+n_lig_tok} > 256")
                if len(lig_coords) != n_lig_atoms:
                    raise RuntimeError(f"ligand atom count mismatch: rdkit={len(lig_coords)} vs chai={n_lig_atoms}")
                merged_sc = AllAtomStructureContext.merge([c.structure_context for c in prot_chains] + [l_sc])
                n_tok = merged_sc.num_tokens
                emb_ctx = EmbeddingContext(
                    esm_embeddings=torch.cat(
                        [prot_esm_ctx.esm_embeddings, torch.zeros((n_lig_tok, prot_esm_ctx.esm_embeddings.shape[1]), dtype=prot_esm_ctx.esm_embeddings.dtype)],
                        dim=0,
                    )
                )
                fctx = AllAtomFeatureContext(
                    chains=list(prot_chains) + [lig_chain],
                    structure_context=merged_sc,
                    msa_context=MSAContext.create_empty(n_tokens=n_tok, depth=MAX_MSA_DEPTH),
                    profile_msa_context=MSAContext.create_empty(n_tokens=n_tok, depth=MAX_MSA_DEPTH),
                    template_context=TemplateContext.empty(n_tokens=n_tok, n_templates=MAX_NUM_TEMPLATES),
                    embedding_context=emb_ctx,
                    restraint_context=RestraintContext.empty(),
                )
                cpu_batch = collator([fctx])
                q_batch.put((idx, lid, cpu_batch, lig_coords, n_tok, n_lig_atoms, None))
            except Exception as e:
                q_batch.put((idx, lid, None, None, 0, 0, f"{type(e).__name__}: {e}"))
        q_batch.put(None)

    prod_t = threading.Thread(target=_producer, daemon=True)
    prod_t.start()

    n_ok, n_fail = 0, 0
    t_loop = time.monotonic()
    step = 0
    while True:
        item = q_batch.get()
        if item is None:
            break
        idx, lid, cpu_batch, lig_coords, n_tok, n_lig_atoms, err = item
        step += 1
        if cpu_batch is None:
            n_fail += 1
            if n_fail <= 5:
                print(f"  [WARN] {pocket} {lid} prep failed: {err}", flush=True)
            done[idx] = True
            continue
        try:
            batch = move_data_to_device(cpu_batch, device=device)
            feats = {k: v for k, v in batch["features"].items()}
            inputs = batch["inputs"]
            atom_single_mask = inputs["atom_exists_mask"]
            atom_token_indices = inputs["atom_token_index"].long()
            token_single_mask = inputs["token_exists_mask"]
            token_pair_mask = und_self(token_single_mask, "b i, b j -> b i j")
            token_reference_atom_index = inputs["token_ref_atom_index"]
            atom_within_token_index = inputs["atom_within_token_index"]
            msa_mask = inputs["msa_mask"]
            template_input_masks = und_self(inputs["template_mask"], "b t n1, b t n2 -> b t n1 n2")
            block_atom_pair_mask = inputs["block_atom_pair_mask"]
            block_indices_h = inputs["block_atom_pair_q_idces"]
            block_indices_w = inputs["block_atom_pair_kv_idces"]
            _, _, model_size = msa_mask.shape

            ef = mods["feature_embedding"].forward(crop_size=model_size, move_to_device=device, return_on_cpu=False, **feats)
            ts_in = ef["TOKEN"]
            tp_in, tp_st = ef["TOKEN_PAIR"].chunk(2, dim=-1)
            as_in, as_st = ef["ATOM"].chunk(2, dim=-1)
            bap_in, bap_st = ef["ATOM_PAIR"].chunk(2, dim=-1)
            tpl_in = ef["TEMPLATES"]
            msa_in = ef["MSA"]

            bond_ft = bond_ft_gen.generate(batch=batch).data
            tb_f, sb_f = mods["bond_loss_input_proj"].forward(return_on_cpu=False, move_to_device=device, crop_size=model_size, input=bond_ft).chunk(2, dim=-1)
            tp_in = tp_in + tb_f.to(tp_in.dtype)
            tp_st = tp_st + sb_f.to(tp_st.dtype)

            ts_init, ts_struct, tp_init = mods["token_embedder"].forward(
                return_on_cpu=False, move_to_device=device,
                token_single_input_feats=ts_in, token_pair_input_feats=tp_in,
                atom_single_input_feats=as_in, block_atom_pair_feat=bap_in,
                block_atom_pair_mask=block_atom_pair_mask, block_indices_h=block_indices_h,
                block_indices_w=block_indices_w, atom_single_mask=atom_single_mask,
                atom_token_indices=atom_token_indices, crop_size=model_size,
            )
            ts_tr, tp_tr = ts_init, tp_init
            for _ in range(num_recycles):
                ts_tr, tp_tr = mods["trunk"].forward(
                    move_to_device=device,
                    token_single_trunk_initial_repr=ts_init, token_pair_trunk_initial_repr=tp_init,
                    token_single_trunk_repr=ts_tr, token_pair_trunk_repr=tp_tr,
                    msa_input_feats=msa_in, msa_mask=msa_mask,
                    template_input_feats=tpl_in, template_input_masks=template_input_masks,
                    token_single_mask=token_single_mask, token_pair_mask=token_pair_mask,
                    crop_size=model_size,
                )

            _, n_atoms_pad = atom_single_mask.shape
            if mode == "gnina_conf":
                # Build exact crystal pocket + GNINA ligand 3D atom_coords (centered at 0)
                ac = np.zeros((1, n_atoms_pad, 3), dtype=np.float32)
                ac[0, :n_prot_atoms] = prot_coords
                n_copy = min(n_lig_atoms, len(lig_coords))
                ac[0, n_prot_atoms : n_prot_atoms + n_copy] = lig_coords[:n_copy]
                n_real = n_prot_atoms + n_copy
                ac[0, :n_real] -= ac[0, :n_real].mean(axis=0, keepdims=True)
                atom_pos = torch.from_numpy(ac).to(device)
            else:
                sched = InferenceNoiseSchedule(s_max=160.0, s_min=0.0004, p=7.0, sigma_data=DiffusionConfig.sigma_data)
                sigmas = sched.get_schedule(device=device, num_timesteps=diff_steps)
                atom_pos = sigmas[0] * torch.randn(1, n_atoms_pad, 3, device=device)
                static_d = dict(
                    token_single_initial_repr=ts_struct.float(), token_pair_initial_repr=tp_st.float(),
                    token_single_trunk_repr=ts_tr.float(), token_pair_trunk_repr=tp_tr.float(),
                    atom_single_input_feats=as_st.float(), atom_block_pair_input_feats=bap_st.float(),
                    atom_single_mask=atom_single_mask, atom_block_pair_mask=block_atom_pair_mask,
                    token_single_mask=token_single_mask, block_indices_h=block_indices_h,
                    block_indices_w=block_indices_w, atom_token_indices=atom_token_indices,
                )
                for sc_cur, sc_nxt in zip(sigmas[:-1], sigmas[1:]):
                    atom_pos = center_random_augmentation(atom_pos, atom_single_mask=atom_single_mask)
                    den = mods["diffusion_module"].forward(
                        atom_pos=atom_pos.float(), sigma=sc_cur.view(1).float(),
                        move_to_device=device, crop_size=model_size, **static_d,
                    )
                    atom_pos = atom_pos + (sc_nxt - sc_cur) * ((atom_pos - den) / sc_cur)

            pae_l, pde_l, plddt_l = mods["confidence_head"].forward(
                move_to_device=device,
                token_single_input_repr=ts_init, token_single_trunk_repr=ts_tr, token_pair_trunk_repr=tp_tr,
                token_single_mask=token_single_mask, atom_single_mask=atom_single_mask,
                atom_coords=atom_pos, token_reference_atom_index=token_reference_atom_index,
                atom_token_index=atom_token_indices, atom_within_token_index=atom_within_token_index,
                crop_size=model_size,
            )
            # Extract calibrated PAE, PDE, pLDDT, ipTM on [prot, lig] interface
            pae_p = pae_l[0, :n_tok, :n_tok].float().softmax(dim=-1)
            pae_mat = (pae_p * pae_bins).sum(dim=-1)  # (n_tok, n_tok)
            pde_mat = (pde_l[0, :n_tok, :n_tok].float().softmax(dim=-1) * pde_bins).sum(dim=-1)
            plddt_bins = _bin_centers(0.0, 1.0, plddt_l.shape[-1]).to(device)
            plddt_atom = (plddt_l[0].float().softmax(dim=-1) * plddt_bins).sum(dim=-1)

            d0 = 1.24 * (max(n_tok, 27) - 15) ** (1.0 / 3.0) - 1.8
            tm_w = 1.0 / (1.0 + (pae_bins / max(d0, 1.0)) ** 2)
            tm_mat = (pae_p * tm_w).sum(dim=-1)

            pae_pl = pae_mat[:n_prot_tok, n_prot_tok:n_tok]
            pde_pl = pde_mat[:n_prot_tok, n_prot_tok:n_tok]
            iptm_pl = float(tm_mat[:n_prot_tok, n_prot_tok:n_tok].mean(dim=1).max().item())
            iptm_lp = float(tm_mat[n_prot_tok:n_tok, :n_prot_tok].mean(dim=1).max().item())

            lig_plddt = plddt_atom[n_prot_atoms : n_prot_atoms + n_lig_atoms]
            prot_plddt = plddt_atom[:n_prot_atoms]

            sc_vec = np.array([
                iptm_pl,
                iptm_lp,
                float(pae_pl.mean().item()),
                float(pae_pl.min().item()),
                float(torch.quantile(pae_pl.reshape(-1), 0.10).item()),
                float(pde_pl.mean().item()),
                float(pde_pl.min().item()),
                float(torch.quantile(pde_pl.reshape(-1), 0.10).item()),
                float(lig_plddt.mean().item()),
                float(lig_plddt.min().item()),
                float(lig_plddt.max().item()),
                float(prot_plddt.mean().item()),
            ], dtype=np.float32)

            s_lig = ts_tr[0, n_prot_tok:n_tok].float().mean(dim=0)
            z_cross = tp_tr[0, :n_prot_tok, n_prot_tok:n_tok].float().mean(dim=(0, 1))
            emb_vec = torch.cat([s_lig, z_cross], dim=0).cpu().numpy().astype(np.float16)
            if embs is None:
                embs = np.zeros((n_all, len(emb_vec)), dtype=np.float16)
            scores[idx] = sc_vec
            embs[idx] = emb_vec
            n_ok += 1
        except Exception as e:
            n_fail += 1
            if n_fail <= 5:
                print(f"  [WARN] {pocket} {lid} failed: {type(e).__name__}: {e}", flush=True)
        done[idx] = True

        if step % 100 == 0 or step == len(todo):
            dt = time.monotonic() - t_loop
            spm = dt / max(step, 1)
            print(f"  [Chai1 {pocket}] {step}/{len(todo)} ok={n_ok} fail={n_fail} | {spm:.3f} s/mol | ETA={(len(todo)-step)*spm/60:.1f}m", flush=True)
        if out_path is not None and embs is not None and (step % 500 == 0 or step == len(todo)):
            np.savez_compressed(out_path, scores=scores, emb=embs, done=done)

    prod_t.join(timeout=5.0)

    non_nov = np.ones(len(data["train_ids"]), dtype=bool)
    non_nov[data["novel_idx"]] = False
    eval_pool = target_indices if benchmark_n > 0 else np.flatnonzero(non_nov)
    y_ev = data["y_eval"]
    print(f"=== Chai-1 Summary [{pocket} | {mode}] (ok={n_ok}/{len(todo)}, {(time.monotonic()-t_loop)/max(len(todo),1):.3f} s/mol) ===", flush=True)
    for j, tname in enumerate(["HLM_CLint", "MDCK-MDR1_Papp", "PPB_fu", "RPTEC_Cytotoxicity", "hERG_Inhibition"]):
        sub = eval_pool[np.isfinite(scores[eval_pool, 0]) & np.isfinite(y_ev[eval_pool, j])]
        if len(sub) >= 15:
            r_iptm = float(np.corrcoef(scores[sub, 0], y_ev[sub, j])[0, 1])
            r_pae = float(np.corrcoef(scores[sub, 2], y_ev[sub, j])[0, 1])
            r_plddt = float(np.corrcoef(scores[sub, 8], y_ev[sub, j])[0, 1])
            print(f"  {tname:18s} (n={len(sub):4d}): r(iptm)={r_iptm:+.3f} | r(pae)={r_pae:+.3f} | r(lig_plddt)={r_plddt:+.3f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pockets", type=str, default="hERG_KCNH2,CYP3A4,HSA_ALB_Site1,MATE1_SLC47A1,Pgp_ABCB1")
    ap.add_argument("--mode", type=str, choices=["gnina_conf", "cofold"], default="gnina_conf")
    ap.add_argument("--recycles", type=int, default=1)
    ap.add_argument("--diff-steps", type=int, default=12)
    ap.add_argument("--max-prot-res", type=int, default=140)
    ap.add_argument("--benchmark", type=int, default=0)
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    data = load_canonical_data()
    mods = _load_chai_models(dev, need_diffusion=(args.mode == "cofold"))
    for pk in [p.strip() for p in args.pockets.split(",") if p.strip()]:
        run_pocket(pk, mods, data, args.mode, args.recycles, args.diff_steps, args.max_prot_res, args.benchmark, dev)


if __name__ == "__main__":
    main()
