"""Official Boltz-2 Protein-Ligand Affinity & Co-Folding Feature Extractor (In-Memory, Resumable, Zero Leakage).

Supports BOTH:
  - Mode A (`--mode affinity_gnina`, default): `skip_run_structure=True` ("Boltzina"-style) feeding our pre-docked
    3D GNINA pose (`data/processed/gnina/poses/<pocket>/<lid>.sdf` + `receptor.pdb`) directly through Boltz-2's
    official `Boltz2Tokenizer` -> `AffinityCropper(200 protein + ligand <= 256 tokens)` -> `Boltz2Featurizer` ->
    `boltz2_aff.ckpt` PairFormer + 2-model Affinity Ensemble!
  - Mode B (`--mode cofold_pocket`): `skip_run_structure=False` running Boltz-2's induced-fit diffusion co-folding
    on the cropped 200-residue pocket + ligand before the affinity head!

Extracts per molecule & pocket (saved to `cache/boltz2_<mode>_<pocket>.npz` aligned to all 9,298 IDs):
  - `scores` (9298, 6) float32 : [aff_val, aff_prob, aff_val1, aff_prob1, aff_val2, aff_prob2]
  - `emb`    (9298, 512) float16: [mean(s[lig_mask]) (384), mean(z[prot, lig]) (128)] Boltz-2 PairFormer interface repr!
"""

from __future__ import annotations

import argparse
import os
import queue
import tempfile
import threading
import time
import warnings
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import gemmi
import numpy as np
import torch
torch.set_float32_matmul_precision("high")
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

from boltz.data import const
from boltz.data.crop.affinity import AffinityCropper
from boltz.data.feature.featurizerv2 import Boltz2Featurizer
from boltz.data.mol import load_canonicals, load_molecules
from boltz.data.module.inferencev2 import collate
from boltz.data.parse.mmcif import parse_mmcif
from boltz.data.tokenize.boltz2 import Boltz2Tokenizer
from boltz.data.types import (
    AffinityInfo,
    AtomV2,
    BondV2,
    Chain,
    ChainInfo,
    Coords,
    Ensemble,
    Input,
    Record,
    Residue,
    StructureV2,
)
from boltz.main import (
    Boltz2DiffusionParams,
    BoltzSteeringParams,
    MSAModuleArgs,
    PairformerArgsV2,
)
from boltz.model.models.boltz2 import Boltz2

from eval_utils import CACHE_DIR, load_canonical_data
from src.config import GNINA_POSES_DIR, MODELS_DIR, RECEPTORS_DIR

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

BOLTZ2_CACHE = MODELS_DIR / "foundation" / "boltz2"


def _prep_rdkit_ligand(sdf_path: Path, fallback_smi: str) -> tuple[Chem.Mol, np.ndarray, float] | None:
    """Load top-1 GNINA 3D pose (heavy atoms only), assign Boltz-2 atom names, return (mol, coords_3d, mw)."""
    mol = None
    if sdf_path.exists():
        try:
            suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=True, sanitize=True)
            for m in suppl:
                if m is not None and m.GetNumConformers() > 0:
                    mol = m
                    break
            if mol is None:
                suppl2 = Chem.SDMolSupplier(str(sdf_path), removeHs=True, sanitize=False)
                for m in suppl2:
                    if m is not None and m.GetNumConformers() > 0:
                        try:
                            Chem.SanitizeMol(m)
                            mol = m
                            break
                        except Exception:
                            pass
        except Exception:
            mol = None
    if mol is None:
        return None
    mol = Chem.RemoveHs(mol, sanitize=False)
    if mol.GetNumAtoms() == 0 or mol.GetNumConformers() == 0:
        return None
    conf = mol.GetConformer()
    coords = np.zeros((mol.GetNumAtoms(), 3), dtype=np.float32)
    elem_counts: dict[str, int] = {}
    for i, atom in enumerate(mol.GetAtoms()):
        # Unique <=4-char CCD-style atom name preserving 2-letter elements (CL1, BR1, SI1, C1...) for AtomAttentionEncoder
        sym = atom.GetSymbol().upper()
        c_idx = elem_counts.get(sym, 0) + 1
        elem_counts[sym] = c_idx
        max_digits = max(1, 4 - len(sym))
        if c_idx < 10 ** max_digits:
            aname = f"{sym}{c_idx}"
        else:
            aname = f"{sym[:1]}{i}"[:4]
        atom.SetProp("name", aname)
        pos = conf.GetAtomPosition(i)
        coords[i] = (pos.x, pos.y, pos.z)
    # CRITICAL: Center the RDKit reference conformer (ref_pos) at (0,0,0) while returning world-frame `coords` for StructureV2!
    ctr = coords.mean(axis=0)
    for i in range(mol.GetNumAtoms()):
        conf.SetAtomPosition(i, (float(coords[i, 0] - ctr[0]), float(coords[i, 1] - ctr[1]), float(coords[i, 2] - ctr[2])))
    try:
        mw = float(Descriptors.MolWt(mol))
    except Exception:
        mw = float(mol.GetNumAtoms() * 13.0)
    return mol, coords, mw


def _safe_parse_receptor(pdb_path: Path, mol_dir: str):
    """Parse GNINA receptor.pdb robustly (preserving CYP HEM cofactors & setting exact full_sequence/label_seq)."""
    st = gemmi.read_structure(str(pdb_path))
    st.remove_hydrogens()
    st.remove_waters()
    model = st[0]
    for ch in model:
        for i in range(len(ch) - 1, -1, -1):
            if ch[i].name not in const.tokens and ch[i].name != "HEM":
                del ch[i]
    st.setup_entities()
    sub_ren = {}
    for ch in model:
        cnt = 0
        for res in ch:
            if res.subchain not in sub_ren:
                cnt += 1
                sub_ren[res.subchain] = ch.name + str(cnt)
            res.subchain = sub_ren[res.subchain]
    for ent in st.entities:
        ent.subchains = [sub_ren[s] for s in ent.subchains if s in sub_ren]
        if ent.entity_type == gemmi.EntityType.Polymer and ent.subchains:
            sc = model.get_subchain(ent.subchains[0])
            ent.full_sequence = [r.name for r in sc]
    st.assign_label_seq_id()
    with tempfile.NamedTemporaryFile(suffix=".cif") as tf:
        st.make_mmcif_document().write_file(tf.name)
        return parse_mmcif(tf.name, moldir=mol_dir, use_assembly=True, compute_interfaces=False)


def _combine_receptor_and_ligand(
    rec_struct: StructureV2, rec_info, rec_chain_infos: list[ChainInfo],
    lig_mol: Chem.Mol, lig_coords: np.ndarray, mw: float, rec_id: str,
) -> Input:
    """Append docked ligand as a NONPOLYMER chain directly onto parsed receptor StructureV2 in memory."""
    n_atoms_rec = len(rec_struct.atoms)
    n_res_rec = len(rec_struct.residues)
    n_chains_rec = len(rec_struct.chains)
    n_lig = lig_mol.GetNumAtoms()

    # Build ligand AtomV2 & Coords
    lig_atoms = np.zeros(n_lig, dtype=AtomV2)
    lig_coords_arr = np.zeros(n_lig, dtype=Coords)
    for i, atom in enumerate(lig_mol.GetAtoms()):
        lig_atoms[i]["name"] = atom.GetProp("name")
        lig_atoms[i]["coords"] = lig_coords[i]
        lig_atoms[i]["is_present"] = True
        lig_atoms[i]["bfactor"] = 0.0
        lig_atoms[i]["plddt"] = 1.0
        lig_coords_arr[i]["coords"] = lig_coords[i]

    # Build ligand BondV2
    unk_bond = const.bond_type_ids[const.unk_bond_type]
    bonds_list = []
    for bond in lig_mol.GetBonds():
        a1, a2 = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        btype = const.bond_type_ids.get(bond.GetBondType().name, unk_bond)
        bonds_list.append((n_chains_rec, n_chains_rec, n_res_rec, n_res_rec, n_atoms_rec + min(a1, a2), n_atoms_rec + max(a1, a2), btype))
    lig_bonds = np.array(bonds_list, dtype=BondV2) if bonds_list else np.zeros(0, dtype=BondV2)

    unk_id = const.token_ids[const.unk_token["PROTEIN"]]
    lig_res = np.zeros(1, dtype=Residue)
    lig_res[0] = ("LIG0", unk_id, 0, n_atoms_rec, n_lig, n_atoms_rec, n_atoms_rec, False, True)

    max_ent = int(rec_struct.chains["entity_id"].max()) + 1 if n_chains_rec > 0 else 0
    lig_chain = np.zeros(1, dtype=Chain)
    lig_chain[0] = ("LIG", const.chain_type_ids["NONPOLYMER"], max_ent, 0, n_chains_rec, n_atoms_rec, n_lig, n_res_rec, 1, 0)

    # Concatenate with receptor (using 0th conformer slice of receptor coords)
    rec_off = int(rec_struct.ensemble[0]["atom_coord_idx"])
    rec_c = rec_struct.coords[rec_off : rec_off + n_atoms_rec]

    comb_struct = StructureV2(
        atoms=np.concatenate([rec_struct.atoms, lig_atoms]),
        bonds=np.concatenate([rec_struct.bonds, lig_bonds]),
        residues=np.concatenate([rec_struct.residues, lig_res]),
        chains=np.concatenate([rec_struct.chains, lig_chain]),
        interfaces=rec_struct.interfaces,
        mask=np.concatenate([rec_struct.mask, np.array([True], dtype=bool)]),
        coords=np.concatenate([rec_c, lig_coords_arr]),
        ensemble=np.array([(0, n_atoms_rec + n_lig)], dtype=Ensemble),
    )

    lig_cinfo = ChainInfo(
        chain_id=n_chains_rec,
        chain_name="LIG",
        mol_type=int(const.chain_type_ids["NONPOLYMER"]),
        cluster_id=-1,
        msa_id=-1,
        num_residues=1,
        valid=True,
        entity_id=max_ent,
    )
    record = Record(
        id=rec_id,
        structure=rec_info,
        chains=[*rec_chain_infos, lig_cinfo],
        interfaces=[],
        affinity=AffinityInfo(chain_id=n_chains_rec, mw=mw),
    )
    return Input(comb_struct, {}, record=record, extra_mols={"LIG0": lig_mol})


def _load_boltz2_aff_model(skip_run_structure: bool, recycling_steps: int, sampling_steps: int) -> Boltz2:
    diffusion_params = Boltz2DiffusionParams()
    diffusion_params.step_scale = 1.5
    pairformer_args = PairformerArgsV2()
    msa_args = MSAModuleArgs(subsample_msa=False, num_subsampled_msa=1024, use_paired_feature=True)
    steering_args = BoltzSteeringParams()
    steering_args.fk_steering = False
    steering_args.physical_guidance_update = False
    steering_args.contact_guidance_update = False

    predict_args = {
        "recycling_steps": recycling_steps,
        "sampling_steps": sampling_steps,
        "diffusion_samples": 1,
        "max_parallel_samples": 1,
        "write_confidence_summary": False,
        "write_full_pae": False,
        "write_full_pde": False,
    }
    model = Boltz2.load_from_checkpoint(
        str(BOLTZ2_CACHE / "boltz2_aff.ckpt"),
        strict=True,
        weights_only=False,
        predict_args=predict_args,
        map_location="cpu",
        diffusion_process_args=asdict(diffusion_params),
        ema=False,
        use_kernels=False,
        pairformer_args=asdict(pairformer_args),
        msa_args=asdict(msa_args),
        steering_args=asdict(steering_args),
        skip_run_structure=skip_run_structure,
        affinity_mw_correction=True,
    )
    model.eval()
    return model.to("cuda")


def _extract_one(
    model: Boltz2, feat: dict, recycling_steps: int, sampling_steps: int, skip_run_structure: bool,
) -> tuple[np.ndarray, np.ndarray]:
    batch = collate([feat])
    batch_gpu = {
        k: v.to("cuda", non_blocking=True) if isinstance(v, torch.Tensor) else v
        for k, v in batch.items()
    }
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        if skip_run_structure:
            # Run official Boltz-2 trunk + confidence_module on GNINA coords, then affinity modules directly on coords!
            orig_aff = model.affinity_prediction
            model.affinity_prediction = False
            try:
                out = model(
                    batch_gpu,
                    recycling_steps=recycling_steps,
                    num_sampling_steps=sampling_steps,
                    diffusion_samples=1,
                    max_parallel_samples=1,
                    run_confidence_sequentially=True,
                )
            finally:
                model.affinity_prediction = orig_aff

            pad_token_mask = batch_gpu["token_pad_mask"][0]
            rec_mask = (batch_gpu["mol_type"][0] == 0) * pad_token_mask
            lig_mask = batch_gpu["affinity_token_mask"][0].to(torch.bool) * pad_token_mask
            cross_pair_mask = (
                lig_mask[:, None] * rec_mask[None, :]
                + rec_mask[:, None] * lig_mask[None, :]
                + lig_mask[:, None] * lig_mask[None, :]
            )
            z_aff = out["z"] * cross_pair_mask[None, :, :, None]
            # batch_gpu["coords"] is (1, 1, L, 3) -> exact shape expected by affinity_module (B=1, mult=1, L, 3)
            coords_aff = batch_gpu["coords"].float()
            s_in_aff = model.input_embedder(batch_gpu, affinity=True)
            with torch.autocast("cuda", enabled=False):
                d1 = model.affinity_module1(
                    s_inputs=s_in_aff.detach(), z=z_aff.detach(), x_pred=coords_aff,
                    feats=batch_gpu, multiplicity=1, use_kernels=model.use_kernels,
                )
                d1["affinity_probability_binary"] = torch.sigmoid(d1["affinity_logits_binary"])
                d2 = model.affinity_module2(
                    s_inputs=s_in_aff.detach(), z=z_aff.detach(), x_pred=coords_aff,
                    feats=batch_gpu, multiplicity=1, use_kernels=model.use_kernels,
                )
                d2["affinity_probability_binary"] = torch.sigmoid(d2["affinity_logits_binary"])
                aff_val = 0.5 * (d1["affinity_pred_value"] + d2["affinity_pred_value"])
                aff_prob = 0.5 * (d1["affinity_probability_binary"] + d2["affinity_probability_binary"])
                if model.affinity_mw_correction:
                    mw = batch_gpu["affinity_mw"][0] ** 0.3
                    aff_val = 1.03525938 * aff_val - 0.59992683 * mw + 2.83288489
                out["affinity_pred_value"] = aff_val
                out["affinity_probability_binary"] = aff_prob
                out["affinity_pred_value1"] = d1["affinity_pred_value"]
                out["affinity_probability_binary1"] = d1["affinity_probability_binary"]
                out["affinity_pred_value2"] = d2["affinity_pred_value"]
                out["affinity_probability_binary2"] = d2["affinity_probability_binary"]
        else:
            out = model(
                batch_gpu,
                recycling_steps=recycling_steps,
                num_sampling_steps=sampling_steps,
                diffusion_samples=1,
                max_parallel_samples=1,
                run_confidence_sequentially=True,
            )

    def _f(k: str, default: float = 0.0) -> float:
        return float(out[k].float().mean().item()) if k in out else default

    sc = np.array([
        _f("affinity_pred_value"),
        _f("affinity_probability_binary"),
        _f("affinity_pred_value1"),
        _f("affinity_probability_binary1"),
        _f("affinity_pred_value2"),
        _f("affinity_probability_binary2"),
        _f("iptm"),
        _f("ligand_iptm"),
        _f("complex_plddt"),
        _f("complex_iplddt"),
        _f("complex_pde"),
        _f("complex_ipde"),
    ], dtype=np.float32)

    # Pool PairFormer representations: s[lig] (384-d) + z[prot, lig] (128-d) -> 512-d complex interaction embedding!
    lig_m = batch_gpu["affinity_token_mask"][0].to(torch.bool)
    tok_m = batch_gpu["token_pad_mask"][0].to(torch.bool)
    prot_m = tok_m & (~lig_m)
    s = out["s"][0].float()
    z = out["z"][0].float()
    s_lig = s[lig_m].mean(dim=0) if lig_m.any() else s.mean(dim=0)
    if prot_m.any() and lig_m.any():
        z_pl = z[prot_m][:, lig_m, :].mean(dim=(0, 1))
        z_lp = z[lig_m][:, prot_m, :].mean(dim=(0, 1))
        z_cross = 0.5 * (z_pl + z_lp)
    else:
        z_cross = z.mean(dim=(0, 1))
    emb = torch.cat([s_lig, z_cross], dim=0).cpu().numpy().astype(np.float16)
    return sc, emb


def run_pocket(
    pocket: str,
    model: Boltz2,
    canonicals: dict,
    data: dict,
    mode: str,
    recycling_steps: int,
    sampling_steps: int,
    max_tokens_protein: int = 140,
    max_tokens: int = 196,
    max_atoms: int = 1600,
    benchmark_n: int = 0,
) -> None:
    t0 = time.monotonic()
    rec_pdb = RECEPTORS_DIR / pocket / "receptor.pdb"
    poses_dir = GNINA_POSES_DIR / pocket
    mol_dir = BOLTZ2_CACHE / "mols"

    parsed_rec = _safe_parse_receptor(rec_pdb, mol_dir=str(mol_dir))
    rec_struct = parsed_rec.data
    rec_info = parsed_rec.info
    rec_cinfos = [
        ChainInfo(
            chain_id=int(c["asym_id"]),
            chain_name=str(c["name"]),
            mol_type=int(c["mol_type"]),
            cluster_id=-1,
            msa_id=-1,
            num_residues=int(c["res_num"]),
            valid=bool(rec_struct.mask[i]),
            entity_id=int(c["entity_id"]),
        )
        for i, c in enumerate(rec_struct.chains)
    ]

    tokenizer = Boltz2Tokenizer()
    cropper = AffinityCropper(neighborhood_size=10, max_tokens_protein=max_tokens_protein)
    featurizer = Boltz2Featurizer()
    # Preload HEM if present in receptor (all 6 CYPs)
    extra_rec_mols = {}
    rec_res_names = set(rec_struct.residues["name"].tolist()) - set(canonicals.keys())
    if rec_res_names:
        extra_rec_mols.update(load_molecules(str(mol_dir), rec_res_names))

    all_ids = data["all_ids"]
    all_smis = data["train_df"]["SMILES"].astype(str).tolist() + data["test_df"]["SMILES"].astype(str).tolist()
    n_all = len(all_ids)

    if benchmark_n > 0:
        non_nov = np.ones(len(data["train_ids"]), dtype=bool)
        non_nov[data["novel_idx"]] = False
        pool = np.flatnonzero(non_nov)
        rng_b = np.random.default_rng(42)
        target_indices = rng_b.choice(pool, size=min(benchmark_n, len(pool)), replace=False)
        out_path = None
    else:
        target_indices = np.arange(n_all, dtype=np.int64)
        out_path = CACHE_DIR / f"boltz2_{mode}_{pocket}.npz"

    scores = np.full((n_all, 12), np.nan, dtype=np.float32)
    embs = np.zeros((n_all, 512), dtype=np.float16)
    done = np.zeros(n_all, dtype=bool)
    if out_path is not None and out_path.exists():
        prev = np.load(out_path)
        scores[:] = prev["scores"]
        embs[:] = prev["emb"]
        done[:] = prev["done"]
        print(f"Resuming {out_path}: {int(done.sum())}/{n_all} already completed", flush=True)

    todo = [int(i) for i in target_indices if not done[int(i)]]
    print(f"[{pocket} | {mode}] Running {len(todo)} mols (prot_tok={max_tokens_protein}, rec={recycling_steps}, steps={sampling_steps}) ...", flush=True)

    # Background CPU prefetch thread overlaps RDKit/Tokenizer/Cropper/Featurizer with GPU forward pass!
    q_feat: queue.Queue = queue.Queue(maxsize=16)

    def _producer():
        for idx in todo:
            lid = all_ids[idx]
            prep = _prep_rdkit_ligand(poses_dir / f"{lid}.sdf", all_smis[idx])
            if prep is None:
                q_feat.put((idx, lid, None, "missing_pose"))
                continue
            lig_mol, lig_coords, mw = prep
            try:
                inp = _combine_receptor_and_ligand(rec_struct, rec_info, rec_cinfos, lig_mol, lig_coords, mw, lid)
                tok = tokenizer.tokenize(inp)
                tok = cropper.crop(tok, max_tokens=max_tokens, max_atoms=max_atoms)
                mols = {**canonicals, **extra_rec_mols, "LIG0": lig_mol}
                extra_names = set(tok.tokens["res_name"].tolist()) - set(mols.keys())
                if extra_names:
                    mols.update(load_molecules(str(mol_dir), extra_names))
                feat = featurizer.process(
                    tok,
                    molecules=mols,
                    random=np.random.default_rng(42),
                    training=False,
                    max_atoms=None,
                    max_tokens=None,
                    max_seqs=const.max_msa_seqs,
                    pad_to_max_seqs=False,
                    single_sequence_prop=0.0,
                    compute_frames=True,
                    compute_constraint_features=True,
                    override_method="other",
                    compute_affinity=True,
                )
                q_feat.put((idx, lid, feat, None))
            except Exception as e:
                q_feat.put((idx, lid, None, f"{type(e).__name__}: {e}"))
        q_feat.put(None)

    prod_t = threading.Thread(target=_producer, daemon=True)
    prod_t.start()

    n_ok = 0
    n_fail = 0
    t_loop = time.monotonic()
    step = 0
    while True:
        item = q_feat.get()
        if item is None:
            break
        idx, lid, feat, err = item
        step += 1
        if feat is None:
            n_fail += 1
            if n_fail <= 5:
                print(f"  [WARN] {pocket} {lid} prep failed: {err}", flush=True)
        else:
            try:
                sc, emb = _extract_one(model, feat, recycling_steps=recycling_steps, sampling_steps=sampling_steps, skip_run_structure=(mode == "affinity_gnina"))
                scores[idx] = sc
                embs[idx] = emb
                n_ok += 1
            except Exception as e:
                n_fail += 1
                if n_fail <= 5:
                    print(f"  [WARN] {pocket} {lid} gpu failed: {type(e).__name__}: {e}", flush=True)
        done[idx] = True

        if step % 200 == 0 or step == len(todo):
            dt = time.monotonic() - t_loop
            spm = dt / max(step, 1)
            eta_m = (len(todo) - step) * spm / 60.0
            print(f"  [{pocket}] {step}/{len(todo)} ok={n_ok} fail={n_fail} | {spm:.3f} s/mol | ETA={eta_m:.1f}m", flush=True)
        if out_path is not None and (step % 500 == 0 or step == len(todo)):
            np.savez_compressed(out_path, scores=scores, emb=embs, done=done)

    prod_t.join(timeout=5.0)

    # Print diagnostic correlations strictly on non-novel training rows (never touching nov_824!)
    non_nov = np.ones(len(data["train_ids"]), dtype=bool)
    non_nov[data["novel_idx"]] = False
    eval_pool = target_indices if benchmark_n > 0 else np.flatnonzero(non_nov)
    y_ev = data["y_eval"]
    print(f"=== Summary [{pocket} | {mode}] (ok={int(np.isfinite(scores[:,0]).sum())}/{n_all}, {(time.monotonic()-t_loop)/max(len(todo),1):.3f} s/mol) ===", flush=True)
    for j, tname in enumerate(["HLM_CLint", "MDCK-MDR1_Papp", "PPB_fu", "RPTEC_Cytotoxicity", "hERG_Inhibition"]):
        sub = eval_pool[np.isfinite(scores[eval_pool, 0]) & np.isfinite(y_ev[eval_pool, j])]
        if len(sub) >= 15:
            r_val = float(np.corrcoef(scores[sub, 0], y_ev[sub, j])[0, 1])
            r_prb = float(np.corrcoef(scores[sub, 1], y_ev[sub, j])[0, 1])
            r_iptm = float(np.corrcoef(scores[sub, 7], y_ev[sub, j])[0, 1]) if np.std(scores[sub, 7]) > 1e-8 else 0.0
            print(f"  {tname:18s} (n={len(sub):4d}): r(aff_val)={r_val:+.3f} | r(aff_prob)={r_prb:+.3f} | r(lig_iptm)={r_iptm:+.3f}", flush=True)
    if out_path is not None:
        print(f"Saved {out_path} ({time.monotonic()-t0:.1f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pockets", type=str, default="hERG_KCNH2,CYP3A4,Pgp_ABCB1,HSA_ALB_Site1,MATE1_SLC47A1")
    ap.add_argument("--mode", type=str, choices=["affinity_gnina", "cofold_pocket"], default="affinity_gnina")
    ap.add_argument("--recycling-steps", type=int, default=0)
    ap.add_argument("--sampling-steps", type=int, default=8)
    ap.add_argument("--max-tokens-protein", type=int, default=140)
    ap.add_argument("--max-tokens", type=int, default=196)
    ap.add_argument("--max-atoms", type=int, default=1600)
    ap.add_argument("--benchmark", type=int, default=0)
    args = ap.parse_args()

    data = load_canonical_data()
    canonicals = load_canonicals(str(BOLTZ2_CACHE / "mols"))
    skip_struct = args.mode == "affinity_gnina"
    model = _load_boltz2_aff_model(skip_run_structure=skip_struct, recycling_steps=args.recycling_steps, sampling_steps=args.sampling_steps)
    for pk in [p.strip() for p in args.pockets.split(",") if p.strip()]:
        run_pocket(
            pk, model, canonicals, data, args.mode, args.recycling_steps, args.sampling_steps,
            max_tokens_protein=args.max_tokens_protein, max_tokens=args.max_tokens, max_atoms=args.max_atoms,
            benchmark_n=args.benchmark,
        )


if __name__ == "__main__":
    main()
