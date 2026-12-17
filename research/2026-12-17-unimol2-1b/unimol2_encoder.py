"""Uni-Mol2 1.1B conformer featurization, bf16 embedding extraction, and LoRA + checkpointing."""

from __future__ import annotations

import math
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
from rdkit import RDLogger
from torch import nn
from torch.utils.checkpoint import checkpoint
from unimol_tools.data.conformer import inner_smi2coords, mol2unimolv2
from unimol_tools.models.unimolv2 import UniMolV2Model

from src.config import MODELS_DIR, PROCESSED_DATA_DIR

RDLogger.DisableLog("rdApp.*")

DEFAULT_CKPT_PATH = (
    MODELS_DIR / "foundation" / "unimol2-1.1B" / "modelzoo" / "1.1B" / "checkpoint.pt"
)
CONFORMER_CACHE_PATH = PROCESSED_DATA_DIR / "unimol2_conformers.pkl"
EMBEDDING_CACHE_PATH = PROCESSED_DATA_DIR / "unimol2_1b_embeddings.npz"


def _featurize_one(args: tuple[str, int, int]) -> dict[str, Any]:
    smi, max_atoms, seed = args
    RDLogger.DisableLog("rdApp.*")
    mol = inner_smi2coords(smi, seed=seed, mode="fast", remove_hs=True, return_mol=True)
    feat = mol2unimolv2(mol, max_atoms=max_atoms, remove_hs=True)
    # Compact dtypes for fast serialization & low RAM
    return {
        "atom_feat": np.asarray(feat["atom_feat"], dtype=np.int16),
        "atom_mask": np.asarray(feat["atom_mask"], dtype=np.int8),
        "edge_feat": np.asarray(feat["edge_feat"], dtype=np.int16),
        "shortest_path": np.asarray(feat["shortest_path"], dtype=np.int16),
        "degree": np.asarray(feat["degree"], dtype=np.int16),
        "pair_type": np.asarray(feat["pair_type"], dtype=np.int16),
        "attn_bias": np.asarray(feat["attn_bias"], dtype=np.float32),
        "src_tokens": np.asarray(feat["src_tokens"], dtype=np.int16),
        "src_coord": np.asarray(feat["src_coord"], dtype=np.float32),
    }


def featurize_smiles_unimol2(
    smiles_list: list[str],
    max_atoms: int = 128,
    n_workers: int = 12,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Convert SMILES to Uni-Mol2 3D conformer + 2D graph feature dicts in parallel."""
    tasks = [(s, max_atoms, seed) for s in smiles_list]
    if n_workers <= 1 or len(tasks) < 32:
        return [_featurize_one(t) for t in tasks]
    n_proc = min(n_workers, os.cpu_count() or 1, len(tasks))
    with ProcessPoolExecutor(max_workers=n_proc) as ex:
        return list(ex.map(_featurize_one, tasks, chunksize=32))


def load_or_build_conformers(
    smiles_list: list[str],
    cache_path: Path = CONFORMER_CACHE_PATH,
    max_atoms: int = 128,
    n_workers: int = 12,
) -> list[dict[str, Any]]:
    """Load cached Uni-Mol2 conformer features or build and save them."""
    if cache_path.exists():
        with cache_path.open("rb") as f:
            payload = pickle.load(f)
        if payload.get("smiles") == smiles_list:
            return payload["feats"]
    feats = featurize_smiles_unimol2(smiles_list, max_atoms=max_atoms, n_workers=n_workers)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as f:
        pickle.dump({"smiles": smiles_list, "feats": feats}, f, protocol=pickle.HIGHEST_PROTOCOL)
    return feats


def collate_unimol2_batch(
    model: UniMolV2Model, feats: list[dict[str, Any]], device: str | torch.device = "cuda"
) -> dict[str, torch.Tensor]:
    """Collate a list of feature dicts using UniMolV2Model.batch_collate_fn onto device."""
    samples = [(f, 0) for f in feats]
    batch, _ = model.batch_collate_fn(samples)
    out: dict[str, torch.Tensor] = {}
    for k, v in batch.items():
        if k in ("attn_bias", "src_coord"):
            out[k] = v.to(device=device, dtype=torch.float32, non_blocking=True)
        else:
            out[k] = v.to(device=device, dtype=torch.long, non_blocking=True)
    return out


def forward_unimol2_repr(
    model: UniMolV2Model, batch: dict[str, torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run UniMolV2Model backbone and return (cls_repr, atom_mean_repr), both [B, 1536]."""
    pos = batch["src_coord"]
    atom_feat = batch["atom_feat"]
    atom_mask = batch["atom_mask"]
    edge_feat = batch["edge_feat"]
    shortest_path = batch["shortest_path"]
    degree = batch["degree"]
    pair_type = batch["pair_type"]
    attn_bias = batch["attn_bias"]
    src_tokens = batch["src_tokens"]

    n_mol = atom_feat.shape[0]
    dtype = model.dtype

    token_feat = model.embed_tokens(src_tokens)
    x = model.atom_feature({"atom_feat": atom_feat, "degree": degree}, token_feat).to(dtype)

    attn_mask = attn_bias.clone()
    pair = torch.zeros_like(attn_mask)
    attn_mask = attn_mask.unsqueeze(1).repeat(1, model.args.encoder_attention_heads, 1, 1).to(dtype)
    pair = pair.unsqueeze(-1).repeat(1, 1, 1, model.args.pair_embed_dim)
    pair = model.edge_feature({"shortest_path": shortest_path, "edge_feat": edge_feat}, pair)

    atom_mask_cls = torch.cat(
        [torch.ones(n_mol, 1, device=atom_mask.device, dtype=atom_mask.dtype), atom_mask], dim=1
    ).to(dtype)
    pair_mask = atom_mask_cls.unsqueeze(-1) * atom_mask_cls.unsqueeze(-2)

    # Fix upstream unimol_tools pad_2d bug: mask padded key positions with -inf (not 0.0)
    key_valid = atom_mask_cls.bool().unsqueeze(1).unsqueeze(2)  # [B, 1, 1, L]
    attn_mask = torch.where(
        key_valid,
        torch.zeros_like(attn_mask),
        torch.full_like(attn_mask, float("-inf")),
    )

    delta_pos = pos.unsqueeze(1) - pos.unsqueeze(2)
    dist = delta_pos.norm(dim=-1)
    attn_bias_3d = model.se3_invariant_kernel(dist.detach(), pair_type)
    new_attn_bias = pair.clone()
    new_attn_bias[:, 1:, 1:, :] = new_attn_bias[:, 1:, 1:, :] + attn_bias_3d
    new_attn_bias = new_attn_bias.to(dtype)

    x, _ = model.encoder(
        x,
        new_attn_bias,
        atom_mask=atom_mask_cls,
        pair_mask=pair_mask,
        attn_mask=attn_mask,
    )

    cls_repr = x[:, 0, :]
    valid_mask = atom_mask.to(x.dtype).unsqueeze(-1)
    atom_mean = (x[:, 1:, :] * valid_mask).sum(dim=1) / valid_mask.sum(dim=1).clamp_min(1.0)
    return cls_repr, atom_mean


def load_unimol2_1b(
    ckpt_path: Path = DEFAULT_CKPT_PATH,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> UniMolV2Model:
    """Load pretrained Uni-Mol2 1.1B checkpoint onto GPU cleanly."""
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Uni-Mol2 1.1B checkpoint not found at {ckpt_path}")
    model = UniMolV2Model(
        output_dim=1,
        model_size="1.1B",
        pretrained_model_path=str(ckpt_path),
        remove_hs=True,
    )
    model.dtype = dtype
    model.to(device=device, dtype=dtype)
    model.eval()
    return model


@torch.no_grad()
def encode_features_unimol2(
    model: UniMolV2Model,
    feats: list[dict[str, Any]],
    batch_size: int = 32,
    device: str = "cuda",
) -> tuple[np.ndarray, np.ndarray]:
    """Exact-length grouped batched inference (0 padding tokens) returning (cls_repr, atom_mean)."""
    n = len(feats)
    d = model.args.encoder_embed_dim
    cls_out = np.zeros((n, d), dtype=np.float32)
    mean_out = np.zeros((n, d), dtype=np.float32)

    # Group by exact heavy-atom count so every batch has zero PAD tokens (bit-identical to bs=1)
    by_len: dict[int, list[int]] = {}
    for i, f in enumerate(feats):
        by_len.setdefault(len(f["src_tokens"]), []).append(i)

    model.eval()
    for length in sorted(by_len):
        group = by_len[length]
        for start in range(0, len(group), batch_size):
            idxs = group[start : start + batch_size]
            batch = collate_unimol2_batch(model, [feats[i] for i in idxs], device=device)
            with torch.amp.autocast("cuda", dtype=model.dtype, enabled=(device == "cuda")):
                cls_r, mean_r = forward_unimol2_repr(model, batch)
            cls_out[idxs] = cls_r.float().cpu().numpy()
            mean_out[idxs] = mean_r.float().cpu().numpy()
    return cls_out, mean_out


class LoRALinear(nn.Module):
    """Lightweight rank-r LoRA adapter wrapping a frozen Linear layer."""

    def __init__(
        self, base: nn.Linear, r: int = 16, alpha: float = 32.0, dropout: float = 0.05
    ) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = r
        self.scaling = alpha / r
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        device = base.weight.device
        self.lora_a = nn.Parameter(torch.empty((r, base.in_features), device=device, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros((base.out_features, r), device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = (self.dropout(x).float() @ self.lora_a.t() @ self.lora_b.t()) * self.scaling
        return out + delta.to(out.dtype)


def apply_lora_to_unimol2(
    model: UniMolV2Model,
    r: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.05,
    start_layer: int = 0,
    target_ffn: bool = False,
) -> int:
    """Freeze entire Uni-Mol2 1.1B backbone and inject LoRA adapters on layers[start_layer:]."""
    for p in model.parameters():
        p.requires_grad = False

    n_wrapped = 0
    for idx, layer in enumerate(model.encoder.layers):
        if idx < start_layer:
            continue
        attn = layer.self_attn
        for name in ("linear_q", "linear_k", "linear_v", "linear_o"):
            setattr(attn, name, LoRALinear(getattr(attn, name), r=r, alpha=alpha, dropout=dropout))
            n_wrapped += 1
        if target_ffn:
            for name in ("linear_1", "linear_2"):
                setattr(
                    layer.ffn,
                    name,
                    LoRALinear(getattr(layer.ffn, name), r=r, alpha=alpha, dropout=dropout),
                )
                n_wrapped += 1
    return n_wrapped


def enable_gradient_checkpointing(model: UniMolV2Model, start_layer: int = 0) -> None:
    """Wrap TransformerEncoderWithPairV2 layers[start_layer:] with activation checkpointing."""
    enc = model.encoder

    def _ckpt_forward(x, pair, atom_mask, pair_mask, attn_mask=None):
        x = enc.layer_norm(x)
        pair = enc.pair_layer_norm(pair)
        op_mask = atom_mask.unsqueeze(-1) * (atom_mask.size(-2) ** -0.5)
        op_norm = 1.0 / (1e-3 + torch.einsum("...bc,...dc->...bdc", op_mask, op_mask))
        for idx, layer in enumerate(enc.layers):
            if enc.training and idx >= start_layer:
                x, pair = checkpoint(
                    lambda _x, _p, _l=layer: _l(
                        _x,
                        _p,
                        pair_mask=pair_mask,
                        self_attn_mask=attn_mask,
                        op_mask=op_mask,
                        op_norm=op_norm,
                    ),
                    x,
                    pair,
                    use_reentrant=False,
                )
            elif idx < start_layer and enc.training:
                with torch.no_grad():
                    x, pair = layer(
                        x,
                        pair,
                        pair_mask=pair_mask,
                        self_attn_mask=attn_mask,
                        op_mask=op_mask,
                        op_norm=op_norm,
                    )
            else:
                x, pair = layer(
                    x,
                    pair,
                    pair_mask=pair_mask,
                    self_attn_mask=attn_mask,
                    op_mask=op_mask,
                    op_norm=op_norm,
                )
        return x, pair

    enc.forward = _ckpt_forward
