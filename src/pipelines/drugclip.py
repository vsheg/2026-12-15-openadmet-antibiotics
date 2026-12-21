"""DrugCLIP 3D pocket & ligand embeddings -> features/drugclip/{pockets,etkdgv3,gnina}.parquet."""

import json
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from rdkit import Chem
from scipy.spatial.distance import cdist
from torch import nn

from src.config import (
    CONFORMERS_DIR,
    DATA_DIR,
    FEATURES_DIR,
    GNINA_POSES_DIR,
    MODELS_DIR,
    PDB_DIR,
    RECEPTORS_DIR,
)
from src.pipelines.conformers import load_all_ligands
from src.pipelines.receptors import PRIORITY_PROTEINS, _parse_cif_atoms

DEFAULT_CKPT_PATH = MODELS_DIR / "foundation" / "drugclip" / "checkpoint_best.pt"

MOL_VOCAB: tuple[str, ...] = (
    "[PAD]", "[CLS]", "[SEP]", "[UNK]", "C", "N", "O", "S", "H", "Cl", "F", "Br", "I",
    "Si", "P", "B", "Na", "K", "Al", "Ca", "Sn", "As", "Hg", "Fe", "Zn", "Cr", "Se",
    "Gd", "Au", "Li", "[MASK]",
)
POCKET_VOCAB: tuple[str, ...] = (
    "[PAD]", "[CLS]", "[SEP]", "[UNK]", "C", "N", "O", "S", "H", "[MASK]",
)
MOL_DICT: dict[str, int] = {sym: idx for idx, sym in enumerate(MOL_VOCAB)}
POCKET_DICT: dict[str, int] = {sym: idx for idx, sym in enumerate(POCKET_VOCAB)}

PAD_IDX, BOS_IDX, EOS_IDX, UNK_IDX = 0, 1, 2, 3
_NON_PROTEIN_TWO_LETTER = {
    "SE", "ZN", "FE", "MG", "MN", "CU", "CL", "BR", "NA", "LI", "SI", "AL", "SN", "AS", "HG", "CR", "GD", "AU",
}

_MODEL_LOCK = threading.Lock()
_MODEL_CACHE: dict[str, "DrugCLIPInferenceModel"] = {}


def _act(name: str):
    if name == "relu":
        return F.relu
    if name == "gelu":
        return F.gelu
    if name == "tanh":
        return torch.tanh
    raise ValueError(f"Unsupported activation: {name}")


class GaussianLayer(nn.Module):
    def __init__(self, k: int = 128, edge_types: int = 1024) -> None:
        super().__init__()
        self.k = k
        self.means = nn.Embedding(1, k)
        self.stds = nn.Embedding(1, k)
        self.mul = nn.Embedding(edge_types, 1)
        self.bias = nn.Embedding(edge_types, 1)

    def forward(self, x: torch.Tensor, edge_type: torch.Tensor) -> torch.Tensor:
        mul = self.mul(edge_type).type_as(x)
        bias = self.bias(edge_type).type_as(x)
        x = (mul * x.unsqueeze(-1) + bias).expand(-1, -1, -1, self.k)
        mean = self.means.weight.float().view(-1)
        std = self.stds.weight.float().view(-1).abs() + 1e-5
        pi = 3.14159
        return (
            torch.exp(-0.5 * (((x.float() - mean) / std) ** 2)) / (((2.0 * pi) ** 0.5) * std)
        ).type_as(self.means.weight)


class NonLinearHead(nn.Module):
    def __init__(
        self, input_dim: int, out_dim: int, activation_fn: str, hidden: int | None = None
    ) -> None:
        super().__init__()
        hidden = input_dim if hidden is None else hidden
        self.linear1 = nn.Linear(input_dim, hidden)
        self.linear2 = nn.Linear(hidden, out_dim)
        self.activation_fn = _act(activation_fn)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.activation_fn(self.linear1(x)))


class DistanceHead(nn.Module):
    def __init__(self, heads: int, activation_fn: str) -> None:
        super().__init__()
        self.dense = nn.Linear(heads, heads)
        self.layer_norm = nn.LayerNorm(heads)
        self.out_proj = nn.Linear(heads, 1)
        self.activation_fn = _act(activation_fn)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _, _ = x.size()
        x = self.layer_norm(self.activation_fn(self.dense(x.masked_fill(x == float("-inf"), 0.0))))
        x = self.out_proj(x).view(bsz, seq_len, seq_len)
        return (x + x.transpose(-1, -2)) * 0.5


class SelfMultiheadAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scaling = self.head_dim**-0.5
        self.in_proj = nn.Linear(embed_dim, embed_dim * 3, bias=True)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=True)

    def forward(self, query: torch.Tensor, attn_bias: torch.Tensor | None = None):
        bsz, tgt_len, embed_dim = query.size()
        q, k, v = self.in_proj(query).chunk(3, dim=-1)
        q = (
            q.view(bsz, tgt_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
            .contiguous()
            .view(bsz * self.num_heads, tgt_len, self.head_dim)
            * self.scaling
        )
        k = (
            k.view(bsz, tgt_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
            .contiguous()
            .view(bsz * self.num_heads, tgt_len, self.head_dim)
        )
        v = (
            v.view(bsz, tgt_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
            .contiguous()
            .view(bsz * self.num_heads, tgt_len, self.head_dim)
        )
        attn_weights = torch.bmm(q, k.transpose(1, 2))
        if attn_bias is not None:
            attn_weights = attn_weights + attn_bias
        attn_probs = F.softmax(attn_weights, dim=-1, dtype=torch.float32).type_as(attn_weights)
        o = (
            torch.bmm(attn_probs, v)
            .view(bsz, self.num_heads, tgt_len, self.head_dim)
            .transpose(1, 2)
            .contiguous()
            .view(bsz, tgt_len, embed_dim)
        )
        return self.out_proj(o), attn_weights


class TransformerEncoderLayer(nn.Module):
    def __init__(
        self,
        embed_dim: int = 512,
        ffn_embed_dim: int = 2048,
        attention_heads: int = 64,
        activation_fn: str = "gelu",
        post_ln: bool = False,
    ) -> None:
        super().__init__()
        self.post_ln = post_ln
        self.activation_fn = _act(activation_fn)
        self.self_attn = SelfMultiheadAttention(embed_dim, attention_heads)
        self.self_attn_layer_norm = nn.LayerNorm(embed_dim)
        self.fc1 = nn.Linear(embed_dim, ffn_embed_dim)
        self.fc2 = nn.Linear(ffn_embed_dim, embed_dim)
        self.final_layer_norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor | None = None):
        residual = x
        if not self.post_ln:
            x = self.self_attn_layer_norm(x)
        x, attn_weights = self.self_attn(x, attn_bias=attn_bias)
        x = residual + x
        if self.post_ln:
            x = self.self_attn_layer_norm(x)
        residual = x
        if not self.post_ln:
            x = self.final_layer_norm(x)
        x = residual + self.fc2(self.activation_fn(self.fc1(x)))
        if self.post_ln:
            x = self.final_layer_norm(x)
        return x, attn_weights


class TransformerEncoderWithPair(nn.Module):
    def __init__(
        self,
        encoder_layers: int = 15,
        embed_dim: int = 512,
        ffn_embed_dim: int = 2048,
        attention_heads: int = 64,
        activation_fn: str = "gelu",
        post_ln: bool = False,
    ) -> None:
        super().__init__()
        self.emb_layer_norm = nn.LayerNorm(embed_dim)
        self.final_layer_norm = None if post_ln else nn.LayerNorm(embed_dim)
        self.layers = nn.ModuleList(
            [
                TransformerEncoderLayer(
                    embed_dim, ffn_embed_dim, attention_heads, activation_fn, post_ln
                )
                for _ in range(encoder_layers)
            ]
        )

    def forward(
        self,
        emb: torch.Tensor,
        attn_mask: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = emb.size()
        x = self.emb_layer_norm(emb)
        if padding_mask is not None and padding_mask.any():
            x = x * (1.0 - padding_mask.unsqueeze(-1).type_as(x))
            attn_mask = (
                attn_mask.view(bsz, -1, seq_len, seq_len)
                .masked_fill(padding_mask.unsqueeze(1).unsqueeze(2), float("-inf"))
                .view(-1, seq_len, seq_len)
            )
        for layer in self.layers:
            x, attn_mask = layer(x, attn_bias=attn_mask)
        if self.final_layer_norm is not None:
            x = self.final_layer_norm(x)
        return x


class UniMolEncoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        encoder_layers: int = 15,
        embed_dim: int = 512,
        ffn_embed_dim: int = 2048,
        attention_heads: int = 64,
        activation_fn: str = "gelu",
        post_ln: bool = False,
    ) -> None:
        super().__init__()
        self.padding_idx = PAD_IDX
        self.embed_tokens = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.encoder = TransformerEncoderWithPair(
            encoder_layers, embed_dim, ffn_embed_dim, attention_heads, activation_fn, post_ln
        )
        self.gbf_proj = NonLinearHead(128, attention_heads, activation_fn)
        self.gbf = GaussianLayer(128, vocab_size * vocab_size)

    def forward(
        self,
        src_tokens: torch.Tensor,
        src_distance: torch.Tensor,
        src_edge_type: torch.Tensor,
    ) -> torch.Tensor:
        padding_mask = src_tokens.eq(self.padding_idx)
        x = self.embed_tokens(src_tokens)
        n_node = src_distance.size(-1)
        bias = (
            self.gbf_proj(self.gbf(src_distance, src_edge_type))
            .permute(0, 3, 1, 2)
            .contiguous()
            .view(-1, n_node, n_node)
        )
        return self.encoder(x, attn_mask=bias, padding_mask=padding_mask)[:, 0, :]


class DrugCLIPInferenceModel(nn.Module):
    embed_dim: int = 128

    def __init__(self) -> None:
        super().__init__()
        self.mol_model = UniMolEncoder(len(MOL_VOCAB))
        self.pocket_model = UniMolEncoder(len(POCKET_VOCAB))
        self.mol_project = NonLinearHead(512, 128, "relu")
        self.pocket_project = NonLinearHead(512, 128, "relu")
        self.logit_scale = nn.Parameter(torch.ones([1]) * float(np.log(14.0)))
        self.cross_distance_project = NonLinearHead(512 * 2 + 64, 1, "relu")
        self.holo_distance_project = DistanceHead(512 + 64, "relu")
        self.fuse_project = NonLinearHead(256, 1, "relu")
        self.classification_head = nn.Sequential(
            nn.Linear(1024, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def encode_mol(
        self,
        src_tokens: torch.Tensor,
        src_distance: torch.Tensor,
        src_edge_type: torch.Tensor,
    ) -> torch.Tensor:
        emb = self.mol_project(self.mol_model(src_tokens, src_distance, src_edge_type))
        return emb / emb.norm(dim=-1, keepdim=True).clamp(min=1e-12)

    def encode_pocket(
        self,
        src_tokens: torch.Tensor,
        src_distance: torch.Tensor,
        src_edge_type: torch.Tensor,
    ) -> torch.Tensor:
        emb = self.pocket_project(self.pocket_model(src_tokens, src_distance, src_edge_type))
        return emb / emb.norm(dim=-1, keepdim=True).clamp(min=1e-12)


def get_drugclip_model(
    ckpt_path: Path = DEFAULT_CKPT_PATH, device: str = "cuda"
) -> DrugCLIPInferenceModel:
    key = f"{ckpt_path}:{device}"
    with _MODEL_LOCK:
        if key not in _MODEL_CACHE:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
            model = DrugCLIPInferenceModel()
            model.load_state_dict(sd, strict=True)
            _MODEL_CACHE[key] = model.eval().to(device)
        return _MODEL_CACHE[key]


def release_drugclip_model() -> None:
    with _MODEL_LOCK:
        _MODEL_CACHE.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _normalize_pocket_atom(atom: str) -> str:
    s = atom.strip()
    if not s:
        return "[UNK]"
    if s[0].isdigit() and len(s) > 1:
        return s[1].upper()
    upper = s.upper()
    if upper in ("H", "D"):
        return "H"
    if upper in ("C", "N", "O", "S"):
        return upper
    if upper in _NON_PROTEIN_TWO_LETTER:
        return "[UNK]"
    return upper[0]


def _parse_pdb_or_cif_atoms(path: Path) -> tuple[list[dict], list[dict]]:
    """Parse heavy ATOM and HETATM records (filtering H/D from both, model 1 only)."""
    if path.suffix == ".cif":
        rows = _parse_cif_atoms(path)
        prot = [
            {
                "elem": r["elem"],
                "chain": r.get("chain_full", r["chain"]),
                "resseq": str(r["resseq"]),
                "xyz": (r["x"], r["y"], r["z"]),
            }
            for r in rows
            if r["record"] == "ATOM" and r["elem"].upper() not in ("H", "D")
        ]
        het = [
            {
                "res": r["resname"],
                "chain": r.get("chain_full", r["chain"]),
                "resseq": str(r["resseq"]),
                "xyz": (r["x"], r["y"], r["z"]),
            }
            for r in rows
            if r["record"] == "HETATM" and r["elem"].upper() not in ("H", "D")
        ]
        return prot, het

    prot, het = [], []
    for ln in path.read_text(errors="ignore").splitlines():
        if ln.startswith("MODEL ") and prot:
            break
        if ln.startswith(("ATOM  ", "HETATM")):
            if ln[16:17] not in (" ", "A", "1"):
                continue
            elem_raw = ln[76:78].strip() or ln[12:16].strip()
            if _normalize_pocket_atom(elem_raw) == "H":
                continue
            xyz = (float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))
            chain, resseq = ln[21:22], ln[22:26].strip()
            if ln.startswith("ATOM  "):
                prot.append({"elem": elem_raw, "chain": chain, "resseq": resseq, "xyz": xyz})
            else:
                het.append(
                    {"res": ln[17:20].strip(), "chain": chain, "resseq": resseq, "xyz": xyz}
                )
    return prot, het


def _encode_one_pocket(model: DrugCLIPInferenceModel, path: Path, comp_id: str) -> np.ndarray:
    prot, het = _parse_pdb_or_cif_atoms(path)
    lig_atoms = [a for a in het if a["res"] == comp_id]
    groups: dict[tuple[str, str], list[tuple[float, float, float]]] = {}
    for a in lig_atoms:
        groups.setdefault((a["chain"], a["resseq"]), []).append(a["xyz"])
    lig_xyz = np.asarray(max(groups.values(), key=len), dtype=np.float32)

    p_syms = [_normalize_pocket_atom(a["elem"]) for a in prot]
    p_xyz = np.asarray([a["xyz"] for a in prot], dtype=np.float32)
    p_res = [f"{a['chain']}:{a['resseq']}" for a in prot]

    hit_idx = np.where(cdist(p_xyz, lig_xyz).min(axis=1) <= 6.0)[0]
    hit_res = {p_res[i] for i in hit_idx}
    sel = [i for i, r in enumerate(p_res) if r in hit_res]
    syms = [p_syms[i] for i in sel]
    xyz = p_xyz[sel]

    if len(syms) > 256:
        rng = np.random.RandomState(1)
        d = np.linalg.norm(xyz - xyz.mean(axis=0), axis=1) + 1.0
        inv = np.reciprocal(d)
        w = np.exp(inv - inv.max())
        w /= w.sum()
        idx = rng.choice(len(syms), 256, replace=False, p=w)
        syms = [syms[i] for i in idx]
        xyz = xyz[idx]

    xyz = xyz - xyz.mean(axis=0, keepdims=True)
    tids = np.array([POCKET_DICT.get(s, UNK_IDX) for s in syms], dtype=np.int64)
    seq_len = len(tids) + 2
    tokens = np.empty((1, seq_len), dtype=np.int64)
    tokens[0, 0], tokens[0, 1:-1], tokens[0, -1] = BOS_IDX, tids, EOS_IDX
    dist = np.zeros((1, seq_len, seq_len), dtype=np.float32)
    dist[0, 1:-1, 1:-1] = cdist(xyz, xyz).astype(np.float32)
    et = tokens[:, :, None] * len(POCKET_VOCAB) + tokens[:, None, :]
    dev = next(model.parameters()).device
    with torch.inference_mode():
        emb = model.encode_pocket(
            torch.from_numpy(tokens).to(dev),
            torch.from_numpy(dist).to(dev),
            torch.from_numpy(et).to(dev),
        )
    return emb[0].float().cpu().numpy().astype(np.float32)


def _fast_parse_sdf_heavy(sdf_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Hardened V2000 SDF parser (with RDKit V3000 fallback) -> (heavy_tids [N_h], coords [N_p, N_h, 3])."""
    txt = sdf_path.read_text(errors="ignore")
    blocks = [b for b in txt.split("$$$$") if b.strip()]
    if not blocks:
        return np.zeros(0, dtype=np.int64), np.zeros((0, 0, 3), dtype=np.float32)

    lines0 = blocks[0].removeprefix("\r\n").removeprefix("\n").splitlines()
    if len(lines0) < 4 or "V2000" not in lines0[3]:
        # Fallback to RDKit for V3000 or non-standard records
        suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=False)
        mols = [m for m in suppl if m is not None]
        if not mols:
            return np.zeros(0, dtype=np.int64), np.zeros((0, 0, 3), dtype=np.float32)
        h_idx = [a.GetIdx() for a in mols[0].GetAtoms() if a.GetAtomicNum() != 1][:510]
        tids = np.array(
            [MOL_DICT.get(mols[0].GetAtomWithIdx(i).GetSymbol(), UNK_IDX) for i in h_idx],
            dtype=np.int64,
        )
        coords = np.stack(
            [m.GetConformer().GetPositions()[h_idx].astype(np.float32) for m in mols], axis=0
        )
        if coords.shape[1] > 0:
            coords -= coords.mean(axis=1, keepdims=True)
        return tids, coords

    n_atoms = int(lines0[3][:3])
    heavy_pos: list[int] = []
    token_ids: list[int] = []
    for j in range(n_atoms):
        sym = lines0[4 + j][31:34].strip()
        if sym != "H":
            heavy_pos.append(j)
            token_ids.append(MOL_DICT.get(sym, UNK_IDX))
    heavy_pos = heavy_pos[:510]
    token_ids = token_ids[:510]
    n_h = len(heavy_pos)
    tids = np.asarray(token_ids, dtype=np.int64)
    if n_h == 0:
        return tids, np.zeros((len(blocks), 0, 3), dtype=np.float32)

    coords = np.empty((len(blocks), n_h, 3), dtype=np.float32)
    for b_idx, blk in enumerate(blocks):
        lines = blk.removeprefix("\r\n").removeprefix("\n").splitlines()
        if int(lines[3][:3]) != n_atoms:
            raise ValueError(f"Atom count changed across records in {sdf_path}")
        for k, a_idx in enumerate(heavy_pos):
            ln = lines[4 + a_idx]
            coords[b_idx, k, 0] = float(ln[0:10])
            coords[b_idx, k, 1] = float(ln[10:20])
            coords[b_idx, k, 2] = float(ln[20:30])
    coords -= coords.mean(axis=1, keepdims=True)
    return tids, coords


@torch.inference_mode()
def _encode_mol_coords_batched(
    model: DrugCLIPInferenceModel,
    tids_per_mol: list[np.ndarray],
    coords_per_mol: list[np.ndarray],
) -> list[np.ndarray]:
    """Exact-length GPU-batched DrugCLIP encoding with exact Euclidean cdist & bf16 autocast."""
    by_len: dict[int, list[tuple[int, int]]] = {}
    for m_i, c in enumerate(coords_per_mol):
        n_p, n_h = c.shape[0], c.shape[1]
        if n_p == 0 or n_h == 0:
            continue
        bucket = by_len.setdefault(n_h, [])
        for p_i in range(n_p):
            bucket.append((m_i, p_i))

    out = [np.zeros((c.shape[0], model.embed_dim), dtype=np.float32) for c in coords_per_mol]
    dev = next(model.parameters()).device
    vocab_sz = len(MOL_VOCAB)
    amp_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    for n_h in sorted(by_len):
        items = by_len[n_h]
        seq_len = n_h + 2
        bs = max(16, min(512, 393216 // (seq_len * seq_len)))
        for start in range(0, len(items), bs):
            chunk = items[start : start + bs]
            b = len(chunk)
            tok_np = np.empty((b, seq_len), dtype=np.int64)
            tok_np[:, 0] = BOS_IDX
            tok_np[:, -1] = EOS_IDX
            crd_np = np.empty((b, n_h, 3), dtype=np.float32)
            for k, (m_i, p_i) in enumerate(chunk):
                tok_np[k, 1:-1] = tids_per_mol[m_i]
                crd_np[k] = coords_per_mol[m_i][p_i]

            tokens = torch.from_numpy(tok_np).to(dev, non_blocking=True)
            coords_t = torch.from_numpy(crd_np).to(dev, non_blocking=True)
            dist = torch.zeros((b, seq_len, seq_len), device=dev, dtype=torch.float32)
            # donot_use_mm avoids 0.0156A non-zero diagonal self-distance error on n_h > 25
            dist[:, 1:-1, 1:-1] = torch.cdist(
                coords_t, coords_t, p=2.0, compute_mode="donot_use_mm_for_euclid_dist"
            )
            edge_type = tokens.unsqueeze(2) * vocab_sz + tokens.unsqueeze(1)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(dev.type == "cuda")):
                emb = model.encode_mol(tokens, dist, edge_type)
            emb_np = emb.float().cpu().numpy()
            for k, (m_i, p_i) in enumerate(chunk):
                out[m_i][p_i] = emb_np[k]
    return out


def _fixed_f32_array(mat: np.ndarray) -> pa.FixedSizeListArray:
    mat_c = np.ascontiguousarray(mat, dtype=np.float32)
    return pa.FixedSizeListArray.from_arrays(
        pa.array(mat_c.reshape(-1), type=pa.float32()), mat_c.shape[1]
    )


def extract_drugclip_pockets(
    manifest_path: Path | None = None, out_path: Path | None = None
) -> Path:
    """Encode all 44 holo PDB pockets -> data/processed/features/drugclip/pockets.parquet."""
    mp = manifest_path or (PDB_DIR / "proteins_manifest.json")
    dst = out_path or (FEATURES_DIR / "drugclip" / "pockets.parquet")
    dst.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    model = get_drugclip_model()
    manifest = json.loads(mp.read_text())
    pdb_ids, pocket_ids, embs = [], [], []
    seen: set[tuple[str, str]] = set()
    for item in manifest:
        pocket_id = item["key"]
        for e in item.get("all_downloaded", [item["selected_entry"]]):
            lig = e.get("primary_ligand")
            if not lig or not lig.get("comp_id"):
                continue
            key = (e["pdb_id"], pocket_id)
            if key in seen:
                continue
            seen.add(key)
            src = PDB_DIR / Path(e["file"]).name
            if not src.exists():
                src = DATA_DIR / e["file"]
            embs.append(_encode_one_pocket(model, src, lig["comp_id"]))
            pdb_ids.append(e["pdb_id"])
            pocket_ids.append(pocket_id)

    mat = np.vstack(embs).astype(np.float32)
    if not np.isfinite(mat).all():
        raise RuntimeError("Non-finite DrugCLIP pocket embeddings detected")
    table = pa.table(
        {
            "pdb_id": pa.array(pdb_ids, type=pa.string()),
            "pocket_id": pa.array(pocket_ids, type=pa.string()),
            "emb": _fixed_f32_array(mat),
        }
    )
    tmp = dst.with_name(f".{dst.name}.tmp")
    pq.write_table(table, tmp, compression="zstd", use_dictionary=["pdb_id", "pocket_id"])
    os.replace(tmp, dst)
    print(
        f"[DONE drugclip/pockets] {table.num_rows} pockets ({dst.stat().st_size / 1e6:.2f} MB) "
        f"in {time.monotonic() - t0:.1f}s -> {dst}",
        flush=True,
    )
    return dst


def extract_drugclip_etkdgv3(out_path: Path | None = None) -> Path:
    """Encode all 96,668 ETKDGv3 conformers -> features/drugclip/etkdgv3.parquet."""
    dst = out_path or (FEATURES_DIR / "drugclip" / "etkdgv3.parquet")
    dst.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    expected = sorted(lid for _, lid, _ in load_all_ligands())
    sdf_files = [CONFORMERS_DIR / f"{lid}.sdf" for lid in expected]
    with ThreadPoolExecutor(max_workers=8) as ex:
        parsed = list(ex.map(_fast_parse_sdf_heavy, sdf_files))
    tids_list = [p[0] for p in parsed]
    coords_list = [p[1] for p in parsed]

    model = get_drugclip_model()
    embs_list = _encode_mol_coords_batched(model, tids_list, coords_list)

    lig_ids: list[str] = []
    conf_idxs: list[int] = []
    for fp, emb in zip(sdf_files, embs_list, strict=True):
        n = emb.shape[0]
        lig_ids.extend([fp.stem] * n)
        conf_idxs.extend(range(n))
    mat = np.vstack(embs_list).astype(np.float32)
    if not np.isfinite(mat).all():
        raise RuntimeError("Non-finite DrugCLIP etkdgv3 embeddings detected")

    table = pa.table(
        {
            "ligand_id": pa.array(lig_ids, type=pa.string()),
            "conf_idx": pa.array(np.asarray(conf_idxs, dtype=np.uint8), type=pa.uint8()),
            "emb": _fixed_f32_array(mat),
        }
    )
    tmp = dst.with_name(f".{dst.name}.tmp")
    pq.write_table(table, tmp, compression="zstd", use_dictionary=["ligand_id"])
    os.replace(tmp, dst)
    el = time.monotonic() - t0
    print(
        f"[DONE drugclip/etkdgv3] {table.num_rows:,d} conformers ({table.num_rows / el:.0f} conf/s, "
        f"{dst.stat().st_size / 1e6:.1f} MB) in {el:.1f}s -> {dst}",
        flush=True,
    )
    return dst


def extract_drugclip_gnina_pocket(pocket_id: str, force: bool = False) -> Path:
    """Encode all GNINA poses of one pocket -> features/drugclip/_pockets/{pocket_id}.parquet."""
    out_dir = FEATURES_DIR / "drugclip" / "_pockets"
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / f"{pocket_id}.parquet"
    if not force and dst.exists() and dst.stat().st_size > 1000:
        print(f"Reusing cached DrugCLIP pocket -> {dst}", flush=True)
        return dst

    t0 = time.monotonic()
    pdb_id = json.loads((RECEPTORS_DIR / pocket_id / "box.json").read_text())["pdb_id"]
    expected = sorted(lid for _, lid, _ in load_all_ligands())
    sdf_files = [GNINA_POSES_DIR / pocket_id / f"{lid}.sdf" for lid in expected]

    with ThreadPoolExecutor(max_workers=8) as ex:
        parsed = list(ex.map(_fast_parse_sdf_heavy, sdf_files))
    tids_list = [p[0] for p in parsed]
    coords_list = [p[1] for p in parsed]

    model = get_drugclip_model()
    embs_list = _encode_mol_coords_batched(model, tids_list, coords_list)

    lig_ids: list[str] = []
    pose_idxs: list[int] = []
    for fp, emb in zip(sdf_files, embs_list, strict=True):
        n = emb.shape[0]
        lig_ids.extend([fp.stem] * n)
        pose_idxs.extend(range(n))
    mat = np.vstack(embs_list).astype(np.float32)
    if not np.isfinite(mat).all():
        raise RuntimeError(f"Non-finite DrugCLIP GNINA embeddings detected for {pocket_id}")
    n_tot = mat.shape[0]

    table = pa.table(
        {
            "pdb_id": pa.array([pdb_id] * n_tot, type=pa.string()),
            "pocket_id": pa.array([pocket_id] * n_tot, type=pa.string()),
            "ligand_id": pa.array(lig_ids, type=pa.string()),
            "pose_idx": pa.array(np.asarray(pose_idxs, dtype=np.uint8), type=pa.uint8()),
            "emb": _fixed_f32_array(mat),
        }
    )
    tmp = dst.with_name(f".{dst.name}.tmp")
    pq.write_table(
        table, tmp, compression="zstd", use_dictionary=["pdb_id", "pocket_id", "ligand_id"]
    )
    os.replace(tmp, dst)
    el = time.monotonic() - t0
    print(
        f"[DONE DrugCLIP {pocket_id:15s}] {n_tot:,d} poses ({n_tot / el:.0f} pose/s, "
        f"{dst.stat().st_size / 1e6:.1f} MB) in {el:.1f}s",
        flush=True,
    )
    return dst


def extract_drugclip_gnina_all(
    pocket_ids: list[str] | None = None,
    out_path: Path | None = None,
    force: bool = False,
) -> Path:
    """Encode all 15 GNINA pockets with DrugCLIP (resumable per pocket) -> features/drugclip/gnina.parquet."""
    targets = pocket_ids or PRIORITY_PROTEINS
    pocket_paths = [extract_drugclip_gnina_pocket(pid, force=force) for pid in targets]
    release_drugclip_model()

    dst = out_path or (FEATURES_DIR / "drugclip" / "gnina.parquet")
    dst.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    tmp = dst.with_name(f".{dst.name}.tmp")

    total_rows = 0
    schema = pq.read_schema(pocket_paths[0])
    with pq.ParquetWriter(
        tmp,
        schema,
        compression="zstd",
        use_dictionary=["pdb_id", "pocket_id", "ligand_id"],
    ) as writer:
        for p in pocket_paths:
            pf = pq.ParquetFile(p)
            for rg in range(pf.num_row_groups):
                tbl = pf.read_row_group(rg)
                writer.write_table(tbl)
                total_rows += tbl.num_rows

    os.replace(tmp, dst)
    shutil.rmtree(FEATURES_DIR / "drugclip" / "_pockets", ignore_errors=True)
    print(
        f"[DONE drugclip/gnina] {total_rows:,d} rows ({dst.stat().st_size / 1e6:.1f} MB) "
        f"in {time.monotonic() - t0:.1f}s -> {dst}",
        flush=True,
    )
    return dst
