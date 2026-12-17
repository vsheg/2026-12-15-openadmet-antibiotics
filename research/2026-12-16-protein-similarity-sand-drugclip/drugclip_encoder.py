"""Pure-PyTorch DrugCLIP (Uni-Mol dual encoder) inference module without unicore."""

from __future__ import annotations

import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from contextlib import suppress
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from scipy.spatial.distance import cdist
from torch import nn

from src.config import MODELS_DIR

RDLogger.DisableLog("rdApp.*")

DEFAULT_CKPT_PATH = MODELS_DIR / "foundation" / "drugclip" / "checkpoint_best.pt"

# Exact vocabularies from models/external/DrugCLIP/data/dict_{mol,pkt}.txt + [MASK] added in DrugCLIP.__init__
MOL_VOCAB: tuple[str, ...] = (
    "[PAD]",
    "[CLS]",
    "[SEP]",
    "[UNK]",
    "C",
    "N",
    "O",
    "S",
    "H",
    "Cl",
    "F",
    "Br",
    "I",
    "Si",
    "P",
    "B",
    "Na",
    "K",
    "Al",
    "Ca",
    "Sn",
    "As",
    "Hg",
    "Fe",
    "Zn",
    "Cr",
    "Se",
    "Gd",
    "Au",
    "Li",
    "[MASK]",
)
POCKET_VOCAB: tuple[str, ...] = (
    "[PAD]",
    "[CLS]",
    "[SEP]",
    "[UNK]",
    "C",
    "N",
    "O",
    "S",
    "H",
    "[MASK]",
)

MOL_DICT: dict[str, int] = {sym: idx for idx, sym in enumerate(MOL_VOCAB)}
POCKET_DICT: dict[str, int] = {sym: idx for idx, sym in enumerate(POCKET_VOCAB)}

PAD_IDX = 0
BOS_IDX = 1
EOS_IDX = 2
UNK_IDX = 3

# Two-letter non-protein elements that should map to [UNK] rather than first-letter element
_NON_PROTEIN_TWO_LETTER = {
    "SE",
    "ZN",
    "FE",
    "MG",
    "MN",
    "CU",
    "CL",
    "BR",
    "NA",
    "LI",
    "SI",
    "AL",
    "SN",
    "AS",
    "HG",
    "CR",
    "GD",
    "AU",
}


def _get_activation_fn(name: str):
    if name == "relu":
        return F.relu
    if name == "gelu":
        return F.gelu
    if name == "tanh":
        return torch.tanh
    raise ValueError(f"Unsupported activation: {name}")


def _gaussian(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    pi = 3.14159
    a = (2.0 * pi) ** 0.5
    return torch.exp(-0.5 * (((x - mean) / std) ** 2)) / (a * std)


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
        x = mul * x.unsqueeze(-1) + bias
        x = x.expand(-1, -1, -1, self.k)
        mean = self.means.weight.float().view(-1)
        std = self.stds.weight.float().view(-1).abs() + 1e-5
        return _gaussian(x.float(), mean, std).type_as(self.means.weight)


class NonLinearHead(nn.Module):
    def __init__(
        self,
        input_dim: int,
        out_dim: int,
        activation_fn: str,
        hidden: int | None = None,
    ) -> None:
        super().__init__()
        hidden = input_dim if hidden is None else hidden
        self.linear1 = nn.Linear(input_dim, hidden)
        self.linear2 = nn.Linear(hidden, out_dim)
        self.activation_fn = _get_activation_fn(activation_fn)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.activation_fn(self.linear1(x)))


class DistanceHead(nn.Module):
    def __init__(self, heads: int, activation_fn: str) -> None:
        super().__init__()
        self.dense = nn.Linear(heads, heads)
        self.layer_norm = nn.LayerNorm(heads)
        self.out_proj = nn.Linear(heads, 1)
        self.activation_fn = _get_activation_fn(activation_fn)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _, _ = x.size()
        x = x.masked_fill(x == float("-inf"), 0.0)
        x = self.layer_norm(self.activation_fn(self.dense(x)))
        x = self.out_proj(x).view(bsz, seq_len, seq_len)
        return (x + x.transpose(-1, -2)) * 0.5


class SelfMultiheadAttention(nn.Module):
    """Pure-PyTorch equivalent of unicore.modules.SelfMultiheadAttention."""

    def __init__(self, embed_dim: int, num_heads: int) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scaling = self.head_dim**-0.5
        self.in_proj = nn.Linear(embed_dim, embed_dim * 3, bias=True)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=True)

    def forward(
        self,
        query: torch.Tensor,
        attn_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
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
        o = torch.bmm(attn_probs, v)
        o = (
            o.view(bsz, self.num_heads, tgt_len, self.head_dim)
            .transpose(1, 2)
            .contiguous()
            .view(bsz, tgt_len, embed_dim)
        )
        return self.out_proj(o), attn_weights


class TransformerEncoderLayer(nn.Module):
    """Pure-PyTorch equivalent of unicore.modules.TransformerEncoderLayer (Pre-LN)."""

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
        self.activation_fn = _get_activation_fn(activation_fn)
        self.self_attn = SelfMultiheadAttention(embed_dim, attention_heads)
        self.self_attn_layer_norm = nn.LayerNorm(embed_dim)
        self.fc1 = nn.Linear(embed_dim, ffn_embed_dim)
        self.fc2 = nn.Linear(ffn_embed_dim, embed_dim)
        self.final_layer_norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        x: torch.Tensor,
        attn_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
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
        x = self.fc2(self.activation_fn(self.fc1(x)))
        x = residual + x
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
                    embed_dim=embed_dim,
                    ffn_embed_dim=ffn_embed_dim,
                    attention_heads=attention_heads,
                    activation_fn=activation_fn,
                    post_ln=post_ln,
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
        if padding_mask is not None:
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
        padding_idx: int = PAD_IDX,
    ) -> None:
        super().__init__()
        self.padding_idx = padding_idx
        self.embed_tokens = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        self.encoder = TransformerEncoderWithPair(
            encoder_layers=encoder_layers,
            embed_dim=embed_dim,
            ffn_embed_dim=ffn_embed_dim,
            attention_heads=attention_heads,
            activation_fn=activation_fn,
            post_ln=post_ln,
        )
        k = 128
        self.gbf_proj = NonLinearHead(k, attention_heads, activation_fn)
        self.gbf = GaussianLayer(k, vocab_size * vocab_size)

    def forward(
        self,
        src_tokens: torch.Tensor,
        src_distance: torch.Tensor,
        src_edge_type: torch.Tensor,
    ) -> torch.Tensor:
        padding_mask = src_tokens.eq(self.padding_idx)
        x = self.embed_tokens(src_tokens)
        n_node = src_distance.size(-1)
        gbf_feature = self.gbf(src_distance, src_edge_type)
        graph_attn_bias = self.gbf_proj(gbf_feature).permute(0, 3, 1, 2).contiguous()
        graph_attn_bias = graph_attn_bias.view(-1, n_node, n_node)
        encoder_rep = self.encoder(x, attn_mask=graph_attn_bias, padding_mask=padding_mask)
        return encoder_rep[:, 0, :]


class DrugCLIPInferenceModel(nn.Module):
    """Exact state_dict match to DrugCLIP's BindingAffinityModel for strict=True loading."""

    embed_dim: int = 128

    def __init__(
        self,
        mol_vocab_size: int = len(MOL_VOCAB),
        pocket_vocab_size: int = len(POCKET_VOCAB),
        encoder_layers: int = 15,
        encoder_embed_dim: int = 512,
        encoder_ffn_embed_dim: int = 2048,
        encoder_attention_heads: int = 64,
        proj_dim: int = 128,
    ) -> None:
        super().__init__()
        self.embed_dim = proj_dim
        self.mol_model = UniMolEncoder(
            vocab_size=mol_vocab_size,
            encoder_layers=encoder_layers,
            embed_dim=encoder_embed_dim,
            ffn_embed_dim=encoder_ffn_embed_dim,
            attention_heads=encoder_attention_heads,
        )
        self.pocket_model = UniMolEncoder(
            vocab_size=pocket_vocab_size,
            encoder_layers=encoder_layers,
            embed_dim=encoder_embed_dim,
            ffn_embed_dim=encoder_ffn_embed_dim,
            attention_heads=encoder_attention_heads,
        )
        # Projection heads used in DrugCLIP retrieval / scoring
        self.mol_project = NonLinearHead(encoder_embed_dim, proj_dim, "relu")
        self.pocket_project = NonLinearHead(encoder_embed_dim, proj_dim, "relu")
        self.logit_scale = nn.Parameter(torch.ones([1]) * float(np.log(14.0)))

        # Auxiliary heads present in DrugCLIP checkpoint_best.pt (kept for strict=True loading)
        self.cross_distance_project = NonLinearHead(
            encoder_embed_dim * 2 + encoder_attention_heads, 1, "relu"
        )
        self.holo_distance_project = DistanceHead(
            encoder_embed_dim + encoder_attention_heads, "relu"
        )
        self.fuse_project = NonLinearHead(proj_dim * 2, 1, "relu")
        self.classification_head = nn.Sequential(
            nn.Linear(encoder_embed_dim * 2, 1024),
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
        cls_rep = self.mol_model(src_tokens, src_distance, src_edge_type)
        emb = self.mol_project(cls_rep)
        return emb / emb.norm(dim=-1, keepdim=True).clamp(min=1e-12)

    def encode_pocket(
        self,
        src_tokens: torch.Tensor,
        src_distance: torch.Tensor,
        src_edge_type: torch.Tensor,
    ) -> torch.Tensor:
        cls_rep = self.pocket_model(src_tokens, src_distance, src_edge_type)
        emb = self.pocket_project(cls_rep)
        return emb / emb.norm(dim=-1, keepdim=True).clamp(min=1e-12)


def load_drugclip_model(
    ckpt_path: Path = DEFAULT_CKPT_PATH,
    device: str = "cuda",
) -> DrugCLIPInferenceModel:
    """Load DrugCLIP checkpoint into pure-PyTorch model with strict=True verification."""
    ckpt = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model = DrugCLIPInferenceModel()
    model.load_state_dict(state_dict, strict=True)
    model.eval().to(device)
    return model


def _normalize_pocket_atom(atom: str) -> str:
    """Map element symbol or PDB atom name to DrugCLIP pocket dictionary token."""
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


def _build_graph_inputs(
    token_ids: np.ndarray,
    coords: np.ndarray,
    vocab_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Center coords, wrap with BOS/EOS, compute distances with 0-padded BOS/EOS border."""
    coords = np.asarray(coords, dtype=np.float32)
    coords = coords - coords.mean(axis=0, keepdims=True)

    n_atoms = len(token_ids)
    seq_len = n_atoms + 2
    tokens = np.empty(seq_len, dtype=np.int64)
    tokens[0] = BOS_IDX
    tokens[1:-1] = token_ids
    tokens[-1] = EOS_IDX

    edge_type = tokens[:, None] * vocab_size + tokens[None, :]

    # Exact match to DrugCLIP: pairwise distances on atoms, then 0.0 border for BOS/EOS
    dist = np.zeros((seq_len, seq_len), dtype=np.float32)
    if n_atoms > 0:
        dist[1:-1, 1:-1] = cdist(coords, coords, metric="euclidean").astype(np.float32)
    return tokens, dist, edge_type


def _collate_graphs(
    items: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz = len(items)
    max_len = max(len(t) for t, _, _ in items)
    tokens = torch.full((bsz, max_len), PAD_IDX, dtype=torch.long)
    dist = torch.zeros((bsz, max_len, max_len), dtype=torch.float32)
    edge_type = torch.zeros((bsz, max_len, max_len), dtype=torch.long)
    for i, (t, d, e) in enumerate(items):
        n = len(t)
        tokens[i, :n] = torch.from_numpy(t)
        dist[i, :n, :n] = torch.from_numpy(d)
        edge_type[i, :n, :n] = torch.from_numpy(e)
    return tokens, dist, edge_type


def crop_pocket_around_ligand(
    atom_symbols: list[str],
    atom_coords: np.ndarray,
    ligand_coords: np.ndarray,
    cutoff: float = 6.0,
    residue_ids: list[object] | None = None,
) -> tuple[list[str], np.ndarray]:
    """Select non-hydrogen protein heavy atoms (or full residues if residue_ids given) within cutoff."""
    coords = np.asarray(atom_coords, dtype=np.float32)
    lig = np.asarray(ligand_coords, dtype=np.float32)
    norm_syms = [_normalize_pocket_atom(a) for a in atom_symbols]
    heavy_mask = np.array([s != "H" for s in norm_syms], dtype=bool)
    coords = coords[heavy_mask]
    norm_syms = [s for s, keep in zip(norm_syms, heavy_mask) if keep]
    res_ids = (
        [r for r, keep in zip(residue_ids, heavy_mask) if keep]
        if residue_ids is not None
        else None
    )
    if len(coords) == 0 or len(lig) == 0:
        return [], np.zeros((0, 3), dtype=np.float32)
    min_dist = cdist(coords, lig, metric="euclidean").min(axis=1)
    hit_idx = np.where(min_dist <= cutoff)[0]
    if res_ids is not None:
        hit_res = {res_ids[i] for i in hit_idx}
        keep_idx = np.array([i for i, r in enumerate(res_ids) if r in hit_res], dtype=np.int64)
    else:
        keep_idx = hit_idx
    return [norm_syms[i] for i in keep_idx], coords[keep_idx]


def encode_pocket_coords(
    model: DrugCLIPInferenceModel,
    atom_symbols: list[str],
    coords: np.ndarray,
    max_pocket_atoms: int = 256,
    seed: int = 1,
) -> np.ndarray:
    """Encode a protein binding pocket into an L2-normalized 1D float32 DrugCLIP vector."""
    coords_arr = np.asarray(coords, dtype=np.float32)
    if coords_arr.ndim != 2 or coords_arr.shape[1] != 3:
        raise ValueError(f"Expected coords of shape (N, 3), got {coords_arr.shape}")
    if len(atom_symbols) != len(coords_arr):
        raise ValueError(
            f"atom_symbols length ({len(atom_symbols)}) != coords length ({len(coords_arr)})"
        )

    # Remove hydrogens (matching RemoveHydrogenPocketDataset)
    norm_syms = [_normalize_pocket_atom(a) for a in atom_symbols]
    heavy_mask = np.array([s != "H" for s in norm_syms], dtype=bool)
    norm_syms = [s for s, keep in zip(norm_syms, heavy_mask) if keep]
    coords_arr = coords_arr[heavy_mask]
    if len(norm_syms) == 0:
        raise ValueError("Pocket has zero non-hydrogen atoms after filtering.")

    # Crop to max_pocket_atoms using DrugCLIP's exact CroppingPocketDataset weighting
    if max_pocket_atoms and len(norm_syms) > max_pocket_atoms:
        rng = np.random.RandomState(seed)
        dist_center = np.linalg.norm(coords_arr - coords_arr.mean(axis=0), axis=1) + 1.0
        inv_dist = np.reciprocal(dist_center)
        inv_dist = inv_dist - np.max(inv_dist)
        weights = np.exp(inv_dist) / np.sum(np.exp(inv_dist))
        sel = rng.choice(len(norm_syms), max_pocket_atoms, replace=False, p=weights)
        norm_syms = [norm_syms[i] for i in sel]
        coords_arr = coords_arr[sel]

    token_ids = np.array([POCKET_DICT.get(s, UNK_IDX) for s in norm_syms], dtype=np.int64)
    graph = _build_graph_inputs(token_ids, coords_arr, len(POCKET_VOCAB))
    tokens, dist, edge_type = _collate_graphs([graph])

    device = next(model.parameters()).device
    with torch.inference_mode():
        emb = model.encode_pocket(tokens.to(device), dist.to(device), edge_type.to(device))
    return emb[0].float().cpu().numpy().astype(np.float32)


def _smiles_to_conformer_graphs(
    args: tuple[str, int, int],
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Worker: generate RDKit 3D conformers (ETKDGv3 + MMFF/UFF) and build Uni-Mol inputs."""
    smi, n_confs, seed = args
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return []

    mol_h = Chem.AddHs(mol)
    n_heavy = mol.GetNumHeavyAtoms()
    k_confs = 1 if n_heavy > 90 else n_confs
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.numThreads = 1
    params.maxIterations = 100 if n_heavy > 70 else 200
    params.useRandomCoords = n_heavy > 90
    cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=k_confs, params=params))
    if not cids:
        params.useRandomCoords = True
        params.maxIterations = 100
        cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=1, params=params))

    if cids:
        max_opt = 50 if n_heavy > 70 else 150
        with suppress(RuntimeError, ValueError):
            if AllChem.MMFFHasAllMoleculeParams(mol_h):
                AllChem.MMFFOptimizeMoleculeConfs(mol_h, numThreads=1, maxIters=max_opt)
            else:
                AllChem.UFFOptimizeMoleculeConfs(mol_h, numThreads=1, maxIters=max_opt)
        mol_no_h = Chem.RemoveHs(mol_h)
    else:
        mol_no_h = Chem.RemoveHs(mol_h)
        AllChem.Compute2DCoords(mol_no_h)

    atoms = [a.GetSymbol() for a in mol_no_h.GetAtoms()]
    heavy_idx = [i for i, a in enumerate(atoms) if a != "H"]
    if not heavy_idx:
        return []
    # Respect Uni-Mol max_seq_len=512 (510 atoms + BOS + EOS)
    heavy_idx = heavy_idx[:510]
    token_ids = np.array([MOL_DICT.get(atoms[i], UNK_IDX) for i in heavy_idx], dtype=np.int64)

    graphs: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for conf_idx in range(mol_no_h.GetNumConformers()):
        pos = np.asarray(mol_no_h.GetConformer(conf_idx).GetPositions(), dtype=np.float32)
        graphs.append(_build_graph_inputs(token_ids, pos[heavy_idx], len(MOL_VOCAB)))
    return graphs


def encode_smiles_drugclip(
    model: DrugCLIPInferenceModel,
    smiles: list[str],
    n_confs: int = 3,
    batch_size: int = 128,
    n_workers: int = 12,
    seed: int = 42,
    use_amp: bool = True,
) -> np.ndarray:
    """Encode SMILES into (len(smiles), 128) L2-normalized float32 DrugCLIP embeddings."""
    n_mols = len(smiles)
    if n_mols == 0:
        return np.zeros((0, model.embed_dim), dtype=np.float32)

    tasks = [(smi, n_confs, seed) for smi in smiles]
    if n_workers > 1 and n_mols > 1:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=min(n_workers, n_mols), mp_context=ctx) as pool:
            per_mol_graphs = list(pool.map(_smiles_to_conformer_graphs, tasks, chunksize=32))
    else:
        per_mol_graphs = [_smiles_to_conformer_graphs(t) for t in tasks]

    # Flatten conformer graphs and sort by length to minimize attention padding waste
    flat_graphs: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    mol_indices: list[int] = []
    for mol_idx, graphs in enumerate(per_mol_graphs):
        for g in graphs:
            flat_graphs.append(g)
            mol_indices.append(mol_idx)

    if not flat_graphs:
        return np.zeros((n_mols, model.embed_dim), dtype=np.float32)

    order = sorted(range(len(flat_graphs)), key=lambda i: len(flat_graphs[i][0]))
    sorted_graphs = [flat_graphs[i] for i in order]

    device = next(model.parameters()).device
    amp_enabled = use_amp and device.type == "cuda"
    conf_embs = np.empty((len(flat_graphs), model.embed_dim), dtype=np.float32)

    with torch.inference_mode():
        for start in range(0, len(sorted_graphs), batch_size):
            batch = sorted_graphs[start : start + batch_size]
            tokens, dist, edge_type = _collate_graphs(batch)
            tokens = tokens.to(device, non_blocking=True)
            dist = dist.to(device, non_blocking=True)
            edge_type = edge_type.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                emb = model.encode_mol(tokens, dist, edge_type)
            emb_np = emb.float().cpu().numpy()
            for offset, orig_pos in enumerate(order[start : start + len(batch)]):
                conf_embs[orig_pos] = emb_np[offset]

    # Average L2-normalized conformer embeddings per molecule, then L2-normalize
    out = np.zeros((n_mols, model.embed_dim), dtype=np.float32)
    counts = np.zeros(n_mols, dtype=np.int32)
    for conf_idx, mol_idx in enumerate(mol_indices):
        out[mol_idx] += conf_embs[conf_idx]
        counts[mol_idx] += 1

    valid = counts > 0
    out[valid] /= counts[valid, None]
    norms = np.linalg.norm(out[valid], axis=1, keepdims=True)
    out[valid] /= np.clip(norms, 1e-12, None)
    return out
