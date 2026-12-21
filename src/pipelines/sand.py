"""SAND 2D shape-aware embeddings -> features/sand/{ligands,ref-ligands}.parquet."""

import json
import os
import pickle
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from torch import nn

from src.config import FEATURES_DIR, MODELS_DIR, PDB_DIR
from src.pipelines.conformers import load_all_ligands

DEFAULT_CKPT_PATH = MODELS_DIR / "foundation" / "sand" / "sand_no_comp.ckpt"

_ATOMIC_NUMBERS = (1, 6, 7, 8, 9, 14, 15, 16, 17, 26, 35, 53)
_ATOMIC_NUMBER_OTHER = 12
_DEGREES = (0, 1, 2, 3, 4)
_DEGREE_OTHER = 5
_FORMAL_CHARGES = (-2, -1, 0, 1, 2)
_FORMAL_CHARGE_NEG = 5
_FORMAL_CHARGE_POS = 6
_IMPLICIT_HS = (0, 1, 2, 3, 4)
_IMPLICIT_H_OTHER = 5
_BOND_ORDERS = (1, 1.5, 2, 3, 4)
_BOND_ORDER_OTHER = 5
_RING_SIZES = (3, 4, 5, 6, 7, 8, 9, 10)

_ATOM_FEATURE_SIZES = (
    len(_ATOMIC_NUMBERS) + 1,
    len(_DEGREES) + 1,
    len(_FORMAL_CHARGES) + 2,
    len(_IMPLICIT_HS) + 1,
    2,
    6,
    2,
    *([2] * len(_RING_SIZES)),
    4,
)
_BOND_FEATURE_SIZES = (len(_BOND_ORDERS) + 1, 2, 2, 2, 4)

NUM_ATOM_FEATURES = len(_ATOM_FEATURE_SIZES)
NUM_BOND_FEATURES = len(_BOND_FEATURE_SIZES)
ATOM_FEATURE_VOCAB = sum(_ATOM_FEATURE_SIZES)
BOND_FEATURE_VOCAB = sum(_BOND_FEATURE_SIZES)

_ATOM_FEATURE_OFFSETS = np.cumsum((0, *_ATOM_FEATURE_SIZES[:-1]), dtype=np.int64)
_BOND_FEATURE_OFFSETS = np.cumsum((0, *_BOND_FEATURE_SIZES[:-1]), dtype=np.int64)

_HYBRIDIZATION_MAP = {
    Chem.rdchem.HybridizationType.SP: 1,
    Chem.rdchem.HybridizationType.SP2: 2,
    Chem.rdchem.HybridizationType.SP3: 3,
    Chem.rdchem.HybridizationType.SP3D: 4,
    Chem.rdchem.HybridizationType.SP3D2: 5,
}
_ATOMIC_NUMBER_TO_IDX = {z: i for i, z in enumerate(_ATOMIC_NUMBERS)}
_DEGREE_TO_IDX = {d: i for i, d in enumerate(_DEGREES)}
_CHARGE_TO_IDX = {c: i for i, c in enumerate(_FORMAL_CHARGES)}
_IMPLICIT_H_TO_IDX = {h: i for i, h in enumerate(_IMPLICIT_HS)}
_BOND_ORDER_TO_IDX = {o: i for i, o in enumerate(_BOND_ORDERS)}


def _atom_cip_stereo_index(atom: Chem.rdchem.Atom) -> int:
    if atom.HasProp("_CIPCode"):
        code = atom.GetProp("_CIPCode")
        if code == "S":
            return 1
        if code == "R":
            return 2
        return 3
    if atom.GetChiralTag() != Chem.rdchem.ChiralType.CHI_UNSPECIFIED:
        return 3
    return 0


def _atom_feature_row(atom: Chem.rdchem.Atom) -> list[int]:
    charge = atom.GetFormalCharge()
    charge_idx = _CHARGE_TO_IDX.get(
        charge, _FORMAL_CHARGE_NEG if charge < 0 else _FORMAL_CHARGE_POS
    )
    row = [
        _ATOMIC_NUMBER_TO_IDX.get(atom.GetAtomicNum(), _ATOMIC_NUMBER_OTHER),
        _DEGREE_TO_IDX.get(atom.GetDegree(), _DEGREE_OTHER),
        charge_idx,
        _IMPLICIT_H_TO_IDX.get(atom.GetTotalNumHs(), _IMPLICIT_H_OTHER),
        int(atom.GetIsAromatic()),
        _HYBRIDIZATION_MAP.get(atom.GetHybridization(), 0),
        int(atom.IsInRing()),
    ]
    row.extend(int(atom.IsInRingSize(size)) for size in _RING_SIZES)
    row.append(_atom_cip_stereo_index(atom))
    return row


def _bond_order_index(bond: Chem.rdchem.Bond) -> int:
    if bond.GetIsAromatic():
        order: float = 1.5
    else:
        order = bond.GetBondTypeAsDouble()
        if order != 1.5 and order == int(order):
            order = int(order)
    return _BOND_ORDER_TO_IDX.get(order, _BOND_ORDER_OTHER)


def _bond_is_rotor_index(bond: Chem.rdchem.Bond) -> int:
    if bond.GetBondType() != Chem.rdchem.BondType.SINGLE or bond.IsInRing():
        return 0
    return int(bond.GetBeginAtom().GetDegree() > 1 and bond.GetEndAtom().GetDegree() > 1)


def _bond_cip_stereo_index(bond: Chem.rdchem.Bond) -> int:
    stereo = bond.GetStereo()
    if stereo in (Chem.rdchem.BondStereo.STEREOE, Chem.rdchem.BondStereo.STEREOTRANS):
        return 1
    if stereo in (Chem.rdchem.BondStereo.STEREOZ, Chem.rdchem.BondStereo.STEREOCIS):
        return 2
    if stereo == Chem.rdchem.BondStereo.STEREOANY:
        return 3
    return 0


def _bond_feature_row(bond: Chem.rdchem.Bond) -> list[int]:
    return [
        _bond_order_index(bond),
        int(bond.IsInRing()),
        int(bond.GetIsAromatic()),
        _bond_is_rotor_index(bond),
        _bond_cip_stereo_index(bond),
    ]


def featurize_smiles(smiles: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    x = np.asarray([_atom_feature_row(atom) for atom in mol.GetAtoms()], dtype=np.int64)
    x += _ATOM_FEATURE_OFFSETS

    num_atoms = mol.GetNumAtoms()
    ei_list: list[list[int]] = []
    ea_list: list[list[int]] = []
    for bond in mol.GetBonds():
        ba, ea = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        ei_list.extend(([ba, ea], [ea, ba]))
        feat = _bond_feature_row(bond)
        ea_list.extend((feat, feat))
    if not ei_list:
        return x, np.zeros((2, 0), dtype=np.int64), np.zeros((0, NUM_BOND_FEATURES), dtype=np.int64)

    edge_index = np.asarray(ei_list, dtype=np.int64)
    edge_attr = np.asarray(ea_list, dtype=np.int64)
    perm = (edge_index[:, 0] * num_atoms + edge_index[:, 1]).argsort()
    return x, edge_index[perm].T, edge_attr[perm] + _BOND_FEATURE_OFFSETS


def _collate_graphs(
    graphs: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    xs, eis, eas, batches = [], [], [], []
    offset = 0
    for g_idx, (x, ei, ea) in enumerate(graphs):
        n = x.shape[0]
        xs.append(x)
        if ei.shape[1] > 0:
            eis.append(ei + offset)
            eas.append(ea)
        batches.append(np.full(n, g_idx, dtype=np.int64))
        offset += n
    x_cat = torch.from_numpy(np.concatenate(xs, axis=0))
    batch_cat = torch.from_numpy(np.concatenate(batches, axis=0))
    if eis:
        ei_cat = torch.from_numpy(np.concatenate(eis, axis=1))
        ea_cat = torch.from_numpy(np.concatenate(eas, axis=0))
    else:
        ei_cat = torch.zeros((2, 0), dtype=torch.long)
        ea_cat = torch.zeros((0, NUM_BOND_FEATURES), dtype=torch.long)
    return x_cat, ei_cat, ea_cat, batch_cat, len(graphs)


class _MultiEmbedding(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, padding_idx: int = 0) -> None:
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings + 1, embedding_dim, padding_idx=padding_idx)

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        return self.embedding(indices).sum(dim=1)


class _MLP(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int,
        num_layers: int = 3,
        norm: str | None = None,
        raw_last_layer: bool = True,
    ) -> None:
        super().__init__()
        self.in_layer = nn.Linear(in_dim, hidden_dim)
        self.hidden_layers = nn.ModuleList(
            [nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers - 2)]
        )
        self.out_layer = nn.Linear(hidden_dim, out_dim)
        self.raw_last_layer = raw_last_layer
        if norm == "layer":
            norms = [nn.LayerNorm(hidden_dim) for _ in range(num_layers - 1)]
            if not raw_last_layer:
                norms.append(nn.LayerNorm(out_dim))
            self.norm_layers: nn.ModuleList | None = nn.ModuleList(norms)
        elif norm is None:
            self.norm_layers = None
        else:
            raise ValueError(f"Unsupported norm: {norm!r}")

    def _norm_act(self, x: torch.Tensor, idx: int) -> torch.Tensor:
        if self.norm_layers is not None:
            x = self.norm_layers[idx](x)
        return F.silu(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._norm_act(self.in_layer(x), 0)
        for i, layer in enumerate(self.hidden_layers):
            x = self._norm_act(layer(x), i + 1)
        out = self.out_layer(x)
        if not self.raw_last_layer:
            out = self._norm_act(out, len(self.hidden_layers) + 1)
        return out


class _GINEConv(nn.Module):
    def __init__(self, mlp: nn.Module, eps: float = 0.0) -> None:
        super().__init__()
        self.nn = mlp
        self.register_buffer("eps", torch.tensor([eps], dtype=torch.float32))

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor
    ) -> torch.Tensor:
        out = torch.zeros_like(x)
        if edge_index.numel() > 0:
            out.index_add_(0, edge_index[1], F.relu(x[edge_index[0]] + edge_attr))
        return self.nn(out + (1.0 + self.eps) * x)


class _GraphLayerNorm(nn.Module):
    def __init__(self, in_channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(in_channels))
        self.bias = nn.Parameter(torch.zeros(in_channels))

    def forward(self, x: torch.Tensor, batch: torch.Tensor, batch_size: int) -> torch.Tensor:
        n_ch = x.size(-1)
        counts = torch.zeros(batch_size, device=x.device, dtype=x.dtype)
        counts.index_add_(0, batch, torch.ones(x.size(0), device=x.device, dtype=x.dtype))
        denom = counts.clamp(min=1.0) * n_ch
        sum_x = torch.zeros(batch_size, device=x.device, dtype=x.dtype)
        sum_x.index_add_(0, batch, x.sum(dim=-1))
        centered = x - (sum_x / denom)[batch].unsqueeze(-1)
        sum_sq = torch.zeros(batch_size, device=x.device, dtype=x.dtype)
        sum_sq.index_add_(0, batch, (centered * centered).sum(dim=-1))
        out = centered / torch.sqrt(sum_sq / denom + self.eps)[batch].unsqueeze(-1)
        return out * self.weight + self.bias


class _GINELayers(nn.Module):
    def __init__(self, hidden_dim: int, num_layers: int) -> None:
        super().__init__()
        self.conv_layers = nn.ModuleList(
            [
                _GINEConv(
                    _MLP(hidden_dim, hidden_dim, hidden_dim, 3, norm=None, raw_last_layer=False)
                )
                for _ in range(num_layers)
            ]
        )
        self.norm_layers = nn.ModuleList([_GraphLayerNorm(hidden_dim) for _ in range(num_layers)])

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch: torch.Tensor,
        batch_size: int,
    ) -> torch.Tensor:
        h = x
        for conv, norm in zip(self.conv_layers, self.norm_layers, strict=True):
            h = norm(conv(h, edge_index, edge_attr), batch, batch_size) + h
        return h


class _SoftMaxAttentionAggregation(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.node_net = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.gate_net = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, 1))

    def forward(self, x: torch.Tensor, batch: torch.Tensor, batch_size: int) -> torch.Tensor:
        logits = self.gate_net(x)
        max_g = torch.full((batch_size, 1), -torch.inf, device=x.device, dtype=x.dtype)
        max_g.scatter_reduce_(0, batch.unsqueeze(-1), logits, reduce="amax", include_self=True)
        exp_g = torch.exp(logits - max_g[batch])
        sum_exp = torch.zeros((batch_size, 1), device=x.device, dtype=x.dtype)
        sum_exp.index_add_(0, batch, exp_g)
        gate = exp_g / (sum_exp[batch] + 1e-16)
        out = torch.zeros((batch_size, x.size(-1)), device=x.device, dtype=x.dtype)
        out.index_add_(0, batch, gate * self.node_net(x))
        return out


class SANDMoleculeEncoder(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 1024,
        out_dim: int = 512,
        num_gnn_layers: int = 7,
        num_mlp_layers: int = 3,
        num_atom_features: int = ATOM_FEATURE_VOCAB,
        num_edge_features: int = BOND_FEATURE_VOCAB,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.atom_map = _MultiEmbedding(num_atom_features, hidden_dim)
        self.edge_map = _MultiEmbedding(num_edge_features, hidden_dim)
        self.gnn = _GINELayers(hidden_dim, num_gnn_layers)
        self.aggregation = _SoftMaxAttentionAggregation(hidden_dim)
        self.mlp = _MLP(hidden_dim, out_dim, hidden_dim, num_mlp_layers, norm="layer")

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch: torch.Tensor,
        batch_size: int,
    ) -> torch.Tensor:
        node_h = self.gnn(self.atom_map(x), edge_index, self.edge_map(edge_attr), batch, batch_size)
        return F.normalize(self.mlp(self.aggregation(node_h, batch, batch_size)), dim=-1, p=2)


def load_sand_encoder(
    ckpt_path: Path = DEFAULT_CKPT_PATH, device: str | None = None
) -> SANDMoleculeEncoder:
    try:
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError:
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = raw.get("state_dict", raw)
    prefix = "backbone.encoder.model."
    enc_sd: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        ck = k.replace("_orig_mod.", "")
        if ck.startswith(prefix):
            enc_sd[ck[len(prefix) :]] = v
        elif ck.startswith(("atom_map.", "edge_map.", "gnn.", "aggregation.", "mlp.")):
            enc_sd[ck] = v
    atom_v, hid = enc_sd["atom_map.embedding.weight"].shape
    edge_v, _ = enc_sd["edge_map.embedding.weight"].shape
    out_d = enc_sd["mlp.out_layer.weight"].shape[0]
    n_gnn = sum(1 for k in enc_sd if k.startswith("gnn.conv_layers.") and k.endswith(".eps"))
    n_mlp = sum(1 for k in enc_sd if k.startswith("mlp.hidden_layers.") and k.endswith(".weight"))
    model = SANDMoleculeEncoder(hid, out_d, n_gnn, n_mlp + 2, atom_v - 1, edge_v - 1)
    model.load_state_dict(enc_sd, strict=True)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    return model.to(dev).eval()


@torch.inference_mode()
def encode_smiles_sand(
    smiles: list[str], ckpt_path: Path = DEFAULT_CKPT_PATH, batch_size: int = 256
) -> np.ndarray:
    RDLogger.DisableLog("rdApp.*")
    model = load_sand_encoder(ckpt_path)
    out = np.zeros((len(smiles), model.out_dim), dtype=np.float32)
    valid_idx, graphs = [], []
    for i, smi in enumerate(smiles):
        g = featurize_smiles(smi)
        if g is None:
            raise ValueError(f"SAND failed to parse SMILES at index {i}: {smi!r}")
        valid_idx.append(i)
        graphs.append(g)
    dev = next(model.parameters()).device
    for start in range(0, len(graphs), batch_size):
        chunk = graphs[start : start + batch_size]
        x, ei, ea, b, bs = _collate_graphs(chunk)
        emb = model(
            x.to(dev, non_blocking=True),
            ei.to(dev, non_blocking=True),
            ea.to(dev, non_blocking=True),
            b.to(dev, non_blocking=True),
            bs,
        )
        out[valid_idx[start : start + batch_size]] = emb.cpu().numpy()
    del model
    torch.cuda.empty_cache()
    if not np.isfinite(out).all():
        raise RuntimeError("Non-finite SAND embeddings detected")
    return out


def _fixed_emb_array(mat: np.ndarray, pa_type: pa.DataType) -> pa.FixedSizeListArray:
    mat_c = np.ascontiguousarray(mat)
    flat = pa.array(mat_c.reshape(-1), type=pa_type)
    return pa.FixedSizeListArray.from_arrays(flat, mat_c.shape[1])


def extract_sand_ligands(out_path: Path | None = None, batch_size: int = 256) -> Path:
    """Encode all 9,298 challenge ligands -> data/processed/features/sand/ligands.parquet."""
    dst = out_path or (FEATURES_DIR / "sand" / "ligands.parquet")
    dst.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    ligands = load_all_ligands()
    lig_ids = [lid for _, lid, _ in ligands]
    smiles = [smi for _, _, smi in ligands]
    embs = encode_smiles_sand(smiles, batch_size=batch_size)
    table = pa.table(
        {
            "ligand_id": pa.array(lig_ids, type=pa.string()),
            "emb": _fixed_emb_array(embs.astype(np.float32), pa.float32()),
        }
    )
    tmp = dst.with_name(f".{dst.name}.tmp")
    pq.write_table(table, tmp, compression="zstd", use_dictionary=["ligand_id"])
    os.replace(tmp, dst)
    print(
        f"[DONE sand/ligands] {table.num_rows:,d} rows ({dst.stat().st_size / 1e6:.1f} MB) "
        f"in {time.monotonic() - t0:.1f}s -> {dst}",
        flush=True,
    )
    return dst


def extract_sand_ref_ligands(
    manifest_path: Path | None = None, out_path: Path | None = None
) -> Path:
    """Encode all 44 holo co-crystal ref ligands -> features/sand/ref-ligands.parquet."""
    mp = manifest_path or (PDB_DIR / "proteins_manifest.json")
    dst = out_path or (FEATURES_DIR / "sand" / "ref-ligands.parquet")
    dst.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    manifest = json.loads(mp.read_text())
    pdb_ids: list[str] = []
    pocket_ids: list[str] = []
    smiles: list[str] = []
    seen: set[tuple[str, str]] = set()
    for item in manifest:
        pocket_id = item["key"]
        for e in item.get("all_downloaded", [item["selected_entry"]]):
            lig = e.get("primary_ligand")
            if not lig or not lig.get("smiles"):
                continue
            key = (e["pdb_id"], pocket_id)
            if key in seen:
                continue
            seen.add(key)
            pdb_ids.append(e["pdb_id"])
            pocket_ids.append(pocket_id)
            smiles.append(lig["smiles"])

    embs = encode_smiles_sand(smiles, batch_size=64)
    table = pa.table(
        {
            "pdb_id": pa.array(pdb_ids, type=pa.string()),
            "pocket_id": pa.array(pocket_ids, type=pa.string()),
            "emb": _fixed_emb_array(embs.astype(np.float32), pa.float32()),
        }
    )
    tmp = dst.with_name(f".{dst.name}.tmp")
    pq.write_table(table, tmp, compression="zstd", use_dictionary=["pdb_id", "pocket_id"])
    os.replace(tmp, dst)
    print(
        f"[DONE sand/ref-ligands] {table.num_rows:,d} rows ({dst.stat().st_size / 1e6:.2f} MB) "
        f"in {time.monotonic() - t0:.1f}s -> {dst}",
        flush=True,
    )
    return dst
