"""Self-contained pure-PyTorch + RDKit inference encoder for SAND (no_compression).

Reproduces ``sand.nn.backbone.IVFPQEncoderBackbone(..., quantize_emb=False)`` and
``sand.mol_utils.rdkit.featurizer.RDKitGraphFeaturizer`` from ``models/external/SAND``
without requiring ``torch_geometric``, ``jsonargparse``, ``zarr``, or ``faiss``.
"""

from __future__ import annotations

import pickle
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CKPT_PATH = REPO_ROOT / "models" / "foundation" / "sand" / "sand_no_comp.ckpt"

# Categorical feature buckets matching sand.mol_utils.rdkit.featurizer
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
    len(_ATOMIC_NUMBERS) + 1,  # AtomNumber (13)
    len(_DEGREES) + 1,  # AtomDegree (6)
    len(_FORMAL_CHARGES) + 2,  # AtomFormalCharge (7)
    len(_IMPLICIT_HS) + 1,  # AtomImplicitHydrogenCount (6)
    2,  # AtomIsAromatic (2)
    6,  # AtomHybridization (6)
    2,  # AtomIsInRing (2)
    *([2] * len(_RING_SIZES)),  # AtomIsInRingSize(3..10)
    4,  # AtomCIPStereo (4)
)
_BOND_FEATURE_SIZES = (
    len(_BOND_ORDERS) + 1,  # BondOrder (6)
    2,  # BondIsInRing (2)
    2,  # BondIsAromatic (2)
    2,  # BondIsRotor (2)
    4,  # BondCIPStereo (4)
)

NUM_ATOM_FEATURES = len(_ATOM_FEATURE_SIZES)  # 16
NUM_BOND_FEATURES = len(_BOND_FEATURE_SIZES)  # 5
ATOM_FEATURE_VOCAB = sum(_ATOM_FEATURE_SIZES)  # 62
BOND_FEATURE_VOCAB = sum(_BOND_FEATURE_SIZES)  # 16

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
    begin, end = bond.GetBeginAtom(), bond.GetEndAtom()
    return int(begin.GetDegree() > 1 and end.GetDegree() > 1)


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
    """Convert a SMILES string into ``(x, edge_index, edge_attr)`` int64 arrays.

    Returns ``None`` if the SMILES cannot be parsed or has zero atoms.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None

    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    x = np.asarray([_atom_feature_row(atom) for atom in mol.GetAtoms()], dtype=np.int64)
    x += _ATOM_FEATURE_OFFSETS

    num_atoms = mol.GetNumAtoms()
    edge_index_list: list[list[int]] = []
    edge_attr_list: list[list[int]] = []
    for bond in mol.GetBonds():
        ba = bond.GetBeginAtomIdx()
        ea = bond.GetEndAtomIdx()
        edge_index_list.extend(([ba, ea], [ea, ba]))
        feat = _bond_feature_row(bond)
        edge_attr_list.extend((feat, feat))

    if not edge_index_list:
        edge_index = np.zeros((2, 0), dtype=np.int64)
        edge_attr = np.zeros((0, NUM_BOND_FEATURES), dtype=np.int64)
        return x, edge_index, edge_attr

    edge_index = np.asarray(edge_index_list, dtype=np.int64)
    edge_attr = np.asarray(edge_attr_list, dtype=np.int64)
    perm = (edge_index[:, 0] * num_atoms + edge_index[:, 1]).argsort()
    edge_index = edge_index[perm].T
    edge_attr = edge_attr[perm] + _BOND_FEATURE_OFFSETS
    return x, edge_index, edge_attr


def _collate_graphs(
    graphs: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    xs: list[np.ndarray] = []
    edge_indices: list[np.ndarray] = []
    edge_attrs: list[np.ndarray] = []
    batch_parts: list[np.ndarray] = []

    node_offset = 0
    for graph_idx, (x, edge_index, edge_attr) in enumerate(graphs):
        n_nodes = x.shape[0]
        xs.append(x)
        if edge_index.shape[1] > 0:
            edge_indices.append(edge_index + node_offset)
            edge_attrs.append(edge_attr)
        batch_parts.append(np.full(n_nodes, graph_idx, dtype=np.int64))
        node_offset += n_nodes

    x_cat = torch.from_numpy(np.concatenate(xs, axis=0))
    batch_cat = torch.from_numpy(np.concatenate(batch_parts, axis=0))
    if edge_indices:
        ei_cat = torch.from_numpy(np.concatenate(edge_indices, axis=1))
        ea_cat = torch.from_numpy(np.concatenate(edge_attrs, axis=0))
    else:
        ei_cat = torch.zeros((2, 0), dtype=torch.long)
        ea_cat = torch.zeros((0, NUM_BOND_FEATURES), dtype=torch.long)
    return x_cat, ei_cat, ea_cat, batch_cat, len(graphs)


class _MultiEmbedding(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, padding_idx: int = 0) -> None:
        super().__init__()
        self.embedding = nn.Embedding(
            num_embeddings=num_embeddings + 1,
            embedding_dim=embedding_dim,
            padding_idx=padding_idx,
        )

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
    """Exact pure-PyTorch equivalent of ``torch_geometric.nn.GINEConv(nn, edge_dim=None)``."""

    def __init__(self, mlp: nn.Module, eps: float = 0.0) -> None:
        super().__init__()
        self.nn = mlp
        self.register_buffer("eps", torch.tensor([eps], dtype=torch.float32))

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor
    ) -> torch.Tensor:
        out = torch.zeros_like(x)
        if edge_index.numel() > 0:
            msg = F.relu(x[edge_index[0]] + edge_attr)
            out.index_add_(0, edge_index[1], msg)
        out = out + (1.0 + self.eps) * x
        return self.nn(out)


class _GraphLayerNorm(nn.Module):
    """Exact pure-PyTorch equivalent of ``torch_geometric.nn.LayerNorm(..., mode='graph')``."""

    def __init__(self, in_channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(in_channels))
        self.bias = nn.Parameter(torch.zeros(in_channels))

    def forward(self, x: torch.Tensor, batch: torch.Tensor, batch_size: int) -> torch.Tensor:
        num_channels = x.size(-1)
        counts = torch.zeros(batch_size, device=x.device, dtype=x.dtype)
        counts.index_add_(0, batch, torch.ones(x.size(0), device=x.device, dtype=x.dtype))
        denom = counts.clamp(min=1.0) * num_channels

        sum_x = torch.zeros(batch_size, device=x.device, dtype=x.dtype)
        sum_x.index_add_(0, batch, x.sum(dim=-1))
        mean = sum_x / denom

        centered = x - mean[batch].unsqueeze(-1)
        sum_sq = torch.zeros(batch_size, device=x.device, dtype=x.dtype)
        sum_sq.index_add_(0, batch, (centered * centered).sum(dim=-1))
        var = sum_sq / denom

        out = centered / torch.sqrt(var + self.eps)[batch].unsqueeze(-1)
        return out * self.weight + self.bias


class _GINELayers(nn.Module):
    def __init__(self, hidden_dim: int, num_layers: int) -> None:
        super().__init__()
        self.conv_layers = nn.ModuleList(
            [
                _GINEConv(
                    _MLP(
                        in_dim=hidden_dim,
                        out_dim=hidden_dim,
                        hidden_dim=hidden_dim,
                        num_layers=3,
                        norm=None,
                        raw_last_layer=False,
                    )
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
        gate_logits = self.gate_net(x)
        max_per_graph = torch.full((batch_size, 1), -torch.inf, device=x.device, dtype=x.dtype)
        max_per_graph.scatter_reduce_(
            0, batch.unsqueeze(-1), gate_logits, reduce="amax", include_self=True
        )
        exp_gate = torch.exp(gate_logits - max_per_graph[batch])
        sum_exp = torch.zeros((batch_size, 1), device=x.device, dtype=x.dtype)
        sum_exp.index_add_(0, batch, exp_gate)
        gate = exp_gate / (sum_exp[batch] + 1e-16)

        weighted = gate * self.node_net(x)
        out = torch.zeros((batch_size, x.size(-1)), device=x.device, dtype=x.dtype)
        out.index_add_(0, batch, weighted)
        return out


class SANDMoleculeEncoder(nn.Module):
    """Pure-PyTorch SAND GINE molecule encoder returning L2-normalized embeddings."""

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
        self.mlp = _MLP(
            in_dim=hidden_dim,
            out_dim=out_dim,
            hidden_dim=hidden_dim,
            num_layers=num_mlp_layers,
            norm="layer",
            raw_last_layer=True,
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch: torch.Tensor,
        batch_size: int,
    ) -> torch.Tensor:
        node_h = self.atom_map(x)
        edge_h = self.edge_map(edge_attr)
        node_h = self.gnn(node_h, edge_index, edge_h, batch, batch_size)
        graph_h = self.aggregation(node_h, batch, batch_size)
        emb = self.mlp(graph_h)
        return F.normalize(emb, dim=-1, p=2)


def _extract_encoder_state_dict(raw_ckpt: dict) -> dict[str, torch.Tensor]:
    sd = raw_ckpt.get("state_dict", raw_ckpt)
    prefix = "backbone.encoder.model."
    encoder_sd: dict[str, torch.Tensor] = {}
    for key, val in sd.items():
        clean_key = key.replace("_orig_mod.", "")
        if clean_key.startswith(prefix):
            encoder_sd[clean_key[len(prefix) :]] = val
        elif clean_key.startswith(("atom_map.", "edge_map.", "gnn.", "aggregation.", "mlp.")):
            encoder_sd[clean_key] = val
    if not encoder_sd:
        raise KeyError("No SAND encoder weights found in checkpoint state_dict.")
    return encoder_sd


def load_sand_encoder(
    ckpt_path: Path | str = DEFAULT_CKPT_PATH,
    device: torch.device | str | None = None,
) -> SANDMoleculeEncoder:
    """Load a ``SANDMoleculeEncoder`` directly from a SAND Lightning checkpoint."""
    ckpt_path = Path(ckpt_path)
    try:
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError:
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    encoder_sd = _extract_encoder_state_dict(raw)

    atom_vocab_plus_1, hidden_dim = encoder_sd["atom_map.embedding.weight"].shape
    edge_vocab_plus_1, _ = encoder_sd["edge_map.embedding.weight"].shape
    out_dim = encoder_sd["mlp.out_layer.weight"].shape[0]
    num_gnn_layers = sum(
        1 for k in encoder_sd if k.startswith("gnn.conv_layers.") and k.endswith(".eps")
    )
    num_mlp_hidden = sum(
        1 for k in encoder_sd if k.startswith("mlp.hidden_layers.") and k.endswith(".weight")
    )

    model = SANDMoleculeEncoder(
        hidden_dim=hidden_dim,
        out_dim=out_dim,
        num_gnn_layers=num_gnn_layers,
        num_mlp_layers=num_mlp_hidden + 2,
        num_atom_features=atom_vocab_plus_1 - 1,
        num_edge_features=edge_vocab_plus_1 - 1,
    )
    model.load_state_dict(encoder_sd, strict=True)
    target_device = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    return model.to(target_device).eval()


@torch.inference_mode()
def encode_smiles_sand(
    smiles: list[str],
    ckpt_path: Path = DEFAULT_CKPT_PATH,
    batch_size: int = 256,
    device: torch.device | str | None = None,
) -> np.ndarray:
    """Encode SMILES strings into L2-normalized float32 SAND embeddings of shape ``(N, D)``.

    Invalid or unparseable SMILES receive zero vectors.
    """
    model = load_sand_encoder(ckpt_path=ckpt_path, device=device)
    emb_dim = model.out_dim
    n = len(smiles)
    result = np.zeros((n, emb_dim), dtype=np.float32)
    if n == 0:
        return result

    RDLogger.DisableLog("rdApp.*")
    valid_indices: list[int] = []
    valid_graphs: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for idx, smi in enumerate(smiles):
        graph = featurize_smiles(smi)
        if graph is not None:
            valid_indices.append(idx)
            valid_graphs.append(graph)

    if not valid_graphs:
        return result

    model_device = next(model.parameters()).device
    for start in range(0, len(valid_graphs), batch_size):
        chunk_graphs = valid_graphs[start : start + batch_size]
        chunk_indices = valid_indices[start : start + batch_size]
        x, edge_index, edge_attr, batch, bs = _collate_graphs(chunk_graphs)
        emb = model(
            x.to(model_device, non_blocking=True),
            edge_index.to(model_device, non_blocking=True),
            edge_attr.to(model_device, non_blocking=True),
            batch.to(model_device, non_blocking=True),
            bs,
        )
        result[chunk_indices] = emb.detach().cpu().numpy().astype(np.float32, copy=False)

    return result
