#!/usr/bin/env python3
"""
Baseline bond-only MPNN over the atom graph (no cis/trans/site hyperedges)
--------------------------------------------------------------------------
- Nodes: RDKit atoms from trex_to_mol (no haptic ghost atoms)
- Edges: covalent bonds (+ optional metal↔coordinating-atom dative edges)
- Model: stacked GINEConv with residuals + GraphNorm, global mean pool → MLP head
- CLI & training loop match the style of hyper_mpnn_2.py for apples-to-apples comparison

JSONL schema:
{"text": "<T-REX string>", "y": <float>}

Dependencies:
  pip install torch torch-geometric torch-scatter scipy
  conda install -c conda-forge rdkit
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass

try:
    from tqdm import tqdm
except Exception:
    tqdm = None

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---- RDKit ----
from rdkit import Chem, RDLogger
from rdkit.Chem.rdchem import HybridizationType as HT

# ---- PyG / scatter ----
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINEConv, GraphNorm, global_mean_pool

RDLogger.DisableLog("rdApp.*")

# ---- T-REX parser (user-provided) ----
from trex.parse_full import parse_trex_full_string  # noqa: F401 (kept for parity)
from trex.trex2mol import trex_to_mol

# -----------------------------
# Atom feature helpers (copied / simplified from hyper model for parity)
# -----------------------------
PAULING_EN = {
    "H": 2.20,
    "He": 4.16,
    "Li": 0.98,
    "Be": 1.57,
    "B": 2.04,
    "C": 2.55,
    "N": 3.04,
    "O": 3.44,
    "F": 3.98,
    "Na": 0.93,
    "Mg": 1.31,
    "Al": 1.61,
    "Si": 1.90,
    "P": 2.19,
    "S": 2.58,
    "Cl": 3.16,
    "K": 0.82,
    "Ca": 1.00,
    "Sc": 1.36,
    "Ti": 1.54,
    "V": 1.63,
    "Cr": 1.66,
    "Mn": 1.55,
    "Fe": 1.83,
    "Co": 1.88,
    "Ni": 1.91,
    "Cu": 1.90,
    "Zn": 1.65,
    "Ga": 1.81,
    "Ge": 2.01,
    "As": 2.18,
    "Se": 2.55,
    "Br": 2.96,
    "Rb": 0.82,
    "Sr": 0.95,
    "Y": 1.22,
    "Zr": 1.33,
    "Nb": 1.60,
    "Mo": 2.16,
    "Tc": 2.10,
    "Ru": 2.20,
    "Rh": 2.28,
    "Pd": 2.20,
    "Ag": 1.93,
    "Cd": 1.69,
    "In": 1.78,
    "Sn": 1.96,
    "Sb": 2.05,
    "I": 2.66,
    "Cs": 0.79,
    "Ba": 0.89,
    "Hf": 1.30,
    "Ta": 1.50,
    "W": 2.36,
    "Re": 1.90,
    "Os": 2.20,
    "Ir": 2.20,
    "Pt": 2.28,
    "Au": 2.54,
    "Hg": 2.00,
    "Tl": 1.62,
    "Pb": 2.33,
    "Bi": 2.02,
    "La": 1.10,
    "Ce": 1.12,
    "Pr": 1.13,
    "Nd": 1.14,
    "Sm": 1.17,
    "Gd": 1.20,
    "Dy": 1.22,
    "Ho": 1.23,
    "Er": 1.24,
    "Tm": 1.25,
    "Lu": 1.27,
    "Fr": 0.7,
    "Ra": 0.9,
    "Ac": 1.1,
    "Th": 1.3,
    "Pa": 1.5,
    "U": 1.38,
    "Np": 1.36,
    "Pu": 1.28,
    "Am": 1.3,
    "Cm": 1.3,
    "Bk": 1.3,
    "Cf": 1.3,
    "Es": 1.3,
    "Fm": 1.3,
    "Md": 1.3,
    "No": 1.3,
    "Yb": 1.1,
    "Eu": 1.2,
    "Tb": 1.1,
    "Te": 2.10,
}
ATOM_LIST = list(PAULING_EN.keys())
PT = Chem.GetPeriodicTable()

# Hybridization one-hot (SP, SP2, SP3, SP3D, SP3D2, OTHER)
_HYB_MAP = {HT.SP: 0, HT.SP2: 1, HT.SP3: 2, HT.SP3D: 3, HT.SP3D2: 4}
_HYB_DIM = 6
_DEG_DIM = 7

_SYMBOL_TO_IDX = {s: i for i, s in enumerate(ATOM_LIST)}

_METAL_SYMBOLS = {
    "Li",
    "Na",
    "K",
    "Rb",
    "Cs",
    "Fr",
    "Be",
    "Mg",
    "Ca",
    "Sr",
    "Ba",
    "Ra",
    "Sc",
    "Ti",
    "V",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Y",
    "Zr",
    "Nb",
    "Mo",
    "Tc",
    "Ru",
    "Rh",
    "Pd",
    "Ag",
    "Cd",
    "Hf",
    "Ta",
    "W",
    "Re",
    "Os",
    "Ir",
    "Pt",
    "Au",
    "Hg",
    "La",
    "Ce",
    "Pr",
    "Nd",
    "Pm",
    "Sm",
    "Eu",
    "Gd",
    "Tb",
    "Dy",
    "Ho",
    "Er",
    "Tm",
    "Yb",
    "Lu",
    "Ac",
    "Th",
    "Pa",
    "U",
    "Np",
    "Pu",
    "Am",
    "Cm",
    "Bk",
    "Cf",
    "Es",
    "Fm",
    "Md",
    "No",
    "Lr",
    "Al",
    "Ga",
    "In",
    "Sn",
    "Tl",
    "Pb",
    "Bi",
    "Po",
}


def _safe_pt(method: str, sym: str, default: float = 0.0) -> float:
    f = getattr(PT, method, None)
    if f is None:
        return default
    try:
        return float(f(sym))
    except Exception:
        try:
            z = int(PT.GetAtomicNumber(sym))
            return float(f(z))
        except Exception:
            return default


def element_numeric_props(symbol: str) -> dict:
    try:
        Z = float(PT.GetAtomicNumber(symbol))
    except Exception:
        Z = 0.0
    cov = _safe_pt("GetRcovalent", symbol, 0.0)
    has_cov = 0.0 if cov == 0.0 else 1.0
    en_val = PAULING_EN.get(symbol, None)
    has_en = 1.0 if en_val is not None else 0.0
    en = float(en_val) if en_val is not None else 0.0
    ve = _safe_pt("GetNOuterElecs", symbol, 0.0)
    has_ve = 0.0 if ve == 0.0 else 1.0
    row = 0.0
    col = 0.0
    for m in ("GetRow", "GetPeriod"):
        if row == 0.0:
            row = _safe_pt(m, symbol, 0.0)
    for m in ("GetColumn", "GetGroup"):
        if col == 0.0:
            col = _safe_pt(m, symbol, 0.0)
    has_row = 0.0 if row == 0.0 else 1.0
    has_col = 0.0 if col == 0.0 else 1.0
    return {
        "Z": Z,
        "cov": cov,
        "has_cov": has_cov,
        "en": en,
        "has_en": has_en,
        "ve": ve,
        "has_ve": has_ve,
        "row": row,
        "has_row": has_row,
        "col": col,
        "has_col": has_col,
        "is_metal_element": 1.0 if symbol in _METAL_SYMBOLS else 0.0,
    }


_DEF_STATS = None


def _compute_stats():
    Zs, covs, ens, ves, rows, cols = [], [], [], [], [], []
    for s in ATOM_LIST:
        p = element_numeric_props(s)
        Zs.append(p["Z"])
        if p["has_cov"]:
            covs.append(p["cov"])
        if p["has_en"]:
            ens.append(p["en"])
        if p["has_ve"]:
            ves.append(p["ve"])
        if p["has_row"]:
            rows.append(p["row"])
        if p["has_col"]:
            cols.append(p["col"])

    def _mu_sd(vals):
        arr = np.array(vals, dtype=np.float32)
        return float(arr.mean()), float(arr.std() + 1e-8)

    return {
        "Z": _mu_sd(Zs),
        "cov": _mu_sd(covs),
        "en": _mu_sd(ens),
        "ve": _mu_sd(ves),
        "row": _mu_sd(rows),
        "col": _mu_sd(cols),
    }


def _z(x: float, mu_sd) -> float:
    mu, sd = mu_sd
    return (float(x) - mu) / sd


@dataclass
class BuildConfig:
    include_metal_dative: bool = True


# degree & hybridization one-hots


def hybrid_onehot_np(a: Chem.Atom) -> np.ndarray:
    idx = _HYB_MAP.get(a.GetHybridization(), None)
    one = np.zeros(_HYB_DIM, dtype=np.float32)
    one[idx if idx is not None else (_HYB_DIM - 1)] = 1.0
    return one


_DEG_DIM = 7


def degree_onehot_np(a: Chem.Atom) -> np.ndarray:
    deg = int(a.GetDegree())
    idx = deg if deg < (_DEG_DIM - 1) else (_DEG_DIM - 1)
    one = np.zeros(_DEG_DIM, dtype=np.float32)
    one[idx] = 1.0
    return one


def atom_feature(rd_atom: Chem.Atom, is_metal: bool = False) -> np.ndarray:
    global _DEF_STATS
    if _DEF_STATS is None:
        _DEF_STATS = _compute_stats()
    symbol = rd_atom.GetSymbol()
    formal_charge = int(rd_atom.GetFormalCharge())
    onehot = np.zeros(len(ATOM_LIST) + 1, dtype=np.float32)
    idx = _SYMBOL_TO_IDX.get(symbol, len(ATOM_LIST))
    onehot[idx] = 1.0
    p = element_numeric_props(symbol)
    Z_n = _z(p["Z"], _DEF_STATS["Z"])
    cov_n = _z(p["cov"], _DEF_STATS["cov"]) if p["has_cov"] > 0.5 else 0.0
    en_n = _z(p["en"], _DEF_STATS["en"]) if p["has_en"] > 0.5 else 0.0
    ve_n = _z(p["ve"], _DEF_STATS["ve"]) if p["has_ve"] > 0.5 else 0.0
    row_n = _z(p["row"], _DEF_STATS["row"]) if p["has_row"] > 0.5 else 0.0
    col_n = _z(p["col"], _DEF_STATS["col"]) if p["has_col"] > 0.5 else 0.0

    numeric = np.array(
        [
            Z_n,
            cov_n,
            en_n,
            ve_n,
            row_n,
            col_n,
            p["has_cov"],
            p["has_en"],
            p["has_ve"],
            p["has_row"],
            p["has_col"],
            float(formal_charge),
            1.0 if is_metal else 0.0,
            p["is_metal_element"],
        ],
        dtype=np.float32,
    )

    hyb = hybrid_onehot_np(rd_atom)
    arom = np.array([1.0 if rd_atom.GetIsAromatic() else 0.0], dtype=np.float32)
    inrng = np.array([1.0 if rd_atom.IsInRing() else 0.0], dtype=np.float32)
    deg1h = degree_onehot_np(rd_atom)

    return np.concatenate([onehot, numeric, hyb, arom, inrng, deg1h], axis=0)


# -----------------------------
# Bond feature (same layout as hyper model)
# -----------------------------


def bond_feature(is_dative: bool = False, bond: Chem.Bond | None = None) -> np.ndarray:
    vec = np.zeros(8, dtype=np.float32)
    if is_dative:
        vec[4] = 1.0
        return vec
    if bond is None:
        return vec
    btype = bond.GetBondType()
    if btype == Chem.BondType.SINGLE:
        vec[0] = 1.0
    elif btype == Chem.BondType.DOUBLE:
        vec[1] = 1.0
    elif btype == Chem.BondType.TRIPLE:
        vec[2] = 1.0
    if bond.GetIsAromatic():
        vec[3] = 1.0
    vec[5] = 1.0 if bond.GetIsConjugated() else 0.0
    vec[6] = 1.0 if bond.IsInRing() else 0.0
    vec[7] = 1.0 if bond.GetIsAromatic() else 0.0
    return vec


# -----------------------------
# T-REX → PyG Data (no hyperedges)
# -----------------------------


def trex_to_graph(trex_str: str, y: float | None = None, cfg: BuildConfig | None = None) -> Data:
    if cfg is None:
        cfg = BuildConfig()
    t2m = trex_to_mol(
        trex_str,
        add_haptic_centroids=False,
        set_metal_formal_charge_from_ox=True,
        annotate_props=False,
        sanitize=True,
    )
    mol = t2m.mol
    metal_idx = int(t2m.metal_idx)

    # nodes
    X = [atom_feature(a, is_metal=(a.GetIdx() == metal_idx)) for a in mol.GetAtoms()]
    x = torch.tensor(np.stack(X, axis=0), dtype=torch.float32)

    # edges: covalent + optional dative; skip ZERO-order (trex tethers)
    edge_pairs: list[tuple[int, int]] = []
    edge_feats: list[np.ndarray] = []
    for b in mol.GetBonds():
        bt = b.GetBondType()
        if bt == Chem.BondType.ZERO:
            continue
        is_dative = bt == Chem.BondType.DATIVE
        if is_dative and not cfg.include_metal_dative:
            continue
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        edge_pairs.append((i, j))
        edge_feats.append(bond_feature(False, b) if not is_dative else bond_feature(True))
        edge_pairs.append((j, i))
        edge_feats.append(bond_feature(False, b) if not is_dative else bond_feature(True))
    edge_index = (
        torch.tensor(np.array(edge_pairs, dtype=np.int64).T, dtype=torch.long)
        if edge_pairs
        else torch.zeros((2, 0), dtype=torch.long)
    )
    edge_attr = (
        torch.tensor(np.stack(edge_feats, axis=0), dtype=torch.float32)
        if edge_feats
        else torch.empty((0, 8), dtype=torch.float32)
    )

    d = Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=(torch.tensor([float(y)], dtype=torch.float32) if y is not None else None),
    )
    d.num_nodes = int(x.size(0))
    return d


# -----------------------------
# Model
# -----------------------------
class EdgeEncoder(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(8, d), nn.ReLU(), nn.Linear(d, d))

    def forward(self, e):
        return self.net(e)


class MLP(nn.Module):
    def __init__(self, d, p=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Dropout(p), nn.Linear(d, d))

    def forward(self, x):
        return self.net(x)


class BondBlock(nn.Module):
    def __init__(self, d, dropout=0.1, prenorm=False):
        super().__init__()
        self.conv = GINEConv(MLP(d, p=dropout))
        self.norm_in = GraphNorm(d) if prenorm else None
        self.norm_out = GraphNorm(d)
        self.drop = nn.Dropout(p=dropout)
        self.prenorm = prenorm

    def forward(self, x, edge_index, edge_attr, batch):
        h = x
        if self.prenorm:
            h = self.norm_in(h, batch)
        h = self.conv(h, edge_index, edge_attr)
        h = self.drop(h)
        out = x + h
        return self.norm_out(out, batch)


def edrop(edge_index, edge_attr, p: float, training: bool):
    if (not training) or p <= 0.0 or edge_index.size(1) == 0:
        return edge_index, edge_attr
    keep = torch.rand(edge_index.size(1), device=edge_index.device) > p
    ei = edge_index[:, keep]
    ea = edge_attr[keep] if edge_attr is not None and edge_attr.size(0) else edge_attr
    return ei, ea


class BaselineMPNN(nn.Module):
    def __init__(
        self,
        d_in: int,
        d: int = 128,
        layers: int = 6,
        dropout: float = 0.10,
        edrop_p: float = 0.0,
        prenorm: bool = False,
        use_calibrator: bool = False,
        calib_positive: bool = False,
    ):
        super().__init__()
        self.embed = nn.Linear(d_in, d)
        self.edge_encoder = EdgeEncoder(d)
        self.blocks = nn.ModuleList(
            [BondBlock(d, dropout=dropout, prenorm=prenorm) for _ in range(layers)]
        )
        self.head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d, 1))
        self.edrop_p = edrop_p
        self.use_calibrator = use_calibrator
        self.calib_positive = calib_positive
        if self.use_calibrator:
            if self.calib_positive:
                self.calib_a_raw = nn.Parameter(torch.tensor(0.0))
            else:
                self.calib_a = nn.Parameter(torch.tensor(1.0))
            self.calib_b = nn.Parameter(torch.tensor(0.0))

    def forward(self, data: Data):
        x = self.embed(data.x)
        eattr = (
            self.edge_encoder(data.edge_attr)
            if getattr(data, "edge_attr", None) is not None
            else None
        )
        ei, ea = data.edge_index, eattr
        if self.training:
            ei, ea = edrop(ei, ea, self.edrop_p, training=True)
        for blk in self.blocks:
            x = blk(x, ei, ea, data.batch)
        g = global_mean_pool(x, data.batch)
        yhat = self.head(g).squeeze(-1)
        if self.use_calibrator:
            if self.calib_positive:
                a = F.softplus(self.calib_a_raw) + 1e-6
            else:
                a = self.calib_a
            yhat = a * yhat + self.calib_b
        return yhat


# -----------------------------
# Dataset & Eval
# -----------------------------
class TrexJSONLDataset(torch.utils.data.Dataset):
    def __init__(self, jsonl_path: str, cfg: BuildConfig | None = None):
        if cfg is None:
            cfg = BuildConfig()
        with open(jsonl_path) as f:
            self.rows = [json.loads(line) for line in f]
        self.cfg = cfg

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        return trex_to_graph(r["text"], y=r.get("y", None), cfg=self.cfg)


@torch.no_grad()
def evaluate(model, loader, device):
    import numpy as np

    model.eval()
    ys, yh = [], []
    for data in loader:
        data = data.to(device)
        y_hat = model(data)
        ys.append(data.y.detach().float().cpu().view(-1))
        yh.append(y_hat.detach().float().cpu().view(-1))
    y = torch.cat(ys).numpy()
    yhat = torch.cat(yh).numpy()
    mask = np.isfinite(y) & np.isfinite(yhat)
    if mask.sum() == 0:
        return {
            "MAE": float("nan"),
            "RMSE": float("nan"),
            "Spearman": float("nan"),
            "R2": float("nan"),
        }
    y, yhat = y[mask], yhat[mask]
    mae = float(np.mean(np.abs(y - yhat)))
    rmse = float(np.sqrt(np.mean((y - yhat) ** 2)))

    def _rankdata_avg(a: np.ndarray) -> np.ndarray:
        sorter = np.argsort(a, kind="mergesort")
        inv = np.empty_like(sorter)
        inv[sorter] = np.arange(a.size)
        a_sorted = a[sorter]
        diff = np.r_[True, a_sorted[1:] != a_sorted[:-1]]
        idx = np.flatnonzero(diff)
        counts = np.diff(np.r_[idx, a.size])
        ranks = np.empty(a.size, dtype=float)
        c = 0
        for cnt in counts:
            start, stop = c, c + cnt
            ranks[start:stop] = (start + 1 + stop) * 0.5
            c = stop
        return ranks[inv]

    def _pearson(x, z):
        x = np.asarray(x, dtype=float) - np.mean(x)
        z = np.asarray(z, dtype=float) - np.mean(z)
        sx = np.sqrt(np.sum(x * x))
        sz = np.sqrt(np.sum(z * z))
        if sx == 0.0 or sz == 0.0:
            return float("nan")
        return float(np.sum(x * z) / (sx * sz))

    rho = _pearson(_rankdata_avg(y), _rankdata_avg(yhat))
    rho = 0.0 if not np.isfinite(rho) else rho
    sse = float(np.sum((y - yhat) ** 2))
    sst = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 0.0 if sst <= 1e-12 and sse > 1e-12 else (1.0 - sse / sst if sst > 0 else 1.0)
    return {"MAE": mae, "RMSE": rmse, "Spearman": rho, "R2": r2}


@torch.no_grad()
def _ema_init_from(model: nn.Module) -> dict:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


@torch.no_grad()
def _ema_update(model: nn.Module, ema: dict, decay: float):
    msd = model.state_dict()
    for k, v in msd.items():
        ema[k].mul_(decay).add_(v.detach(), alpha=1.0 - decay)


@torch.no_grad()
def _with_ema_eval(model: nn.Module, ema: dict, loader, device):
    backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(ema, strict=False)
    out = evaluate(model, loader, device)
    model.load_state_dict(backup, strict=False)
    return out


# -----------------------------
# Train / Eval
# -----------------------------


def main():
    ap = argparse.ArgumentParser(description="Baseline bond-only MPNN (no cis/trans)")
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-2)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--save_dir", default="runs/mpnn_baseline")
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--edrop", type=float, default=0.0, help="EdgeDrop rate during training")
    ap.add_argument("--prenorm", action="store_true", help="Use PreNorm+residual inside blocks")
    ap.add_argument(
        "--target_scale",
        action="store_true",
        help="Standardize target in loss (keeps reported units)",
    )
    ap.add_argument(
        "--early_stop", action="store_true", help="Early stop on best val MAE (patience=20)"
    )
    ap.add_argument("--ema_decay", type=float, default=0.995, help="EMA decay (0=off)")
    ap.add_argument(
        "--ema_eval", action="store_true", help="Evaluate using EMA weights (if --ema_decay>0)."
    )
    ap.add_argument("--use_calibrator", action="store_true", help="Learn yhat = a*yhat + b")
    ap.add_argument("--calib_positive", action="store_true", help="Constrain a>0 via softplus")
    ap.add_argument("--calib_lr_mult", type=float, default=0.2)
    ap.add_argument("--calib_reg", type=float, default=0.0)
    ap.add_argument(
        "--no_dative", action="store_true", help="(Ablation) Do not add metal→site dative edges"
    )
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg = BuildConfig(include_metal_dative=(not args.no_dative))
    ds_tr = TrexJSONLDataset(args.train, cfg)
    ds_va = TrexJSONLDataset(args.val, cfg)
    ds_te = TrexJSONLDataset(args.test, cfg)

    ys_tr = [float(r["y"]) for r in ds_tr.rows if r.get("y") is not None]
    y_mean = float(np.mean(ys_tr))
    y_std = float(np.std(ys_tr) + 1e-8)

    train_loader = DataLoader(
        ds_tr, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers
    )
    val_loader = DataLoader(
        ds_va, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )
    test_loader = DataLoader(
        ds_te, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )

    # Build model
    d_in = ds_tr[0].x.size(1)
    model = BaselineMPNN(
        d_in,
        d=args.hidden,
        layers=args.layers,
        dropout=args.dropout,
        edrop_p=args.edrop,
        prenorm=args.prenorm,
        use_calibrator=args.use_calibrator,
        calib_positive=args.calib_positive,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    y_mean_t = torch.tensor(y_mean, dtype=torch.float32, device=device)
    y_std_t = torch.tensor(y_std, dtype=torch.float32, device=device)
    model.to(device)

    ema = None
    if args.ema_decay and args.ema_decay > 0.0:
        ema = _ema_init_from(model)

    # optimizer (split calibrator params if present)
    main_params, calib_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "calib_" in n:
            calib_params.append(p)
        else:
            main_params.append(p)
    param_groups = [{"params": main_params, "lr": args.lr, "weight_decay": args.weight_decay}]
    if args.use_calibrator and len(calib_params) > 0:
        param_groups.append(
            {"params": calib_params, "lr": args.lr * args.calib_lr_mult, "weight_decay": 0.0}
        )
    opt = torch.optim.AdamW(param_groups)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    os.makedirs(args.save_dir, exist_ok=True)
    best = {"MAE": 1e18}
    patience = 20
    bad = 0

    for ep in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        n = 0
        it = (
            tqdm(train_loader, desc=f"Epoch {ep}/{args.epochs}", leave=False)
            if tqdm
            else train_loader
        )
        for data in it:
            data = data.to(device)
            y_hat = model(data)
            beta = 0.1 if args.target_scale else 0.05
            loss = (
                F.smooth_l1_loss(
                    (y_hat - y_mean_t) / y_std_t, (data.y - y_mean_t) / y_std_t, beta=beta
                )
                if args.target_scale
                else F.smooth_l1_loss(y_hat, data.y, beta=beta)
            )
            if args.use_calibrator and args.calib_reg > 0.0:
                if model.calib_positive:
                    a_reg = (F.softplus(model.calib_a_raw) + 1e-6 - 1.0) ** 2
                else:
                    a_reg = (model.calib_a - 1.0) ** 2
                b_reg = (model.calib_b - 0.0) ** 2
                loss = loss + args.calib_reg * (a_reg + b_reg)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if ema is not None:
                _ema_update(model, ema, args.ema_decay)
            running += float(loss.detach().cpu())
            n += 1
            if tqdm:
                it.set_postfix(loss=float(loss.detach().cpu()))
        val = (
            _with_ema_eval(model, ema, val_loader, device)
            if (args.ema_eval and ema is not None)
            else evaluate(model, val_loader, device)
        )
        if args.use_calibrator:
            with torch.no_grad():
                if model.calib_positive:
                    a_now = float((F.softplus(model.calib_a_raw) + 1e-6).cpu())
                else:
                    a_now = float(model.calib_a.cpu())
                b_now = float(model.calib_b.cpu())
        else:
            a_now, b_now = None, None
        extra = f" | a={a_now:.3f} b={b_now:.3f}" if a_now is not None else ""
        print(
            f"Epoch {ep:03d} | train={running/max(1,n):.4f} | "
            f"val MAE={val['MAE']:.4f} RMSE={val['RMSE']:.4f} "
            f"ρ={val['Spearman']:.3f} R2={val['R2']:.3f}{extra}"
        )
        scheduler.step()
        if val["MAE"] < best["MAE"]:
            bad = 0
            best = val
            ckpt = {
                "model": model.state_dict(),
                "ema": ({k: v.cpu() for k, v in (ema.items() if ema is not None else {})}),
                "config": vars(args),
            }
            torch.save(ckpt, os.path.join(args.save_dir, "best.pt"))
        else:
            bad += 1
            if args.early_stop and bad >= patience:
                print(f"Early stop at epoch {ep} (no val improvement for {patience})")
                break

    test = (
        _with_ema_eval(model, ema, test_loader, device)
        if (args.ema_eval and ema is not None)
        else evaluate(model, test_loader, device)
    )
    print("Test:", test)
    with open(os.path.join(args.save_dir, "report.json"), "w") as f:
        json.dump({"best_val": best, "test": test}, f, indent=2)


if __name__ == "__main__":
    main()
