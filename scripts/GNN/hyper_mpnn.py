#!/usr/bin/env python3
"""
T-REX → Atom Graph + Cis/Trans Hyperedges (COO) + Trainer (PyG)

What this file provides
----------------------
1) Data builder:
   - Nodes = atoms (metal + ligand atoms)
   - Edges = covalent bonds (from RDKit) + dative metal↔coordinating-atom edges
   - Hyperedges (COO): three types
       0 = CIS   : {metal} ∪ atoms(site_i) ∪ atoms(site_j) for every non-trans site pair
       1 = TRANS : {metal} ∪ atoms(site_i) ∪ atoms(site_j) for T-REX trans pairs
       2 = SITE  : {metal} ∪ atoms(site) for each η^n site
2) Model: GINEConv over bonds + HyperPropCOO over hyperedges (type-aware), residual + GraphNorm
3) Aux heads: Oxidation State (OS), Coordination Number (CN), Geometry (T.get_geo_type())
4) CLI: JSONL → Dataset → Train/Val/Test with MAE/RMSE/Spearman, checkpoint & report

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

# ---- RDKit for ligand expansion ----
from rdkit import Chem, RDLogger
from rdkit.Chem.rdchem import HybridizationType as HT

# ---- PyG / scatter ----
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINEConv, GraphNorm, global_mean_pool
from torch_scatter import scatter_add

RDLogger.DisableLog("rdApp.*")

# ---- T-REX parser (user-provided) ----
from trex.model import TrexFull  # type: ignore
from trex.parse_full import parse_trex_full_string  # -> TrexFull
from trex.trex2mol import SiteKey, trex_to_mol

# Pauling electronegativities
# --- Use your supplied Pauling electronegativities ---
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


def _safe_pt(method: str, sym: str, default: float = 0.0) -> float:
    """Call RDKit PeriodicTable method by symbol, fallback -> default, never crash."""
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


# --- Metal classification (element category) ---
# Simple, explicit list that covers s-, d-, f-block metals (and common p-block metals).
# Tweak as needed (e.g., remove metalloids like Al for a stricter definition).
_METAL_SYMBOLS = {
    # Alkali + alkaline earth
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
    # Transition metals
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
    # Lanthanides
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
    # Actinides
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
    # Common p-block metals
    "Al",
    "Ga",
    "In",
    "Sn",
    "Tl",
    "Pb",
    "Bi",
    "Po",
}


def is_metal_element(symbol: str) -> float:
    return 1.0 if symbol in _METAL_SYMBOLS else 0.0


# Ordered list of hybridization states we care about; everything else → OTHER
# Hybridization one-hot (SP, SP2, SP3, SP3D, SP3D2, OTHER)
_HYB_MAP = {
    HT.SP: 0,
    HT.SP2: 1,
    HT.SP3: 2,
    HT.SP3D: 3,
    HT.SP3D2: 4,
}
_HYB_DIM = 6  # last index = OTHER / unspecified


def hybrid_onehot_np(rd_atom) -> np.ndarray:
    """Return a length-6 NumPy one-hot for RDKit hybridization."""
    idx = _HYB_MAP.get(rd_atom.GetHybridization(), None)
    one = np.zeros(_HYB_DIM, dtype=np.float32)
    one[idx if idx is not None else (_HYB_DIM - 1)] = 1.0
    return one


# Degree one-hot: bins for 0,1,2,3,4,5, >=6  (length 7)
_DEG_DIM = 7


def degree_onehot_np(rd_atom) -> np.ndarray:
    """Return a length-7 one-hot for topological degree (heavy-atom neighbors)."""
    deg = int(rd_atom.GetDegree())  # RDKit degree (excludes hydrogens unless explicit)
    idx = deg if deg < (_DEG_DIM - 1) else (_DEG_DIM - 1)
    one = np.zeros(_DEG_DIM, dtype=np.float32)
    one[idx] = 1.0
    return one


# --- Robust element properties (with masks) ---
# Uses PAULING_EN mapping for electronegativity
def element_numeric_props(symbol: str) -> dict:
    """
    Returns a dict of raw (un-normalized) scalars plus mask bits:
      Z, covalent_radius_A, en, has_en, n_outer_e, has_ve,
      period, has_period, group, has_group, is_metal_element
    Any missing RDKit value -> 0 with corresponding has_* = 0.
    """
    # Atomic number
    try:
        Z = float(PT.GetAtomicNumber(symbol))
    except Exception:
        Z = 0.0

    # Covalent radius (Å)
    cov = _safe_pt("GetRcovalent", symbol, 0.0)
    has_cov = 0.0 if cov == 0.0 else 1.0

    # Electronegativity from table
    en_val = PAULING_EN.get(symbol, None)
    has_en = 1.0 if (en_val is not None) else 0.0
    en = float(en_val) if en_val is not None else 0.0

    # Outer (valence) electrons
    ve = _safe_pt("GetNOuterElecs", symbol, 0.0)
    has_ve = 0.0 if ve == 0.0 else 1.0

    # Period (row) and group (column)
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
        "is_metal_element": is_metal_element(symbol),
    }


# --- Normalization stats computed over available values only ---
def _mu_sd(vals):
    arr = np.array(vals, dtype=np.float32)
    mu = float(arr.mean())
    sd = float(arr.std() + 1e-8)
    return mu, sd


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
    # Fallback lists if any are empty (avoid zero-division)
    if len(covs) == 0:
        covs = [0.0]
    if len(ens) == 0:
        ens = [0.0]
    if len(ves) == 0:
        ves = [0.0]
    if len(rows) == 0:
        rows = [0.0]
    if len(cols) == 0:
        cols = [0.0]
    return {
        "Z": _mu_sd(Zs),
        "cov": _mu_sd(covs),
        "en": _mu_sd(ens),
        "ve": _mu_sd(ves),
        "row": _mu_sd(rows),
        "col": _mu_sd(cols),
    }


ATOM_SCALAR_STATS = _compute_stats()


def _z(x: float, mu_sd) -> float:
    mu, sd = mu_sd
    return (float(x) - mu) / sd


# =============================
# 1) Atom features & constants
# =============================
SYMBOL_TO_IDX = {s: i for i, s in enumerate(ATOM_LIST)}


@dataclass
class BuildConfig:
    include_metal_dative: bool = True  # add metal↔coordinating atom simple edges
    include_site_hyperedges: bool = True  # add SITE hyperedge per η^n site: {metal} ∪ atoms(site)


def atom_feature(rd_atom: Chem.Atom, is_metal: bool = False) -> np.ndarray:
    """
    Per-atom feature =
      [ element one-hot (+unknown) ]                                     (|ATOM_LIST|+1)
    + [ z-scored periodic scalars: Z, cov, en, ve, row, col ]            (6)
    + [ availability masks for cov,en,ve,row,col ]                        (5)
    + [ formal charge, metal_role_flag, is_metal_element ]                (3)
    + [ RDKit hybridization one-hot: SP,SP2,SP3,SP3D,SP3D2,OTHER ]        (6)
    + [ aromatic_flag, ring_flag ]                                        (2)
    + [ degree one-hot: 0,1,2,3,4,5,>=6 ]                                 (7)
    """
    symbol = rd_atom.GetSymbol()
    formal_charge = int(rd_atom.GetFormalCharge())

    # element one-hot (+unknown bucket)
    onehot = np.zeros(len(ATOM_LIST) + 1, dtype=np.float32)
    idx = SYMBOL_TO_IDX.get(symbol, len(ATOM_LIST))
    onehot[idx] = 1.0

    # numeric props + masks (z-scored where present)
    p = element_numeric_props(symbol)
    Z_n = _z(p["Z"], ATOM_SCALAR_STATS["Z"])
    cov_n = _z(p["cov"], ATOM_SCALAR_STATS["cov"]) if p["has_cov"] > 0.5 else 0.0
    en_n = _z(p["en"], ATOM_SCALAR_STATS["en"]) if p["has_en"] > 0.5 else 0.0
    ve_n = _z(p["ve"], ATOM_SCALAR_STATS["ve"]) if p["has_ve"] > 0.5 else 0.0
    row_n = _z(p["row"], ATOM_SCALAR_STATS["row"]) if p["has_row"] > 0.5 else 0.0
    col_n = _z(p["col"], ATOM_SCALAR_STATS["col"]) if p["has_col"] > 0.5 else 0.0

    # role/category bits
    charge = float(formal_charge)
    metal_role_flag = 1.0 if is_metal else 0.0
    is_metal_element_ = p["is_metal_element"]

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
            charge,
            metal_role_flag,
            is_metal_element_,
        ],
        dtype=np.float32,
    )

    # NEW: RDKit-derived features
    hyb = hybrid_onehot_np(rd_atom)  # len 6
    arom = 1.0 if rd_atom.GetIsAromatic() else 0.0
    inrng = 1.0 if rd_atom.IsInRing() else 0.0
    deg1h = degree_onehot_np(rd_atom)  # len 7

    return np.concatenate(
        [onehot, numeric, hyb, np.array([arom, inrng], dtype=np.float32), deg1h], axis=0
    )


# ==============================================
# 2) Data subclass with hyperedge id auto-offset
# ==============================================
class HyperData(Data):
    def __inc__(self, key, value, *args, **kwargs):
        if key == "edge_index":
            # scalar is fine; broadcasts to both rows
            return int(self.num_nodes)

        if key == "he_index":
            # Return (2,1) so it broadcasts over columns of shape (2, M)
            n_nodes = int(getattr(self, "num_nodes", 0))
            n_hes = int(getattr(self, "num_hyperedges", 0))
            if isinstance(value, torch.Tensor):
                return value.new_tensor([[n_nodes], [n_hes]])
            else:
                return torch.tensor([[n_nodes], [n_hes]], dtype=torch.long)

        return super().__inc__(key, value, *args, **kwargs)

    def __cat_dim__(self, key, value, *args, **kwargs):
        # Both edge_index and he_index concatenate along columns
        if key in ("edge_index", "he_index"):
            return 1
        return 0


# ==============================================
# 3) T-REX → HyperData (COO hyperedges) with bonds & aux labels
# ==============================================
def bond_feature(is_dative: bool = False, bond: Chem.Bond | None = None) -> np.ndarray:
    """8-dim raw edge feature:
    one-hot: SINGLE, DOUBLE, TRIPLE, AROMATIC, DATIVE
    flags:   conjugated, in_ring, aromatic_dup
    """
    vec = np.zeros(8, dtype=np.float32)
    if is_dative:
        vec[4] = 1.0  # DATIVE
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


def trex_to_hyperdata(
    trex_str: str,
    y: float | None = None,
    cfg: BuildConfig | None = None,
    aux_maps: dict[str, dict] | None = None,
) -> HyperData:
    """
    Build HyperData using trex2mol:
      - Nodes = RDKit atoms from trex2mol.mol
      (NO ghost atoms: add_haptic_centroids=False)
      - Edges = covalent + (optionally) dative bonds
      (skip ZERO-order bonds so trans isn't leaked via edges)
      - Hyperedges = SITE and CIS/TRANS from T-REX
      sites/pairs mapped via trex2mol's site→global indices
    """
    if cfg is None:
        cfg = BuildConfig()
    # Parse T for aux labels & site/pair lists
    T: TrexFull = parse_trex_full_string(trex_str)

    # Build molecule & mappings from trex2mol (NO haptic centroids; annotate, sanitize tolerant)
    t2m = trex_to_mol(
        trex_str,
        add_haptic_centroids=False,  # <— important: no ghost '*' atoms for hyperMPNN
        set_metal_formal_charge_from_ox=True,
        annotate_props=False,
        sanitize=True,
    )

    mol = t2m.mol
    metal_idx = int(t2m.metal_idx)

    # ------------- Nodes (atom features) -------------
    X = []
    for a in mol.GetAtoms():
        X.append(atom_feature(a, is_metal=(a.GetIdx() == metal_idx)))
    x = torch.tensor(np.stack(X, axis=0), dtype=torch.float32)

    # ------------- Edges (covalent + optional dative) -------------
    edge_pairs: list[tuple[int, int]] = []
    edge_feats: list[np.ndarray] = []
    for b in mol.GetBonds():
        btype = b.GetBondType()
        # Skip ZERO-order (used by trex2mol for trans or
        # haptic tethers). We represent trans via hyperedges.
        if btype == Chem.BondType.ZERO:
            continue

        is_dative = btype == Chem.BondType.DATIVE
        if is_dative and not cfg.include_metal_dative:
            continue  # ablation: drop dative edges

        i = b.GetBeginAtomIdx()
        j = b.GetEndAtomIdx()
        # undirected → add both directions
        edge_pairs.append((i, j))
        edge_feats.append(bond_feature(False, b) if not is_dative else bond_feature(True))
        edge_pairs.append((j, i))
        edge_feats.append(bond_feature(False, b) if not is_dative else bond_feature(True))

    edge_index = (
        torch.tensor(np.array(edge_pairs, dtype=np.int64).T, dtype=torch.long)
        if len(edge_pairs) > 0
        else torch.zeros((2, 0), dtype=torch.long)
    )
    edge_attr = (
        torch.tensor(np.stack(edge_feats, axis=0), dtype=torch.float32)
        if len(edge_feats) > 0
        else torch.empty((0, 8), dtype=torch.float32)
    )

    # ------------- Hyperedges: directional CIS/TRANS over (A, M, B) -------------
    he_node, he_id, he_role, he_type = [], [], [], []  # role per member

    # helper: map site -> list of global atom indices (no ghosts)
    def _atoms_for(site):
        key = SiteKey(lig=site.lig, atoms=tuple(sorted(site.atoms)))
        return t2m.site_to_atoms_global.get(key, [])

    # build a set of trans pairs in 1-based key space
    trans_pairs = set()
    for a, b in T.pairs:
        ka = (a.lig, tuple(sorted(a.atoms)))
        kb = (b.lig, tuple(sorted(b.atoms)))
        trans_pairs.add(tuple(sorted([ka, kb])))

    # collect all resolvable sites (from singles and pairs)
    collected = []
    for s in T.singles:
        A = _atoms_for(s)
        if A:
            collected.append((s, A))
    for a, b in T.pairs:
        A = _atoms_for(a)
        B = _atoms_for(b)
        if A:
            collected.append((a, A))
        if B:
            collected.append((b, B))

    # indexable lists for pair enumeration
    sites = [s for (s, atoms) in collected]
    s_atoms = [atoms for (s, atoms) in collected]

    # metal index (from trex2mol)
    metal_idx = int(t2m.metal_idx)

    # create one cis/trans hyperedge per unordered pair of collected sites
    nS = len(sites)
    for i in range(nS):
        for j in range(i + 1, nS):
            Si, Sj = sites[i], sites[j]
            key_pair = tuple(
                sorted([(Si.lig, tuple(sorted(Si.atoms))), (Sj.lig, tuple(sorted(Sj.atoms)))])
            )
            is_trans = key_pair in trans_pairs

            hid = len(he_type)
            he_type.append(1 if is_trans else 0)  # 0=CIS, 1=TRANS

            # role A(0): atoms of site i
            for gid in s_atoms[i]:
                he_node.append(gid)
                he_id.append(hid)
                he_role.append(0)
            # role M(1): metal
            he_node.append(metal_idx)
            he_id.append(hid)
            he_role.append(1)
            # role B(2): atoms of site j
            for gid in s_atoms[j]:
                he_node.append(gid)
                he_id.append(hid)
                he_role.append(2)

    he_index = (
        torch.tensor([he_node, he_id], dtype=torch.long)
        if he_id
        else torch.zeros((2, 0), dtype=torch.long)
    )
    he_role = (
        torch.tensor(he_role, dtype=torch.long) if he_role else torch.zeros((0,), dtype=torch.long)
    )
    he_type = (
        torch.tensor(he_type, dtype=torch.long) if he_type else torch.zeros((0,), dtype=torch.long)
    )
    num_hes = int(he_type.numel())

    data = HyperData(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        he_index=he_index,
        he_type=he_type,
        num_hyperedges=num_hes,
        y=(torch.tensor([float(y)], dtype=torch.float32) if y is not None else None),
    )
    # NEW: store per-membership roles (A/M/B)
    data.he_role = he_role

    # ------------- Aux labels (OS, CN, geometry) -------------
    os_val = int(getattr(T, "ox", 0))
    cn_val = 2 * len(T.pairs) + len(T.singles)
    try:
        geom_val = str(T.get_geo_type())
    except Exception:
        geom_val = str(getattr(T, "G", "UNK"))

    if aux_maps is not None:
        data.os = torch.tensor([aux_maps["os"].get(os_val, -1)], dtype=torch.long)
        data.cn = torch.tensor([aux_maps["cn"].get(cn_val, -1)], dtype=torch.long)
        data.geom = torch.tensor([aux_maps["geom"].get(geom_val, -1)], dtype=torch.long)

    data.num_nodes = int(x.size(0))
    return data


class HyperCardinalDirectional(nn.Module):
    """
    Directional cis/trans hyperedges with roles A(0), M(1), B(2),
    now with role-wise attention pooling and a persistent hyperedge state H
    that is updated across layers.

    forward(...) now returns (x_out, H_out).
    """

    def __init__(self, d: int, num_types: int = 2):
        super().__init__()
        self.type_emb = nn.Embedding(num_types, d)  # 0=CIS, 1=TRANS

        # Encode member features before attention
        self.enc = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d))

        # Role-wise attention scorers: scalar score per member (after enc)
        self.scA = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
        self.scM = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
        self.scB = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))

        # Directional hyperedge state builders (use previous H as hidden)
        self.h_fwd = nn.GRUCell(3 * d, d)  # inputs: [ā, m̄, t], hidden: H_prev
        self.h_bwd = nn.GRUCell(3 * d, d)  # inputs: [b̄, m̄, t], hidden: H_prev

        # Node message projectors
        self.to_B = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d))
        self.to_A = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d))
        self.to_M = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d))

        # Gates
        self.gate_f = nn.Sequential(nn.Linear(d, d), nn.Sigmoid())
        self.gate_b = nn.Sequential(nn.Linear(d, d), nn.Sigmoid())
        self.gate_m = nn.Sequential(nn.Linear(d, d), nn.Sigmoid())

        # Node updater
        self.n_upd = nn.GRUCell(d, d)

    def _attn_pool_role(self, x, node_ids, he_ids, mask, H, d, dev, scorer):
        """
        Attention pool over members for a single role.
        Returns [H, d]. If no members, returns zeros.
        """
        if not mask.any():
            return torch.zeros(H, d, device=dev)

        # Encoded member feats and unnormalized scores
        mem_idx = node_ids[mask]  # [M_role]
        hed_idx = he_ids[mask]  # [M_role]
        feats = self.enc(x[mem_idx])  # [M_role, d]
        scores = scorer(feats).squeeze(-1)  # [M_role]

        # Grouped softmax over members per hyperedge
        # subtract per-hyperedge max for stability
        max_per_he = torch.full((H,), -1e9, device=dev)
        max_per_he.index_reduce_(0, hed_idx, scores, reduce="amax")
        scores_stab = scores - max_per_he[hed_idx]
        weights = torch.exp(scores_stab)

        # normalize: sum weights per hyperedge
        sum_w = torch.zeros(H, device=dev)
        sum_w.index_add_(0, hed_idx, weights)
        sum_w = sum_w.clamp_min(1e-12)

        # weighted sum of feats per hyperedge
        num = torch.zeros(H, d, device=dev)
        num.index_add_(0, hed_idx, feats * weights.unsqueeze(-1))

        return num / sum_w.unsqueeze(-1)

    def forward(self, x, he_index, he_type, he_role, H_prev=None):
        """
        x: [N, d]
        he_index: [2, M_memberships]  (rows: node_id, he_id)
        he_type: [H]  (0=CIS, 1=TRANS)
        he_role: [M_memberships]  (0=A, 1=M, 2=B)
        H_prev: [H, d] or None  (persistent hyperedge state)
        returns: (x_out, H_out)
        """
        if he_index.numel() == 0 or he_type.numel() == 0:
            # nothing to do
            if H_prev is None:
                return x, torch.zeros((0, x.size(1)), device=x.device)
            return x, H_prev

        node_ids, he_ids = he_index[0], he_index[1]
        H, d = he_type.size(0), x.size(1)
        dev = x.device

        rA = he_role == 0
        rM = he_role == 1
        rB = he_role == 2

        # Role-wise ATTENTION pooling
        a_bar = self._attn_pool_role(x, node_ids, he_ids, rA, H, d, dev, self.scA)
        m_bar = self._attn_pool_role(x, node_ids, he_ids, rM, H, d, dev, self.scM)
        b_bar = self._attn_pool_role(x, node_ids, he_ids, rB, H, d, dev, self.scB)

        t = self.type_emb(torch.clamp(he_type, max=1))  # ensure {0,1}

        # Initialize H_prev if needed
        if H_prev is None or H_prev.numel() == 0:
            H_prev = t

        # Directional states use H_prev as hidden → persistence across layers
        h_f = self.h_fwd(torch.cat([a_bar, m_bar, t], dim=1), H_prev)  # A→M→B
        h_b = self.h_bwd(torch.cat([b_bar, m_bar, t], dim=1), H_prev)  # B→M→A
        H_new = 0.5 * (h_f + h_b)  # persistent hyperedge state for next layer

        # Messages to roles
        msg_B = self.to_B(h_f) * self.gate_f(h_f)
        msg_A = self.to_A(h_b) * self.gate_b(h_b)
        msg_M = self.to_M(H_new) * self.gate_m(H_new)  # via the fused state

        # Scatter to nodes (mean over incident hyperedges)
        n_msg = torch.zeros_like(x)
        n_cnt = torch.zeros(x.size(0), 1, device=dev)
        if rB.any():
            n_msg.index_add_(0, node_ids[rB], msg_B[he_ids[rB]])
            n_cnt.index_add_(
                0, node_ids[rB], torch.ones_like(node_ids[rB], dtype=torch.float32).unsqueeze(-1)
            )
        if rA.any():
            n_msg.index_add_(0, node_ids[rA], msg_A[he_ids[rA]])
            n_cnt.index_add_(
                0, node_ids[rA], torch.ones_like(node_ids[rA], dtype=torch.float32).unsqueeze(-1)
            )
        if rM.any():
            n_msg.index_add_(0, node_ids[rM], msg_M[he_ids[rM]])
            n_cnt.index_add_(
                0, node_ids[rM], torch.ones_like(node_ids[rM], dtype=torch.float32).unsqueeze(-1)
            )
        n_cnt.clamp_min_(1.0)

        x_out = self.n_upd(n_msg / n_cnt, x)
        return x_out, H_new


# =============================
# 5) Hyperedge propagation (COO)
# =============================
class HyperPropCOO(nn.Module):
    """Node↔hyperedge propagation via COO memberships.
    X' = ReLU( D_v^{-1} * H * (S[he_type] * D_e^{-1}) * H^T * X * W ),
    implemented with scatter adds. S[t] is a learnable scale per type (CIS/TRANS/SITE).
    """

    def __init__(self, d, num_types=3):
        super().__init__()
        self.lin = nn.Linear(d, d)
        self.type_scale = nn.Parameter(torch.ones(num_types))

    def forward(self, x, he_index, he_type, num_hyperedges):
        node_ids, he_ids = he_index  # [R], [R]
        XW = self.lin(x)  # [N,d]
        # node -> hyperedge sum
        he_sum = scatter_add(XW[node_ids], he_ids, dim=0, dim_size=num_hyperedges)  # [M,d]
        he_deg = scatter_add(
            torch.ones_like(he_ids, dtype=XW.dtype), he_ids, dim=0, dim_size=num_hyperedges
        )
        he_deg = torch.clamp(he_deg, min=1.0)
        he_msg = he_sum * (self.type_scale[he_type] / he_deg).unsqueeze(-1)  # [M,d]
        # hyperedge -> node sum
        node_msg = scatter_add(he_msg[he_ids], node_ids, dim=0, dim_size=x.size(0))  # [N,d]
        node_deg = (
            scatter_add(
                torch.ones_like(node_ids, dtype=XW.dtype), node_ids, dim=0, dim_size=x.size(0)
            )
            .clamp(min=1.0)
            .unsqueeze(-1)
        )
        out = node_msg / node_deg
        return F.relu(out)


def edrop(edge_index, edge_attr, p: float, training: bool):
    if (not training) or p <= 0.0 or edge_index.size(1) == 0:
        return edge_index, edge_attr
    keep = torch.rand(edge_index.size(1), device=edge_index.device) > p
    ei = edge_index[:, keep]
    ea = edge_attr[keep] if edge_attr is not None and edge_attr.size(0) else edge_attr
    return ei, ea


def hedrop(he_index, he_type, he_role=None, p: float = 0.0, training: bool = False):
    if (not training) or p <= 0.0 or he_index.size(1) == 0:
        # Always return a triple for uniformity
        return he_index, he_type, he_role

    H = he_type.size(0)
    keep_he = torch.rand(H, device=he_type.device) > p
    if keep_he.all():
        return he_index, he_type, he_role

    # remap kept hyperedges to compact ids
    remap = -torch.ones(H, dtype=torch.long, device=he_type.device)
    remap[keep_he] = torch.arange(int(keep_he.sum()), device=he_type.device)

    # keep only memberships whose hyperedge is kept
    keep_members = keep_he[he_index[1]]
    he_index_new = torch.stack([he_index[0, keep_members], remap[he_index[1, keep_members]]], 0)
    he_type_new = he_type[keep_he]
    he_role_new = he_role[keep_members] if he_role is not None else None
    return he_index_new, he_type_new, he_role_new


# =============================
# 6) Bond MPNN + HyperProp model
# =============================
class EdgeEncoder(nn.Module):
    """Map raw bond feature vectors to hidden dim d for GINE.
    Raw vector layout (len = 8):
      [onehot: SINGLE, DOUBLE, TRIPLE, AROMATIC,  DATIVE,
       conj_flag, ring_flag, aromatic_flag_dup]
    """

    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(8, d), nn.ReLU(), nn.Linear(d, d))

    def forward(self, e):
        return self.net(e)


class AuxHeads(nn.Module):
    def __init__(self, d, n_os: int, n_cn: int, n_geom: int):
        super().__init__()
        self.os = nn.Linear(d, n_os) if n_os > 0 else None
        self.cn = nn.Linear(d, n_cn) if n_cn > 0 else None
        self.geom = nn.Linear(d, n_geom) if n_geom > 0 else None

    def forward(self, g):
        outs = {}
        if self.os is not None:
            outs["os"] = self.os(g)
        if self.cn is not None:
            outs["cn"] = self.cn(g)
        if self.geom is not None:
            outs["geom"] = self.geom(g)
        return outs


class AtomHyperBlock(nn.Module):
    def __init__(self, d, bond_layer: nn.Module, dropout: float = 0.1, prenorm: bool = False):
        super().__init__()
        self.bond = bond_layer
        self.hyper = HyperCardinalDirectional(d, num_types=2)
        self.norm_in = GraphNorm(d) if prenorm else None
        self.norm_out = GraphNorm(d)
        self.drop = nn.Dropout(p=dropout)
        self.prenorm = prenorm

    def forward(self, x, edge_index, edge_attr, he_index, he_type, he_role, batch, H_prev=None):
        """
        Returns: (x_out, H_out)
        """
        h = x
        if self.prenorm:
            h = self.norm_in(h, batch)
        h = self.bond(h, edge_index, edge_attr)
        h = self.drop(h)
        h, H_new = self.hyper(h, he_index, he_type, he_role, H_prev)  # <-- pass H_prev
        h = self.drop(h)
        out = x + h
        return self.norm_out(out, batch), H_new


class MLP(nn.Module):
    def __init__(self, d, p=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Dropout(p), nn.Linear(d, d))

    def forward(self, x):
        return self.net(x)


class AtomHyperNet(nn.Module):
    def __init__(
        self,
        d_in: int,
        d: int = 128,
        layers: int = 6,
        n_os: int = 0,
        n_cn: int = 0,
        n_geom: int = 0,
        dropout: float = 0.10,
        edrop: float = 0.0,
        hedrop_p: float = 0.0,
        prenorm: bool = False,
        use_calibrator: bool = False,
        calib_positive: bool = False,
    ):
        super().__init__()
        self.embed = nn.Linear(d_in, d)
        self.edge_encoder = EdgeEncoder(d)

        def bond():
            return GINEConv(MLP(d, p=dropout))  # edge-aware

        self.blocks = nn.ModuleList(
            [AtomHyperBlock(d, bond(), dropout=dropout, prenorm=prenorm) for _ in range(layers)]
        )
        self.head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d, 1))
        self.aux = AuxHeads(d, n_os, n_cn, n_geom)
        self.edrop = edrop
        self.hedrop = hedrop_p
        self.use_calibrator = use_calibrator
        self.calib_positive = calib_positive
        if self.use_calibrator:
            # a ~ 1, b ~ 0 at start
            if self.calib_positive:
                self.calib_a_raw = nn.Parameter(
                    torch.tensor(0.0)
                )  # a = softplus(raw)+eps -> starts near 0+eps; we'll offset below
            else:
                self.calib_a = nn.Parameter(torch.tensor(1.0))
            self.calib_b = nn.Parameter(torch.tensor(0.0))

    def forward(self, data: HyperData):
        x = self.embed(data.x)
        eattr = (
            self.edge_encoder(data.edge_attr)
            if (getattr(data, "edge_attr", None) is not None)
            else None
        )

        ei, ea = data.edge_index, eattr
        he_i, he_t, he_r = data.he_index, data.he_type, data.he_role

        if self.training:
            ei, ea = edrop(ei, ea, self.edrop, training=True)
            he_i, he_t, he_r = hedrop(he_i, he_t, he_r, p=self.hedrop, training=True)

        H = None
        for blk in self.blocks:
            x, H = blk(x, ei, ea, he_i, he_t, he_r, data.batch, H_prev=H)

        g = global_mean_pool(x, data.batch)
        yhat = self.head(g).squeeze(-1)
        if self.use_calibrator:
            if self.calib_positive:
                a = F.softplus(self.calib_a_raw) + 1e-6  # strictly positive
            else:
                a = self.calib_a
            yhat = a * yhat + self.calib_b

        aux_out = self.aux(g) if self.aux is not None else {}
        return yhat, aux_out


# =============================
# 7) Dataset (JSONL)
# =============================
class TrexJSONLDataset(torch.utils.data.Dataset):
    def __init__(self, jsonl_path: str, cfg: BuildConfig | None = None):
        if cfg is None:
            cfg = BuildConfig()
        with open(jsonl_path) as f:
            self.rows = [json.loads(line) for line in f]
        self.cfg = cfg
        # Build vocabularies from dataset
        os_vals, cn_vals, geom_vals = set(), set(), set()
        for r in self.rows:
            T = parse_trex_full_string(r["text"])
            os_vals.add(int(getattr(T, "ox", 0)))
            cn_vals.add(2 * len(T.pairs) + len(T.singles))
            try:
                geom_label = str(T.get_geo_type())
            except Exception:
                geom_label = str(getattr(T, "G", "UNK"))
            geom_vals.add(geom_label)
        self.aux_maps = {
            "os": {v: i for i, v in enumerate(sorted(os_vals))},
            "cn": {v: i for i, v in enumerate(sorted(cn_vals))},
            "geom": {v: i for i, v in enumerate(sorted(geom_vals))},
        }

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        d = trex_to_hyperdata(r["text"], y=r.get("y", None), cfg=self.cfg, aux_maps=self.aux_maps)
        return d


# =============================
# 8) Train / Eval
# =============================
@torch.no_grad()
def evaluate(model, loader, device):
    import numpy as np

    model.eval()
    ys, yh = [], []
    for data in loader:
        data = data.to(device)
        y_hat, _ = model(data)
        ys.append(data.y.detach().float().cpu().view(-1))
        yh.append(y_hat.detach().float().cpu().view(-1))

    y = torch.cat(ys).numpy()
    yhat = torch.cat(yh).numpy()

    # strip NaNs/Infs just in case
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

    # ---- Spearman (SciPy-free): Pearson on average ranks  ----
    def _rankdata_avg(a: np.ndarray) -> np.ndarray:
        sorter = np.argsort(a, kind="mergesort")
        inv = np.empty_like(sorter)
        inv[sorter] = np.arange(a.size)
        a_sorted = a[sorter]
        # block starts
        diff = np.r_[True, a_sorted[1:] != a_sorted[:-1]]
        idx = np.flatnonzero(diff)
        counts = np.diff(np.r_[idx, a.size])
        ranks = np.empty(a.size, dtype=float)
        c = 0
        for cnt in counts:
            start, stop = c, c + cnt
            ranks[start:stop] = (start + 1 + stop) * 0.5  # average of 1-based ranks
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
    if not np.isfinite(rho):
        rho = 0.0  # constant vector case → report 0.0 instead of NaN

    sse = float(np.sum((y - yhat) ** 2))
    sst = float(np.sum((y - np.mean(y)) ** 2))
    if sst <= 1e-12:
        # undefined when y is constant; use 0.0 so logs stay finite
        r2 = 0.0 if sse > 1e-12 else 1.0
    else:
        r2 = 1.0 - sse / sst

    return {"MAE": mae, "RMSE": rmse, "Spearman": rho, "R2": r2}


@torch.no_grad()
def _ema_init_from(model: nn.Module) -> dict:
    # Copy full state_dict (params + buffers) so norms stay consistent
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


@torch.no_grad()
def _ema_update(model: nn.Module, ema: dict, decay: float):
    msd = model.state_dict()
    for k, v in msd.items():
        # in-place: ema[k] = decay*ema[k] + (1-decay)*v
        ema[k].mul_(decay).add_(v.detach(), alpha=1.0 - decay)


@torch.no_grad()
def _with_ema_eval(model: nn.Module, ema: dict, loader, device):
    # Swap in EMA weights, run evaluate(), then restore
    backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(ema, strict=False)
    out = evaluate(model, loader, device)
    model.load_state_dict(backup, strict=False)
    return out


def main():
    ap = argparse.ArgumentParser(
        description="Atom MPNN + cis/trans/site hyperedges (COO) + bond features + aux heads"
    )
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-2)
    ap.add_argument("--aux_weight", type=float, default=0.2)
    ap.add_argument(
        "--no_dative", action="store_true", help="(Ablation) Do not add metal→site atom edges"
    )
    ap.add_argument(
        "--no_site", action="store_true", help="(Ablation) Do not add per-site hyperedges"
    )
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--save_dir", default="runs/hypermpnn")
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--edrop", type=float, default=0.0, help="EdgeDrop rate during training")
    ap.add_argument("--hedrop", type=float, default=0.0, help="HyperedgeDrop rate during training")
    ap.add_argument("--prenorm", action="store_true", help="Use PreNorm+residual inside blocks")
    ap.add_argument(
        "--target_scale",
        action="store_true",
        help="Standardize target in loss (keeps reported units)",
    )
    ap.add_argument(
        "--early_stop", action="store_true", help="Early stop on best val MAE (patience=20)"
    )
    ap.add_argument(
        "--ema_decay",
        type=float,
        default=0.995,
        help="Exponential moving average decay for EMA weights (0=off).",
    )
    ap.add_argument(
        "--ema_eval", action="store_true", help="Evaluate using EMA weights (if --ema_decay>0)."
    )
    ap.add_argument(
        "--use_calibrator",
        action="store_true",
        help="Use a learnable affine calibrator yhat = a*yhat + b.",
    )
    ap.add_argument(
        "--calib_positive", action="store_true", help="Constrain calibrator slope a>0 via softplus."
    )
    ap.add_argument(
        "--calib_lr_mult",
        type=float,
        default=0.2,
        help="LR multiplier for calibrator params (relative to --lr).",
    )
    ap.add_argument(
        "--calib_reg",
        type=float,
        default=0.0,
        help="L2 regularization toward a=1, b=0 for the calibrator.",
    )

    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg = BuildConfig(
        include_metal_dative=(not args.no_dative), include_site_hyperedges=(not args.no_site)
    )
    ds_tr = TrexJSONLDataset(args.train, cfg)
    ds_va = TrexJSONLDataset(args.val, cfg)
    ds_te = TrexJSONLDataset(args.test, cfg)

    # compute train y stats
    ys_tr = []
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

    # Aux head sizes from train set vocabs
    n_os = len(ds_tr.aux_maps["os"])
    n_cn = len(ds_tr.aux_maps["cn"])
    n_geom = len(ds_tr.aux_maps["geom"])

    d_in = ds_tr[0].x.size(1)
    model = AtomHyperNet(
        d_in,
        d=args.hidden,
        layers=args.layers,
        n_os=n_os,
        n_cn=n_cn,
        n_geom=n_geom,
        dropout=args.dropout,
        edrop=args.edrop,
        hedrop_p=args.hedrop,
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

    # Split params so calibrator can have its own (smaller) LR and no weight decay
    main_params, calib_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "calib_" in n:
            calib_params.append(p)
        else:
            main_params.append(p)

    param_groups = [
        {"params": main_params, "lr": args.lr, "weight_decay": args.weight_decay},
    ]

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
            y_hat, aux_out = model(data)
            beta = 0.1 if args.target_scale else 0.05
            if args.target_scale:
                # SmoothL1 in standardized space (z-score)
                loss = F.smooth_l1_loss(
                    (y_hat - y_mean_t) / y_std_t, (data.y - y_mean_t) / y_std_t, beta=beta
                )
            else:
                # Unscaled SmoothL1 but with a small beta tuned for ~0–0.25 targets
                loss = F.smooth_l1_loss(y_hat, data.y, beta=beta)
            # Aux CE losses (mask -1 if present)
            aux_loss = 0.0
            if hasattr(data, "os") and model.aux.os is not None:
                mask = data.os.view(-1) >= 0
                if mask.any():
                    aux_loss = aux_loss + F.cross_entropy(
                        aux_out["os"][mask], data.os.view(-1)[mask]
                    )
            if hasattr(data, "cn") and model.aux.cn is not None:
                mask = data.cn.view(-1) >= 0
                if mask.any():
                    aux_loss = aux_loss + F.cross_entropy(
                        aux_out["cn"][mask], data.cn.view(-1)[mask]
                    )
            if hasattr(data, "geom") and model.aux.geom is not None:
                mask = data.geom.view(-1) >= 0
                if mask.any():
                    aux_loss = aux_loss + F.cross_entropy(
                        aux_out["geom"][mask], data.geom.view(-1)[mask]
                    )
            loss = loss + args.aux_weight * aux_loss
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
        if args.ema_eval and ema is not None:
            val = _with_ema_eval(model, ema, val_loader, device)
        else:
            val = evaluate(model, val_loader, device)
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
                "ema": {
                    k: v.cpu() for k, v in (ema.items() if ema is not None else {})
                },  # save on CPU
                "config": vars(args),
                "aux_maps": ds_tr.aux_maps,
            }
            torch.save(ckpt, os.path.join(args.save_dir, "best.pt"))
        else:
            bad += 1
            if args.early_stop and bad >= patience:
                print(f"Early stop at epoch {ep} (no val improvement for {patience})")
                break

    if args.ema_eval and ema is not None:
        test = _with_ema_eval(model, ema, test_loader, device)
    else:
        test = evaluate(model, test_loader, device)
    print("Test:", test)
    with open(os.path.join(args.save_dir, "report.json"), "w") as f:
        json.dump({"best_val": best, "test": test}, f, indent=2)


if __name__ == "__main__":
    main()
