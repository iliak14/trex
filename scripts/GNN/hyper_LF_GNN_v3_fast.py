#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
T-REX → Ligand-Field GNN 

"""
from __future__ import annotations

import os, json, argparse
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional

try:
    from tqdm import tqdm
except Exception:
    tqdm = None

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast, GradScaler

from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINEConv, global_mean_pool, global_max_pool, GraphNorm
from torch_scatter import scatter_add

from rdkit import Chem
from rdkit.Chem.rdchem import ChiralType, HybridizationType as HT
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

from trex.parse_full import parse_trex_full_string
from trex.model import TrexFull
from trex.trex2mol import trex_to_mol, SiteKey

from trex.geometry import (
    get_ideal_cis_cos,
    IDEAL_TRANS_COS,
)

# ============================================================
# Performance Settings
# ============================================================
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True  # Auto-tune for input sizes


# ============================================================
# Atom Features & Constants
# ============================================================

PAULING_EN = {
    "H": 2.20, "He": 4.16,
    "Li": 0.98, "Be": 1.57, "B": 2.04, "C": 2.55, "N": 3.04, "O": 3.44, "F": 3.98,
    "Na": 0.93, "Mg": 1.31, "Al": 1.61, "Si": 1.90, "P": 2.19, "S": 2.58, "Cl": 3.16,
    "K": 0.82, "Ca": 1.00, "Sc": 1.36, "Ti": 1.54, "V": 1.63, "Cr": 1.66,
    "Mn": 1.55, "Fe": 1.83, "Co": 1.88, "Ni": 1.91, "Cu": 1.90, "Zn": 1.65, "Ga": 1.81,
    "Ge": 2.01, "As": 2.18, "Se": 2.55, "Br": 2.96, "Rb": 0.82, "Sr": 0.95, "Y": 1.22,
    "Zr": 1.33, "Nb": 1.60, "Mo": 2.16, "Tc": 2.10, "Ru": 2.20, "Rh": 2.28,
    "Pd": 2.20, "Ag": 1.93, "Cd": 1.69, "In": 1.78, "Sn": 1.96, "Sb": 2.05, "I": 2.66,
    "Cs": 0.79, "Ba": 0.89, "Hf": 1.30, "Ta": 1.50, "W": 2.36, "Re": 1.90, "Os": 2.20, "Ir": 2.20,
    "Pt": 2.28, "Au": 2.54, "Hg": 2.00, "Tl": 1.62, "Pb": 2.33, "Bi": 2.02,
    "La": 1.10, "Ce": 1.12, "Pr": 1.13, "Nd": 1.14, "Sm": 1.17,
    "Gd": 1.20, "Dy": 1.22, "Ho": 1.23, "Er": 1.24, "Tm": 1.25, "Lu": 1.27,
    "Fr": 0.7, "Ra": 0.9, "Ac": 1.1, "Th": 1.3, "Pa": 1.5, "U": 1.38, "Np": 1.36, "Pu": 1.28,
    "Am": 1.3, "Cm": 1.3, "Bk": 1.3, "Cf": 1.3, "Es": 1.3, "Fm": 1.3, "Md": 1.3, "No": 1.3,
    "Yb": 1.1, "Eu": 1.2, "Tb": 1.1, "Te": 2.10
}
ATOM_LIST = list(PAULING_EN.keys())
PT = Chem.GetPeriodicTable()

def _safe_pt(method: str, sym: str, default: float = 0.0) -> float:
    f = getattr(PT, method, None)
    if f is None: return default
    try: return float(f(sym))
    except Exception: return default

_METAL_SYMBOLS = {
    "Li","Na","K","Rb","Cs","Fr","Be","Mg","Ca","Sr","Ba","Ra",
    "Sc","Ti","V","Cr","Mn","Fe","Co","Ni","Cu","Zn",
    "Y","Zr","Nb","Mo","Tc","Ru","Rh","Pd","Ag","Cd",
    "Hf","Ta","W","Re","Os","Ir","Pt","Au","Hg",
    "La","Ce","Pr","Nd","Pm","Sm","Eu","Gd","Tb","Dy","Ho","Er","Tm","Yb","Lu",
    "Ac","Th","Pa","U","Np","Pu","Am","Cm","Bk","Cf","Es","Fm","Md","No","Lr",
    "Al","Ga","In","Sn","Tl","Pb","Bi","Po"
}

def is_metal_element(symbol: str) -> float:
    return 1.0 if symbol in _METAL_SYMBOLS else 0.0

_HYB_MAP = {HT.SP: 0, HT.SP2: 1, HT.SP3: 2, HT.SP3D: 3, HT.SP3D2: 4}
_HYB_DIM = 6

def hybrid_onehot_np(rd_atom) -> np.ndarray:
    idx = _HYB_MAP.get(rd_atom.GetHybridization(), None)
    one = np.zeros(_HYB_DIM, dtype=np.float32)
    one[idx if idx is not None else (_HYB_DIM - 1)] = 1.0
    return one

_DEG_DIM = 7

def degree_onehot_np(rd_atom) -> np.ndarray:
    deg = int(rd_atom.GetDegree())
    idx = deg if deg < (_DEG_DIM - 1) else (_DEG_DIM - 1)
    one = np.zeros(_DEG_DIM, dtype=np.float32)
    one[idx] = 1.0
    return one

_CHIRAL_MAP = {
    ChiralType.CHI_UNSPECIFIED: 0,
    ChiralType.CHI_TETRAHEDRAL_CW: 1,
    ChiralType.CHI_TETRAHEDRAL_CCW: 2,
}
_CHIRAL_DIM = 3

def chiral_onehot_np(rd_atom) -> np.ndarray:
    chiral_tag = rd_atom.GetChiralTag()
    idx = _CHIRAL_MAP.get(chiral_tag, 0)
    one = np.zeros(_CHIRAL_DIM, dtype=np.float32)
    one[idx] = 1.0
    return one

def element_numeric_props(symbol: str) -> dict:
    try: Z = float(PT.GetAtomicNumber(symbol))
    except Exception: Z = 0.0
    cov = _safe_pt('GetRcovalent', symbol, 0.0)
    en_val = PAULING_EN.get(symbol, None)
    en = float(en_val) if en_val is not None else 0.0
    ve = _safe_pt('GetNOuterElecs', symbol, 0.0)
    row = 0.0; col = 0.0
    for m in ('GetRow','GetPeriod'):
        if row == 0.0: row = _safe_pt(m, symbol, 0.0)
    for m in ('GetColumn','GetGroup'):
        if col == 0.0: col = _safe_pt(m, symbol, 0.0)
    return {
        'Z': Z,
        'cov': cov, 'has_cov': (1.0 if cov > 0 else 0.0),
        'en': en,   'has_en': (1.0 if en_val is not None else 0.0),
        've': ve,   'has_ve': (1.0 if ve > 0 else 0.0),
        'row': row, 'has_row': (1.0 if row > 0 else 0.0),
        'col': col, 'has_col': (1.0 if col > 0 else 0.0),
        'is_metal_element': is_metal_element(symbol),
    }

def _mu_sd(vals):
    arr = np.array(vals, dtype=np.float32)
    return float(arr.mean()), float(arr.std() + 1e-8)

def _compute_stats():
    Zs, covs, ens, ves, rows, cols = [], [], [], [], [], []
    for s in ATOM_LIST:
        p = element_numeric_props(s)
        Zs.append(p['Z'])
        if p['has_cov']: covs.append(p['cov'])
        if p['has_en']:  ens.append(p['en'])
        if p['has_ve']:  ves.append(p['ve'])
        if p['has_row']: rows.append(p['row'])
        if p['has_col']: cols.append(p['col'])
    if not covs: covs=[0.0]
    if not ens:  ens=[0.0]
    if not ves:  ves=[0.0]
    if not rows: rows=[0.0]
    if not cols: cols=[0.0]
    return {'Z': _mu_sd(Zs), 'cov': _mu_sd(covs), 'en': _mu_sd(ens),
            've': _mu_sd(ves), 'row': _mu_sd(rows), 'col': _mu_sd(cols)}

ATOM_SCALAR_STATS = _compute_stats()

def _z(x: float, mu_sd) -> float:
    return (float(x) - mu_sd[0]) / mu_sd[1]

SYMBOL_TO_IDX = {s:i for i,s in enumerate(ATOM_LIST)}

@dataclass
class BuildConfig:
    include_metal_dative: bool = False
    include_site_hyperedges: bool = True
    include_all_site_hyperedges: bool = False  # all M-L 1-body terms, not just haptic


def atom_feature(rd_atom: Chem.Atom, is_metal: bool = False, metal_chirality: float = 0.0) -> np.ndarray:
    symbol = rd_atom.GetSymbol()
    idx = SYMBOL_TO_IDX.get(symbol, len(ATOM_LIST))
    onehot = np.zeros(len(ATOM_LIST) + 1, dtype=np.float32)
    onehot[idx] = 1.0

    p = element_numeric_props(symbol)
    numeric = np.array([
        _z(p['Z'], ATOM_SCALAR_STATS['Z']),
        _z(p['cov'], ATOM_SCALAR_STATS['cov']) if p['has_cov'] else 0.0,
        _z(p['en'], ATOM_SCALAR_STATS['en']) if p['has_en'] else 0.0,
        _z(p['ve'], ATOM_SCALAR_STATS['ve']) if p['has_ve'] else 0.0,
        _z(p['row'], ATOM_SCALAR_STATS['row']) if p['has_row'] else 0.0,
        _z(p['col'], ATOM_SCALAR_STATS['col']) if p['has_col'] else 0.0,
        p['has_cov'], p['has_en'], p['has_ve'], p['has_row'], p['has_col'],
        float(rd_atom.GetFormalCharge()), 1.0 if is_metal else 0.0, p['is_metal_element'],
    ], dtype=np.float32)

    hyb = hybrid_onehot_np(rd_atom)
    arom = 1.0 if rd_atom.GetIsAromatic() else 0.0
    inrng = 1.0 if rd_atom.IsInRing() else 0.0
    deg1h = degree_onehot_np(rd_atom)
    
    chiral = chiral_onehot_np(rd_atom)
    metal_chiral = np.array([metal_chirality if is_metal else 0.0], dtype=np.float32)

    return np.concatenate([
        onehot, numeric, hyb, 
        np.array([arom, inrng], dtype=np.float32), 
        deg1h, chiral, metal_chiral
    ], axis=0)


# ============================================================
# Angle Class Mapping (Discrete, not continuous)
# ============================================================

ANGLE_COS_VALUES = [
    -1.000,  # 0: 180° (trans)
    -0.809,  # 1: 144° (pentagonal bipyramidal non-adjacent equatorial)
    -0.500,  # 2: 120° (trigonal)
    -0.333,  # 3: 109.5° (tetrahedral)
     0.000,  # 4: 90° (octahedral/square planar cis)
     0.309,  # 5: 72° (pentagonal bipyramidal adjacent equatorial)
]
ANGLE_CLASS_NONE = 6
NUM_ANGLE_CLASSES = 7


def cos_to_angle_class(cos_val: float) -> int:
    min_dist = float('inf')
    best_idx = 4
    for i, ref_cos in enumerate(ANGLE_COS_VALUES):
        dist = abs(cos_val - ref_cos)
        if dist < min_dist:
            min_dist = dist
            best_idx = i
    return best_idx


def _compute_ideal_cos_for_pair(T: TrexFull, site_i, site_j, is_trans: bool) -> float:
    if is_trans:
        return IDEAL_TRANS_COS
    
    geometry = T.G or T.get_geo_type()
    n_singles = len(T.singles)
    
    singles_set = {(s.lig, tuple(sorted(s.atoms))): idx for idx, s in enumerate(T.singles)}
    
    site_i_key = (site_i.lig, tuple(sorted(site_i.atoms)))
    site_j_key = (site_j.lig, tuple(sorted(site_j.atoms)))
    
    site_i_in_trans = site_i_key not in singles_set
    site_j_in_trans = site_j_key not in singles_set
    
    site_i_singles_idx = singles_set.get(site_i_key)
    site_j_singles_idx = singles_set.get(site_j_key)
    
    return get_ideal_cis_cos(
        geometry=geometry,
        site_i_in_trans=site_i_in_trans,
        site_j_in_trans=site_j_in_trans,
        site_i_singles_idx=site_i_singles_idx,
        site_j_singles_idx=site_j_singles_idx,
        n_singles=n_singles,
    )


# ============================================================
# Data Classes
# ============================================================

class HyperData(Data):
    def __inc__(self, key, value, *args, **kwargs):
        if key == 'edge_index': return int(self.num_nodes)
        if key == 'he_index':
            n_nodes = int(getattr(self, 'num_nodes', 0))
            n_hes   = int(getattr(self, 'num_hyperedges', 0))
            if isinstance(value, torch.Tensor): return value.new_tensor([[n_nodes], [n_hes]])
            else: return torch.tensor([[n_nodes], [n_hes]], dtype=torch.long)
        return super().__inc__(key, value, *args, **kwargs)

    def __cat_dim__(self, key, value, *args, **kwargs):
        if key in ('edge_index', 'he_index'): return 1
        return 0


def bond_feature(is_dative: bool = False, bond: Optional['Chem.Bond'] = None) -> np.ndarray:
    vec = np.zeros(8, dtype=np.float32)
    if is_dative:
        vec[4] = 1.0
        return vec
    if bond is None: return vec
    btype = bond.GetBondType()
    if btype == Chem.BondType.SINGLE: vec[0] = 1.0
    elif btype == Chem.BondType.DOUBLE: vec[1] = 1.0
    elif btype == Chem.BondType.TRIPLE: vec[2] = 1.0
    if bond.GetIsAromatic(): vec[3] = 1.0
    vec[5] = 1.0 if bond.GetIsConjugated() else 0.0
    vec[6] = 1.0 if bond.IsInRing() else 0.0
    vec[7] = 1.0 if bond.GetIsAromatic() else 0.0
    return vec


def trex_to_hyperdata(trex_str: str, y: Optional[float] = None,
                      cfg: BuildConfig = BuildConfig(),
                      aux_maps: Optional[Dict[str, Dict]] = None) -> HyperData:
    T: TrexFull = parse_trex_full_string(trex_str)
    t2m = trex_to_mol(trex_str, add_haptic_centroids=False, set_metal_formal_charge_from_ox=True, annotate_props=False, sanitize=True)
    mol = t2m.mol
    metal_idx = int(t2m.metal_idx)
    
    metal_chirality = 0.0
    if T.X == '@':
        metal_chirality = 1.0
    elif T.X == '@@':
        metal_chirality = -1.0

    X = [atom_feature(a, is_metal=(a.GetIdx() == metal_idx), metal_chirality=metal_chirality) 
         for a in mol.GetAtoms()]
    x = torch.tensor(np.stack(X, axis=0), dtype=torch.float32)

    edge_pairs, edge_feats = [], []
    dative_ids = set(t2m.dative_bond_ids)

    for b in mol.GetBonds():
        if b.GetBondType() == Chem.BondType.ZERO: continue
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        
        if i == metal_idx or j == metal_idx:
            if cfg.include_metal_dative:
                is_dat = (b.GetBondType() == Chem.BondType.DATIVE) or (b.GetIdx() in dative_ids)
                edge_pairs.append((i, j)); edge_feats.append(bond_feature(is_dat, b))
                edge_pairs.append((j, i)); edge_feats.append(bond_feature(is_dat, b))
            continue

        edge_pairs.append((i, j)); edge_feats.append(bond_feature(False, b))
        edge_pairs.append((j, i)); edge_feats.append(bond_feature(False, b))

    edge_index = (torch.tensor(np.array(edge_pairs, dtype=np.int64).T, dtype=torch.long)
                  if edge_pairs else torch.zeros((2, 0), dtype=torch.long))
    edge_attr = (torch.tensor(np.stack(edge_feats, axis=0), dtype=torch.float32)
                 if edge_feats else torch.empty((0, 8), dtype=torch.float32))

    he_node, he_id, he_role, he_type = [], [], [], []
    he_angle_class: List[int] = []
    
    def _atoms_for(site):
        key = SiteKey(lig=site.lig, atoms=tuple(sorted(site.atoms)))
        return t2m.site_to_atoms_global.get(key, [])

    trans_pairs = set()
    for a, b in T.pairs:
        ka = (a.lig, tuple(sorted(a.atoms)))
        kb = (b.lig, tuple(sorted(b.atoms)))
        trans_pairs.add(tuple(sorted([ka, kb])))

    collected = []
    for s in T.singles:
        A = _atoms_for(s)
        if A: collected.append((s, A))
    for a, b in T.pairs:
        A = _atoms_for(a); B = _atoms_for(b)
        if A: collected.append((a, A))
        if B: collected.append((b, B))

    sites = [s for (s, _) in collected]
    s_atoms = [atoms for (_, atoms) in collected]
    nS = len(sites)

    for i in range(nS):
        for j in range(i + 1, nS):
            Si, Sj = sites[i], sites[j]
            key_pair = tuple(sorted([(Si.lig, tuple(sorted(Si.atoms))), (Sj.lig, tuple(sorted(Sj.atoms)))]))
            is_trans = (key_pair in trans_pairs)
            hid = len(he_type)
            he_type.append(1 if is_trans else 0)
            
            ideal_cos = _compute_ideal_cos_for_pair(T, Si, Sj, is_trans)
            he_angle_class.append(cos_to_angle_class(ideal_cos))
            
            for gid in s_atoms[i]: he_node.append(gid); he_id.append(hid); he_role.append(0)
            he_node.append(metal_idx); he_id.append(hid); he_role.append(1)
            for gid in s_atoms[j]: he_node.append(gid); he_id.append(hid); he_role.append(2)

    if cfg.include_site_hyperedges:
        for site, atoms in collected:
            if cfg.include_all_site_hyperedges or len(atoms) > 1 or site.lig in T.singles:
                hid = len(he_type)
                he_type.append(2)
                he_angle_class.append(ANGLE_CLASS_NONE)
                he_node.append(metal_idx); he_id.append(hid); he_role.append(1)
                for gid in atoms: he_node.append(gid); he_id.append(hid); he_role.append(0)

    he_index = (torch.tensor([he_node, he_id], dtype=torch.long) if he_id else torch.zeros((2,0), dtype=torch.long))
    he_role_t = (torch.tensor(he_role, dtype=torch.long) if he_role else torch.zeros((0,), dtype=torch.long))
    he_type_t = (torch.tensor(he_type, dtype=torch.long) if he_type else torch.zeros((0,), dtype=torch.long))
    he_angle_class_t = (torch.tensor(he_angle_class, dtype=torch.long) 
                        if he_angle_class else torch.zeros((0,), dtype=torch.long))
    
    data = HyperData(
        x=x, 
        edge_index=edge_index, 
        edge_attr=edge_attr, 
        he_index=he_index, 
        he_type=he_type_t, 
        he_angle_class=he_angle_class_t,
        num_hyperedges=int(he_type_t.numel()), 
        y=(torch.tensor([float(y)], dtype=torch.float32) if y is not None else None)
    )
    data.he_role = he_role_t

    os_val = int(getattr(T, 'ox', 0))
    cn_val = 2 * len(T.pairs) + len(T.singles)
    try: geom_val = str(T.get_geo_type())
    except: geom_val = str(getattr(T, 'G', 'UNK'))

    if aux_maps:
        data.os = torch.tensor([aux_maps['os'].get(os_val, -1)], dtype=torch.long)
        data.cn = torch.tensor([aux_maps['cn'].get(cn_val, -1)], dtype=torch.long)
        data.geom = torch.tensor([aux_maps['geom'].get(geom_val, -1)], dtype=torch.long)
    data.num_nodes = int(x.size(0))
    return data


# ============================================================
# Model Components
# ============================================================

class HyperCardinalDirectional(nn.Module):
    def __init__(self, d: int, num_types: int = 3, num_angle_classes: int = NUM_ANGLE_CLASSES):
        super().__init__()
        self.d = d
        self.type_emb = nn.Embedding(num_types, d)
        self.angle_emb = nn.Embedding(num_angle_classes, d)
        
        self.enc = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d))
        self.scA = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
        self.scM = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
        self.scB = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
        
        self.h_fwd = nn.GRUCell(4 * d, d)
        self.h_bwd = nn.GRUCell(4 * d, d)
        
        self.to_B = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d))
        self.to_A = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d))
        self.to_M = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d))
        self.gate_f = nn.Sequential(nn.Linear(d, d), nn.Sigmoid())
        self.gate_b = nn.Sequential(nn.Linear(d, d), nn.Sigmoid())
        self.gate_m = nn.Sequential(nn.Linear(d, d), nn.Sigmoid())
        self.n_upd = nn.GRUCell(d, d)
        self.ln_h = nn.LayerNorm(d)  # Stabilize H accumulation across layers

    def _attn_pool_role(self, x, node_ids, he_ids, mask, H, d, dev, scorer):
        if not mask.any(): return torch.zeros(H, d, device=dev)
        mem_idx = node_ids[mask]; hed_idx = he_ids[mask]
        feats = self.enc(x[mem_idx])
        scores = scorer(feats).squeeze(-1)
        
        # Cast to float32 for scatter operations (AMP compatibility)
        scores_f32 = scores.float()
        feats_f32 = feats.float()
        
        max_per_he = torch.full((H,), -1e4, device=dev, dtype=torch.float32)  # float16-safe sentinel
        max_per_he.index_reduce_(0, hed_idx, scores_f32, reduce='amax')
        scores_stab = scores_f32 - max_per_he[hed_idx]
        weights = torch.exp(scores_stab)
        sum_w = torch.zeros(H, device=dev, dtype=torch.float32)
        sum_w.index_add_(0, hed_idx, weights)
        sum_w = sum_w.clamp_min(1e-12)
        num = torch.zeros(H, d, device=dev, dtype=torch.float32)
        num.index_add_(0, hed_idx, feats_f32 * weights.unsqueeze(-1))
        return (num / sum_w.unsqueeze(-1)).to(x.dtype)  # Cast back to original dtype

    def forward(self, x, he_index, he_type, he_role, he_angle_class=None, H_prev=None):
        if he_index.numel() == 0 or he_type.numel() == 0:
            return (x, torch.zeros((0, x.size(1)), device=x.device)) if H_prev is None else (x, H_prev)
        
        node_ids, he_ids = he_index[0], he_index[1]
        H, d = he_type.size(0), x.size(1); dev = x.device
        rA, rM, rB = (he_role==0), (he_role==1), (he_role==2)

        a_bar = self._attn_pool_role(x, node_ids, he_ids, rA, H, d, dev, self.scA)
        m_bar = self._attn_pool_role(x, node_ids, he_ids, rM, H, d, dev, self.scM)
        b_bar = self._attn_pool_role(x, node_ids, he_ids, rB, H, d, dev, self.scB)

        t = self.type_emb(torch.clamp(he_type, max=2))
        
        if he_angle_class is not None:
            angle_enc = self.angle_emb(torch.clamp(he_angle_class, max=NUM_ANGLE_CLASSES-1))
        else:
            angle_enc = torch.zeros(H, d, device=dev)
        
        if H_prev is None or H_prev.numel() == 0: 
            H_prev = t + angle_enc
        
        # GRUs in float32 always — sigmoid/tanh overflow in float16 is the #1 NaN source
        with torch.cuda.amp.autocast(enabled=False):
            h_f = self.h_fwd(torch.cat([a_bar, m_bar, t, angle_enc], dim=1).float(), H_prev.float())
            h_b = self.h_bwd(torch.cat([b_bar, m_bar, t, angle_enc], dim=1).float(), H_prev.float())
        
        H_new = H_prev + 0.5 * (h_f + h_b)
        H_new = self.ln_h(H_new)  # Prevent unbounded H growth across layers

        msg_B = self.to_B(h_f) * self.gate_f(h_f)
        msg_A = self.to_A(h_b) * self.gate_b(h_b)
        msg_M = self.to_M(H_new) * self.gate_m(H_new)

        # Use float32 for scatter operations (AMP compatibility)
        orig_dtype = x.dtype
        n_msg = torch.zeros(x.size(0), x.size(1), device=dev, dtype=torch.float32)
        n_cnt = torch.zeros(x.size(0), 1, device=dev, dtype=torch.float32)
        
        if rB.any(): 
            n_msg.index_add_(0, node_ids[rB], msg_B[he_ids[rB]].float())
            n_cnt.index_add_(0, node_ids[rB], torch.ones(node_ids[rB].size(0), 1, device=dev, dtype=torch.float32))
        if rA.any(): 
            n_msg.index_add_(0, node_ids[rA], msg_A[he_ids[rA]].float())
            n_cnt.index_add_(0, node_ids[rA], torch.ones(node_ids[rA].size(0), 1, device=dev, dtype=torch.float32))
        if rM.any(): 
            n_msg.index_add_(0, node_ids[rM], msg_M[he_ids[rM]].float())
            n_cnt.index_add_(0, node_ids[rM], torch.ones(node_ids[rM].size(0), 1, device=dev, dtype=torch.float32))
        n_cnt.clamp_min_(1.0)
        
        # Cast back to float32 for GRU — never run GRU in float16
        with torch.cuda.amp.autocast(enabled=False):
            n_msg_normalized = n_msg / n_cnt
            x_new = self.n_upd(n_msg_normalized, x.float())
        return x_new.to(orig_dtype), H_new


def edrop(edge_index, edge_attr, p: float, training: bool):
    if (not training) or p <= 0.0 or edge_index.size(1) == 0: return edge_index, edge_attr
    keep = torch.rand(edge_index.size(1), device=edge_index.device) > p
    return edge_index[:, keep], (edge_attr[keep] if edge_attr is not None else None)


def hedrop(he_index, he_type, he_role, he_angle_class=None, p: float = 0.0, training: bool = False):
    if (not training) or p <= 0.0 or he_index.size(1) == 0: 
        return he_index, he_type, he_role, he_angle_class
    
    H = he_type.size(0)
    keep = torch.rand(H, device=he_type.device) > p
    if keep.all(): 
        return he_index, he_type, he_role, he_angle_class
    
    remap = -torch.ones(H, dtype=torch.long, device=he_type.device)
    remap[keep] = torch.arange(int(keep.sum()), device=he_type.device)
    keep_mem = keep[he_index[1]]
    
    he_index_new = torch.stack([he_index[0, keep_mem], remap[he_index[1, keep_mem]]], 0)
    he_type_new = he_type[keep]
    he_role_new = he_role[keep_mem]
    he_angle_class_new = he_angle_class[keep] if he_angle_class is not None else None
    
    return he_index_new, he_type_new, he_role_new, he_angle_class_new


class EdgeEncoder(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(8, d), nn.ReLU(), nn.Linear(d, d))
    def forward(self, e): return self.net(e)


class LigandFieldBlock(nn.Module):
    def __init__(self, d, bond_layer, dropout=0.1, prenorm=False):
        super().__init__()
        self.bond = bond_layer
        self.hyper = HyperCardinalDirectional(d, num_types=3)
        self.norm_in = GraphNorm(d) if prenorm else None
        self.norm_mid = GraphNorm(d) if prenorm else None
        self.norm_out = GraphNorm(d)
        self.drop = nn.Dropout(p=dropout)
        self.prenorm = prenorm

    def forward(self, x, edge_index, edge_attr, he_index, he_type, he_role, he_angle_class, batch, H_prev=None):
        h_lig = self.norm_in(x, batch) if self.prenorm else x
        h_lig = self.drop(self.bond(h_lig, edge_index, edge_attr))
        x_lig = x + h_lig
        
        h_hyp = self.norm_mid(x_lig, batch) if self.prenorm else x_lig
        h_hyp, H_new = self.hyper(h_hyp, he_index, he_type, he_role, he_angle_class, H_prev)
        h_hyp = self.drop(h_hyp)
        
        return self.norm_out(x_lig + h_hyp, batch), H_new


class MLP(nn.Module):
    def __init__(self, d, p=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Dropout(p), nn.Linear(d, d))
    def forward(self, x): return self.net(x)


class AtomHyperNet(nn.Module):
    def __init__(self, d_in: int, d: int = 128, layers: int = 6,
                 n_os: int = 0, n_cn: int = 0, n_geom: int = 0,
                 dropout: float = 0.1, edrop: float = 0.0, hedrop_p: float = 0.0,
                 prenorm: bool = False, use_calibrator: bool = False, calib_positive: bool = False):
        super().__init__()
        self.embed = nn.Linear(d_in, d)
        self.edge_encoder = EdgeEncoder(d)
        bond = lambda: GINEConv(MLP(d, p=dropout))
        self.blocks = nn.ModuleList([LigandFieldBlock(d, bond(), dropout=dropout, prenorm=prenorm) for _ in range(layers)])
        
        self.head = nn.Sequential(
            nn.Linear(3 * d, d), 
            nn.ReLU(), 
            nn.Dropout(dropout), 
            nn.Linear(d, 1)
        )
        
        self.aux = nn.ModuleDict({
            'os': nn.Linear(d, n_os) if n_os > 0 else None,
            'cn': nn.Linear(d, n_cn) if n_cn > 0 else None,
            'geom': nn.Linear(d, n_geom) if n_geom > 0 else None
        })
        self.edrop_p, self.hedrop_p = edrop, hedrop_p
        self.use_calibrator, self.calib_positive = use_calibrator, calib_positive
        if use_calibrator:
            self.calib_a_raw = nn.Parameter(torch.tensor(0.0)) if calib_positive else None
            self.calib_a = nn.Parameter(torch.tensor(1.0)) if not calib_positive else None
            self.calib_b = nn.Parameter(torch.tensor(0.0))

    def forward(self, data: HyperData):
        x = self.embed(data.x)
        ea = self.edge_encoder(data.edge_attr) if getattr(data, 'edge_attr', None) is not None else None
        ei, he_i, he_t, he_r = data.edge_index, data.he_index, data.he_type, data.he_role
        he_angle = getattr(data, 'he_angle_class', None)

        if self.training:
            ei, ea = edrop(ei, ea, self.edrop_p, True)
            he_i, he_t, he_r, he_angle = hedrop(he_i, he_t, he_r, he_angle, p=self.hedrop_p, training=True)

        H = None
        for blk in self.blocks:
            x, H = blk(x, ei, ea, he_i, he_t, he_r, he_angle, data.batch, H_prev=H)

        g_atoms = global_mean_pool(x, data.batch)
        B = g_atoms.size(0)  # Actual batch size
        d = g_atoms.size(1)
        
        if H is not None and H.numel() > 0 and he_i.numel() > 0:
            # Build hyperedge batch assignment
            he_batch = torch.zeros(H.size(0), dtype=torch.long, device=x.device)
            he_batch[he_i[1]] = data.batch[he_i[0]]
            
            # Do all scatter ops in float32 for AMP compatibility
            H_f32 = H.float()
            
            # Initialize accumulators for all B graphs
            g_hyper_sum = torch.zeros(B, d, device=x.device, dtype=torch.float32)
            g_hyper_max = torch.full((B, d), -1e4, device=x.device, dtype=torch.float32)  # float16-safe sentinel
            g_hyper_cnt = torch.zeros(B, device=x.device, dtype=torch.float32)
            
            # Scatter hyperedge features
            g_hyper_sum.index_add_(0, he_batch, H_f32)
            g_hyper_cnt.index_add_(0, he_batch, torch.ones(H.size(0), device=x.device, dtype=torch.float32))
            g_hyper_max = g_hyper_max.scatter_reduce(0, he_batch.unsqueeze(-1).expand(-1, d), H_f32, reduce='amax', include_self=True)
            
            # Mean pooling (avoid div by zero for graphs with no hyperedges)
            g_hyper_cnt = g_hyper_cnt.clamp_min(1.0).unsqueeze(-1)
            g_hyper_mean = g_hyper_sum / g_hyper_cnt
            
            # Replace sentinel with 0 for graphs that had no hyperedges
            g_hyper_max = torch.where(g_hyper_max < -1e3, torch.zeros_like(g_hyper_max), g_hyper_max)
            
            g_hyper = torch.cat([g_hyper_mean, g_hyper_max], dim=1).to(g_atoms.dtype)
        else:
            g_hyper = torch.zeros(B, 2 * d, device=x.device, dtype=g_atoms.dtype)
            
        g_final = torch.cat([g_atoms, g_hyper], dim=1)
        yhat = self.head(g_final).squeeze(-1)

        if self.use_calibrator:
            a = (F.softplus(self.calib_a_raw) + 1e-6) if self.calib_positive else self.calib_a
            yhat = a * yhat + self.calib_b

        aux_out = {}
        for k, layer in self.aux.items():
            if layer is not None: aux_out[k] = layer(g_atoms)
            
        return yhat, aux_out


# ============================================================
# Dataset & Evaluation
# ============================================================

class TrexJSONLDataset(torch.utils.data.Dataset):
    def __init__(self, jsonl_path: str, cfg: BuildConfig = BuildConfig()):
        with open(jsonl_path, 'r') as f: self.rows = [json.loads(l) for l in f]
        self.cfg = cfg
        os_vals, cn_vals, geom_vals = set(), set(), set()
        for r in self.rows:
            T = parse_trex_full_string(r['text'])
            os_vals.add(int(getattr(T, 'ox', 0)))
            cn_vals.add(2*len(T.pairs) + len(T.singles))
            try: geom_vals.add(str(T.get_geo_type()))
            except: geom_vals.add(str(getattr(T, 'G', 'UNK')))
        self.aux_maps = {
            'os': {v:i for i,v in enumerate(sorted(os_vals))},
            'cn': {v:i for i,v in enumerate(sorted(cn_vals))},
            'geom': {v:i for i,v in enumerate(sorted(geom_vals))},
        }
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        r = self.rows[i]
        return trex_to_hyperdata(r['text'], y=r.get('y', None), cfg=self.cfg, aux_maps=self.aux_maps)


@torch.no_grad()
def evaluate(model, loader, device, use_amp=False):
    model.eval()
    ys, yh = [], []
    for data in loader:
        data = data.to(device)
        with autocast('cuda', enabled=use_amp):
            y_hat, _ = model(data)
        ys.append(data.y.view(-1)); yh.append(y_hat.float().view(-1))
    
    if not ys: return {'MAE':float('nan'), 'RMSE':float('nan'), 'Spearman':float('nan'), 'R2':float('nan')}
    y = torch.cat(ys).cpu().numpy(); yhat = torch.cat(yh).cpu().numpy()
    mask = np.isfinite(y) & np.isfinite(yhat)
    if mask.sum() == 0: return {'MAE':float('nan'), 'RMSE':float('nan'), 'Spearman':float('nan'), 'R2':float('nan')}
    y, yhat = y[mask], yhat[mask]

    mae = float(np.mean(np.abs(y - yhat)))
    rmse = float(np.sqrt(np.mean((y - yhat)**2)))
    
    def _pearson(x, z):
        dx = x - x.mean(); dz = z - z.mean()
        return float(np.sum(dx*dz) / (np.sqrt(np.sum(dx**2)) * np.sqrt(np.sum(dz**2)) + 1e-9))
    
    rho = _pearson(np.argsort(np.argsort(y)), np.argsort(np.argsort(yhat)))
    sse = np.sum((y - yhat)**2); sst = np.sum((y - y.mean())**2)
    r2 = 1.0 - sse/sst if sst > 1e-9 else 0.0
    return {'MAE': mae, 'RMSE': rmse, 'Spearman': rho, 'R2': r2}


@torch.no_grad()
def _ema_update(model, ema, decay):
    for k, v in model.state_dict().items(): ema[k].mul_(decay).add_(v.detach(), alpha=1.0-decay)


# ============================================================
# Main
# ============================================================

def main():
    ap = argparse.ArgumentParser(description="Ligand-Field GNN v2 (FAST)")
    ap.add_argument('--train', required=True)
    ap.add_argument('--val', required=True)
    ap.add_argument('--test', required=True)
    ap.add_argument('--batch_size', type=int, default=128, help="Higher batch = faster on GPU")
    ap.add_argument('--layers', type=int, default=6)
    ap.add_argument('--hidden', type=int, default=128)
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--weight_decay', type=float, default=1e-2)
    ap.add_argument('--aux_weight', type=float, default=0.2)
    ap.add_argument('--no_dative', action='store_true')
    ap.add_argument('--no_site', action='store_true')
    ap.add_argument('--save_dir', default='runs/lf_gnn_v2_fast')
    ap.add_argument('--dropout', type=float, default=0.1)
    ap.add_argument('--edrop', type=float, default=0.0)
    ap.add_argument('--hedrop', type=float, default=0.0)
    ap.add_argument('--prenorm', action='store_true')
    ap.add_argument('--target_scale', action='store_true')
    ap.add_argument('--early_stop', action='store_true')
    ap.add_argument('--ema_decay', type=float, default=0.995)
    ap.add_argument('--ema_eval', action='store_true')
    ap.add_argument('--use_calibrator', action='store_true')
    ap.add_argument('--calib_positive', action='store_true')
    ap.add_argument('--calib_lr_mult', type=float, default=0.2, help="LR multiplier for calibrator")
    ap.add_argument('--calib_reg', type=float, default=0.0, help="L2 reg for calibrator")
    ap.add_argument('--seed', type=int, default=1234)
    # Speed options
    ap.add_argument('--num_workers', type=int, default=4, help="DataLoader workers")
    ap.add_argument('--amp', action='store_true', help="Enable mixed precision (AMP)")
    ap.add_argument('--compile', action='store_true', help="torch.compile (PyTorch 2.0+)")
    ap.add_argument('--grad_accum', type=int, default=1, help="Gradient accumulation steps")
    # Compatibility with HPO (these are no-ops in this script but prevent argument errors)
    ap.add_argument('--pool_mode', default='concat', help="(ignored, v2 always uses concat)")
    ap.add_argument('--angle_ohe', action='store_true', help="(ignored, v2 always uses OHE)")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    cfg = BuildConfig(include_metal_dative=(not args.no_dative), include_site_hyperedges=(not args.no_site))
    
    print("Loading datasets...")
    ds_tr = TrexJSONLDataset(args.train, cfg)
    ds_va = TrexJSONLDataset(args.val, cfg)
    ds_te = TrexJSONLDataset(args.test, cfg)
    
    ys = [float(r['y']) for r in ds_tr.rows if r.get('y') is not None]
    y_mean, y_std = np.mean(ys), np.std(ys) + 1e-8

    # Optimized DataLoaders
    tr_ldr = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True, 
                        num_workers=args.num_workers, pin_memory=True, persistent_workers=(args.num_workers > 0))
    va_ldr = DataLoader(ds_va, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True, persistent_workers=(args.num_workers > 0))
    te_ldr = DataLoader(ds_te, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True, persistent_workers=(args.num_workers > 0))

    n_aux = {k:len(v) for k,v in ds_tr.aux_maps.items()}
    model = AtomHyperNet(
        ds_tr[0].x.size(1), 
        d=args.hidden, 
        layers=args.layers,
        n_os=n_aux['os'], 
        n_cn=n_aux['cn'], 
        n_geom=n_aux['geom'],
        dropout=args.dropout,
        edrop=args.edrop,
        hedrop_p=args.hedrop,
        prenorm=args.prenorm,
        use_calibrator=args.use_calibrator, 
        calib_positive=args.calib_positive
    )
    
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(dev)
    
    # Optional torch.compile
    if args.compile and hasattr(torch, 'compile'):
        print("Compiling model with torch.compile...")
        model = torch.compile(model, mode='reduce-overhead')
    
    y_mu = torch.tensor(y_mean, device=dev, dtype=torch.float32)
    y_sd = torch.tensor(y_std, device=dev, dtype=torch.float32)

    ema = {k: v.detach().clone() for k, v in model.state_dict().items()} if args.ema_decay > 0 else None
    
    # Separate param groups for calibrator (different LR, no weight decay)
    main_params, calib_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad: continue
        if "calib_" in n:
            calib_params.append(p)
        else:
            main_params.append(p)
    
    param_groups = [{"params": main_params, "lr": args.lr, "weight_decay": args.weight_decay}]
    if args.use_calibrator and calib_params:
        param_groups.append({"params": calib_params, "lr": args.lr * args.calib_lr_mult, "weight_decay": 0.0})
    
    opt = torch.optim.AdamW(param_groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    
    # AMP scaler
    scaler = GradScaler('cuda', enabled=args.amp)

    os.makedirs(args.save_dir, exist_ok=True)
    best_mae = 1e9
    best_val = {'MAE': 1e9, 'RMSE': 1e9, 'Spearman': 0.0, 'R2': 0.0}
    patience = 20
    bad_epochs = 0
    
    print(f"Training on {dev} | Params: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Train: {len(ds_tr)}, Val: {len(ds_va)}, Test: {len(ds_te)}")
    print(f"AMP: {args.amp}, Workers: {args.num_workers}, Batch: {args.batch_size}, Accum: {args.grad_accum}")
    
    for ep in range(1, args.epochs+1):
        model.train()
        it = tqdm(tr_ldr, desc=f"Ep {ep}", leave=False) if tqdm else tr_ldr
        loss_sum = 0.0
        opt.zero_grad()
        
        for step, data in enumerate(it):
            data = data.to(dev, non_blocking=True)
            
            with autocast('cuda', enabled=args.amp):
                yh, aux = model(data)
                
                if args.target_scale: 
                    loss = F.smooth_l1_loss((yh-y_mu)/y_sd, (data.y-y_mu)/y_sd, beta=0.1)
                else: 
                    loss = F.smooth_l1_loss(yh, data.y, beta=0.05)
                
                for k, pred in aux.items():
                    tgt = getattr(data, k).view(-1)
                    mask = tgt >= 0
                    if mask.any(): loss += args.aux_weight * F.cross_entropy(pred[mask], tgt[mask])
                
                # Calibrator regularization
                if args.use_calibrator and args.calib_reg > 0.0:
                    if model.calib_positive:
                        a_reg = (F.softplus(model.calib_a_raw) + 1e-6 - 1.0) ** 2
                    else:
                        a_reg = (model.calib_a - 1.0) ** 2
                    loss = loss + args.calib_reg * (a_reg + model.calib_b ** 2)
                
                loss = loss / args.grad_accum
            
            # NaN guard: skip corrupted batches instead of poisoning weights
            if not torch.isfinite(loss):
                opt.zero_grad()
                continue
            
            scaler.scale(loss).backward()
            
            if (step + 1) % args.grad_accum == 0:
                scaler.unscale_(opt)
                # Check for NaN gradients before stepping
                grad_norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if torch.isfinite(grad_norm):
                    scaler.step(opt)
                    scaler.update()
                    if ema: _ema_update(model, ema, args.ema_decay)
                else:
                    scaler.update()  # still update scaler scale factor
                opt.zero_grad()
            
            loss_sum += loss.item() * args.grad_accum
        
        # Eval
        if args.ema_eval and ema:
            bak = {k:v.detach().clone() for k,v in model.state_dict().items()}
            model.load_state_dict(ema, strict=False)
            val = evaluate(model, va_ldr, dev, use_amp=args.amp)
            model.load_state_dict(bak, strict=False)
        else:
            val = evaluate(model, va_ldr, dev, use_amp=args.amp)

        print(f"Ep {ep:03d} | Loss {loss_sum/len(tr_ldr):.4f} | Val MAE {val['MAE']:.4f} RMSE {val['RMSE']:.4f} ρ={val['Spearman']:.3f} R²={val['R2']:.3f}")
        sched.step()

        if val['MAE'] < best_mae:
            bad_epochs = 0
            best_mae = val['MAE']
            best_val = val
            torch.save({
                'model': model.state_dict(), 
                'ema': ema,
                'config': vars(args),
                'aux_maps': ds_tr.aux_maps,
            }, os.path.join(args.save_dir, 'best.pt'))
        else:
            bad_epochs += 1
            if args.early_stop and bad_epochs >= patience:
                print(f"Early stop at epoch {ep}")
                break

    if ema: 
        model.load_state_dict(ema, strict=False)
    else: 
        ckpt = torch.load(os.path.join(args.save_dir, 'best.pt'))
        model.load_state_dict(ckpt['model'])
    
    test_results = evaluate(model, te_ldr, dev, use_amp=args.amp)
    print("Test:", test_results)
    
    # Convert numpy types to native Python for JSON serialization
    best_val_json = {k: float(v) for k, v in best_val.items()}
    test_json = {k: float(v) for k, v in test_results.items()}
    with open(os.path.join(args.save_dir, 'report.json'), 'w') as f:
        json.dump({'best_val': best_val_json, 'test': test_json}, f, indent=2)

if __name__ == '__main__':
    main()
