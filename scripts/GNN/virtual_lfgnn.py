#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LF-GNN: Virtual Node Augmentation

Key idea: Remove dedicated hyperedge processing entirely.
Instead, encode hyperedge information as VIRTUAL NODES in the graph.

For each hyperedge (A-M-B relationship):
1. Create a virtual node representing the hyperedge
2. Connect virtual node to member atoms with typed edges
3. Initialize virtual node with type + angle embedding
4. Let standard bond message passing handle everything

Advantages:
- Uses existing optimized GNN infrastructure
- No separate hyperedge scatter operations
- Much simpler code
- reduction in hyperedge-specific parameters

Disadvantages:
- NO explicit H state to pool into head (like Hyper-MPNN v2)
- Hyperedge info must propagate through atom features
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
from torch_scatter import scatter_add, scatter_mean

from rdkit import Chem
from rdkit.Chem.rdchem import ChiralType, HybridizationType as HT
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

from trex.parse_full import parse_trex_full_string
from trex.model import TrexFull
from trex.trex2mol import trex_to_mol, SiteKey
from trex.geometry import get_ideal_cis_cos, IDEAL_TRANS_COS

# Import utilities from original
from hyper_LF_GNN_v3_fast import (
    BuildConfig, evaluate, _ema_update, edrop, MLP,
    NUM_ANGLE_CLASSES, ANGLE_CLASS_NONE, cos_to_angle_class,
    atom_feature, PAULING_EN, ATOM_LIST, PT,
    _safe_pt, element_numeric_props, ATOM_SCALAR_STATS, _z, SYMBOL_TO_IDX,
    is_metal_element, hybrid_onehot_np, degree_onehot_np, chiral_onehot_np,
)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True


# ============================================================
# Virtual Node Data Building
# ============================================================

# Edge types for virtual node connections
EDGE_TYPE_BOND = 0       # Regular bond
EDGE_TYPE_SITE_TO_V = 1     # Sites A/B → Virtual node
EDGE_TYPE_M_TO_V = 2     # Metal → Virtual node  
EDGE_TYPE_V_TO_ALL = 3   # Virtual node → member (bidirectional)

NUM_EDGE_TYPES = 4


class VirtualNodeData(Data):
    """PyG Data with virtual nodes for hyperedges."""
    def __inc__(self, key: str, value, *args, **kwargs):
        if key == 'edge_index':
            return self.num_nodes
        if key == 'virtual_node_mask':
            return 0  # Boolean mask, no increment
        return super().__inc__(key, value, *args, **kwargs)


def trex_to_virtualnode_data(
    trex_str: str,
    y: Optional[float] = None,
    cfg: BuildConfig = BuildConfig(),
    aux_maps: Optional[Dict] = None,
) -> VirtualNodeData:
    """
    Convert T-REX string to graph data with virtual nodes for hyperedges.
    
    Instead of separate hyperedge tensors, we:
    1. Add real atoms as usual
    2. Add one virtual node per hyperedge
    3. Connect virtual nodes to member atoms with typed edges
    """
    T = parse_trex_full_string(trex_str)
    t2m = trex_to_mol(T, add_haptic_centroids=False, set_metal_formal_charge_from_ox=True, annotate_props=False, sanitize=True)
    mol = t2m.mol
    
    # Get metal index from result
    metal_idx = int(t2m.metal_idx)
    
    # Build ordered site list using t2m.site_to_atoms_global
    site_order: List[Tuple[SiteKey, List[int]]] = []
    for idx, (sA, sB) in enumerate(T.pairs):
        for site in (sA, sB):
            sk = SiteKey(lig=site.lig, atoms=tuple(sorted(site.atoms)))
            gids = t2m.site_to_atoms_global.get(sk, [])
            site_order.append((sk, gids))
    for site in T.singles:
        sk = SiteKey(lig=site.lig, atoms=tuple(sorted(site.atoms)))
        gids = t2m.site_to_atoms_global.get(sk, [])
        site_order.append((sk, gids))
    
    # Determine metal chirality
    metal_chir = 0.0
    if hasattr(T, 'X') and T.X:
        metal_chir = 1.0 if T.X == '@' else (-1.0 if T.X == '@@' else 0.0)
    
    # Build atom features (real atoms only)
    num_real_atoms = mol.GetNumAtoms()
    x_list = []
    for i in range(num_real_atoms):
        atom = mol.GetAtomWithIdx(i)
        is_m = (i == metal_idx)
        x_list.append(atom_feature(atom, is_metal=is_m, metal_chirality=(metal_chir if is_m else 0.0)))
    
    d_atom = len(x_list[0]) if x_list else 128  # Feature dimension
    
    # Build bond edges (real atoms)
    # Note: Metal-ligand bonds are optionally excluded (default: excluded)
    # The coordination info is captured via virtual nodes instead
    src, dst, edge_attr_list = [], [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        
        # Skip metal-ligand bonds unless include_metal_dative is True
        if (i == metal_idx or j == metal_idx) and not cfg.include_metal_dative:
            continue
            
        btype = bond.GetBondTypeAsDouble()
        conj = float(bond.GetIsConjugated())
        ring = float(bond.IsInRing())
        src.extend([i, j])
        dst.extend([j, i])
        # Edge type + bond features
        edge_attr_list.extend([
            [EDGE_TYPE_BOND, btype, conj, ring, 0, 0, 0, 0],  # Regular bond
            [EDGE_TYPE_BOND, btype, conj, ring, 0, 0, 0, 0],
        ])
    
    # === Build hyperedges as virtual nodes ===
    # Collect hyperedge definitions first
    hyperedge_defs = []  # [(type, angle_class, member_atoms_with_roles), ...]
    
    # Trans hyperedges (pairs)
    n_pairs = len(T.pairs)
    for pi in range(n_pairs):
        siteA_idx = 2 * pi
        siteB_idx = 2 * pi + 1
        _, atomsA = site_order[siteA_idx]
        _, atomsB = site_order[siteB_idx]
        
        he_type = 0  # trans
        angle_class = cos_to_angle_class(IDEAL_TRANS_COS)
        
        # Members: (atom_idx, role) where role: A=0, M=1, B=2
        members = []
        for gid in atomsA:
            members.append((gid, 0))  # Role A
        members.append((metal_idx, 1))  # Role M
        for gid in atomsB:
            members.append((gid, 2))  # Role B
        
        hyperedge_defs.append((he_type, angle_class, members))
    
    # Cis hyperedges
    n_sites = len(site_order)
    trans_set = {(2*pi, 2*pi+1) for pi in range(n_pairs)}
    trans_set |= {(2*pi+1, 2*pi) for pi in range(n_pairs)}
    
    n_pair_sites = 2 * n_pairs
    n_singles = len(T.singles)
    geometry = T.get_geo_type() if hasattr(T, 'get_geo_type') else 'O'
    
    for i in range(n_sites):
        for j in range(i + 1, n_sites):
            if (i, j) in trans_set:
                continue
            
            _, atomsA = site_order[i]
            _, atomsB = site_order[j]
            
            he_type = 1  # cis
            
            # Compute ideal cis angle
            site_i_in_trans = (i < n_pair_sites)
            site_j_in_trans = (j < n_pair_sites)
            site_i_singles_idx = None if site_i_in_trans else (i - n_pair_sites)
            site_j_singles_idx = None if site_j_in_trans else (j - n_pair_sites)
            
            ideal_cos = get_ideal_cis_cos(
                geometry=geometry,
                site_i_in_trans=site_i_in_trans,
                site_j_in_trans=site_j_in_trans,
                site_i_singles_idx=site_i_singles_idx,
                site_j_singles_idx=site_j_singles_idx,
                n_singles=n_singles,
            )
            angle_class = cos_to_angle_class(ideal_cos)
            
            members = []
            for gid in atomsA:
                members.append((gid, 0))
            members.append((metal_idx, 1))
            for gid in atomsB:
                members.append((gid, 2))
            
            hyperedge_defs.append((he_type, angle_class, members))
    
    # Site hyperedges (metal + all atoms of a site)
    if cfg.include_site_hyperedges:
        for site, atoms in site_order:
            if len(atoms) > 1:  # Only for haptic sites
                he_type = 2  # site
                angle_class = ANGLE_CLASS_NONE
                
                members = [(metal_idx, 1)]  # Metal as M
                for gid in atoms:
                    members.append((gid, 0))  # Site atoms as A
                
                hyperedge_defs.append((he_type, angle_class, members))
    
    # === Add virtual nodes ===
    num_virtual = len(hyperedge_defs)
    virtual_node_start = num_real_atoms
    
    # Virtual node features: [type_onehot (3), angle_class_onehot (NUM_ANGLE_CLASSES), zeros for rest]
    virtual_x_list = []
    for he_type, angle_class, members in hyperedge_defs:
        # Simple feature: type and angle class
        feat = np.zeros(d_atom, dtype=np.float32)
        # Put type in first 3 dims
        if he_type < 3:
            feat[he_type] = 1.0
        # Put angle class in next NUM_ANGLE_CLASSES dims
        if angle_class < NUM_ANGLE_CLASSES:
            feat[3 + angle_class] = 1.0
        virtual_x_list.append(feat)
    
    # Combine real + virtual node features
    if virtual_x_list:
        x = torch.tensor(np.vstack(x_list + virtual_x_list), dtype=torch.float32)
    else:
        x = torch.tensor(np.vstack(x_list) if x_list else np.zeros((0, d_atom)), dtype=torch.float32)
    
    # Add edges between virtual nodes and their members
    for v_idx, (he_type, angle_class, members) in enumerate(hyperedge_defs):
        virtual_node_idx = virtual_node_start + v_idx
        
        for atom_idx, role in members:
            # Edge from atom to virtual node (with role-specific type)
            if role == 1:
                edge_type = EDGE_TYPE_M_TO_V
            else:
                edge_type = EDGE_TYPE_SITE_TO_V #maps both sites A and B
            
            src.append(atom_idx)
            dst.append(virtual_node_idx)
            edge_attr_list.append([edge_type, 0, 0, 0, he_type, angle_class, 0, 0])
            
            # Bidirectional: virtual node to atom
            src.append(virtual_node_idx)
            dst.append(atom_idx)
            edge_attr_list.append([EDGE_TYPE_V_TO_ALL, 0, 0, 0, he_type, angle_class, 0, 0])
    
    # Build tensors
    edge_index = torch.tensor([src, dst], dtype=torch.long) if src else torch.zeros((2, 0), dtype=torch.long)
    edge_attr = torch.tensor(edge_attr_list, dtype=torch.float32) if edge_attr_list else torch.zeros((0, 8), dtype=torch.float32)
    
    # Virtual node mask (for pooling: only pool real atoms)
    virtual_mask = torch.zeros(num_real_atoms + num_virtual, dtype=torch.bool)
    virtual_mask[virtual_node_start:] = True
    
    data = VirtualNodeData(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        virtual_node_mask=virtual_mask,
        num_real_atoms=num_real_atoms,
        num_virtual_nodes=num_virtual,
        y=(torch.tensor([float(y)], dtype=torch.float32) if y is not None else None),
    )
    
    # Aux targets
    os_val = int(getattr(T, 'ox', 0))
    cn_val = 2 * len(T.pairs) + len(T.singles)
    try:
        geom_val = str(T.get_geo_type())
    except:
        geom_val = str(getattr(T, 'G', 'UNK'))
    
    if aux_maps:
        data.os = torch.tensor([aux_maps['os'].get(os_val, -1)], dtype=torch.long)
        data.cn = torch.tensor([aux_maps['cn'].get(cn_val, -1)], dtype=torch.long)
        data.geom = torch.tensor([aux_maps['geom'].get(geom_val, -1)], dtype=torch.long)
    
    data.num_nodes = int(x.size(0))
    return data


# ============================================================
# Dataset
# ============================================================

class TrexVirtualNodeDataset(torch.utils.data.Dataset):
    """Dataset that builds virtual node graphs."""
    def __init__(self, jsonl_path: str, cfg: BuildConfig = BuildConfig()):
        import json
        with open(jsonl_path, 'r') as f:
            self.rows = [json.loads(l) for l in f]
        self.cfg = cfg
        
        # Build aux maps
        os_vals, cn_vals, geom_vals = set(), set(), set()
        for r in self.rows:
            T = parse_trex_full_string(r['text'])
            os_vals.add(int(getattr(T, 'ox', 0)))
            cn_vals.add(2*len(T.pairs) + len(T.singles))
            try:
                geom_vals.add(str(T.get_geo_type()))
            except:
                geom_vals.add(str(getattr(T, 'G', 'UNK')))
        
        self.aux_maps = {
            'os': {v: i for i, v in enumerate(sorted(os_vals))},
            'cn': {v: i for i, v in enumerate(sorted(cn_vals))},
            'geom': {v: i for i, v in enumerate(sorted(geom_vals))},
        }
    
    def __len__(self):
        return len(self.rows)
    
    def __getitem__(self, i):
        r = self.rows[i]
        return trex_to_virtualnode_data(r['text'], y=r.get('y', None), cfg=self.cfg, aux_maps=self.aux_maps)


# ============================================================
# Model Components
# ============================================================

class EdgeEncoderTyped(nn.Module):
    """Edge encoder that handles edge types."""
    def __init__(self, d: int, num_edge_types: int = NUM_EDGE_TYPES):
        super().__init__()
        self.type_emb = nn.Embedding(num_edge_types, d)
        self.net = nn.Sequential(nn.Linear(8, d), nn.ReLU(), nn.Linear(d, d))
    
    def forward(self, e):
        # e[:, 0] is edge type
        edge_type = e[:, 0].long().clamp(0, NUM_EDGE_TYPES - 1)
        type_vec = self.type_emb(edge_type)
        feat_vec = self.net(e)
        return type_vec + feat_vec


class VirtualNodeBlock(nn.Module):
    """Standard GNN block (no special hyperedge processing)."""
    def __init__(self, d: int, dropout: float = 0.1, prenorm: bool = False):
        super().__init__()
        self.conv = GINEConv(MLP(d, p=dropout))
        self.norm_in = GraphNorm(d) if prenorm else None
        self.norm_out = GraphNorm(d)
        self.drop = nn.Dropout(p=dropout)
        self.prenorm = prenorm
    
    def forward(self, x, edge_index, edge_attr, batch):
        h = self.norm_in(x, batch) if self.prenorm else x
        h = self.drop(self.conv(h, edge_index, edge_attr))
        return self.norm_out(x + h, batch)


class AtomHyperNetC(nn.Module):
    """
    AtomHyperNet using Option C (Virtual Nodes).
    
    NO dedicated hyperedge processing - all through standard GNN.
    Virtual nodes aggregate hyperedge information implicitly.
    
    Readout options:
    1. Pool only real atoms (ignore virtual nodes)
    2. Pool real atoms + virtual nodes separately
    3. Use virtual nodes as summary (like [CLS])
    """
    def __init__(self, d_in: int, d: int = 128, layers: int = 6,
                 n_os: int = 0, n_cn: int = 0, n_geom: int = 0,
                 dropout: float = 0.1, edrop: float = 0.0,
                 prenorm: bool = False, pool_virtual: bool = True,
                 use_calibrator: bool = False, calib_positive: bool = False):
        super().__init__()
        self.embed = nn.Linear(d_in, d)
        self.edge_encoder = EdgeEncoderTyped(d)
        
        self.blocks = nn.ModuleList([
            VirtualNodeBlock(d, dropout=dropout, prenorm=prenorm)
            for _ in range(layers)
        ])
        
        self.pool_virtual = pool_virtual
        
        # Head input dim depends on whether we pool virtual nodes
        if pool_virtual:
            head_in = 3 * d  # atoms_mean + virtual_mean + virtual_max
        else:
            head_in = d  # just atoms_mean
        
        self.head = nn.Sequential(
            nn.Linear(head_in, d),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d, 1)
        )
        
        self.aux = nn.ModuleDict({
            'os': nn.Linear(d, n_os) if n_os > 0 else None,
            'cn': nn.Linear(d, n_cn) if n_cn > 0 else None,
            'geom': nn.Linear(d, n_geom) if n_geom > 0 else None
        })
        self.edrop_p = edrop
        self.use_calibrator, self.calib_positive = use_calibrator, calib_positive
        if use_calibrator:
            self.calib_a_raw = nn.Parameter(torch.tensor(0.0)) if calib_positive else None
            self.calib_a = nn.Parameter(torch.tensor(1.0)) if not calib_positive else None
            self.calib_b = nn.Parameter(torch.tensor(0.0))

    def forward(self, data: VirtualNodeData):
        x = self.embed(data.x)
        ea = self.edge_encoder(data.edge_attr)
        ei = data.edge_index
        
        if self.training and self.edrop_p > 0:
            ei, ea = edrop(ei, ea, self.edrop_p, True)
        
        # Message passing (same for real and virtual nodes)
        for blk in self.blocks:
            x = blk(x, ei, ea, data.batch)
        
        # === Readout ===
        virtual_mask = data.virtual_node_mask
        real_mask = ~virtual_mask
        
        # Pool real atoms
        real_x = x[real_mask]
        real_batch = data.batch[real_mask]
        g_atoms = global_mean_pool(real_x, real_batch)
        B = g_atoms.size(0)
        d = g_atoms.size(1)
        
        if self.pool_virtual and virtual_mask.any():
            # Pool virtual nodes (similar to hyperedge pooling)
            virtual_x = x[virtual_mask]
            virtual_batch = data.batch[virtual_mask]
            
            # Mean and max pooling
            g_virtual_mean = torch.zeros(B, d, device=x.device, dtype=torch.float32)
            g_virtual_max = torch.full((B, d), -1e9, device=x.device, dtype=torch.float32)
            g_virtual_cnt = torch.zeros(B, device=x.device, dtype=torch.float32)
            
            g_virtual_mean.index_add_(0, virtual_batch, virtual_x.float())
            g_virtual_cnt.index_add_(0, virtual_batch, torch.ones(virtual_x.size(0), device=x.device, dtype=torch.float32))
            g_virtual_max = g_virtual_max.scatter_reduce(0, virtual_batch.unsqueeze(-1).expand(-1, d), 
                                                          virtual_x.float(), reduce='amax', include_self=True)
            
            g_virtual_cnt = g_virtual_cnt.clamp_min(1.0).unsqueeze(-1)
            g_virtual_mean = g_virtual_mean / g_virtual_cnt
            g_virtual_max = torch.where(g_virtual_max < -1e8, torch.zeros_like(g_virtual_max), g_virtual_max)
            
            g_final = torch.cat([g_atoms, g_virtual_mean.to(g_atoms.dtype), g_virtual_max.to(g_atoms.dtype)], dim=1)
        else:
            g_final = g_atoms
        
        yhat = self.head(g_final).squeeze(-1)
        
        if self.use_calibrator:
            a = (F.softplus(self.calib_a_raw) + 1e-6) if self.calib_positive else self.calib_a
            yhat = a * yhat + self.calib_b
        
        aux_out = {}
        for k, layer in self.aux.items():
            if layer is not None:
                aux_out[k] = layer(g_atoms)
        
        return yhat, aux_out


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ============================================================
# Evaluation (adapted for VirtualNodeData)
# ============================================================

@torch.no_grad()
def evaluate_c(model, loader, device, use_amp=False):
    model.eval()
    ys, yh = [], []
    for data in loader:
        data = data.to(device)
        with autocast('cuda', enabled=use_amp):
            y_hat, _ = model(data)
        ys.append(data.y.view(-1))
        yh.append(y_hat.float().view(-1))
    
    if not ys:
        return {'MAE': float('nan'), 'RMSE': float('nan'), 'Spearman': float('nan'), 'R2': float('nan')}
    
    y = torch.cat(ys).cpu().numpy()
    yhat = torch.cat(yh).cpu().numpy()
    mask = np.isfinite(y) & np.isfinite(yhat)
    if mask.sum() == 0:
        return {'MAE': float('nan'), 'RMSE': float('nan'), 'Spearman': float('nan'), 'R2': float('nan')}
    y, yhat = y[mask], yhat[mask]
    
    mae = float(np.mean(np.abs(y - yhat)))
    rmse = float(np.sqrt(np.mean((y - yhat)**2)))
    
    def _pearson(x, z):
        dx = x - x.mean()
        dz = z - z.mean()
        return float(np.sum(dx*dz) / (np.sqrt(np.sum(dx**2)) * np.sqrt(np.sum(dz**2)) + 1e-9))
    
    rho = _pearson(np.argsort(np.argsort(y)), np.argsort(np.argsort(yhat)))
    sse = np.sum((y - yhat)**2)
    sst = np.sum((y - y.mean())**2)
    r2 = 1.0 - sse/sst if sst > 1e-9 else 0.0
    
    return {'MAE': mae, 'RMSE': rmse, 'Spearman': rho, 'R2': r2}


# ============================================================
# Main Training Loop
# ============================================================

def main():
    ap = argparse.ArgumentParser(description="LF-GNN Option C: Virtual Nodes")
    ap.add_argument('--train', required=True)
    ap.add_argument('--val', required=True)
    ap.add_argument('--test', required=True)
    ap.add_argument('--batch_size', type=int, default=64)
    ap.add_argument('--layers', type=int, default=6)
    ap.add_argument('--hidden', type=int, default=128)
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--weight_decay', type=float, default=1e-2)
    ap.add_argument('--aux_weight', type=float, default=0.2)
    ap.add_argument('--no_dative', action='store_true')
    ap.add_argument('--no_site', action='store_true')
    ap.add_argument('--save_dir', default='runs/lf_gnn_option_c')
    ap.add_argument('--dropout', type=float, default=0.1)
    ap.add_argument('--edrop', type=float, default=0.0)
    ap.add_argument('--prenorm', action='store_true')
    ap.add_argument('--target_scale', action='store_true')
    ap.add_argument('--early_stop', action='store_true')
    ap.add_argument('--ema_decay', type=float, default=0.995)
    ap.add_argument('--ema_eval', action='store_true')
    ap.add_argument('--use_calibrator', action='store_true')
    ap.add_argument('--calib_positive', action='store_true')
    ap.add_argument('--calib_lr_mult', type=float, default=0.2)
    ap.add_argument('--calib_reg', type=float, default=0.0)
    ap.add_argument('--seed', type=int, default=1234)
    ap.add_argument('--num_workers', type=int, default=4)
    ap.add_argument('--amp', action='store_true')
    ap.add_argument('--compile', action='store_true')
    ap.add_argument('--grad_accum', type=int, default=1)
    # No-op args for HPO compatibility (C has no traditional hyperedges)
    ap.add_argument('--hedrop', type=float, default=0.0, help="(ignored in Option C)")
    ap.add_argument('--pool_mode', default='concat', help="(ignored)")
    ap.add_argument('--angle_ohe', action='store_true', help="(ignored)")
    # Option C specific
    ap.add_argument('--no_pool_virtual', action='store_true', help="Don't pool virtual nodes")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    cfg = BuildConfig(include_metal_dative=(not args.no_dative), include_site_hyperedges=(not args.no_site))
    
    print("Loading datasets...")
    ds_tr = TrexVirtualNodeDataset(args.train, cfg)
    ds_va = TrexVirtualNodeDataset(args.val, cfg)
    ds_te = TrexVirtualNodeDataset(args.test, cfg)
    
    ys = [float(r['y']) for r in ds_tr.rows if r.get('y') is not None]
    y_mean, y_std = np.mean(ys), np.std(ys) + 1e-8

    tr_ldr = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.num_workers, pin_memory=True,
                        persistent_workers=(args.num_workers > 0))
    va_ldr = DataLoader(ds_va, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True,
                        persistent_workers=(args.num_workers > 0))
    te_ldr = DataLoader(ds_te, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True,
                        persistent_workers=(args.num_workers > 0))

    n_aux = {k: len(v) for k, v in ds_tr.aux_maps.items()}
    model = AtomHyperNetC(
        ds_tr[0].x.size(1),
        d=args.hidden,
        layers=args.layers,
        n_os=n_aux['os'],
        n_cn=n_aux['cn'],
        n_geom=n_aux['geom'],
        dropout=args.dropout,
        edrop=args.edrop,
        prenorm=args.prenorm,
        pool_virtual=(not args.no_pool_virtual),
        use_calibrator=args.use_calibrator,
        calib_positive=args.calib_positive,
    )
    
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(dev)
    
    if args.compile and hasattr(torch, 'compile'):
        print("Compiling model with torch.compile...")
        model = torch.compile(model, mode='reduce-overhead')
    
    y_mu = torch.tensor(y_mean, device=dev, dtype=torch.float32)
    y_sd = torch.tensor(y_std, device=dev, dtype=torch.float32)

    ema = {k: v.detach().clone() for k, v in model.state_dict().items()} if args.ema_decay > 0 else None
    
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = GradScaler('cuda', enabled=args.amp)

    os.makedirs(args.save_dir, exist_ok=True)
    best_mae = 1e9
    best_val = {'MAE': 1e9, 'RMSE': 1e9, 'Spearman': 0.0, 'R2': 0.0}
    patience = 20
    bad_epochs = 0
    
    total_params = count_parameters(model)
    print(f"[Option C: Virtual Nodes] Training on {dev}")
    print(f"Total Parameters: {total_params:,}")
    print(f"Pool virtual nodes: {not args.no_pool_virtual}")
    print(f"Train: {len(ds_tr)}, Val: {len(ds_va)}, Test: {len(ds_te)}")
    print(f"AMP: {args.amp}, Workers: {args.num_workers}, Batch: {args.batch_size}")
    
    for ep in range(1, args.epochs + 1):
        model.train()
        it = tqdm(tr_ldr, desc=f"Ep {ep}", leave=False) if tqdm else tr_ldr
        loss_sum = 0.0
        opt.zero_grad()
        
        for step, data in enumerate(it):
            data = data.to(dev, non_blocking=True)
            
            with autocast('cuda', enabled=args.amp):
                yh, aux = model(data)
                
                if args.target_scale:
                    loss = F.smooth_l1_loss((yh - y_mu) / y_sd, (data.y - y_mu) / y_sd, beta=0.1)
                else:
                    loss = F.smooth_l1_loss(yh, data.y, beta=0.05)
                
                for k, pred in aux.items():
                    tgt = getattr(data, k).view(-1)
                    mask = tgt >= 0
                    if mask.any():
                        loss += args.aux_weight * F.cross_entropy(pred[mask], tgt[mask])
                
                loss = loss / args.grad_accum
            
            # NaN guard: skip corrupted batches instead of poisoning weights
            if not torch.isfinite(loss):
                opt.zero_grad()
                continue
            
            scaler.scale(loss).backward()
            
            if (step + 1) % args.grad_accum == 0:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
                if ema:
                    _ema_update(model, ema, args.ema_decay)
            
            loss_sum += loss.item() * args.grad_accum
        
        if args.ema_eval and ema:
            bak = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema, strict=False)
            val = evaluate_c(model, va_ldr, dev, use_amp=args.amp)
            model.load_state_dict(bak, strict=False)
        else:
            val = evaluate_c(model, va_ldr, dev, use_amp=args.amp)

        print(f"Ep {ep:03d} | Loss {loss_sum/len(tr_ldr):.4f} | Val MAE {val['MAE']:.4f} "
              f"RMSE {val['RMSE']:.4f} ρ={val['Spearman']:.3f} R²={val['R2']:.3f}")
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
    
    test_results = evaluate_c(model, te_ldr, dev, use_amp=args.amp)
    print("Test:", test_results)
    
    with open(os.path.join(args.save_dir, 'report.json'), 'w') as f:
        json.dump({
            'best_val': {k: float(v) for k, v in best_val.items()},
            'test': {k: float(v) for k, v in test_results.items()},
            'total_params': total_params,
            'option': 'C_virtual_nodes',
        }, f, indent=2)


if __name__ == '__main__':
    main()
