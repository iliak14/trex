#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LF-GNN: DeepSets-Style Hyperedge Processing

Architecture:
- 1 shared site encoder (φ_site): for both A and B roles
- 1 metal encoder (φ_M): separate for metal
- Type + angle embeddings (same as original)
- Decoder ρ: transforms aggregated representation
- Direct H→head pathway preserved (this is what matters!)

Options:
- --all_site_he: include all M-L 1-body site hyperedges (not just haptic)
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

from hyper_LF_GNN_v3_fast import (
    HyperData, trex_to_hyperdata, BuildConfig, TrexJSONLDataset,
    evaluate, _ema_update, edrop, hedrop, EdgeEncoder, MLP,
    NUM_ANGLE_CLASSES
)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True


# ============================================================
# Option B: DeepSets Hyperedge Module
# ============================================================

class HyperDeepSets(nn.Module):
    """
    DeepSets-style hyperedge processing with A/B permutation invariance.
    
    Core idea: Replace attention with role-specific encoders + sum aggregation.
    Sites A and B use a SHARED encoder (phi_site) so that swapping which site
    is labeled A vs B produces the same hyperedge representation. Metal uses
    its own encoder (phi_M) since it plays a distinct role.
    
    H = ρ( φ_site(x_A) + φ_M(x_M) + φ_site(x_B) + type_emb + angle_emb )
    
    A/B invariance proof: since φ_site is shared and aggregation is summation,
    swapping the A and B atom sets yields the same H_sum.
    """
    
    def __init__(self, d: int, num_types: int = 3, num_angle_classes: int = NUM_ANGLE_CLASSES,
                 phi_hidden: int = None, use_residual_h: bool = True):
        super().__init__()
        self.d = d
        self.use_residual_h = use_residual_h
        
        # Smaller hidden dim for phi (bottleneck)
        if phi_hidden is None:
            phi_hidden = d // 2
        
        # Shared site encoder for A and B (ensures A/B permutation invariance)
        self.phi_site = nn.Sequential(
            nn.Linear(d, phi_hidden), nn.ReLU(), nn.Linear(phi_hidden, d)
        )
        # Separate metal encoder (metal is always distinguishable)
        self.phi_M = nn.Sequential(
            nn.Linear(d, phi_hidden), nn.ReLU(), nn.Linear(phi_hidden, d)
        )
        
        # Embeddings for hyperedge type and angle class
        self.type_emb = nn.Embedding(num_types, d)
        self.angle_emb = nn.Embedding(num_angle_classes, d)
        
        # Decoder ρ: transforms aggregated sum to final hyperedge representation
        self.rho = nn.Sequential(
            nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d)
        )
        
        # Optional: combine with previous H for residual connection
        if use_residual_h:
            self.H_combine = nn.Sequential(
                nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, d)
            )
        
        # Node update: project H to messages, then GRU update
        self.to_node = nn.Sequential(
            nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d)
        )
        self.n_upd = nn.GRUCell(d, d)
        
        # Layer norm for stability
        self.ln_h = nn.LayerNorm(d)
    
    def forward(self, x, he_index, he_type, he_role, he_angle_class=None, H_prev=None):
        """
        Args:
            x: Node features [N, d]
            he_index: [2, E] where E is total node-hyperedge memberships
                      he_index[0] = node indices, he_index[1] = hyperedge indices
            he_type: [H] hyperedge types (trans=0, cis=1, site=2)
            he_role: [E] role of each node in its hyperedge (A=0, M=1, B=2)
            he_angle_class: [H] discretized angle class
            H_prev: Previous hyperedge states [H, d] (for residual)
            
        Returns:
            x_new: Updated node features [N, d]
            H_new: New hyperedge states [H, d]
        """
        if he_index.numel() == 0 or he_type.numel() == 0:
            empty_H = torch.zeros((0, x.size(1)), device=x.device, dtype=x.dtype)
            return (x, empty_H) if H_prev is None else (x, H_prev)
        
        node_ids, he_ids = he_index[0], he_index[1]
        num_hyperedges = he_type.size(0)
        d = x.size(1)
        dev = x.device
        
        # Role masks
        rA = (he_role == 0)  # Site A
        rM = (he_role == 1)  # Metal
        rB = (he_role == 2)  # Site B
        
        # === DeepSets aggregation (A/B invariant) ===
        # Sites A and B use the same encoder; metal has its own.
        # Since phi_site is shared and we sum, f(A,M,B) = f(B,M,A).
        
        # Initialize accumulator (always float32 for numerical stability)
        H_sum = torch.zeros(num_hyperedges, d, device=dev, dtype=torch.float32)
        
        # φ_site: encode and aggregate site A nodes
        if rA.any():
            encoded_A = self.phi_site(x[node_ids[rA]])
            # Cast to float32 for index_add (AMP produces half, index_add needs matching types)
            H_sum = H_sum.index_add(0, he_ids[rA], encoded_A.float())
        
        # φ_M: encode and aggregate metal nodes
        if rM.any():
            encoded_M = self.phi_M(x[node_ids[rM]])
            H_sum = H_sum.index_add(0, he_ids[rM], encoded_M.float())
        
        # φ_site: encode and aggregate site B nodes (SAME encoder as A)
        if rB.any():
            encoded_B = self.phi_site(x[node_ids[rB]])
            H_sum = H_sum.index_add(0, he_ids[rB], encoded_B.float())
        
        # Add type and angle embeddings (cast to float32 as well)
        type_enc = self.type_emb(torch.clamp(he_type, max=2)).float()
        if he_angle_class is not None:
            angle_enc = self.angle_emb(torch.clamp(he_angle_class, max=NUM_ANGLE_CLASSES-1)).float()
        else:
            angle_enc = torch.zeros(num_hyperedges, d, device=dev, dtype=torch.float32)
        
        H_sum = H_sum + type_enc + angle_enc
        
        # Apply decoder ρ
        H_new = self.rho(H_sum)
        
        # Optional: residual connection with previous H
        if self.use_residual_h and H_prev is not None and H_prev.numel() > 0:
            H_new = self.H_combine(torch.cat([H_prev, H_new], dim=-1))
        
        # Layer norm for stability
        H_new = self.ln_h(H_new)
        
        # === Node update ===
        # Generate messages from hyperedge states
        msg = self.to_node(H_new)
        
        # Scatter messages to nodes (average over hyperedges a node belongs to)
        n_msg = torch.zeros(x.size(0), d, device=dev, dtype=torch.float32)
        n_cnt = torch.zeros(x.size(0), 1, device=dev, dtype=torch.float32)
        
        # All roles receive the same message from their hyperedge
        n_msg.index_add_(0, node_ids, msg[he_ids].float())
        n_cnt.index_add_(0, node_ids, torch.ones(node_ids.size(0), 1, device=dev, dtype=torch.float32))
        n_cnt.clamp_min_(1.0)
        n_msg_avg = n_msg / n_cnt
        
        # GRU in float32 always — sigmoid/tanh overflow in float16 is the #1 NaN source
        with torch.cuda.amp.autocast(enabled=False):
            x_new = self.n_upd(n_msg_avg, x.float())
        
        return x_new.to(x.dtype), H_new


class HyperDeepSetsSimple(nn.Module):
    """
    Even simpler DeepSets: single shared φ with role embedding.
    A/B invariant: sites A and B share the same role embedding (role 0=site, 1=metal).
    
    H = ρ( Σ φ(x + role_emb) + type_emb + angle_emb )
    
    Parameters: ~100K per layer (88% reduction)
    """
    
    def __init__(self, d: int, num_types: int = 3, num_angle_classes: int = NUM_ANGLE_CLASSES):
        super().__init__()
        self.d = d
        
        # 2 role embeddings: site=0, metal=1 (A and B both map to site)
        self.role_emb = nn.Embedding(2, d)
        self.phi = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d))
        
        # Type + angle embeddings
        self.type_emb = nn.Embedding(num_types, d)
        self.angle_emb = nn.Embedding(num_angle_classes, d)
        
        # Decoder
        self.rho = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d))
        
        # Node update
        self.to_node = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d))
        self.n_upd = nn.GRUCell(d, d)
        self.ln_h = nn.LayerNorm(d)
    
    def forward(self, x, he_index, he_type, he_role, he_angle_class=None, H_prev=None):
        if he_index.numel() == 0 or he_type.numel() == 0:
            empty_H = torch.zeros((0, x.size(1)), device=x.device, dtype=x.dtype)
            return (x, empty_H) if H_prev is None else (x, H_prev)
        
        node_ids, he_ids = he_index[0], he_index[1]
        num_hyperedges = he_type.size(0)
        d = x.size(1)
        dev = x.device
        
        # Map roles: A(0)→site(0), M(1)→metal(1), B(2)→site(0) for A/B invariance
        role_mapped = torch.where(he_role == 2, torch.zeros_like(he_role), 
                                  torch.where(he_role == 1, torch.ones_like(he_role), he_role))
        role_vec = self.role_emb(role_mapped)
        encoded = self.phi(x[node_ids] + role_vec)
        
        # Sum into hyperedges (use float32 for numerical stability with AMP)
        H_sum = torch.zeros(num_hyperedges, d, device=dev, dtype=torch.float32)
        H_sum = H_sum.index_add(0, he_ids, encoded.float())
        
        # Add type and angle (cast to float32)
        type_enc = self.type_emb(torch.clamp(he_type, max=2)).float()
        angle_enc = self.angle_emb(torch.clamp(he_angle_class, max=NUM_ANGLE_CLASSES-1)).float() if he_angle_class is not None else 0
        H_sum = H_sum + type_enc + angle_enc
        
        # Decode
        H_new = self.ln_h(self.rho(H_sum))
        
        # Residual
        if H_prev is not None and H_prev.numel() > 0:
            H_new = H_prev + H_new
        
        # Node update
        msg = self.to_node(H_new)
        n_msg = torch.zeros(x.size(0), d, device=dev, dtype=torch.float32)
        n_cnt = torch.zeros(x.size(0), 1, device=dev, dtype=torch.float32)
        n_msg.index_add_(0, node_ids, msg[he_ids].float())
        n_cnt.index_add_(0, node_ids, torch.ones(node_ids.size(0), 1, device=dev, dtype=torch.float32))
        n_cnt.clamp_min_(1.0)
        
        # GRU in float32 always — sigmoid/tanh overflow in float16 is the #1 NaN source
        with torch.cuda.amp.autocast(enabled=False):
            x_new = self.n_upd(n_msg / n_cnt, x.float())
        
        return x_new.to(x.dtype), H_new


# ============================================================
# Model with Option B
# ============================================================

class LigandFieldBlockB(nn.Module):
    """LigandFieldBlock using HyperDeepSets."""
    def __init__(self, d, bond_layer, dropout=0.1, prenorm=False, simple=False):
        super().__init__()
        self.bond = bond_layer
        if simple:
            self.hyper = HyperDeepSetsSimple(d, num_types=3)
        else:
            self.hyper = HyperDeepSets(d, num_types=3)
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


class AtomHyperNetB(nn.Module):
    """
    AtomHyperNet using Option B (DeepSets).
    
    Key: Maintains direct H→head pathway (the critical feature from LF-GNN).
    """
    def __init__(self, d_in: int, d: int = 128, layers: int = 6,
                 n_os: int = 0, n_cn: int = 0, n_geom: int = 0,
                 dropout: float = 0.1, edrop: float = 0.0, hedrop_p: float = 0.0,
                 prenorm: bool = False, simple: bool = False,
                 use_calibrator: bool = False, calib_positive: bool = False):
        super().__init__()
        self.embed = nn.Linear(d_in, d)
        self.edge_encoder = EdgeEncoder(d)
        bond = lambda: GINEConv(MLP(d, p=dropout))
        self.blocks = nn.ModuleList([
            LigandFieldBlockB(d, bond(), dropout=dropout, prenorm=prenorm, simple=simple) 
            for _ in range(layers)
        ])
        
        # CRITICAL: Same readout as original LF-GNN
        # This direct H→head pathway is what makes hyperedges useful for dipole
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

        # === CRITICAL: Direct hyperedge readout ===
        # This is what makes LF-GNN work for dipole prediction
        g_atoms = global_mean_pool(x, data.batch)
        B = g_atoms.size(0)
        d = g_atoms.size(1)
        
        if H is not None and H.numel() > 0 and he_i.numel() > 0:
            # Build hyperedge batch assignment
            he_batch = torch.zeros(H.size(0), dtype=torch.long, device=x.device)
            he_batch[he_i[1]] = data.batch[he_i[0]]
            
            H_f32 = H.float()
            g_hyper_sum = torch.zeros(B, d, device=x.device, dtype=torch.float32)
            g_hyper_max = torch.full((B, d), -1e4, device=x.device, dtype=torch.float32)  # float16-safe sentinel
            g_hyper_cnt = torch.zeros(B, device=x.device, dtype=torch.float32)
            
            g_hyper_sum.index_add_(0, he_batch, H_f32)
            g_hyper_cnt.index_add_(0, he_batch, torch.ones(H.size(0), device=x.device, dtype=torch.float32))
            g_hyper_max = g_hyper_max.scatter_reduce(0, he_batch.unsqueeze(-1).expand(-1, d), H_f32, 
                                                      reduce='amax', include_self=True)
            
            g_hyper_cnt = g_hyper_cnt.clamp_min(1.0).unsqueeze(-1)
            g_hyper_mean = g_hyper_sum / g_hyper_cnt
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
            if layer is not None: 
                aux_out[k] = layer(g_atoms)
            
        return yhat, aux_out


def count_parameters(model):
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ============================================================
# Main Training Loop
# ============================================================

def main():
    ap = argparse.ArgumentParser(description="LF-GNN Option B: DeepSets")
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
    ap.add_argument('--save_dir', default='runs/lf_gnn_option_b')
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
    ap.add_argument('--calib_lr_mult', type=float, default=0.2)
    ap.add_argument('--calib_reg', type=float, default=0.0)
    ap.add_argument('--seed', type=int, default=1234)
    ap.add_argument('--num_workers', type=int, default=4)
    ap.add_argument('--amp', action='store_true')
    ap.add_argument('--compile', action='store_true')
    ap.add_argument('--grad_accum', type=int, default=1)
    # No-op args for HPO compatibility
    ap.add_argument('--pool_mode', default='concat', help="(ignored)")
    ap.add_argument('--angle_ohe', action='store_true', help="(ignored)")
    # Option B specific
    ap.add_argument('--simple', action='store_true', help="Use simpler shared-phi variant")
    ap.add_argument('--all_site_he', action='store_true', help="Include all M-L 1-body site hyperedges, not just haptic")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    cfg = BuildConfig(include_metal_dative=(not args.no_dative), include_site_hyperedges=(not args.no_site),
                      include_all_site_hyperedges=args.all_site_he)
    
    print("Loading datasets...")
    ds_tr = TrexJSONLDataset(args.train, cfg)
    ds_va = TrexJSONLDataset(args.val, cfg)
    ds_te = TrexJSONLDataset(args.test, cfg)
    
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
    model = AtomHyperNetB(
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
        simple=args.simple,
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
    variant = "Simple (shared φ)" if args.simple else "Role-specific φ"
    print(f"[Option B: DeepSets - {variant}] Training on {dev}")
    print(f"Total Parameters: {total_params:,}")
    print(f"Train: {len(ds_tr)}, Val: {len(ds_va)}, Test: {len(ds_te)}")
    print(f"AMP: {args.amp}, Workers: {args.num_workers}, Batch: {args.batch_size}")
    print(f"A/B invariant: yes, All site HE: {args.all_site_he}")
    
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
                # Check for NaN gradients before stepping
                grad_norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if torch.isfinite(grad_norm):
                    scaler.step(opt)
                    scaler.update()
                    if ema:
                        _ema_update(model, ema, args.ema_decay)
                else:
                    scaler.update()  # still update scaler scale factor
                opt.zero_grad()
            
            loss_sum += loss.item() * args.grad_accum
        
        if args.ema_eval and ema:
            bak = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema, strict=False)
            val = evaluate(model, va_ldr, dev, use_amp=args.amp)
            model.load_state_dict(bak, strict=False)
        else:
            val = evaluate(model, va_ldr, dev, use_amp=args.amp)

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

    best_ckpt = torch.load(os.path.join(args.save_dir, 'best.pt'), map_location=dev)
    model.load_state_dict(best_ckpt.get('ema') or best_ckpt['model'], strict=False)

    
    test_results = evaluate(model, te_ldr, dev, use_amp=args.amp)
    print("Test:", test_results)
    
    with open(os.path.join(args.save_dir, 'report.json'), 'w') as f:
        json.dump({
            'best_val': {k: float(v) for k, v in best_val.items()},
            'test': {k: float(v) for k, v in test_results.items()},
            'total_params': total_params,
            'option': f'B_deepsets{"_simple" if args.simple else ""}_abinv{"_allsite" if args.all_site_he else ""}',
        }, f, indent=2)


if __name__ == '__main__':
    main()

