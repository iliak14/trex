# trex/canon_full.py
from __future__ import annotations

from collections.abc import Iterable

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as rdMD

from .graph_hash import hash_mol
from .model import LigandPayload, MapSite, TrexFull
from .smiles_map_utils import remap_indices_from_smiles

# ---------------- helpers: site collection & simple stats ----------------


def _collect_sites_by_lig(
    pairs: list[tuple[MapSite, MapSite]],
    singles: list[MapSite],
) -> dict[int, list[tuple[int, ...]]]:
    """
    Build a map: lig_index -> list of (sorted, deduped) atom-tuples representing unique sites.
    """
    per_lig: dict[int, set[tuple[int, ...]]] = {}

    def add_site(s: MapSite):
        per_lig.setdefault(s.lig, set()).add(tuple(sorted(set(s.atoms))))

    for a, b in pairs:
        add_site(a)
        add_site(b)
    for s in singles:
        add_site(s)
    return {k: [t for t in v if t] for k, v in per_lig.items()}


def _coordination_number(pairs: list[tuple[MapSite, MapSite]], singles: list[MapSite]) -> int:
    """Number of unique sites (across all ligands)."""
    sites = set()
    for a, b in pairs:
        sites.add((a.lig, tuple(a.atoms)))
        sites.add((b.lig, tuple(b.atoms)))
    for s in singles:
        sites.add((s.lig, tuple(s.atoms)))
    return len(sites)


def _denticity_for_lig(lig: int, sites_by_lig: dict[int, list[tuple[int, ...]]]) -> int:
    return len(sites_by_lig.get(lig, []))


def _max_hapticity_for_lig(lig: int, sites_by_lig: dict[int, list[tuple[int, ...]]]) -> int:
    sites = sites_by_lig.get(lig, [])
    return max((len(s) for s in sites), default=0)


def _hash_from_smiles(smi: str) -> str:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return f"TXT:{smi}"
    try:
        return hash_mol(m, include_hs=True, charge_agnostic=True)
    except Exception:
        return f"TXT:{smi}"


# ---------------- helpers: SMILES canonicalization + per-ligand remaps ----------------


def _remap_atoms_for_ligand(
    payload: LigandPayload,
    needed_indices_1b: Iterable[int],
) -> tuple[LigandPayload, dict[int, int]]:
    """
    If payload.kind == 'SMILES', canonicalize the SMILES and remap the *subset*
    of indices we actually need (1-based -> 1-based). Return:
        - new LigandPayload(kind='SMILES', text=<canonical smiles>)
        - mapping dict old_1b -> new_1b (only for provided indices)

    For non-SMILES ligands: returns payload unchanged and an empty mapping.
    """
    if payload.kind != "SMILES":
        return payload, {}

    smi_in = payload.text
    need_0b = sorted({i - 1 for i in needed_indices_1b if i >= 1})
    try:
        can_smi, mapped_0b = remap_indices_from_smiles(smi_in, need_0b, mode="smiles")
    except Exception:
        # On failure, keep input unchanged, identity mapping for provided indices
        return payload, {i: i for i in needed_indices_1b}

    remap_1b = {
        old1b: (new0b + 1)
        for old1b, new0b in zip([i + 1 for i in need_0b], mapped_0b, strict=False)
    }
    return LigandPayload(kind="SMILES", text=can_smi), remap_1b


def _apply_within_ligand_remap(
    pairs: list[tuple[MapSite, MapSite]],
    singles: list[MapSite],
    per_lig_remap: dict[int, dict[int, int]],
) -> tuple[list[tuple[MapSite, MapSite]], list[MapSite]]:
    """
    Apply per-ligand (1-based) remaps to every site atom list.
    """

    def remap_site(s: MapSite) -> MapSite:
        mp = per_lig_remap.get(s.lig, {})
        if not mp:
            return s
        atoms_new = sorted({mp.get(a, a) for a in s.atoms})
        return MapSite(lig=s.lig, atoms=atoms_new)

    out_pairs = []
    for a, b in pairs:
        aa, bb = remap_site(a), remap_site(b)
        a2, b2 = (aa, bb) if (aa.lig, aa.atoms) <= (bb.lig, bb.atoms) else (bb, aa)
        out_pairs.append((a2, b2))

    out_singles = [remap_site(s) for s in singles]
    return out_pairs, out_singles


def _remap_lig_indices(
    pairs: list[tuple[MapSite, MapSite]],
    singles: list[MapSite],
    order_map: dict[int, int],
) -> tuple[list[tuple[MapSite, MapSite]], list[MapSite]]:
    def relabel(s: MapSite) -> MapSite:
        return MapSite(lig=order_map[s.lig], atoms=list(s.atoms))

    pairs2: list[tuple[MapSite, MapSite]] = []
    for a, b in pairs:
        aa, bb = relabel(a), relabel(b)
        a2, b2 = (aa, bb) if (aa.lig, aa.atoms) <= (bb.lig, bb.atoms) else (bb, aa)
        pairs2.append((a2, b2))
    singles2 = [relabel(s) for s in singles]
    pairs2.sort(key=lambda ab: ((ab[0].lig, ab[0].atoms), (ab[1].lig, ab[1].atoms)))
    singles2.sort(key=lambda s: (s.lig, s.atoms))
    return pairs2, singles2


# ---------------- mass metrics (coord atoms + full ligand) ----------------


def _written_order_to_rdidx(smi: str) -> list[int]:
    """
    Return a list `pos -> rd_idx` mapping SMILES writing order (0-based) to RDKit atom index.
    Round-trip with atom-map numbers equal to RD indices; fallback to canonical ranks.
    """
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return []
    m2 = Chem.Mol(m)
    for a in m2.GetAtoms():
        a.SetAtomMapNum(a.GetIdx() + 1)
    s = Chem.MolToSmiles(m2, canonical=True, isomericSmiles=True)
    import re

    ids = [int(x) - 1 for x in re.findall(r":(\d+)\]", s)]
    if not ids and m2.GetNumAtoms() == 1:
        return [0]
    if len(ids) != m2.GetNumAtoms():
        ranks = Chem.CanonicalRankAtoms(m)
        order = sorted(range(m.GetNumAtoms()), key=lambda i: (ranks[i], i))
        return order
    return ids


def _coord_mass_for_ligand_smi(smi: str, site_positions_1b: Iterable[int]) -> float:
    """Sum of average atomic weights for the unique coordinating atoms."""
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return 0.0
    pos_to_rd = _written_order_to_rdidx(smi)  # 0-based pos -> rd_idx
    pt = Chem.GetPeriodicTable()
    rd_ids = set()
    for p1 in set(site_positions_1b):
        p0 = p1 - 1
        if 0 <= p0 < len(pos_to_rd):
            rd_ids.add(pos_to_rd[p0])
    mass = 0.0
    for rid in rd_ids:
        z = m.GetAtomWithIdx(rid).GetAtomicNum()
        mass += pt.GetAtomicWeight(z)
    return float(mass)


def _lig_exact_mass_from_smi(smi: str) -> float:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return 0.0
    mh = Chem.AddHs(Chem.Mol(m), addCoords=False)
    try:
        return float(rdMD.CalcExactMolWt(mh))
    except Exception:
        return 0.0


# ---------------- geometry policy ----------------


def _validated_geometry(pairs: list[tuple[MapSite, MapSite]], singles: list[MapSite]) -> str | None:
    """
    Policy: Only emit 'O' (octahedral) if CN == 6. Otherwise, return None.
    This prevents, e.g., CN=3 being labeled 'O'.
    """
    cn = _coordination_number(pairs, singles)
    if cn == 6:
        # Optional stricter check: exactly 3 trans pairs
        # if len(pairs) == 3: return "O"
        return "O"
    return None


# ---------------- main canonicalizer ----------------


def canonicalize_full(t: TrexFull) -> TrexFull:
    """
    Canonicalize a T-REX Full object:
      1) Per-SMILES ligand canonicalization + remap site indices to the new writing order.
      2) Recompute sites; rank ligands by:
           denticity ↓, max hapticity ↓, coordinating-atom mass ↓, ligand mass ↓, WL hash
      3) Remap ligand indices accordingly.
      4) Minimize the MAP over identical ligands (smaller ligand indices get lexicographically
         smaller usages). Then apply a FULL mapping (identity+perm) to pairs/singles.
      5) Geometry validation: only keep/emit 'O' when CN==6; else omit G.
    """
    # collect sites from the input (which indices to remap)
    # sites_by_lig_input = _collect_sites_by_lig(t.pairs, t.singles)

    # per-ligand canonicalization + within-ligand atom-index remap
    new_payloads: list[LigandPayload] = list(t.ligands)
    per_lig_remap: dict[int, dict[int, int]] = {}

    need_by_lig: dict[int, set[int]] = {}
    for a, b in t.pairs:
        need_by_lig.setdefault(a.lig, set()).update(a.atoms)
        need_by_lig.setdefault(b.lig, set()).update(b.atoms)
    for s in t.singles:
        need_by_lig.setdefault(s.lig, set()).update(s.atoms)

    for lig_idx, payload in enumerate(t.ligands, start=1):
        needed = need_by_lig.get(lig_idx, set())
        new_pl, idx_map_1b = _remap_atoms_for_ligand(payload, needed)
        new_payloads[lig_idx - 1] = new_pl
        per_lig_remap[lig_idx] = idx_map_1b

    pairs1, singles1 = _apply_within_ligand_remap(t.pairs, t.singles, per_lig_remap)

    # recompute sites (canonical SMILES positions)
    sites_by_lig = _collect_sites_by_lig(pairs1, singles1)

    # ligand-level metrics
    coord_mass_by_lig: dict[int, float] = {}
    lig_mass_by_lig: dict[int, float] = {}
    hash_by_lig: dict[int, str] = {}

    for lig_idx, pl in enumerate(new_payloads, start=1):
        if pl.kind == "SMILES":
            smi = pl.text
            site_positions = sorted({pos for site in sites_by_lig.get(lig_idx, []) for pos in site})
            coord_mass_by_lig[lig_idx] = _coord_mass_for_ligand_smi(smi, site_positions)
            lig_mass_by_lig[lig_idx] = _lig_exact_mass_from_smi(smi)
            hash_by_lig[lig_idx] = _hash_from_smiles(smi)
        else:
            coord_mass_by_lig[lig_idx] = 0.0
            lig_mass_by_lig[lig_idx] = 0.0
            hash_by_lig[lig_idx] = f"TXT:{pl.text}"

    def _key(lig_idx: int) -> tuple[int, int, float, float, str]:
        dent = _denticity_for_lig(lig_idx, sites_by_lig)
        hap = _max_hapticity_for_lig(lig_idx, sites_by_lig)
        cmw = coord_mass_by_lig.get(lig_idx, 0.0)
        lmw = lig_mass_by_lig.get(lig_idx, 0.0)
        h = hash_by_lig.get(lig_idx, "")
        return (-dent, -hap, -cmw, -lmw, h)

    order = sorted(range(1, len(new_payloads) + 1), key=_key)
    order_map = {old: i + 1 for i, old in enumerate(order)}

    # reorder payloads and remap ligand indices in MAP
    payloads2 = [new_payloads[old - 1] for old in order]
    pairs2, singles2 = _remap_lig_indices(pairs1, singles1, order_map)

    # ---------- identical-ligand minimization ----------
    from collections import defaultdict

    classes: dict[tuple[str, str], list[int]] = defaultdict(list)
    for i, pl in enumerate(payloads2, start=1):
        classes[(pl.kind, pl.text)].append(i)

    perm: dict[int, int] = {}
    for _, ligs in classes.items():
        if len(ligs) < 2:
            continue
        target_slots = sorted(ligs)  # smallest indices we want to occupy

        # usage signature per ligand (pairs first, then singles)
        usage: dict[int, list[tuple]] = {li: [] for li in ligs}
        for a, b in pairs2:
            if a.lig in usage:
                usage[a.lig].append((0, b.lig, tuple(b.atoms), tuple(a.atoms)))
            if b.lig in usage:
                usage[b.lig].append((0, a.lig, tuple(a.atoms), tuple(b.atoms)))
        for s in singles2:
            if s.lig in usage:
                usage[s.lig].append((1, float("inf"), (), tuple(s.atoms)))

        ranked = sorted(
            ((tuple(sorted(v)), li) for li, v in usage.items()), key=lambda x: (x[0], x[1])
        )
        for tgt_idx, (_, old_li) in zip(target_slots, ranked, strict=False):
            perm[old_li] = tgt_idx

    if perm:
        n = len(payloads2)
        # full identity map + perm (so every key is present)
        full_map: dict[int, int] = {i: i for i in range(1, n + 1)}
        full_map.update(perm)

        # remap payload array
        payloads3: list[LigandPayload] = [None] * n  # type: ignore
        for old_i in range(1, n + 1):
            new_i = full_map[old_i]
            payloads3[new_i - 1] = payloads2[old_i - 1]

        # remap pairs/singles using the FULL map and stably sort
        pairs3, singles3 = _remap_lig_indices(pairs2, singles2, full_map)

        # normalize pair ordering within tuple and across list
        norm_pairs = []
        for a, b in pairs3:
            aa, bb = (a, b) if (a.lig, a.atoms) <= (b.lig, b.atoms) else (b, a)
            norm_pairs.append((aa, bb))
        norm_pairs.sort(key=lambda ab: ((ab[0].lig, ab[0].atoms), (ab[1].lig, ab[1].atoms)))
        singles3.sort(key=lambda s: (s.lig, s.atoms))
    else:
        payloads3, pairs3, singles3 = payloads2, pairs2, singles2
    # ---------- end identical-ligand minimization ----------

    # geometry validation (emit only 'O' when CN==6)
    G2 = _validated_geometry(pairs3, singles3)

    return TrexFull(
        metal=t.metal,
        ox=t.ox,
        spin=t.spin,
        ligands=payloads3,
        pairs=pairs3,
        singles=singles3,
        G=G2,
        X=t.X,
    )


# Pretty printer
def pretty_trex_full(t: TrexFull) -> str:
    """
    Pretty-print a TrexFull with bracketed haptic sites.
    - Pairs are shown as (A, B)
    - Multi-atom sites use brackets: lig:[i,j,k]
    - Single-atom sites: lig:i
    - Empty sites (shouldn't occur): lig
    - Geometry 'G' emitted only when CN == 6 (via _validated_geometry)
    """
    lig = ", ".join(f"{p.kind}:{p.text}" for p in t.ligands)

    def _site(s: MapSite) -> str:
        if not s.atoms:
            return f"{s.lig}"
        if len(s.atoms) == 1:
            return f"{s.lig}:{s.atoms[0]}"
        return f"{s.lig}:[{','.join(str(x) for x in s.atoms)}]"

    pairs = ", ".join(f"({_site(a)}, {_site(b)})" for a, b in t.pairs)
    singles = ", ".join(_site(s) for s in t.singles)

    # geometry policy (only 'O' when CN == 6)
    Gout = _validated_geometry(t.pairs, t.singles)

    ox = f"+{t.ox}" if t.ox > 0 else str(t.ox)
    tail = []
    if Gout:
        tail.append(f"G:{Gout}")
    if t.X:
        tail.append(f"X:{t.X}")
    tail_s = f" | {' | '.join(tail)}" if tail else ""

    # MAP section keeps ';' separator even if singles is empty
    return (
        f"{t.metal}{{{ox}{'' if t.spin is None else f',S={t.spin}'}}} | "
        f"L=[ {lig} ] | "
        f"MAP:{{ {pairs}{'' if not singles else ('; ' if pairs else '') + singles} }}{tail_s}"
    )
