# trex/canon.py
from __future__ import annotations

from collections import Counter

from rdkit import Chem

from .graph_hash import hash_mol
from .model import TrexMin
from .registry import Registry

# ----------------------------- utilities -----------------------------


def infer_denticities(t: TrexMin) -> dict[int, int]:
    """
    Infer denticity for each ligand (1-based index) from the MAP.
    - Count appearances in pairs (each appearance = one site).
    - Count singles with multiplicity (do NOT deduplicate).
    """
    c: Counter[int] = Counter()
    for i, j in t.pairs:
        c[i] += 1
        c[j] += 1
    for i in t.singles:
        c[i] += 1
    # ensure every ligand gets a value (0 if completely unused — parser should prevent this)
    for idx in range(1, len(t.ligands) + 1):
        c[idx] += 0
    return dict(c)


def _tiebreak_hash_for_idx(t: TrexMin, reg: Registry, idx: int) -> str:
    """
    Return a stable structural tiebreaker for ligand at 1-based index `idx`.

    Preference order:
      1) If converter supplied t.lig_hashes → use that (fast, exact).
      2) If token exists in registry and has SMILES → WL hash from registry SMILES
         (include Hs, ignore formal charge).
      3) Fallback to the token string itself (e.g., a formula for hand-crafted inputs).
    """
    if getattr(t, "lig_hashes", None):
        return t.lig_hashes[idx - 1]

    token = t.ligands[idx - 1]
    try:
        lig = reg.get(token)
    except Exception:
        lig = None

    smi = getattr(lig, "smiles", None) if lig else None
    if smi:
        m = Chem.MolFromSmiles(smi)
        if m is not None:
            try:
                return hash_mol(m, include_hs=True, charge_agnostic=True)
            except Exception:
                pass

    # Last resort: token itself (stable but not structural)
    return token


def _build_new_order(t: TrexMin, reg: Registry) -> list[int]:
    """
    Compute canonical ligand order as a list of 1-based indices.

    Rule (minimal + robust):
      1) Primary: denticity descending.
      2) Final tiebreaker: WL graph hash (include Hs, ignore formal charge).

    (If you later want to re-introduce charge/MW as secondary keys,
     add them between #1 and #2.)
    """
    D = infer_denticities(t)

    def key(i: int) -> tuple[int, str]:
        # i is 1-based
        tb = _tiebreak_hash_for_idx(t, reg, i)
        return (-D[i], tb)

    return sorted(range(1, len(t.ligands) + 1), key=key)


def _remap_pairs(pairs: list[tuple[int, int]], index_map: dict[int, int]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for a, b in pairs:
        na = index_map[a]
        nb = index_map[b]
        if na == nb:
            # A trans pair within the same ligand is out of scope; keep but normalized.
            pair = (na, nb)
        else:
            pair = (na, nb) if na < nb else (nb, na)
        out.append(pair)
    # sort & dedupe to be safe
    out = sorted(set(out))
    return out


def _remap_singles(singles: list[int], index_map: dict[int, int]) -> list[int]:
    # preserve multiplicities, sort ascending
    mapped = [index_map[i] for i in singles]
    mapped.sort()
    return mapped


# ----------------------------- public API -----------------------------


def canonicalize_min(t: TrexMin, reg: Registry) -> TrexMin:
    """
    Return a canonicalized copy of `t`:
      - reorders ligands using denticity + graph-hash tiebreaker,
      - renumbers and normalizes MAP (pairs/singles),
      - preserves header (metal/ox/spin) and G,
      - carries `lig_hashes` if present.

    Idempotent: applying twice yields the same result.
    """
    if not t.ligands:
        # Degenerate, but handle gracefully
        return t

    old_to_new_order = _build_new_order(t, reg)
    # old_to_new_order is a list of 1-based old indices in new order.
    # Build maps:
    new_index_of: dict[int, int] = {}
    for new_pos, old_idx in enumerate(old_to_new_order, start=1):
        new_index_of[old_idx] = new_pos

    # Reorder ligands
    new_ligands = [t.ligands[old_idx - 1] for old_idx in old_to_new_order]

    # Reorder hashes if present
    if getattr(t, "lig_hashes", None):
        new_hashes = [t.lig_hashes[old_idx - 1] for old_idx in old_to_new_order]
    else:
        new_hashes = None

    # Remap MAP
    new_pairs = _remap_pairs(t.pairs, new_index_of)
    new_singles = _remap_singles(t.singles, new_index_of)

    # Build result
    t_out = TrexMin(
        metal=t.metal,
        ox=t.ox,
        spin=t.spin,
        ligands=new_ligands,
        pairs=new_pairs,
        singles=new_singles,
        G=t.G,
        lig_hashes=new_hashes,
    )
    return t_out
