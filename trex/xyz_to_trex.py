# trex/xyz_to_trex.py
from __future__ import annotations

from pathlib import Path

from rdkit import Chem
from rdkit.Chem.rdchem import Mol

# --- XYZ → bonded mol (Jensen path) ---
from trex.xyz2mol_tmc import (
    get_basic_mol,  # xyz -> RDKit Mol with bonds & 3D
    get_lig_mol,  # build sanitizable ligand + refine charge
    get_proposed_ligand_charge,  # EHT-based ligand charge guess
)

# --- Use helpers (mapping, hapticity grouping, pretty) ---
from trex.xyz_helper import (
    D_BLOCK_METALS,
    _connected_components_on_atoms,
    _fix_fragment_topology_minimal,
    _noncanonical_smiles_and_order,
    _pick_trans_pairs_greedy_by_centroid,
    _pretty_noncanon_trex,
    _remove_atom_and_get_fragmaps,
    geometry_to_n_trans_pairs,
    _pick_top_k_trans_pairs_by_centroid
)


def _find_single_metal(m: Mol) -> int:
    metals = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() in D_BLOCK_METALS]
    if len(metals) != 1:
        raise ValueError(f"Expected exactly one metal center; found {len(metals)}")
    return metals[0]


def _align_local_indices_heavy(src: Mol, dst: Mol) -> dict[int, int]:
    """
    Map heavy-atom indices: src_idx0 (no H) -> dst_idx0 (no H).
    Uses substructure match with kekulé fallback; identity if sizes match and match fails.
    """
    # ensure both are heavy-only
    srcH = Chem.RemoveHs(Chem.Mol(src))
    dstH = Chem.RemoveHs(Chem.Mol(dst))

    match = dstH.GetSubstructMatch(srcH)
    if not match or len(match) != srcH.GetNumAtoms():
        q = Chem.Mol(srcH)
        t = Chem.Mol(dstH)
        try:
            Chem.Kekulize(q, clearAromaticFlags=True)
            Chem.Kekulize(t, clearAromaticFlags=True)
        except Exception:
            pass
        match = t.GetSubstructMatch(q)

    if match and len(match) == srcH.GetNumAtoms():
        return {i: match[i] for i in range(len(match))}

    if srcH.GetNumAtoms() == dstH.GetNumAtoms():
        # last-resort identity mapping
        return {i: i for i in range(srcH.GetNumAtoms())}

    raise ValueError("Could not align fragment to EHT-refined ligand (heavy-atom mismatch).")


def _child1b_to_heavy_child1b(m: Mol) -> dict[int, int]:
    """
    Build a map from local child index (1-based, with H) -> local heavy-only index (1-based).
    We tag atoms with their child1b, remove H, then read tags back.
    """
    m2 = Chem.Mol(m)
    for a in m2.GetAtoms():
        a.SetIntProp("_child1b", a.GetIdx() + 1)
    mh = Chem.RemoveHs(m2)
    out: dict[int, int] = {}
    for i, a in enumerate(mh.GetAtoms()):
        out[a.GetIntProp("_child1b")] = i + 1  # now heavy index is 1-based
    return out


def _noncanon_smiles_and_positions_from_lig_best(lig_best: Mol) -> tuple[str, dict[int, int]]:
    """
    Produce clean (implicit-H) non-canonical SMILES from lig_best and the map:
      local heavy 1-based index -> SMILES writing position (1-based).
    """
    ligH = Chem.RemoveHs(Chem.Mol(lig_best))
    s_noH, _ord0, child1b_to_pos1b = _noncanonical_smiles_and_order(ligH)
    return s_noH, child1b_to_pos1b


def noncanonical_trex_from_xyz(
    xyz_path: str | Path,
    overall_charge: int,
    angle_trans: float = 150.0,
    geometry: str | None = None,
) -> str:
    """
    XYZ → non-canonical T-REX (mapping tied to printed SMILES) + EHT ligand charges.
      • SMILES are implicit-H (no [H] in text).
      • MAP indices are *SMILES writing positions* (per ligand).
      • Haptic sites are bracketed; trans pairs picked by centroid vectors.
      • Metal oxidation state = overall_charge - sum(ligand_charges by EHT).
      If `geometry` is one of the supported names, choose exactly that many
    non-overlapping, most-trans site pairs (no threshold). Otherwise fall back
    to the greedy-by-cutoff logic with `angle_trans`.
    """
    xyz_path = Path(xyz_path)

    # 1) Build bonded mol from XYZ
    mol = get_basic_mol(xyz_path, overall_charge)
    if mol is None or mol.GetNumConformers() == 0:
        raise ValueError("XYZ build failed or has no 3D conformer.")

    # 2) Metal & first shell donors
    m_idx = _find_single_metal(mol)
    metal_symbol = mol.GetAtomWithIdx(m_idx).GetSymbol()
    donors_old = [n.GetIdx() for n in mol.GetAtomWithIdx(m_idx).GetNeighbors()]
    if not donors_old:
        raise ValueError("No metal–ligand bonds detected from XYZ topology.")

    # 3) Remove metal → fragments & maps (as in MOL2 path)
    mol_noM, old2new, atom_to_frag, frags_as_mols = _remove_atom_and_get_fragmaps(mol, m_idx)

    # donor -> fragment id, and donor-old -> child (1-based) index inside its fragment (WITH H)
    frag_atom_tuples = Chem.GetMolFrags(mol_noM, asMols=False, sanitizeFrags=False)
    new_to_child1b: dict[int, dict[int, int]] = {
        fid: {new_idx: (pos + 1) for pos, new_idx in enumerate(atoms)}
        for fid, atoms in enumerate(frag_atom_tuples)
    }

    site_to_frag: dict[int, int] = {}
    site_old_to_child1b: dict[int, int] = {}
    for a_old in donors_old:
        a_new = old2new[a_old]
        if a_new is None:
            raise RuntimeError("Neighbor vanished after metal removal.")
        fid = atom_to_frag[a_new]
        site_to_frag[a_old] = fid
        site_old_to_child1b[a_old] = new_to_child1b[fid][a_new]

    # Stable ligand order by fragment id
    frag_order = sorted(set(site_to_frag.values()))

    # 4) Hapticity: group donor atoms per fragment using connectivity in the parent mol
    lig_sites_old: list[list[list[int]]] = []
    for fid in frag_order:
        atoms_for_f = [a_old for a_old in donors_old if site_to_frag[a_old] == fid]
        comps = _connected_components_on_atoms(mol, atoms_for_f)  # lists of OLD atom indices
        lig_sites_old.append(comps)

        # 5) Per-ligand smiles + writing-order mapping from lig_best (EHT-refined)
    lig_smiles: list[str] = []
    # heavy child(1b) on lig_best → SMILES pos(1b)
    lig_best_heavy1b_to_smipos1b: list[dict[int, int]] = []
    # heavy index mapping: frag_fix(0b) -> lig_best(0b)
    lig_align_fixH_to_bestH: list[dict[int, int]] = []
    # child(1b with H) -> heavy(1b) map for frag_fix
    lig_child1b_to_heavy_fix: list[dict[int, int]] = []

    ligand_charge_sum = 0

    for fid in frag_order:
        frag = frags_as_mols[fid]

        # donors for this fragment as CHILD indices (WITH H)
        donor_child1b = [
            site_old_to_child1b[a_old] for a_old in donors_old if site_to_frag[a_old] == fid
        ]

        # minimal fixes BEFORE EHT/mapping
        frag_fix = _fix_fragment_topology_minimal(frag, donor_child1b)

        # map child(1b, with H) -> heavy(1b) on frag_fix
        child1b_to_heavy = _child1b_to_heavy_child1b(frag_fix)
        lig_child1b_to_heavy_fix.append(child1b_to_heavy)

        # --- EHT charge (Jensen) using refined ligand ---
        try:
            q0 = int(get_proposed_ligand_charge(frag_fix))
        except Exception:
            q0 = 0
        #print(q0)
        try:
            # note: get_lig_mol expects 0-based indices (on frag_fix)
            lig_best, q = get_lig_mol(frag_fix, q0, [i - 1 for i in donor_child1b])
            if lig_best is None:
                lig_best = frag_fix
            ligand_charge_sum += int(q)
        except Exception:
            lig_best = frag_fix
            ligand_charge_sum += q0

        # align HEAVY atoms: frag_fix → lig_best
        try:
            map_fixH_to_bestH = _align_local_indices_heavy(frag_fix, lig_best)  # 0-based
        except Exception:
            # Identity fallback if sizes match
            n_fixH = Chem.RemoveHs(Chem.Mol(frag_fix)).GetNumAtoms()
            n_bestH = Chem.RemoveHs(Chem.Mol(lig_best)).GetNumAtoms()
            if n_fixH != n_bestH:
                raise
            map_fixH_to_bestH = {i: i for i in range(n_fixH)}
        lig_align_fixH_to_bestH.append(map_fixH_to_bestH)

        # implicit-H SMILES from lig_best + heavy(1b) → SMILES pos(1b) map
        s_plain, best_heavy1b_to_pos1b = _noncanon_smiles_and_positions_from_lig_best(lig_best)
        lig_smiles.append(s_plain)
        lig_best_heavy1b_to_smipos1b.append(best_heavy1b_to_pos1b)

    # 6) Global site list and trans pairing (centroid vectors)
    global_sites_old: list[tuple[int, list[int]]] = []
    for lig_temp, comps in enumerate(lig_sites_old, start=1):
        for site in comps:
            global_sites_old.append((lig_temp, site))

    sites_only = [s for (_, s) in global_sites_old]
    k = geometry_to_n_trans_pairs(geometry)

    if k is not None:
        pairs_idx, singles_idx = _pick_top_k_trans_pairs_by_centroid(
            mol, m_idx, sites_only, k
        )
    else:
        pairs_idx, singles_idx = _pick_trans_pairs_greedy_by_centroid(
            mol, m_idx, sites_only, angle_trans
        )

    # helper: OLD atom set → (lig_temp, SMILES positions 1b) using stored heavy-only maps
    def _site_to_out(si: int) -> tuple[int, list[int]]:
        lig_temp, site_atoms_old = global_sites_old[si]
        L = lig_temp - 1

        # donor_old -> child1b(with H) -> HEAVY child1b on frag_fix
        child_map_fix = lig_child1b_to_heavy_fix[L]
        site_heavy_child1b_fix = []
        for a_old in site_atoms_old:
            ch1 = site_old_to_child1b.get(a_old)
            if ch1 is None:
                continue
            hv1 = child_map_fix.get(ch1)
            if hv1 is not None:
                site_heavy_child1b_fix.append(hv1)

        if not site_heavy_child1b_fix:
            return lig_temp, []

        # HEAVY child(1b) on frag_fix → HEAVY (1b) on lig_best
        align = lig_align_fixH_to_bestH[L]  # 0-based indices
        site_best_heavy_1b = []
        for hv1 in site_heavy_child1b_fix:
            hv0 = hv1 - 1
            if hv0 in align:
                site_best_heavy_1b.append(align[hv0] + 1)

        # HEAVY (1b) on lig_best → SMILES writing pos(1b)
        best_map = lig_best_heavy1b_to_smipos1b[L]
        pos = sorted({best_map.get(i) for i in site_best_heavy_1b if best_map.get(i) is not None})
        return lig_temp, pos

    pairs_sites = [(_site_to_out(i), _site_to_out(j)) for i, j in pairs_idx]
    singles_sites = [_site_to_out(i) for i in singles_idx]

    # 7) Metal oxidation state from overall charge and ligand sum
    metal_ox = int(overall_charge - ligand_charge_sum)

    # 8) Compose non-canonical T-REX (ηⁿ bracketed; implicit-H SMILES)
    if geometry=="trigonal prismatic":
        return _pretty_noncanon_trex(
            metal_symbol, metal_ox, lig_smiles, pairs_sites, singles_sites, G="TP"
            )
    else:
        return _pretty_noncanon_trex(
            metal_symbol, metal_ox, lig_smiles, pairs_sites, singles_sites, G=None
            )


def _canonicalize_trex_string(s: str) -> str:
    """Parse → canonicalize → pretty-print (ensure bracket-safe pretty in canon_full)."""
    from trex.canon_full import canonicalize_full, pretty_trex_full
    from trex.parse_full import parse_trex_full_string

    t = parse_trex_full_string(s)
    tc = canonicalize_full(t)
    return pretty_trex_full(tc)


def xyz_to_trex(
    xyz_path: str | Path,
    overall_charge: int,
    canonicalize_fn=None,
    angle_trans: float = 150.0,
    geometry: str | None= None,
) -> str:
    s_nc = noncanonical_trex_from_xyz(xyz_path, overall_charge, angle_trans=angle_trans, geometry=geometry)
    return canonicalize_fn(s_nc) if callable(canonicalize_fn) else s_nc


def xyz_to_trex_canon(s: str) -> str:
    """
    Canonicalize a non-canonical T-REX (FULL) string.

    Args:
        s: Non-canonical T-REX string, e.g.
           'Fe{+2} | L=[ SMILES:..., ... ] | MAP:{ (1:1, 2:1); 3:1 }'

    Returns:
        Canonical T-REX string.

    Raises:
        ImportError: If 'trex.parse_full' is unavailable.
        ValueError: If the input string is invalid.
    """
    # Lazy import to avoid any circular import surprises.
    try:
        from .parse_full import canonicalize_trex_full_string 
    except Exception as e:  
        raise ImportError("trex.parse_full.canonicalize_trex_full_string is not available.") from e

    if not isinstance(s, str) or not s.strip():
        raise ValueError("Input must be a non-empty T-REX string.")

    return canonicalize_trex_full_string(s)
