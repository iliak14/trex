# trex/convert_mol2.py
from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from rdkit import Chem
from rdkit.Chem.inchi import MolToInchiKey
from rdkit.Chem.rdchem import Mol

from .canon import canonicalize_min
from .geometry import guess_geometry_from_counts
from .graph_hash import hash_mol
from .model import TrexMin
from .registry import Registry


# --- helpers (top-level) ---
def _normalize_smiles_keys(smiles: str) -> list[str]:
    keys = [smiles]
    hal_an = {"[Cl-]": "Cl", "[Br-]": "Br", "[I-]": "I", "[F-]": "F"}
    hal_neu = {v: k for k, v in hal_an.items()}
    if smiles in hal_an:
        keys.append(hal_an[smiles])  # anionic -> neutral
    if smiles in hal_neu:
        keys.append(hal_neu[smiles])  # neutral -> anionic
    seen, out = set(), []
    for k in keys:
        if k not in seen:
            seen.add(k)
            out.append(k)
    return out


def _toggle_inchikey_suffixes(ik: str) -> list[str]:
    try:
        a, b, c = ik.split("-")
    except ValueError:
        return [ik]
    variants = [f"{a}-{b}-{t}" for t in ("N", "M", "P", "Q")]
    if ik not in variants:
        variants.insert(0, ik)  # keep original first
    seen, out = set(), []
    for v in variants:
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out


# --- defaults / constants ---
ANGLE_TRANS_DEFAULT = 150.0  # deg: >= this is treated as trans
ANGLE_CIS_DEFAULT = 120.0  # deg: <= this is strongly cis (diagnostic only)

# Conservative set of "metals" (focus on d-block)
D_BLOCK_METALS = {
    # 1st row
    21,
    22,
    23,
    24,
    25,
    26,
    27,
    28,
    29,
    30,
    # 2nd row
    39,
    40,
    41,
    42,
    43,
    44,
    45,
    46,
    47,
    48,
    # 3rd row
    57,
    72,
    73,
    74,
    75,
    76,
    77,
    78,
    79,
    80,
}


@dataclass
class ConvertConfig:
    angle_trans: float = ANGLE_TRANS_DEFAULT
    angle_cis: float = ANGLE_CIS_DEFAULT
    prefer_obabel: bool = True  # try Open Babel pre-pass to keep M–X bonds
    metal_override: str | None = None  # optional header overrides
    ox_override: int | None = None  # (we don't trust MOL2 for ox)
    spin_override: int | None = None


# ---------------- file I/O helpers ----------------


def _have_obabel() -> bool:
    return shutil.which("obabel") is not None


def _obabel_mol2_to_sdf(infile: str) -> str:
    """Use Open Babel to re-perceive bonds and write SDF. Returns temp SDF path."""
    tmp = tempfile.NamedTemporaryFile(suffix=".sdf", delete=False).name
    cmd = ["obabel", "-imol2", infile, "-osdf", "-O", tmp, "--addtotitle", "trex"]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return tmp


def _load_mol_with_obabel_then_rdkit(mol2_path: str) -> Mol:
    sdf_path = _obabel_mol2_to_sdf(mol2_path)
    try:
        suppl = Chem.SDMolSupplier(sdf_path, removeHs=False, sanitize=True)
        mol = suppl[0] if suppl and len(suppl) else None
        if mol is None:
            raise ValueError("RDKit could not read SDF produced by Open Babel.")
        return mol
    finally:
        try:
            Path(sdf_path).unlink(missing_ok=True)
        except Exception:
            pass


def _load_mol_direct_rdkit(mol2_path: str) -> Mol:
    mol = Chem.MolFromMol2File(mol2_path, sanitize=True, removeHs=False)
    if mol is None:
        raise ValueError("RDKit failed to read MOL2 directly.")
    return mol


def load_complex(mol2_path: str, prefer_obabel: bool = True) -> Mol:
    """Load a monometallic complex (ideally with M–X bonds perceived)."""
    if prefer_obabel and _have_obabel():
        try:
            return _load_mol_with_obabel_then_rdkit(mol2_path)
        except Exception:
            pass
    return _load_mol_direct_rdkit(mol2_path)


# ---------------- geometry utilities ----------------


def _angle_at_m(conf: Chem.Conformer, m_idx: int, i_idx: int, j_idx: int) -> float:
    """Return ∠(i–M–j) in degrees using the given conformer."""
    pM = conf.GetAtomPosition(m_idx)
    pI = conf.GetAtomPosition(i_idx)
    pJ = conf.GetAtomPosition(j_idx)
    u = (pI.x - pM.x, pI.y - pM.y, pI.z - pM.z)
    v = (pJ.x - pM.x, pJ.y - pM.y, pJ.z - pM.z)
    du = math.sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2])
    dv = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if du == 0.0 or dv == 0.0:
        return 0.0
    cosang = (u[0] * v[0] + u[1] * v[1] + u[2] * v[2]) / (du * dv)
    cosang = max(-1.0, min(1.0, float(cosang)))
    return math.degrees(math.acos(cosang))


def _pick_trans_pairs_greedy(
    conf: Chem.Conformer, m_idx: int, neighs: list[int], angle_trans: float
) -> tuple[list[tuple[int, int]], list[int], list[tuple[int, int, float]]]:
    """
    Build candidate trans edges (angle >= threshold), then greedily pick
    the largest angles first (maximal matching).
    Returns: (chosen_pairs_atom, singles_atom, all_candidates_with_angles)
    """
    candidates: list[tuple[int, int, float]] = []
    for a in range(len(neighs)):
        for b in range(a + 1, len(neighs)):
            i, j = neighs[a], neighs[b]
            ang = _angle_at_m(conf, m_idx, i, j)
            if ang >= angle_trans:
                candidates.append((i, j, ang))
    candidates.sort(key=lambda t: t[2], reverse=True)

    used = set()
    chosen: list[tuple[int, int]] = []
    for i, j, _ang in candidates:
        if i in used or j in used:
            continue
        chosen.append(tuple(sorted((i, j))))
        used.add(i)
        used.add(j)

    singles = [k for k in neighs if k not in used]
    return sorted(set(chosen)), sorted(singles), candidates


# ---------------- fragmenting after removing the metal ----------------


def _remove_atom_and_get_fragmaps(mol: Mol, remove_idx: int):
    """
    Remove atom at index and return:
      - mol2: new Mol (metal removed)
      - old2new: map old_atom_idx -> new_atom_idx (or None if removed)
      - atom_to_frag: list[int] mapping new_atom_idx -> fragment id (0..n-1)
      - frags_as_mols: list[Mol] of fragments
    """
    # old -> new atom index mapping
    old2new: dict[int, int | None] = {}
    for aidx in range(mol.GetNumAtoms()):
        if aidx == remove_idx:
            old2new[aidx] = None
        elif aidx < remove_idx:
            old2new[aidx] = aidx
        else:
            old2new[aidx] = aidx - 1

    em = Chem.EditableMol(Chem.Mol(mol))
    em.RemoveAtom(remove_idx)
    mol2 = em.GetMol()
    Chem.SanitizeMol(mol2)

    # Robust path: get fragment atom tuples, then build atom->frag map ourselves
    frag_atom_tuples = Chem.GetMolFrags(mol2, asMols=False, sanitizeFrags=False)
    atom_to_frag = [-1] * mol2.GetNumAtoms()
    for fid, atoms in enumerate(frag_atom_tuples):
        for a in atoms:
            atom_to_frag[a] = fid

    frags_as_mols = list(Chem.GetMolFrags(mol2, asMols=True, sanitizeFrags=True))
    return mol2, old2new, atom_to_frag, frags_as_mols


# ---------------- registry/tokenization helpers ----------------


def _build_registry_index(reg: Registry):
    by_inchi, by_smiles, by_graph = {}, {}, {}
    for tok, lig in reg.ligands.items():
        if lig.inchi_key:
            for ikv in _toggle_inchikey_suffixes(lig.inchi_key):
                by_inchi[ikv] = tok
        if lig.smiles:
            m = Chem.MolFromSmiles(lig.smiles)
            if m:
                can = Chem.MolToSmiles(m, canonical=True)
                for k in _normalize_smiles_keys(can):
                    by_smiles[k] = tok
                try:
                    by_graph[hash_mol(m, include_hs=True, charge_agnostic=True)] = tok
                except Exception:
                    pass
        for alias in getattr(lig, "aliases", []) or []:
            m = Chem.MolFromSmiles(alias)
            if m:
                can = Chem.MolToSmiles(m, canonical=True)
                for k in _normalize_smiles_keys(can):
                    by_smiles[k] = tok
                try:
                    by_graph[hash_mol(m, include_hs=True, charge_agnostic=True)] = tok
                except Exception:
                    pass
    return by_inchi, by_smiles, by_graph


def _tokenize_fragments(frags, reg, by_inchi, by_smiles, by_graph):
    tokens = []
    for frag in frags:
        tok = None
        # IK first (toggle suffix N/M/P/Q)
        try:
            ik = MolToInchiKey(frag)
            a, b, c = ik.split("-")
            for sfx in (c, "N", "M", "P", "Q"):
                key = f"{a}-{b}-{sfx}"
                if key in by_inchi:
                    tok = by_inchi[key]
                    break
        except Exception:
            pass
        # SMILES next (normalize)
        if tok is None:
            cands = []
            try:
                cands.append(Chem.MolToSmiles(frag, canonical=True))
            except Exception:
                pass
            try:
                cands.append(Chem.MolToSmiles(Chem.RemoveHs(frag), canonical=True))
            except Exception:
                pass
            for can in cands:
                for k in _normalize_smiles_keys(can):
                    if k in by_smiles:
                        tok = by_smiles[k]
                        break
                if tok:
                    break
            if tok is None and cands and cands[0] in ("Cl", "Br", "I", "F"):
                tok = cands[0].lower()
        # Graph hash last (include Hs, ignore charge)
        if tok is None:
            try:
                h = hash_mol(frag, include_hs=True, charge_agnostic=True)
                tok = by_graph.get(h)
            except Exception:
                pass
        if tok is None:
            try:
                can = Chem.MolToSmiles(frag, canonical=True)
            except Exception:
                can = "<smiles-error>"
            raise ValueError(f"Unknown ligand fragment: {can}. Add to registry.")
        tokens.append(tok)
    return tokens


# ---------------- public API ----------------


def convert_mol2_to_trex_min(
    mol2_path: str,
    registry_path: str,
    cfg: ConvertConfig | None = None,
) -> TrexMin:
    """
    Convert a monometallic MOL2 to a canonical T-REX-min (TrexMin).
    Steps:
      1) Load with OBabel→RDKit (if available), else RDKit direct.
      2) Find the single metal and its neighbors (sites).
      3) Remove the metal; fragment the remainder into ligands.
      4) Tokenize ligands via registry (InChIKey, then SMILES).
      5) Angle-based trans pairing (>= cfg.angle_trans), greedy matching.
      6) Build MAP in current ligand order; infer G from (pairs,singles).
      7) Canonicalize (two-pass) and return TrexMin.
    """
    cfg = cfg or ConvertConfig()

    # 1) load
    mol = load_complex(mol2_path, prefer_obabel=cfg.prefer_obabel)
    if mol.GetNumConformers() == 0:
        raise ValueError("Input has no 3D conformer; angles cannot be computed.")

    # 2) find exactly one metal
    metals = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() in D_BLOCK_METALS]
    if len(metals) != 1:
        raise ValueError(f"Expected exactly one metal center; found {len(metals)}")
    m_idx = metals[0]
    m_atom = mol.GetAtomWithIdx(m_idx)
    metal_symbol = cfg.metal_override or m_atom.GetSymbol()

    # Neighboring atoms (sites at the metal)
    neighs = [n.GetIdx() for n in m_atom.GetNeighbors()]
    if len(neighs) == 0:
        raise ValueError(
            "No metal–ligand bonds detected. Ensure OBabel perception or bonds in input."
        )

    # 3) remove metal → fragment ligands
    mol_noM, old2new, atom_to_frag, frags_as_mols = _remove_atom_and_get_fragmaps(mol, m_idx)

    # site (old index) → fragment id after removal
    site_to_frag: dict[int, int] = {}
    for a_old in neighs:
        a_new = old2new[a_old]
        if a_new is None:
            raise RuntimeError("Internal error: neighbor vanished after metal removal.")
        site_to_frag[a_old] = atom_to_frag[a_new]

    # 4) registry tokenization
    reg = Registry.resolve(registry_path)
    by_inchi, by_smiles, by_graph = _build_registry_index(reg)
    # Deterministic pre-canon order: by fragment id
    frag_order = sorted(range(len(frags_as_mols)))
    frag_tokens = _tokenize_fragments(
        [frags_as_mols[i] for i in frag_order], reg, by_inchi, by_smiles, by_graph
    )
    # fragment id -> ligand index (1-based)
    fragid_to_ligidx: dict[int, int] = {fid: i + 1 for i, fid in enumerate(frag_order)}

    # 5) angle-based trans pairing
    conf = mol.GetConformer()
    pairs_atom, singles_atom, _cand = _pick_trans_pairs_greedy(conf, m_idx, neighs, cfg.angle_trans)

    # Convert atom-based to ligand indices
    pairs_lig: list[tuple[int, int]] = []
    for i_atom, j_atom in pairs_atom:
        li = fragid_to_ligidx[site_to_frag[i_atom]]
        lj = fragid_to_ligidx[site_to_frag[j_atom]]
        if li == lj:
            # trans between two sites on the same ligand → out of scope in v1
            raise ValueError("Trans pair detected within a single ligand (unsupported in v1).")
        pairs_lig.append(tuple(sorted((li, lj))))
    singles_lig: list[int] = [fragid_to_ligidx[site_to_frag[a]] for a in singles_atom]

    # 6) build TrexMin (pre-canonical)
    G = guess_geometry_from_counts(len(set(pairs_lig)), len(singles_lig))
    ox = cfg.ox_override if cfg.ox_override is not None else 0
    spin = cfg.spin_override
    t0 = TrexMin(
        metal=metal_symbol,
        ox=ox,
        spin=spin,
        ligands=frag_tokens,
        pairs=sorted(set(pairs_lig)),
        singles=sorted(singles_lig),
        G=G,
    )

    # 7) canonicalize
    t_can = canonicalize_min(t0, reg)
    return t_can


def convert_and_pretty(
    mol2_path: str,
    registry_path: str,
    cfg: ConvertConfig | None = None,
) -> str:
    t = convert_mol2_to_trex_min(mol2_path, registry_path, cfg=cfg)
    from .parse_min import pretty_trex_min

    return pretty_trex_min(t)
