"""
build_indices_and_parents.py
Create ligand class dictionary (strict/loose), parent complex list, and save all.
Outputs:
  out/class_inv.pkl, out/ligdb.pkl, out/parents.json, out/meta.json

Parents can be selected by:
  - the entire dataset (--parent_mode all)
  - SMARTS matches on coordinating atoms / catoms (--parent_mode smarts)
  - SMARTS-defined ligands in trans or cis based on T-REX site pairs
    (--parent_mode smarts_trans / smarts_cis)

Update:
- For each ligand, compute intra-ligand trans site pairs (site index pairs) and trans_count.
- Add trans_count to class keys (both strict and loose).
- Persist site_trans_pairs and trans_count in LIGDB.
"""

import argparse
import json
import os
import pickle
from collections import defaultdict
from collections.abc import Iterable

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

try:
    import pandas as pd
except Exception:
    pd = None

try:
    from trex.parse_full import parse_trex_full
    from trex.trex2mol import Trex2MolResult, trex_to_mol
except Exception:
    from parse_full import parse_trex_full
    from trex2mol import Trex2MolResult, trex_to_mol

try:
    from canon_full import canonicalize_full
except Exception:
    canonicalize_full = None


# ---------- helpers ----------


def _sites_for_ligand(t, lig_idx_1b: int):
    out = []
    for a, b in t.pairs:
        if a.lig == lig_idx_1b:
            out.append(a)
        if b.lig == lig_idx_1b:
            out.append(b)
    for s in t.singles:
        if s.lig == lig_idx_1b:
            out.append(s)
    return out


def _catom_indices_for_ligand(t, lig_idx_1b: int) -> list[int]:
    """
    Return 1-based local atom indices in this ligand that actually coordinate
    (i.e. appear in at least one site in pairs/singles).
    """
    catoms: set[int] = set()
    for site in _sites_for_ligand(t, lig_idx_1b):
        for a1b in site.atoms:
            catoms.add(a1b)
    return sorted(catoms)


def _compile_smarts_list(patterns: list[str]):
    """Compile a list of SMARTS patterns to RDKit Mol objects."""
    if not patterns:
        return []
    compiled = []
    for p in patterns:
        q = Chem.MolFromSmarts(p)
        if q is None:
            raise ValueError(f"Could not parse SMARTS pattern: {p!r}")
        compiled.append(q)
    return compiled


def _ligand_matches_any_smarts_catom_centered(
    smi: str,
    catoms_1b: list[int],
    qs,
) -> bool:
    """
    Return True if ANY SMARTS in `qs` matches the ligand SMILES such that
    at least one atom in the match is one of the coordinating atoms (catoms).
    """
    if not catoms_1b or not qs:
        return False
    try:
        m = Chem.MolFromSmiles(smi)
    except Exception:
        m = None
    if m is None:
        return False

    catoms0 = {i - 1 for i in catoms_1b if i > 0}  # 0-based indices
    for q in qs:
        for match in m.GetSubstructMatches(q):
            if any(idx in catoms0 for idx in match):
                return True
    return False


def _ligand_charge(smi: str) -> int:
    try:
        m = Chem.MolFromSmiles(smi, sanitize=True)
        return 0 if m is None else Chem.GetFormalCharge(m)
    except Exception:
        return 0


def _donor_elem_set_for_site(res: Trex2MolResult, lig_1b: int, atoms_1b: list[int]):
    elems = set()
    pos_map = res.ligand_pos1b_to_global[lig_1b - 1]
    for a1b in atoms_1b:
        i0 = a1b - 1
        if 0 <= i0 < len(pos_map):
            g = pos_map[i0]
            if g is not None and g >= 0:
                elems.add(res.mol.GetAtomWithIdx(g).GetSymbol())
    return frozenset(elems) if elems else frozenset({"X"})


def _first_anchor_symbol(res: Trex2MolResult, lig_1b: int, atoms_1b: list[int]) -> str:
    pos_map = res.ligand_pos1b_to_global[lig_1b - 1]
    for a1b in sorted(atoms_1b):
        i0 = a1b - 1
        if 0 <= i0 < len(pos_map):
            g = pos_map[i0]
            if g is not None and g >= 0:
                return res.mol.GetAtomWithIdx(g).GetSymbol()
    return "X"


def _internal_trans_pairs_ranked(t, lig_idx_1b: int, sites_sorted) -> tuple[tuple[int, int], ...]:
    """
    sites_sorted: the ordered list of site objects for this ligand (the same order we persist).
    Returns a tuple of (i,j) indices with i<j among
    those sites for which the pair is intra-ligand TRANS.
    """
    # map site atoms -> rank index (use sorted tuple for stable key)
    rank_map: dict[tuple[int, ...], int] = {
        tuple(sorted(s.atoms)): i for i, s in enumerate(sites_sorted)
    }
    pairs: set[tuple[int, int]] = set()
    for a, b in t.pairs:
        if a.lig == lig_idx_1b and b.lig == lig_idx_1b:
            ia = rank_map.get(tuple(sorted(a.atoms)))
            ib = rank_map.get(tuple(sorted(b.atoms)))
            if ia is None or ib is None or ia == ib:
                continue
            i, j = (ia, ib) if ia < ib else (ib, ia)
            pairs.add((i, j))
    return tuple(sorted(pairs))


# ---------- builders ----------


def build_indices_strict(strings: Iterable[str]):
    """
    STRICT class key:
      (dent, haps, charge, donor_multiset_per_site, trans_count)
    """
    CLASS_INV = defaultdict(list)
    LIGDB = {}
    for s in strings:
        try:
            t = parse_trex_full(s)
            res = trex_to_mol(t, annotate_props=True)
        except Exception:
            continue
        for k, lig in enumerate(t.ligands, start=1):
            if getattr(lig, "kind", None) != "SMILES":
                continue
            smi = lig.text
            if smi in LIGDB:
                continue

            sites = _sites_for_ligand(t, k)
            # donor-aware stable order
            sites_sorted = sorted(
                sites,
                key=lambda site: (
                    len(site.atoms),
                    tuple(sorted(_donor_elem_set_for_site(res, site.lig, site.atoms))),
                    tuple(sorted(site.atoms)),
                ),
            )
            site_atoms = [list(s.atoms) for s in sites_sorted]
            dent = len(sites_sorted)
            haps = tuple(sorted(len(s.atoms) for s in sites_sorted))
            chg = _ligand_charge(smi)

            donors_per_site = [
                tuple(sorted(_donor_elem_set_for_site(res, s.lig, s.atoms))) for s in sites_sorted
            ]
            donor_multiset = tuple(
                sorted((len(s.atoms), donors_per_site[i]) for i, s in enumerate(sites_sorted))
            )

            # NEW: intra-ligand trans pairs & count
            trans_pairs = _internal_trans_pairs_ranked(t, k, sites_sorted)
            trans_count = len(trans_pairs)

            class_key = (dent, haps, chg, donor_multiset, trans_count)

            LIGDB[smi] = {
                "class": class_key,
                "site_atoms": site_atoms,
                "site_trans_pairs": list(trans_pairs),  # [(i,j), ...], i<j
                "trans_count": trans_count,
                "charge": chg,
            }
            if smi not in CLASS_INV[class_key]:
                CLASS_INV[class_key].append(smi)
    return dict(CLASS_INV), LIGDB


def build_indices_loose(strings: Iterable[str]):
    """
    LOOSE class key:
      (dent, haps, charge, trans_count)
    (We still store donor info per ligand in LIGDB but don't put it into the class key.)
    """
    CLASS_INV = defaultdict(list)
    LIGDB = {}
    for s in strings:
        try:
            t = parse_trex_full(s)
            res = trex_to_mol(t, annotate_props=True)
        except Exception:
            continue
        for k, lig in enumerate(t.ligands, start=1):
            if getattr(lig, "kind", None) != "SMILES":
                continue
            smi = lig.text
            if smi in LIGDB:
                continue

            sites = _sites_for_ligand(t, k)
            # simpler order (first anchor symbol) but consistent within this build
            sites_sorted = sorted(
                sites,
                key=lambda site: (
                    len(site.atoms),
                    _first_anchor_symbol(res, site.lig, site.atoms),
                    tuple(sorted(site.atoms)),
                ),
            )
            site_atoms = [list(s.atoms) for s in sites_sorted]
            dent = len(sites_sorted)
            haps = tuple(sorted(len(s.atoms) for s in sites_sorted))
            chg = _ligand_charge(smi)

            # NEW: intra-ligand trans pairs & count
            trans_pairs = _internal_trans_pairs_ranked(t, k, sites_sorted)
            trans_count = len(trans_pairs)

            class_key = (dent, haps, chg, trans_count)

            LIGDB[smi] = {
                "class": class_key,
                "site_atoms": site_atoms,
                "site_trans_pairs": list(trans_pairs),
                "trans_count": trans_count,
                "charge": chg,
            }
            if smi not in CLASS_INV[class_key]:
                CLASS_INV[class_key].append(smi)
    return dict(CLASS_INV), LIGDB


# ---------- IO + parents ----------


def load_strings(args) -> list[str]:
    if args.input_json:
        with open(args.input_json, encoding="utf-8") as f:
            data = json.load(f)
        return [str(x) for x in data]
    else:
        if pd is None:
            raise RuntimeError("pandas required for CSV input")
        df = pd.read_csv(args.input_csv, usecols=[args.trex_col])
        return df[args.trex_col].astype(str).tolist()


def find_smarts_parents(
    strings: list[str],
    smarts: list[str],
    require_all: bool = False,
) -> list[str]:
    """
    Parent complexes = complexes where at least one ligand's catom
    matches the given SMARTS patterns.

    - If require_all=False: ANY pattern must match on at least one catom.
    - If require_all=True : EACH pattern must match at least one catom
      (not necessarily in the same ligand).
    """
    qs = _compile_smarts_list(smarts)
    if not qs:
        return []

    out: list[str] = []
    for s in strings:
        try:
            t = parse_trex_full(s)
        except Exception:
            continue

        pattern_hits = [False] * len(qs)

        for lig_idx_1b, lig in enumerate(t.ligands, start=1):
            if getattr(lig, "kind", None) != "SMILES":
                continue
            smi = lig.text
            catoms_1b = _catom_indices_for_ligand(t, lig_idx_1b)
            if not catoms_1b:
                continue

            try:
                m = Chem.MolFromSmiles(smi)
            except Exception:
                m = None
            if m is None:
                continue

            catoms0 = {i - 1 for i in catoms_1b if i > 0}

            for qi, q in enumerate(qs):
                if pattern_hits[qi]:
                    continue
                for match in m.GetSubstructMatches(q):
                    if any(idx in catoms0 for idx in match):
                        pattern_hits[qi] = True
                        break

        if require_all:
            if all(pattern_hits):
                out.append(s)
        else:
            if any(pattern_hits):
                out.append(s)

    return out


def find_smarts_cis_trans_parents(
    strings: list[str],
    smarts_A: list[str],
    smarts_B: list[str] | None = None,
    which: str = "trans",
) -> list[str]:
    """
    Parent complexes = complexes where SMARTS-defined ligands are cis/trans
    according to T-REX trans site pairs.

    - smarts_A / smarts_B are applied to ligand SMILES but restricted to catoms.
    - 'trans' uses T-REX t.pairs (ligand-level pairs where a.lig != b.lig).
    - 'cis' = both ligands coordinate the metal but are not in a trans pair.
    """
    if which not in ("cis", "trans"):
        raise ValueError(f"which must be 'cis' or 'trans', got {which!r}")

    qs_A = _compile_smarts_list(smarts_A or [])
    if not qs_A:
        return []

    if smarts_B:
        qs_B = _compile_smarts_list(smarts_B)
    else:
        qs_B = qs_A

    out: list[str] = []

    for s in strings:
        try:
            t = parse_trex_full(s)
        except Exception:
            continue

        lig_matches_A: set[int] = set()
        lig_matches_B: set[int] = set()

        # classify ligands by catom-centered SMARTS matches
        for lig_idx_1b, lig in enumerate(t.ligands, start=1):
            if getattr(lig, "kind", None) != "SMILES":
                continue
            smi = lig.text
            catoms_1b = _catom_indices_for_ligand(t, lig_idx_1b)
            if not catoms_1b:
                continue

            if _ligand_matches_any_smarts_catom_centered(smi, catoms_1b, qs_A):
                lig_matches_A.add(lig_idx_1b)
            if _ligand_matches_any_smarts_catom_centered(smi, catoms_1b, qs_B):
                lig_matches_B.add(lig_idx_1b)

        if not lig_matches_A or not lig_matches_B:
            continue

        # ligand-level trans map and coordinating ligands
        trans_lig_pairs: set[tuple[int, int]] = set()
        coord_ligs: set[int] = set()
        for a, b in t.pairs:
            coord_ligs.add(a.lig)
            coord_ligs.add(b.lig)
            if a.lig != b.lig:
                i, j = (a.lig, b.lig) if a.lig < b.lig else (b.lig, a.lig)
                trans_lig_pairs.add((i, j))
        for s_site in t.singles:
            coord_ligs.add(s_site.lig)

        if which == "trans":
            hit_trans = False
            for a, b in t.pairs:
                ia, ib = a.lig, b.lig
                if ia == ib:
                    continue
                if (ia in lig_matches_A and ib in lig_matches_B) or (
                    ia in lig_matches_B and ib in lig_matches_A
                ):
                    hit_trans = True
                    break
            if hit_trans:
                out.append(s)
            continue

        # which == "cis"
        hit_cis = False
        for ia in lig_matches_A:
            for ib in lig_matches_B:
                if ia == ib:
                    continue
                if ia not in coord_ligs or ib not in coord_ligs:
                    continue
                i, j = (ia, ib) if ia < ib else (ib, ia)
                if (i, j) not in trans_lig_pairs:
                    hit_cis = True
                    break
            if hit_cis:
                break

        if hit_cis:
            out.append(s)

    return out


def select_parents(strings: list[str], args) -> list[str]:
    """
    Central hook: choose parent complexes given CLI args.

    parent_mode:
      - all          : entire dataset
      - smarts       : SMARTS-defined ligands (catom-centered)
      - smarts_trans : SMARTS-defined ligands in trans
      - smarts_cis   : SMARTS-defined ligands in cis
    """
    mode = args.parent_mode

    if mode == "all":
        # keep order but drop exact duplicates
        parents = list(dict.fromkeys(strings))

    elif mode == "smarts":
        if not args.parent_smarts:
            raise ValueError("--parent_smarts is required when --parent_mode=smarts")
        parents = find_smarts_parents(
            strings,
            args.parent_smarts,
            require_all=getattr(args, "parent_require_all_smarts", False),
        )

    elif mode in ("smarts_trans", "smarts_cis"):
        if not args.parent_smarts_A:
            raise ValueError(
                "--parent_smarts_A is required when " "--parent_mode=smarts_trans or smarts_cis"
            )
        parents = find_smarts_cis_trans_parents(
            strings,
            smarts_A=args.parent_smarts_A,
            smarts_B=args.parent_smarts_B,
            which="trans" if mode == "smarts_trans" else "cis",
        )

    else:
        raise ValueError(f"Unknown parent_mode: {mode!r}")

    return parents


def canonical_parent_dedupe(parents: list[str]) -> list[str]:
    if canonicalize_full is None:
        return list(dict.fromkeys(parents))
    seen = set()
    uniq = []
    for s in parents:
        try:
            c = canonicalize_full(s)
        except Exception:
            c = s
        if c not in seen:
            seen.add(c)
            uniq.append(s)
    return uniq


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--input_csv")
    g.add_argument("--input_json")

    ap.add_argument("--trex_col", default="trex")
    ap.add_argument("--mode", choices=["strict", "loose"], default="strict")

    # parent selection
    ap.add_argument(
        "--parent_mode",
        choices=["all", "smarts", "smarts_trans", "smarts_cis"],
        default="all",
        help=(
            "How to select parent complexes:\n"
            "  all          : entire dataset\n"
            "  smarts       : SMARTS-defined ligands (catom-centered)\n"
            "  smarts_trans : SMARTS-defined ligands in trans by T-REX\n"
            "  smarts_cis   : SMARTS-defined ligands in cis by T-REX"
        ),
    )
    ap.add_argument(
        "--parent_smarts",
        nargs="+",
        help=(
            "SMARTS patterns for selecting parents when --parent_mode=smarts. "
            "Matches are evaluated only on coordinating atoms (catoms). "
            "Example for hydrides: --parent_smarts '[H-]'."
        ),
    )
    ap.add_argument(
        "--parent_require_all_smarts",
        action="store_true",
        help=(
            "With --parent_mode=smarts, require that each SMARTS pattern "
            "matches at least one catom in the complex."
        ),
    )
    ap.add_argument(
        "--parent_smarts_A",
        nargs="+",
        help=(
            "SMARTS patterns for 'A' ligands when parent_mode is "
            "smarts_trans or smarts_cis (catom-centered)."
        ),
    )
    ap.add_argument(
        "--parent_smarts_B",
        nargs="+",
        help=(
            "SMARTS patterns for 'B' ligands when parent_mode is "
            "smarts_trans or smarts_cis. If omitted, A-patterns are reused."
        ),
    )

    ap.add_argument("--no_parent_canon_dedupe", action="store_true")
    ap.add_argument("--output_dir", required=True)
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    strings = load_strings(args)
    parents = select_parents(strings, args)
    if not args.no_parent_canon_dedupe:
        parents = canonical_parent_dedupe(parents)

    if args.mode == "strict":
        CLASS_INV, LIGDB = build_indices_strict(strings)
    else:
        CLASS_INV, LIGDB = build_indices_loose(strings)

    with open(os.path.join(args.output_dir, "class_inv.pkl"), "wb") as f:
        pickle.dump(CLASS_INV, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(os.path.join(args.output_dir, "ligdb.pkl"), "wb") as f:
        pickle.dump(LIGDB, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(os.path.join(args.output_dir, "parents.json"), "w", encoding="utf-8") as f:
        json.dump(parents, f, ensure_ascii=False)

        meta = {
            "mode": args.mode,
            "parent_mode": args.parent_mode,
            "num_classes": len(CLASS_INV),
            "num_ligands": len(LIGDB),
            "num_parents": len(parents),
        }

    with open(os.path.join(args.output_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("[ok] saved:", meta)


if __name__ == "__main__":
    main()
