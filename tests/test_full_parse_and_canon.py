# tests/test_full_parse_and_canon.py
import sys

from trex.canon_full import canonicalize_full
from trex.model import LigandPayload, MapSite, TrexFull
from trex.parse_full import parse_trex_full, pretty_trex_full


def test_full_parse_roundtrip_bpy_ru():
    # 2,2'-bipyridine (plausible SMILES), chloride
    bpy = "n1cccc1c2ccccn2"
    cl = "[Cl-]"

    s = (
        f"Ru{{+2}} | "
        f"L=[ SMILES:{bpy}, SMILES:{bpy}, SMILES:{cl}, SMILES:{cl} ] | "
        # three pairs for octahedral; indices are illustrative
        f"MAP:{{ (1:1, 2:1), (1:2, 3:1), (2:2, 4:1) }} | "
        f"G:O"
    )

    t = parse_trex_full(s)
    # quick sanity
    assert t.metal == "Ru" and t.ox == 2 and t.G == "O"
    assert len(t.ligands) == 4 and len(t.pairs) == 3 and len(t.singles) == 0

    # pretty-print emits a stable form and is parseable again
    out = pretty_trex_full(t)
    assert "MAP:{" in out and "L=[" in out
    t2 = parse_trex_full(out)
    assert t2.metal == "Ru" and len(t2.ligands) == 4

    # Canonicalization should place the two bidentate ligands first by denticity
    tc = canonicalize_full(t2)
    first_two = [pl.text for pl in tc.ligands[:2]]
    last_two = [pl.text for pl in tc.ligands[2:]]
    assert all(bpy == x for x in first_two)
    assert all(cl == x for x in last_two)

    # MAP site ligand indices must be remapped into 1..4 consistently
    used_ligs = set()
    for a, b in tc.pairs:
        used_ligs.add(a.lig)
        used_ligs.add(b.lig)
    assert used_ligs == {1, 2, 3, 4}


def test_full_canon_hapticity_cp_vs_co():
    # Cp (η5) vs CO (η1). Provide CO first to test sorting by hapticity.
    cp = "[CH-]1C=CC=C1"
    co = "C#O"

    s = (
        f"Fe{{0}} | "
        f"L=[ SMILES:{co}, SMILES:{cp} ] | "
        # Linear toy example: one trans pair between CO and Cp pseudo-site
        f"MAP:{{ (1:1, 2:[1,2,3,4,5]) }}"
    )

    t = parse_trex_full(s)
    assert len(t.ligands) == 2 and len(t.pairs) == 1

    # After canonicalization, Cp (η=5) should sort before CO (η=1),
    # since denticity is equal (1 vs 1) and hapticity is the next key.
    tc = canonicalize_full(t)
    assert tc.ligands[0].text == cp
    assert tc.ligands[1].text == co

    # Pairs should still reference both ligands after remap, and stay a single pair
    assert len(tc.pairs) == 1
    a, b = tc.pairs[0]
    assert {a.lig, b.lig} == {1, 2}
    # Haptic atoms preserved on Cp site
    cp_site = a if a.lig == 1 and len(a.atoms) > 1 else b
    assert len(cp_site.atoms) == 5


def test_full_programmatic_build_and_pretty():
    # Build TrexFull via API to ensure pretty writer is robust.
    bpy = "n1cccc1c2ccccn2"
    t = TrexFull(
        metal="Ru",
        ox=2,
        spin=None,
        ligands=[
            LigandPayload(kind="SMILES", text=bpy),
            LigandPayload(kind="SMILES", text="[Cl-]"),
        ],
        pairs=[(MapSite(lig=1, atoms=[1]), MapSite(lig=2, atoms=[1]))],
        singles=[],
        G="T",  # toy example (not chemically accurate here)
        X=None,
    )
    s = pretty_trex_full(t)
    t2 = parse_trex_full(s)
    assert t2.metal == "Ru" and len(t2.ligands) == 2 and len(t2.pairs) == 1
