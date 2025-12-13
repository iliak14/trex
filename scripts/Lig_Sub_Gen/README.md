Scripts for ligand substitution generation from T-REX datasets

build_indices_and_parents.py --> Use a T-REX dataset to generate a parent set with SMARTS rules and ligand classes
enumerate_children.py --> Enumerate single ligand substitution with random double substitution sampling using the parent set and ligand classes
dedupe_canonical.py --> Canonicalize using RDKit-free canonicalizer and remove duplicates
