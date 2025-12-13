# T-REX: Trans-Pairs Relations EXpression

**T-REX** is a modular string notation and Python library designed for the representation, manipulation, and canonicalization of Transition Metal Complexes (TMCs). 

Unlike standard SMILES which often struggle with the dynamic coordination spheres of metals, T-REX explicitly encodes the metal center, oxidation state, ligand payloads (SMILES/SELFIES), and the geometric **trans-pair relations** of the coordination sphere.

## Key Features

* **3D to String:** Convert XYZ coordinates into T-REX strings with automatic ligand detection, charge estimation (EHT), and geometric classification. (xyz_to_trex.py)
* **String to Graph:** Deterministic conversion of T-REX strings into RDKit `Mol` objects, preserving dative bonds and adding virtual "trans" edges. (trex2mol.py)
* **Canonicalization:** Robust canonicalization handling ligand permutations, internal ligand symmetry (graph & ECFP), and stereoisomer equivalence. (canon_full.py)
* **Enumeration:** Combinatorial generation of all valid stereoisomers for a given coordination formula. (enumerate_trex.py)

## Stand-alone scripts

* **Generative ligand substitution:** Generate novel structures through ligand substitution based on ligand topology matching: (build_indices_and_parents.py>enumerate_children_mp.py>dedupe_canonical_batch.py)
* **Graph Neural Networks:** GNNs using T-REX (MPNN.py - standard message passing neural network. HyperMPNN.py - hybrid message passing neural network with hyperedges)

## Installation

### Prerequisites
T-REX relies on **RDKit**. It is recommended to use Conda/Mamba.

###  Installation
1. Clone the repository:
   ```bash
   git clone [https://github.com/iliak14/trex.git](https://github.com/iliak14/trex.git)
   cd trex
2. Create Environment
   conda env create -f environment.yml
   conda activate trex
3. Install using pip
   pip install -e .
