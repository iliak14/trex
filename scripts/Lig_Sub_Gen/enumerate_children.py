#!/usr/bin/env python3
"""
enumerate_children_mp.py
Multiprocessing enumeration (per site) producing:
  • all single substitutions, and
  • ~N random double substitutions (default 1000) per parent.

Writes newline-delimited T-REX to children_raw.jsonl, with a live progress display.

Inputs: --state_dir from Script 1 (class_inv.pkl, ligdb.pkl, parents.json)
Output: --output_jsonl (one T-REX per line)
"""

import argparse
import bisect
import json
import os
import pickle
import random
import sys
import time
import uuid
from copy import deepcopy
from multiprocessing import get_context

from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

# ---- parse/pretty ----
try:
    from trex.parse_full import parse_trex_full, pretty_trex_full
except Exception:
    from parse_full import parse_trex_full, pretty_trex_full


# --- role-preserving mapping helpers (preserve intra-ligand trans roles) ---
def _adj_from_pairs(pairs, dent):
    adj = [set() for _ in range(dent)]
    for i, j in pairs:
        adj[i].add(j)
        adj[j].add(i)
    return adj


def _compute_role_map(orig_pairs, cand_pairs, dent):
    """
    Find a bijection map_[orig]=cand so the candidate's intra-ligand trans edges
    correspond to the original's. Returns list of length dent or None if impossible.
    """
    if dent <= 1:
        return list(range(dent))
    if len(orig_pairs) != len(cand_pairs):
        return None
    if not orig_pairs and not cand_pairs:
        return list(range(dent))

    A_o = _adj_from_pairs(orig_pairs, dent)
    A_c = _adj_from_pairs(cand_pairs, dent)
    deg_o = [len(A_o[i]) for i in range(dent)]
    deg_c = [len(A_c[i]) for i in range(dent)]
    if sorted(deg_o) != sorted(deg_c):
        return None

    by_deg_c = {}
    for ci, d in enumerate(deg_c):
        by_deg_c.setdefault(d, []).append(ci)

    order = sorted(range(dent), key=lambda i: (-deg_o[i], i))
    mapping = [-1] * dent
    used = [False] * dent

    def consistent(k):
        oi = order[k]
        ci = mapping[oi]
        for kk in range(k):
            oj = order[kk]
            cj = mapping[oj]
            if cj == -1:
                continue
            if (oj in A_o[oi]) != (cj in A_c[ci]):
                return False
        return True

    def dfs(k):
        if k == dent:
            return True
        oi = order[k]
        d = deg_o[oi]
        for ci in by_deg_c.get(d, []):
            if used[ci]:
                continue
            mapping[oi] = ci
            used[ci] = True
            if consistent(k) and dfs(k + 1):
                return True
            mapping[oi] = -1
            used[ci] = False
        return False

    return mapping if dfs(0) else None


# ------------ globals loaded by initializer ------------
G_CLASS_INV = None
G_LIGDB = None
G_PER_SLOT_CAP = 0
G_TMP_DIR = None
G_DOUBLE_SAMPLES = 1000
G_RNG = None  # per-process RNG


def _init_worker(class_inv_path, ligdb_path, per_slot_cap, double_samples, seed, tmp_dir):
    """Load heavy dicts + config once per worker."""
    global G_CLASS_INV, G_LIGDB, G_PER_SLOT_CAP, G_DOUBLE_SAMPLES, G_TMP_DIR, G_RNG
    with open(class_inv_path, "rb") as f:
        G_CLASS_INV = pickle.load(f)
    with open(ligdb_path, "rb") as f:
        G_LIGDB = pickle.load(f)
    G_PER_SLOT_CAP = int(per_slot_cap)
    G_DOUBLE_SAMPLES = int(double_samples)
    G_TMP_DIR = tmp_dir
    # per-process deterministic seed (if provided), decorrelated by pid
    base = int(seed) if seed is not None else None
    if base is None:
        G_RNG = random.Random(time.time_ns() ^ os.getpid())
    else:
        G_RNG = random.Random((base << 16) ^ os.getpid())


# ------------ string-only planning & rendering ------------


def _rank_map_for_smi(smi: str):
    atoms_lists = G_LIGDB[smi]["site_atoms"]
    return {tuple(sorted(a)): r for r, a in enumerate(atoms_lists)}


def _plan_parent_string_only(parent_str: str):
    """
    Return (t, plan) or (None, None) if not a hydride parent or parsing fails.
    plan = {'ligs': [...], 'slots': [...]}
    """
    try:
        t = parse_trex_full(parent_str)
    except Exception:
        return None, None

    ligs = []
    slots = []
    for pos, lig in enumerate(t.ligands, start=1):
        smi = lig.text if getattr(lig, "kind", None) == "SMILES" else None
        if smi is None or smi not in G_LIGDB:
            ligs.append({"smi": smi, "rank_map": {}})
            continue

        ligs.append({"smi": smi, "rank_map": _rank_map_for_smi(smi)})

        class_key = G_LIGDB[smi]["class"]
        cands = [c for c in G_CLASS_INV.get(class_key, []) if c != smi]
        if cands:
            slots.append(
                {
                    "lig_idx": pos,
                    "orig_smi": smi,
                    "orig_atoms": G_LIGDB[smi]["site_atoms"],
                    "orig_trans_pairs": G_LIGDB[smi].get("site_trans_pairs", []),
                    "cand_smis": cands,
                    "cand_atoms": [G_LIGDB[c]["site_atoms"] for c in cands],
                    "class_key": class_key,
                }
            )

    return t, {"ligs": ligs, "slots": slots}


def _render_apply_swaps(t, plan, swaps):
    """
    swaps: list[(slot_index, cand_index)] — only those slots change.
    Preserves intra-ligand trans roles via a role map (orig_site_idx -> cand_site_idx).
    """
    t2 = deepcopy(t)

    # Build role maps for swapped ligands
    role_maps = {}  # slot_index -> list[int] (len = dent)
    for sidx, cidx in swaps:
        slot = plan["slots"][sidx]
        dent = len(slot["orig_atoms"])
        orig_pairs = slot.get("orig_trans_pairs", [])
        cand_smi = slot["cand_smis"][cidx]
        cand_pairs = G_LIGDB.get(cand_smi, {}).get("site_trans_pairs", [])
        rm = _compute_role_map(orig_pairs, cand_pairs, dent)
        role_maps[sidx] = rm if rm is not None else list(range(dent))  # identity fallback

    # swap SMILES
    for sidx, cidx in swaps:
        slot = plan["slots"][sidx]
        t2.ligands[slot["lig_idx"] - 1].text = slot["cand_smis"][cidx]

    lig_rank = {i + 1: plan["ligs"][i]["rank_map"] for i in range(len(plan["ligs"]))}
    slot_for_pos = {slot["lig_idx"]: j for j, slot in enumerate(plan["slots"])}
    swaps_dict = dict(swaps)

    def _new_atoms(lig_pos, atoms_tuple):
        j = slot_for_pos.get(lig_pos, None)
        r = lig_rank.get(lig_pos, {}).get(tuple(sorted(atoms_tuple)))
        if r is None:
            return list(atoms_tuple)
        # not swapped: keep original site atoms in the persisted site order
        if j is None or j not in swaps_dict:
            return list(plan["slots"][j]["orig_atoms"][r]) if j is not None else list(atoms_tuple)
        # swapped: use role map to pick the correct candidate site index
        cidx = swaps_dict[j]
        rm = role_maps.get(j)
        rr = r if (rm is None or r >= len(rm)) else rm[r]
        return list(plan["slots"][j]["cand_atoms"][cidx][rr])

    # pairs
    new_pairs = []
    for a, b in t.pairs:
        aa = deepcopy(a)
        bb = deepcopy(b)
        aa.atoms = _new_atoms(a.lig, a.atoms)
        bb.atoms = _new_atoms(b.lig, b.atoms)
        new_pairs.append((aa, bb))
    t2.pairs = new_pairs

    # singles
    new_singles = []
    for s in t.singles:
        ss = deepcopy(s)
        ss.atoms = _new_atoms(s.lig, s.atoms)
        new_singles.append(ss)
    t2.singles = new_singles

    return t2


#    def _new_atoms(lig_pos, atoms_tuple):
#        j = slot_for_pos.get(lig_pos, None)
#        r = lig_rank.get(lig_pos, {}).get(tuple(sorted(atoms_tuple)))
#        if r is None:
#            return list(atoms_tuple)
#        if j is None or j not in swaps_dict:
#            return list(plan["slots"][j]["orig_atoms"][r]) if j is not None else list(atoms_tuple)
#        cidx = swaps_dict[j]
#        return list(plan["slots"][j]["cand_atoms"][cidx][r])

# pairs
#    new_pairs = []
#    for a, b in t.pairs:
#        aa = deepcopy(a); bb = deepcopy(b)
#        aa.atoms = _new_atoms(a.lig, a.atoms)
#        bb.atoms = _new_atoms(b.lig, b.atoms)
#        new_pairs.append((aa, bb))
#    t2.pairs = new_pairs
#
# singles
#    new_singles = []
#    for s in t.singles:
#        ss = deepcopy(s)
#        ss.atoms = _new_atoms(s.lig, s.atoms)
#        new_singles.append(ss)
#    t2.singles = new_singles
#
#    return t2

# ------------ enumeration: all 1-swap + sampled 2-swap ------------


def _enumerate_one_and_sampled_two(parent_str: str) -> list[str]:
    """
    Return list of pretty T-REX strings consisting of:
      • all single substitutions (per site, optionally capped per slot)
      • ~G_DOUBLE_SAMPLES random double substitutions (weighted by pair size)
    Hydride is preserved.
    """
    t, plan = _plan_parent_string_only(parent_str)
    if t is None:
        return []

    out: list[str] = []

    # ---- all single substitutions ----
    for sidx, slot in enumerate(plan["slots"]):
        m = (
            len(slot["cand_smis"])
            if G_PER_SLOT_CAP <= 0
            else min(G_PER_SLOT_CAP, len(slot["cand_smis"]))
        )
        for cidx in range(m):
            child = _render_apply_swaps(t, plan, [(sidx, cidx)])
            out.append(pretty_trex_full(child))

    # ---- sampled double substitutions ----
    S = len(plan["slots"])
    if S >= 2 and G_DOUBLE_SAMPLES > 0:
        # build pair list and weights = si * sj
        pairs = []
        weights = []
        sizes = [len(plan["slots"][i]["cand_smis"]) for i in range(S)]
        for i in range(S - 1):
            si = sizes[i]
            if si == 0:
                continue
            for j in range(i + 1, S):
                sj = sizes[j]
                if sj == 0:
                    continue
                w = si * sj
                if w > 0:
                    pairs.append((i, j, si, sj))
                    weights.append(w)

        if weights:
            total = sum(weights)
            # If the total exact combos is small, enumerate all of them (rare but safe)
            target = min(G_DOUBLE_SAMPLES, total)

            # cumulative weights for weighted pair selection
            cume = []
            acc = 0
            for w in weights:
                acc += w
                cume.append(acc)

            seen = set()
            attempts = 0
            max_attempts = target * 20  # avoid pathological loops

            while len(seen) < target and attempts < max_attempts:
                attempts += 1
                # choose a pair proportional to si*sj
                r = G_RNG.randrange(total)  # 0..total-1
                k = bisect.bisect_left(cume, r + 1)
                i, j, si, sj = pairs[k]
                # choose random candidate indices
                ci = G_RNG.randrange(si)
                cj = G_RNG.randrange(sj)
                key = (i, ci, j, cj)
                if key in seen:
                    continue
                seen.add(key)
                child = _render_apply_swaps(t, plan, [(i, ci), (j, cj)])
                out.append(pretty_trex_full(child))

    return out


# ------------ worker ------------


def _worker(parent: str) -> tuple[str, int, int]:
    """
    Per-parent worker.
    Writes a JSON shard containing: { parent_string: [list_of_child_strings] }
    """
    shard = os.path.join(G_TMP_DIR, f"shard_{uuid.uuid4().hex}.json")
    n_ok = n_err = 0
    try:
        lines = _enumerate_one_and_sampled_two(parent)

        # Structure: { parent_key: [child1, child2, ...] }
        data = {parent: lines}

        with open(shard, "w", encoding="utf-8") as f:
            json.dump(data, f)

        n_ok = len(lines)
    except Exception as e:
        # On error, write an empty dict for this parent to avoid file-not-found issues later
        with open(shard, "w", encoding="utf-8") as f:
            json.dump({parent: []}, f)
        n_err = 1
        print(f"[worker-error] {e}", file=sys.stderr, flush=True)

    return shard, n_ok, n_err


# ------------ small progress helper ------------


def _fmt_time(sec: float) -> str:
    if sec < 60:
        return f"{sec:5.1f}s"
    m, s = divmod(int(sec), 60)
    if m < 60:
        return f"{m:02d}m{s:02d}s"
    h, m = divmod(m, 60)
    return f"{h:02d}h{m:02d}m"


def _print_progress(done, total, n_children, n_failed, start_ts, last_print, interval):
    now = time.time()
    if last_print is None or (now - last_print) >= interval or done == total:
        elapsed = now - start_ts
        rate = done / elapsed if elapsed > 0 else 0.0
        eta = (total - done) / rate if rate > 0 else float("inf")
        msg = (
            f"\r[prog] parents {done}/{total} "
            f"| children {n_children:,} "
            f"| failed {n_failed} "
            f"| elapsed {_fmt_time(elapsed)} "
            f"| eta {_fmt_time(eta)}"
        )
        print(msg, end="", file=sys.stderr, flush=True)
        return now
    return last_print


# ------------ main ------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--state_dir",
        required=True,
        help="Directory from script 1 (class_inv.pkl, ligdb.pkl, parents.json)",
    )
    ap.add_argument("--output_jsonl", required=True, help="Output newline-delimited children (raw)")
    ap.add_argument(
        "--output_map_jsonl", required=True, help="Output 2: JSONL mapping {parent: [children]}"
    )
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument(
        "--per_slot_cap",
        type=int,
        default=0,
        help="Cap candidates per slot for SINGLE swaps (0 = all)",
    )
    ap.add_argument(
        "--double_samples",
        type=int,
        default=1000,
        help="Number of RANDOM DOUBLE substitutions per parent",
    )
    ap.add_argument(
        "--random_seed", type=int, default=None, help="Seed for reproducible sampling (optional)"
    )
    ap.add_argument(
        "--progress_interval", type=float, default=0.5, help="Seconds between progress updates"
    )
    args = ap.parse_args()

    with open(os.path.join(args.state_dir, "parents.json"), encoding="utf-8") as f:
        parents = json.load(f)
    class_inv_path = os.path.join(args.state_dir, "class_inv.pkl")
    ligdb_path = os.path.join(args.state_dir, "ligdb.pkl")

    tmp_dir = os.path.join(args.state_dir, "tmp_enum")
    os.makedirs(tmp_dir, exist_ok=True)

    ctx = get_context("spawn")  # cross-platform

    start_ts = time.time()
    last_print = None
    total = len(parents)
    done = n_children = n_failed = 0

    # open output file and stream shards as they complete
    with (
        open(args.output_jsonl, "w", encoding="utf-8") as out_raw,
        open(args.output_map_jsonl, "w", encoding="utf-8") as out_map,
        ctx.Pool(
            processes=args.processes,
            initializer=_init_worker,
            initargs=(
                class_inv_path,
                ligdb_path,
                args.per_slot_cap,
                args.double_samples,
                args.random_seed,
                tmp_dir,
            ),
        ) as pool,
    ):
        for shard, n_ok, n_err in pool.imap_unordered(_worker, parents, chunksize=1):
            done += 1
            n_children += n_ok
            n_failed += n_err

            if os.path.exists(shard):
                try:
                    with open(shard, encoding="utf-8") as f:
                        # Load the structured data: {parent: [c1, c2...]}
                        data_map = json.load(f)

                    # 1. Write to Map File (JSONL format)
                    # json.dump writes the dict to the file, then we add a newline
                    json.dump(data_map, out_map)
                    out_map.write("\n")

                    # 2. Write to Raw File (Just children)
                    # Extract the list of values (children)
                    for _parent_key, children_list in data_map.items():
                        for child in children_list:
                            out_raw.write(child + "\n")

                except Exception as e:
                    print(f"[main-error] could not process shard {shard}: {e}", file=sys.stderr)
                finally:
                    os.remove(shard)

            last_print = _print_progress(
                done, total, n_children, n_failed, start_ts, last_print, args.progress_interval
            )

        print(file=sys.stderr)

    print(f"[ok] wrote {n_children} children.")
    print(f"   - Raw strings: {args.output_jsonl}")
    print(f"   - Parent maps: {args.output_map_jsonl}")
    print(f"   - Failed parents: {n_failed}")


if __name__ == "__main__":
    main()
