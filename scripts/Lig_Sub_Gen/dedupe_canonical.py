#!/usr/bin/env python3
"""
dedupe_canonical_batch.py
Phase 1: Read children_raw.jsonl, batch-canonicalize, and write unique global list.
Phase 2: Read children_map.jsonl, canonicalize children per parent, and write clean map.

Outputs:
  • children_dedup.jsonl      (newline-delimited, unique canonical T-REX)
  • children_dedup.json       (JSON list of unique canonical T-REX)
  • children_map_dedup.jsonl  (Mapping {parent: [unique_canonical_children]})
"""

import argparse
import json
import sys

# Try/except block to handle potential import paths depending on your folder structure
try:
    from trex.canon_fast import canonicalize_fast_string
except ImportError:
    # Fallback if running locally without package structure
    from canon_fast import canonicalize_fast_string

PROGRESS_STEP = 1000


def canonicalize_batch(lines):
    """
    Canonicalize a list of strings.
    Returns a list of valid canonical strings (skips empty/invalid).
    """
    out = []
    for s in lines:
        s = s.strip()
        if not s:
            continue
        # canonicalize_fast_string usually returns the string or ''/None on failure
        # Adjust based on your specific canon_fast implementation
        can = canonicalize_fast_string(s)
        if can:
            out.append(can)
    return out


def process_global_dedupe(args):
    """
    Reads the raw flat file, creates the global set of unique strings.
    """
    print(f"--- Phase 1: Global Deduplication from {args.input_jsonl} ---", file=sys.stderr)
    seen = set()
    uniq_lines = []
    written = 0
    processed = 0
    buf = []

    with (
        open(args.input_jsonl, encoding="utf-8") as fin,
        open(args.output_dedup_jsonl, "w", encoding="utf-8") as fout,
    ):
        for line in fin:
            buf.append(line)
            if len(buf) >= args.batch:
                canon = canonicalize_batch(buf)
                for s in canon:
                    if s not in seen:
                        seen.add(s)
                        fout.write(s + "\n")
                        uniq_lines.append(s)
                        written += 1

                processed += len(buf)
                buf.clear()

                if processed % (PROGRESS_STEP * 10) == 0:
                    print(
                        f"\r[Phase 1] processed {processed:,} | unique {written:,}",
                        end="",
                        file=sys.stderr,
                        flush=True,
                    )

        # Process remaining buffer
        if buf:
            canon = canonicalize_batch(buf)
            for s in canon:
                if s not in seen:
                    seen.add(s)
                    fout.write(s + "\n")
                    uniq_lines.append(s)
                    written += 1
            processed += len(buf)

    print(f"\r[Phase 1] processed {processed:,} | unique {written:,}", file=sys.stderr)

    # Write the JSON array version
    print(f"--- Writing JSON Array to {args.output_dedup_json} ---", file=sys.stderr)
    with open(args.output_dedup_json, "w", encoding="utf-8") as f:
        json.dump(uniq_lines, f, ensure_ascii=False)

    return written


def process_map_file(args):
    """
    Reads the map file {parent: [children]}, canonicalizes children,
    deduplicates per parent, and writes new map.
    """
    print(f"--- Phase 2: Updating Dictionary Map from {args.input_map_jsonl} ---", file=sys.stderr)

    processed = 0

    with (
        open(args.input_map_jsonl, encoding="utf-8") as fin,
        open(args.output_dedup_map_jsonl, "w", encoding="utf-8") as fout,
    ):
        for line in fin:
            try:
                data = json.loads(line)
                # data is likely { "parent_str": ["child1", "child2"...] }
                # or strictly one key per line based on previous script

                new_data = {}

                for parent, children in data.items():
                    # 1. Canonicalize all children for this parent
                    # We reuse canonicalize_batch as it handles the loop and filtering
                    canon_children = canonicalize_batch(children)

                    # 2. Local Dedupe (ensure no duplicates for this specific parent)
                    # Use sorted(list(set(...))) for deterministic output
                    unique_children = sorted(list(set(canon_children)))

                    new_data[parent] = unique_children

                # Write the cleaned object immediately
                json.dump(new_data, fout, ensure_ascii=False)
                fout.write("\n")

                processed += 1
                if processed % PROGRESS_STEP == 0:
                    print(
                        f"\r[Phase 2] processed {processed:,} parents",
                        end="",
                        file=sys.stderr,
                        flush=True,
                    )

            except json.JSONDecodeError:
                continue

    print(f"\r[Phase 2] processed {processed:,} parents", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    # Input
    ap.add_argument("--input_jsonl", required=True, help="Raw flat file of children strings")
    ap.add_argument("--input_map_jsonl", required=True, help="Raw map file {parent: [children]}")

    # Output Global
    ap.add_argument(
        "--output_dedup_jsonl", required=True, help="Unique global strings (line separated)"
    )
    ap.add_argument("--output_dedup_json", required=True, help="Unique global strings (json array)")

    # Output Map
    ap.add_argument(
        "--output_dedup_map_jsonl",
        required=True,
        help="Cleaned map file {parent: [unique_children]}",
    )

    ap.add_argument("--batch", type=int, default=20000)
    args = ap.parse_args()

    # 1. Dedupe Global List
    count_global = process_global_dedupe(args)

    # 2. Update/Clean Map File
    process_map_file(args)

    print("\n[DONE]")
    print(f"Global Unique Count: {count_global}")
    print(f"Saved Global List:   {args.output_dedup_jsonl}")
    print(f"Saved Global JSON:   {args.output_dedup_json}")
    print(f"Saved Clean Map:     {args.output_dedup_map_jsonl}")


if __name__ == "__main__":
    main()
