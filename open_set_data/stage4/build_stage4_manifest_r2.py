"""Stage 4 manifest revision r2 (evaluation-design revision; nothing trained).

Derived from stage4_manifest.csv (r1, checksum-verified, left unchanged).
Exactly two changes:

1. `bolero deep blue` (40 images, other_val) -> `excluded_unverified_label`.
   The Oxford 102 download has numeric labels only (imagelabels.mat: class 45);
   the species name comes from an external mapping and is flagged
   `unverified_name` in eligibility v6. It cannot be verified from the dataset,
   so it is excluded from validation (and from every other use).

2. The 373 `source_diagnostic` images are split into
   `diagnostic_permanent` (evaluation only, never trained/validated/selected on) and
   `variant_b_pool`      (known-class training pool, used only if variant A fails
                          the predeclared source-bias check).
   Groups stay together: two images are grouped if they meet the r1
   near-duplicate rule (exact, pHash <= 6 or cosine >= 0.90) or the duplicate
   scan marked them as a candidate pair of the same species (5 pairs in total). Within each species, groups are placed largest first (ties in
   seeded random order) on whichever side currently has fewer images; an exact
   tie is broken by the seeded generator.

All r1 checks are re-run, plus checks for the two changes. Writes
stage4_manifest_r2.csv, stage4_manifest_r2.json and diagnostic_split_r2.csv
only if every check passes; refuses to overwrite.
"""
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
R1_CSV, R1_JSON = HERE / "stage4_manifest.csv", HERE / "stage4_manifest.json"
ELIG = BASE / "open_set_data/eligibility/v6/eligibility_v6.csv"
PAIRS = BASE / "open_set_data/manifests/duplicate_pairs.csv"
OUT_CSV, OUT_JSON = HERE / "stage4_manifest_r2.csv", HERE / "stage4_manifest_r2.json"
OUT_DIAG = HERE / "diagnostic_split_r2.csv"

DIAG_SEED = 20261212
UNVERIFIED_SPECIES = "bolero deep blue"
PHASH_MAX, COSINE_MIN = 6, 0.90
SMALL_SPECIES = 50
USED_ROLES = ("known_train", "known_val", "known_test", "other_train", "other_val", "other_test",
              "unknown_val", "unknown_test", "diagnostic_permanent", "variant_b_pool")
SPECIES_ROLES = ("other_train", "other_val", "other_test", "hard_negative_reserved", "unknown_val", "unknown_test")
# Roles defined by Stage 4. known_* and unknown_* are inherited unchanged from
# eligibility v6 / Stage 3; their unverified-name flags are reported, not changed.
STAGE4_DEFINED_ROLES = ("other_train", "other_val", "other_test", "diagnostic_permanent", "variant_b_pool")
ORDER = USED_ROLES + ("other_cap_excess", "hard_negative_reserved", "excluded_near_duplicate_rule",
                      "excluded_unverified_label")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def is_near_duplicate(p):
    return p["exact"] == "yes" or int(p["phash_distance"]) <= PHASH_MAX or float(p["cosine"]) >= COSINE_MIN


def main():
    for p in (OUT_CSV, OUT_JSON, OUT_DIAG):
        if p.exists():
            raise SystemExit(f"{p.name} already exists - refusing to overwrite")
    r1_meta = json.loads(R1_JSON.read_text())
    if sha256(R1_CSV) != r1_meta["outputs_sha256"][R1_CSV.name] or not all(r1_meta["checks"].values()):
        raise SystemExit("r1 manifest does not match its metadata")
    if sha256(ELIG) != r1_meta["inputs_sha256"][ELIG.name] or sha256(PAIRS) != r1_meta["inputs_sha256"][PAIRS.name]:
        raise SystemExit("eligibility v6 or duplicate_pairs.csv changed since r1")
    r1 = list(csv.DictReader(R1_CSV.open(newline="")))
    columns = list(r1[0].keys())
    rows = [dict(r) for r in r1]
    elig_flags = {r["image_path"]: r["info_flags"] for r in csv.DictReader(ELIG.open(newline=""))}

    # 1. unverified label
    for r in rows:
        if r["species_name"] == UNVERIFIED_SPECIES:
            r.update(stage4_role="excluded_unverified_label", label="-1", class_name="")

    # 2. diagnostic split with near-duplicate groups kept together
    diag = [r for r in rows if r["stage4_role"] == "source_diagnostic"]
    diag_paths = {r["image_path"] for r in diag}
    parent = {p: p for p in diag_paths}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    # Grouping rule for the split: the near-duplicate rule, or a candidate pair
    # from the duplicate scan between two images of the same species.
    diag_species_of = {r["image_path"]: r["species_name"] for r in diag}
    internal_pairs = []
    with PAIRS.open(newline="") as f:
        for p in csv.DictReader(f):
            if p["path_a"] in diag_paths and p["path_b"] in diag_paths and (
                    is_near_duplicate(p) or (p["candidate"] == "yes"
                                             and diag_species_of[p["path_a"]] == diag_species_of[p["path_b"]])):
                internal_pairs.append((p["pair_id"], p["path_a"], p["path_b"]))
                parent[find(p["path_a"])] = find(p["path_b"])
    groups = defaultdict(list)
    for r in diag:
        groups[find(r["image_path"])].append(r)
    group_id = {}
    for k, members in enumerate(sorted((g for g in groups.values() if len(g) > 1),
                                       key=lambda g: min(m["image_path"] for m in g)), 1):
        for m in members:
            group_id[m["image_path"]] = f"D{k:02d}"

    rng = random.Random(DIAG_SEED)
    assignment = {}
    for species in sorted({r["species_name"] for r in diag}):
        sp_groups = sorted((g for g in groups.values() if g[0]["species_name"] == species),
                           key=lambda g: min(m["image_path"] for m in g))
        rng.shuffle(sp_groups)
        sp_groups.sort(key=lambda g: -len(g))            # stable: random order among equal sizes
        n = {"diagnostic_permanent": 0, "variant_b_pool": 0}
        for g in sp_groups:
            a, b = n["diagnostic_permanent"], n["variant_b_pool"]
            side = ("diagnostic_permanent" if a < b else "variant_b_pool" if b < a
                    else rng.choice(["diagnostic_permanent", "variant_b_pool"]))
            n[side] += len(g)
            for m in g:
                assignment[m["image_path"]] = side
    for r in rows:
        if r["image_path"] in assignment:
            r["stage4_role"] = assignment[r["image_path"]]

    # ------------------------------------------------------------- checks
    role_of = {r["image_path"]: r["stage4_role"] for r in rows}
    used = [r for r in rows if r["stage4_role"] in USED_ROLES]
    changed = [(a["image_path"], a["stage4_role"], b["stage4_role"]) for a, b in zip(r1, rows) if a != b]
    species = defaultdict(set)
    for r in rows:
        if r["species_name"] and r["stage4_role"] in SPECIES_ROLES:
            species[r["stage4_role"]].add(r["species_name"])
    overlap = {f"{a}&{b}": sorted(species[a] & species[b]) for i, a in enumerate(SPECIES_ROLES)
               for b in SPECIES_ROLES[i + 1:] if species[a] & species[b]}
    cross = Counter()
    with PAIRS.open(newline="") as f:
        for p in csv.DictReader(f):
            a, b = role_of.get(p["path_a"]), role_of.get(p["path_b"])
            if a in USED_ROLES and b in USED_ROLES and a != b and is_near_duplicate(p):
                cross[f"{min(a, b)}&{max(a, b)}"] += 1
    sha_roles = defaultdict(set)
    for r in used:
        sha_roles[r["sha256"]].add(r["stage4_role"])
    split_counts = Counter((r["species_name"], r["stage4_role"]) for r in rows
                           if r["stage4_role"] in ("diagnostic_permanent", "variant_b_pool"))
    diag_species = sorted({r["species_name"] for r in diag})
    max_group = Counter(group_id.values()).most_common(1)[0][1] if group_id else 1
    group_sides = defaultdict(set)
    for p, g in group_id.items():
        group_sides[g].add(assignment[p])
    counts = Counter(r["stage4_role"] for r in rows)
    other_val_species = Counter(r["species_name"] for r in rows if r["stage4_role"] == "other_val")
    other_test_species = Counter(r["species_name"] for r in rows if r["stage4_role"] == "other_test")

    checks = {
        "r1_rows_unchanged_except_two_changes": len(rows) == len(r1) and all(
            p in assignment or role_of[p] == "excluded_unverified_label" for p, _, _ in changed),
        "unverified_species_fully_excluded": counts["excluded_unverified_label"] == 40
        and UNVERIFIED_SPECIES not in {r["species_name"] for r in used},
        "no_stage4_defined_role_flagged_unverified_name": not any(
            elig_flags.get(r["image_path"]) == "unverified_name" for r in used if r["stage4_role"] in STAGE4_DEFINED_ROLES),
        "all_373_diagnostic_images_assigned": len(assignment) == 373 == len(diag),
        "near_duplicate_groups_kept_together": all(len(s) == 1 for s in group_sides.values()),
        "five_internal_near_duplicate_pairs": len(internal_pairs) == 5,
        "species_halves_differ_by_at_most_largest_group": all(
            abs(split_counts[(s, "diagnostic_permanent")] - split_counts[(s, "variant_b_pool")]) <= max_group
            for s in diag_species),
        "no_species_overlap_between_roles": not overlap,
        "no_near_duplicate_pair_across_used_roles": not cross,
        "no_sha256_in_two_used_roles": all(len(v) == 1 for v in sha_roles.values()),
        "image_paths_unique": len(role_of) == len(rows),
        "all_used_sha256_match": all(sha256(BASE / r["image_path"]) == r["sha256"] for r in used),
    }
    if not all(checks.values()):
        print(json.dumps({"checks": checks, "overlap": overlap, "cross": cross}, indent=2))
        raise SystemExit("checks failed - nothing written")

    rows.sort(key=lambda r: ORDER.index(r["stage4_role"]))
    with OUT_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)
    diag_rows = sorted(({"image_path": r["image_path"], "sha256": r["sha256"], "species_name": r["species_name"],
                         "class_name": r["class_name"], "near_duplicate_group": group_id.get(r["image_path"], ""),
                         "assignment": assignment[r["image_path"]]} for r in diag),
                       key=lambda d: (d["assignment"], d["species_name"], d["image_path"]))
    with OUT_DIAG.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(diag_rows[0].keys()))
        w.writeheader()
        w.writerows(diag_rows)
    meta = {
        "stage": 4, "revision": "r2", "derived_from": {R1_CSV.name: sha256(R1_CSV), R1_JSON.name: sha256(R1_JSON)},
        "class_names": r1_meta["class_names"], "diagnostic_split_seed": DIAG_SEED,
        "changes_from_r1": {
            "excluded_unverified_label": {"species": UNVERIFIED_SPECIES, "images": 40, "previous_role": "other_val",
                                          "evidence": "Oxford 102 files hold numeric labels only (imagelabels.mat class 45); "
                                                      "the name comes from an external mapping and is flagged unverified_name "
                                                      "in eligibility v6; no dataset file confirms it."},
            "source_diagnostic_split": {"seed": DIAG_SEED, "internal_near_duplicate_pairs": [p[0] for p in internal_pairs],
                                        "per_species": {s: {"diagnostic_permanent": split_counts[(s, "diagnostic_permanent")],
                                                            "variant_b_pool": split_counts[(s, "variant_b_pool")]}
                                                        for s in diag_species}},
        },
        "species": {"other_train": sorted(species["other_train"]), "other_val": sorted(species["other_val"]),
                    "other_test": sorted(species["other_test"]), "hard_negative_reserved": sorted(species["hard_negative_reserved"])},
        "small_species_flag_below": SMALL_SPECIES,
        "small_species": {"other_val": {s: n for s, n in sorted(other_val_species.items()) if n < SMALL_SPECIES},
                          "other_test": {s: n for s, n in sorted(other_test_species.items()) if n < SMALL_SPECIES}},
        "role_counts": dict(sorted(counts.items())),
        "inherited_unverified_name_flags": {
            f"{role}|{sp}": n for (role, sp), n in sorted(Counter(
                (r["stage4_role"], r["species_name"]) for r in used
                if elig_flags.get(r["image_path"]) == "unverified_name").items())},
        "evaluation_boundaries": {
            "other_test": "fresh species; specialist-only evaluation (the Stage 3 gate was trained on these species as flowers)",
            "unknown_test": "previously used once in Stage 3; not an untouched independent test",
            "diagnostic_permanent": "untouched; evaluation only (source-bias check)",
            "variant_b_pool": "unused unless variant A fails the predeclared source-bias check",
        },
        "checks": checks,
        "inputs_sha256": {R1_CSV.name: sha256(R1_CSV), ELIG.name: sha256(ELIG), PAIRS.name: sha256(PAIRS),
                          Path(__file__).name: sha256(__file__)},
        "outputs_sha256": {OUT_CSV.name: sha256(OUT_CSV), OUT_DIAG.name: sha256(OUT_DIAG)},
    }
    OUT_JSON.write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: meta[k] for k in ("changes_from_r1", "small_species", "role_counts", "checks")}, indent=1))


if __name__ == "__main__":
    main()
