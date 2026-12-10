"""Build the frozen Stage 4 manifest (six-class specialist with an "other flower" class).

Input (read only, checksum-verified): eligibility v6, its audit, and the
duplicate-pair scan (open_set_data/manifests/duplicate_pairs.csv).

Species-level split of the 57 reserved Oxford training species (37 / 10 / 10):
  - the 9 species flagged `lookalike_check` belong to the 37 training-side
    species but are held back as `hard_negative_reserved` (separate experiment);
  - `other_val` and `other_test` (10 species each) are drawn from the other 48
    species: species sorted by image count, cut into 10 size strata, and one
    validation and one test species drawn per stratum (seed SPLIT_SEED);
  - the remaining 28 species are `other_train`.
Every "other" species is capped at 100 images (seed CAP_SEED); dropped images
get the role `other_cap_excess`.

Other roles, copied from eligibility v6 (unchanged):
  known_train / known_val / known_test   Kaggle, labels 0-4
  unknown_val / unknown_test             Oxford species of Stage 3
  source_diagnostic                      the 373 Oxford images of rose, sunflower,
                                         oxeye daisy and common dandelion; evaluation
                                         only, never trained on or used for selection

Writes stage4_manifest.csv and stage4_manifest.json in this folder only after
every check passes, and refuses to overwrite either file.
"""
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
ELIG = BASE / "open_set_data/eligibility/v6/eligibility_v6.csv"
ELIG_AUDIT = BASE / "open_set_data/eligibility/v6/audit_v6.json"
PAIRS = BASE / "open_set_data/manifests/duplicate_pairs.csv"
OUT_CSV = HERE / "stage4_manifest.csv"
OUT_JSON = HERE / "stage4_manifest.json"

SPLIT_SEED = 20261210
CAP_SEED = 20261211
CAP = 100
N_VAL, N_TEST, N_TRAIN_SIDE = 10, 10, 37
CLASS_NAMES = ["daisy", "dandelion", "rose", "sunflower", "tulip", "other"]
OTHER = CLASS_NAMES.index("other")
DIAGNOSTIC_MAP = {"oxeye daisy": "daisy", "common dandelion": "dandelion", "rose": "rose", "sunflower": "sunflower"}
# Near-duplicate rule used in the project README: pHash distance <= 6 or
# cosine similarity >= 0.90 between ImageNet MobileNetV2 features (or exact).
PHASH_MAX, COSINE_MIN = 6, 0.90
TRAIN_ROLES = ("known_train", "other_train")
USED_ROLES = ("known_train", "known_val", "known_test", "other_train", "other_val", "other_test",
              "unknown_val", "unknown_test", "source_diagnostic")
COLUMNS = ["image_path", "sha256", "source", "stage4_role", "label", "class_name", "species_name"]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    for p in (OUT_CSV, OUT_JSON):
        if p.exists():
            raise SystemExit(f"{p.name} already exists - refusing to overwrite")
    audit = json.loads(ELIG_AUDIT.read_text())
    if sha256(ELIG) != audit["outputs_sha256"][ELIG.name] or not all(audit["checks"].values()):
        raise SystemExit("eligibility v6 does not match its audit")
    elig = list(csv.DictReader(ELIG.open(newline="")))

    reserved = [r for r in elig if r["specialist_role"] == "reserved_oxford_train"]
    by_species = defaultdict(list)
    for r in reserved:
        by_species[r["species_name"]].append(r)
    lookalike = sorted({r["species_name"] for r in reserved if r["info_flags"] == "lookalike_check"})
    # every image of a look-alike species must carry the flag (species-level flag)
    assert all(r["info_flags"] == "lookalike_check" for s in lookalike for r in by_species[s])
    candidates = sorted((s for s in by_species if s not in lookalike), key=lambda s: (-len(by_species[s]), s))

    rng = random.Random(SPLIT_SEED)
    sizes = [len(candidates) // N_VAL + (i < len(candidates) % N_VAL) for i in range(N_VAL)]
    val_sp, test_sp, train_sp, start = [], [], [], 0
    for size in sizes:
        stratum = candidates[start:start + size]
        start += size
        rng.shuffle(stratum)
        val_sp.append(stratum[0])
        test_sp.append(stratum[1])
        train_sp += stratum[2:]
    species_role = {**{s: "other_train" for s in train_sp}, **{s: "other_val" for s in val_sp},
                    **{s: "other_test" for s in test_sp}, **{s: "hard_negative_reserved" for s in lookalike}}

    rows = []
    for s in sorted(by_species):          # species-level roles first; the cap is applied below
        for r in sorted(by_species[s], key=lambda r: r["image_path"]):
            rows.append({"image_path": r["image_path"], "sha256": r["sha256"], "source": r["source"],
                         "stage4_role": species_role[s], "label": -1, "class_name": "", "species_name": s})
    for r in elig:
        role = r["specialist_role"]
        if role in ("known_train", "known_val", "known_test"):
            rows.append({"image_path": r["image_path"], "sha256": r["sha256"], "source": r["source"],
                         "stage4_role": role, "label": CLASS_NAMES.index(r["class_label"]),
                         "class_name": r["class_label"], "species_name": ""})
        elif role in ("unknown_val", "unknown_test"):
            rows.append({"image_path": r["image_path"], "sha256": r["sha256"], "source": r["source"],
                         "stage4_role": role, "label": -1, "class_name": "", "species_name": r["species_name"]})
        elif r["specialist_reason"] == "overlaps_supported_class":
            cls = DIAGNOSTIC_MAP[r["species_name"]]
            rows.append({"image_path": r["image_path"], "sha256": r["sha256"], "source": r["source"],
                         "stage4_role": "source_diagnostic", "label": CLASS_NAMES.index(cls),
                         "class_name": cls, "species_name": r["species_name"]})

    # Near-duplicate rule before capping: an "other" image that matches an image
    # in a different used role is excluded (the evaluation-side image is kept).
    pre_role = {r["image_path"]: r["stage4_role"] for r in rows}
    dup_excluded = []
    with PAIRS.open(newline="") as f:
        for p in csv.DictReader(f):
            a, b = pre_role.get(p["path_a"]), pre_role.get(p["path_b"])
            if a in USED_ROLES and b in USED_ROLES and a != b and (
                    p["exact"] == "yes" or int(p["phash_distance"]) <= PHASH_MAX or float(p["cosine"]) >= COSINE_MIN):
                sides = [(p["path_a"], a), (p["path_b"], b)]
                drop = [x for x in sides if x[1] == "other_train"] or [x for x in sides if x[1] in TRAIN_ROLES] \
                    or [x for x in sides if x[1].startswith("other_")]
                if not drop:
                    continue       # left for the final check to report
                dup_excluded.append({"pair_id": p["pair_id"], "excluded": drop[0][0], "role_before": drop[0][1],
                                     "other_image": next(x for x in sides if x != drop[0])[0],
                                     "phash_distance": int(p["phash_distance"]), "cosine": float(p["cosine"])})
    dropped = {d["excluded"] for d in dup_excluded}
    cap_rng = random.Random(CAP_SEED)
    by_role_species = defaultdict(list)
    for r in rows:
        if r["image_path"] in dropped:
            r["stage4_role"] = "excluded_near_duplicate_rule"
        elif r["stage4_role"] in ("other_train", "other_val", "other_test"):
            by_role_species[(r["stage4_role"], r["species_name"])].append(r)
    for (_, _), imgs in sorted(by_role_species.items()):
        keep = {r["image_path"] for r in imgs}
        if len(keep) > CAP:
            keep = set(cap_rng.sample(sorted(keep), CAP))
        for r in imgs:
            if r["image_path"] in keep:
                r["label"], r["class_name"] = OTHER, "other"
            else:
                r["stage4_role"] = "other_cap_excess"

    # ------------------------------------------------------------- checks
    role_of = {r["image_path"]: r["stage4_role"] for r in rows}
    used = [r for r in rows if r["stage4_role"] in USED_ROLES]
    species_sets = defaultdict(set)
    for r in rows:
        if r["species_name"]:
            species_sets[r["stage4_role"]].add(r["species_name"])
    sp_roles = ["other_train", "other_val", "other_test", "hard_negative_reserved", "unknown_val", "unknown_test"]
    species_overlap = {f"{a}&{b}": sorted(species_sets[a] & species_sets[b])
                       for i, a in enumerate(sp_roles) for b in sp_roles[i + 1:] if species_sets[a] & species_sets[b]}
    # other_cap_excess shares species with its own role only
    for r in rows:
        if r["stage4_role"] == "other_cap_excess":
            assert species_role[r["species_name"]] in ("other_train", "other_val", "other_test")

    cross_pairs = Counter()
    with PAIRS.open(newline="") as f:
        for p in csv.DictReader(f):
            a, b = role_of.get(p["path_a"]), role_of.get(p["path_b"])
            if a in USED_ROLES and b in USED_ROLES and a != b and (
                    p["exact"] == "yes" or int(p["phash_distance"]) <= PHASH_MAX or float(p["cosine"]) >= COSINE_MIN):
                cross_pairs[f"{min(a, b)}&{max(a, b)}"] += 1

    sha_roles = defaultdict(set)
    for r in used:
        sha_roles[r["sha256"]].add(r["stage4_role"])
    per_species = Counter((r["stage4_role"], r["species_name"]) for r in rows if r["stage4_role"].startswith("other_")
                          and r["stage4_role"] != "other_cap_excess")
    missing = [r["image_path"] for r in rows if not (BASE / r["image_path"]).is_file()]
    bad_sha = [r["image_path"] for r in used if sha256(BASE / r["image_path"]) != r["sha256"]]
    counts = Counter(r["stage4_role"] for r in rows)

    checks = {
        "species_split_37_10_10": (len(train_sp) + len(lookalike), len(val_sp), len(test_sp)) == (N_TRAIN_SIDE, N_VAL, N_TEST),
        "all_57_reserved_species_assigned": len(species_role) == 57 == len(by_species),
        "lookalike_species_held_back": len(lookalike) == 9 and species_sets["hard_negative_reserved"] == set(lookalike),
        "lookalike_species_not_in_used_roles": not any(r["species_name"] in lookalike for r in used),
        "no_species_overlap_between_roles": not species_overlap,
        "oxford_overlap_species_only_in_source_diagnostic": not any(
            r["species_name"] in DIAGNOSTIC_MAP and r["stage4_role"] != "source_diagnostic" for r in rows),
        "source_diagnostic_is_373_images": counts["source_diagnostic"] == 373,
        "cap_respected": max(per_species.values()) <= CAP,
        "image_paths_unique": len(role_of) == len(rows),
        "no_sha256_in_two_used_roles": all(len(v) == 1 for v in sha_roles.values()),
        "no_near_duplicate_pair_across_used_roles": not cross_pairs,
        "known_roles_match_eligibility": all(
            counts[k] == sum(r["specialist_role"] == k for r in elig) for k in ("known_train", "known_val", "known_test")),
        "all_files_present": not missing,
        "all_used_sha256_match": not bad_sha,
    }
    if not all(checks.values()):
        print(json.dumps({"checks": checks, "species_overlap": species_overlap,
                          "cross_pairs": cross_pairs, "missing": missing[:5], "bad_sha": bad_sha[:5]}, indent=2))
        raise SystemExit("checks failed - nothing written")

    order = USED_ROLES + ("other_cap_excess", "hard_negative_reserved", "excluded_near_duplicate_rule")
    rows.sort(key=lambda r: order.index(r["stage4_role"]))
    with OUT_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    species_counts = {role: {s: n for (rr, s), n in sorted(per_species.items()) if rr == role}
                      for role in ("other_train", "other_val", "other_test")}
    meta = {
        "stage": 4, "class_names": CLASS_NAMES, "split_seed": SPLIT_SEED, "cap_seed": CAP_SEED, "cap_per_species": CAP,
        "near_duplicate_rule": f"exact or pHash <= {PHASH_MAX} or cosine >= {COSINE_MIN}",
        "species": {"other_train": sorted(train_sp), "other_val": sorted(val_sp), "other_test": sorted(test_sp),
                    "hard_negative_reserved": lookalike},
        "images_per_other_species_after_cap": species_counts,
        "role_counts": dict(sorted(counts.items())),
        "class_counts_train": dict(sorted(Counter(r["class_name"] for r in rows if r["stage4_role"] in TRAIN_ROLES).items())),
        "excluded_by_near_duplicate_rule": dup_excluded,
        "checks": checks,
        "inputs_sha256": {ELIG.name: sha256(ELIG), ELIG_AUDIT.name: sha256(ELIG_AUDIT), PAIRS.name: sha256(PAIRS),
                          Path(__file__).name: sha256(__file__)},
        "outputs_sha256": {OUT_CSV.name: sha256(OUT_CSV)},
        "notes": ["Training may read only known_train, other_train (fit) and known_val, other_val (early stopping).",
                  "unknown_val: calibration and method selection only. Test roles and source_diagnostic: final evaluation only.",
                  "unknown_test was already used once in Stage 3; any Stage 4 use is its second use.",
                  ("other_test species were seen by the flower gate during its training (as flowers); "
                  "use them for specialist-level metrics, not end-to-end gate metrics.")],
    }
    OUT_JSON.write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: meta[k] for k in ("species", "role_counts", "class_counts_train", "checks")}, indent=1))


if __name__ == "__main__":
    main()
