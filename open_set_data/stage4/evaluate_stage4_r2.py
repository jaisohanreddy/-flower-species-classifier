"""Stage 4 final frozen evaluation (protocol r2). Nothing is trained or tuned.

Two steps, each refusing to overwrite its outputs:

  predict   Runs every checkpoint ONCE on the evaluation roles and saves
            per-image outputs:
              known_test (647), other_test (665), diagnostic_permanent (186),
              unknown_test (1,383, second use; Stage 3 data)
            Models: control5 and specialist6, seeds 42/43/44 (the checkpoints
            named in the calibration files, checksum-verified), and the Stage 3
            flower gate (for the end-to-end result on known_test + unknown_test).
            -> evaluation_r2_predictions.csv, evaluation_r2_predictions.json

  analyse   Computes every metric from the saved predictions with the frozen
            per-seed thresholds (calibration_specialist6_r2.json,
            calibration_control5_r2.json) and the predeclared source-bias rule
            (stage4_protocol_r2.json). No model is run.
            -> evaluation_r2_results.json, evaluation_r2_tables.md

Roles never read: known_train, other_train, known_val, other_val, unknown_val,
variant_b_pool, hard_negative_reserved and every excluded role.
"""
import argparse
import csv
import datetime
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
sys.path.insert(0, str(BASE))

MANIFEST = HERE / "stage4_manifest_r2.csv"
MANIFEST_META = HERE / "stage4_manifest_r2.json"
DIAG_SPLIT = HERE / "diagnostic_split_r2.csv"
PROTOCOL = HERE / "stage4_protocol_r2.json"
CAL = {"specialist6": HERE / "calibration_specialist6_r2.json", "control5": HERE / "calibration_control5_r2.json"}
CAL_SHA = {"specialist6": "755815b1ea4893b562b40efcfcdd37ef906b19447b7c1867a02487ea2817e0c5"}
GATE_MODEL = BASE / "flower_gate.keras"
GATE_THRESHOLD = BASE / "gate_threshold.json"
STAGE3_CONFIG = BASE / "open_set_data/stage3/open_set_config.json"
STAGE3_TEST = BASE / "open_set_data/stage3/test_report.json"
PRED_CSV, PRED_META = HERE / "evaluation_r2_predictions.csv", HERE / "evaluation_r2_predictions.json"
RESULTS, TABLES = HERE / "evaluation_r2_results.json", HERE / "evaluation_r2_tables.md"

EVAL_ROLES = ("known_test", "other_test", "diagnostic_permanent", "unknown_test")
SEEDS = (42, 43, 44)
KNOWN5 = ["daisy", "dandelion", "rose", "sunflower", "tulip"]
NAMES = {"control5": KNOWN5, "specialist6": KNOWN5 + ["other"]}
RUNS = [(v, s) for v in ("control5", "specialist6") for s in SEEDS]
BOOT_N, BOOT_SEED = 10000, 20261211
DIAG_MATCH = {"oxeye daisy": "daisy", "common dandelion": "dandelion", "rose": "rose", "sunflower": "sunflower"}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * p, 2), round(100 * max(0.0, c - h), 2), round(100 * min(1.0, c + h), 2)]


def col(variant, seed, c):
    return f"{variant}_s{seed}_p{c}"


# =================================================================== predict

def predict():
    import tensorflow as tf

    import train_stage4 as t
    for p in (PRED_CSV, PRED_META):
        if p.exists():
            raise SystemExit(f"{p.name} already exists - the test data is evaluated once")
    meta = json.loads(MANIFEST_META.read_text())
    if sha256(MANIFEST) != meta["outputs_sha256"][MANIFEST.name] or sha256(DIAG_SPLIT) != meta["outputs_sha256"][DIAG_SPLIT.name]:
        raise SystemExit("manifest r2 changed")
    if sha256(CAL["specialist6"]) != CAL_SHA["specialist6"]:
        raise SystemExit("calibration_specialist6_r2.json changed")
    cal = {v: json.loads(p.read_text()) for v, p in CAL.items()}
    stage3 = json.loads(STAGE3_CONFIG.read_text())
    if sha256(GATE_MODEL) != stage3["inputs_sha256"][GATE_MODEL.name] or \
            sha256(GATE_THRESHOLD) != stage3["inputs_sha256"][GATE_THRESHOLD.name]:
        raise SystemExit("gate model or threshold changed since Stage 3")

    rows = [r for r in csv.DictReader(MANIFEST.open(newline="")) if r["stage4_role"] in EVAL_ROLES]
    perm = {d["image_path"] for d in csv.DictReader(DIAG_SPLIT.open(newline="")) if d["assignment"] == "diagnostic_permanent"}
    if {r["image_path"] for r in rows if r["stage4_role"] == "diagnostic_permanent"} != perm:
        raise SystemExit("diagnostic_permanent differs from diagnostic_split_r2.csv")
    counts = Counter(r["stage4_role"] for r in rows)
    if counts != Counter({"known_test": 647, "other_test": 665, "diagnostic_permanent": 186, "unknown_test": 1383}):
        raise SystemExit(f"unexpected role counts {counts}")
    bad = [r["image_path"] for r in rows if sha256(BASE / r["image_path"]) != r["sha256"]]
    if bad:
        raise SystemExit(f"{len(bad)} evaluation images fail their checksum")

    paths = np.array([str(BASE / r["image_path"]) for r in rows])
    ds = t.make_dataset(paths, np.zeros(len(paths), dtype=np.int32))
    outputs, models = {}, {}
    for v, s in RUNS:
        mp = t.run_dir(v, s) / f"{v}.keras"
        if sha256(mp) != cal[v]["seeds"][str(s)]["model_sha256"]:
            raise SystemExit(f"{mp} differs from the calibrated checkpoint")
        outputs[(v, s)] = tf.keras.models.load_model(mp, compile=False).predict(ds, verbose=0)
        models[f"{v}/seed_{s}"] = {"path": str(mp.relative_to(BASE)), "sha256": sha256(mp)}
        print(f"{v} seed {s}: {outputs[(v, s)].shape}", flush=True)
    gate = tf.keras.models.load_model(GATE_MODEL, compile=False).predict(ds, verbose=0).ravel()
    models["gate"] = {"path": GATE_MODEL.name, "sha256": sha256(GATE_MODEL)}

    header = ["image_path", "sha256", "stage4_role", "label", "class_name", "species_name", "gate_score"]
    header += [col(v, s, c) for v, s in RUNS for c in range(len(NAMES[v]))]
    with PRED_CSV.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for i, r in enumerate(rows):
            w.writerow([r["image_path"], r["sha256"], r["stage4_role"], r["label"], r["class_name"], r["species_name"],
                        f"{gate[i]:.8f}"] + [f"{p:.8f}" for v, s in RUNS for p in outputs[(v, s)][i]])
    PRED_META.write_text(json.dumps({
        "roles_accessed": dict(sorted(counts.items())), "models": models,
        "calibration_files_sha256": {p.name: sha256(p) for p in CAL.values()},
        "manifest_sha256": sha256(MANIFEST), "diagnostic_split_sha256": sha256(DIAG_SPLIT),
        "outputs_sha256": {PRED_CSV.name: sha256(PRED_CSV)}, "script_sha256": sha256(__file__),
        "tensorflow": tf.__version__, "created": datetime.datetime.now().isoformat(timespec="seconds")}, indent=2))
    print(f"wrote {PRED_CSV.name} ({len(rows)} images x {len(RUNS)} models + gate)")


# =================================================================== analyse

def entropy(p):
    p = np.clip(p, 1e-12, 1.0)
    return -(p * np.log(p)).sum(axis=1)


def cls_metrics(y, pred, n_cols):
    """Accuracy, macro P/R/F1 over the five known classes, per class, confusion."""
    from sklearn.metrics import precision_recall_fscore_support
    p, r, f, n = precision_recall_fscore_support(y, pred, labels=list(range(5)), zero_division=0)
    cm = [[int(((y == a) & (pred == b)).sum()) for b in range(n_cols)] for a in range(5)]
    return {"accuracy": float((y == pred).mean()), "macro_precision": float(p.mean()), "macro_recall": float(r.mean()),
            "macro_f1": float(f.mean()),
            "per_class": {KNOWN5[c]: {"precision": float(p[c]), "recall": float(r[c]), "f1": float(f[c]), "n": int(n[c])}
                          for c in range(5)},
            "confusion": cm}


def mcnemar(a_ok, b_ok):
    from scipy.stats import binomtest
    b = int((a_ok & ~b_ok).sum())
    c = int((~a_ok & b_ok).sum())
    p = float(binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0
    return {"control5_only_correct": b, "specialist6_only_correct": c, "exact_p": p}


def species_bootstrap(species, a, b):
    """95% CI of mean(b) - mean(a) (per-image 0/1 or rates), resampling species."""
    rng = np.random.default_rng(BOOT_SEED)
    sp = sorted(set(species))
    idx = {s: np.where(species == s)[0] for s in sp}
    diffs = np.empty(BOOT_N)
    for i in range(BOOT_N):
        pick = np.concatenate([idx[s] for s in rng.choice(sp, len(sp), replace=True)])
        diffs[i] = b[pick].mean() - a[pick].mean()
    return {"difference_pct": round(100 * float(b.mean() - a.mean()), 2),
            "ci95_pct": [round(100 * float(np.quantile(diffs, 0.025)), 2), round(100 * float(np.quantile(diffs, 0.975)), 2)],
            "resamples": BOOT_N, "seed": BOOT_SEED, "unit": "species"}


def mean_range(vals):
    vals = [float(v) for v in vals]
    return {"mean": round(float(np.mean(vals)), 4), "min": round(min(vals), 4), "max": round(max(vals), 4)}


def analyse(pred_csv=PRED_CSV, pred_meta=PRED_META, results=RESULTS, tables=TABLES, check_inputs=True):
    for p in (results, tables):
        if Path(p).exists():
            raise SystemExit(f"{Path(p).name} already exists - refusing to overwrite")
    if check_inputs:
        pm = json.loads(Path(pred_meta).read_text())
        if sha256(pred_csv) != pm["outputs_sha256"][Path(pred_csv).name]:
            raise SystemExit("predictions file changed")
        if sha256(CAL["specialist6"]) != CAL_SHA["specialist6"] or \
                pm["calibration_files_sha256"] != {p.name: sha256(p) for p in CAL.values()}:
            raise SystemExit("calibration files changed since prediction")
    else:
        pm = {}
    cal = {v: json.loads(p.read_text()) for v, p in CAL.items()}
    thr = {(v, s): cal[v]["seeds"][str(s)]["threshold"] for v, s in RUNS}
    proto = json.loads(PROTOCOL.read_text())["source_bias_check"]
    gate_thr = json.loads(GATE_THRESHOLD.read_text())["threshold"]

    with Path(pred_csv).open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    role =np.array([r["stage4_role"] for r in rows])
    label = np.array([int(r["label"]) for r in rows])
    species = np.array([r["species_name"] for r in rows])
    gate = np.array([float(r["gate_score"]) for r in rows])
    prob = {(v, s): np.array([[float(r[col(v, s, c)]) for c in range(len(NAMES[v]))] for r in rows]) for v, s in RUNS}

    # per run: unknown score, open-set rejection, known-class prediction
    score, reject, known_pred, top6 = {}, {}, {}, {}
    for v, s in RUNS:
        p = prob[(v, s)]
        score[(v, s)] = entropy(p) if v == "control5" else p[:, 5]
        reject[(v, s)] = score[(v, s)] > thr[(v, s)]
        known_pred[(v, s)] = p[:, :5].argmax(axis=1)
        top6[(v, s)] = p.argmax(axis=1)

    out = {"protocol": "STAGE4_PROTOCOL.md / stage4_protocol_r2.json (r2)", "thresholds": {f"{v}/seed_{s}": thr[(v, s)] for v, s in RUNS},
           "threshold_files_sha256": {p.name: sha256(p) for p in CAL.values()},
           "gate_threshold": gate_thr, "roles_analysed": dict(Counter(role)), "models": pm.get("models")}
    md = []

    # ---------------------------------------------------------- A. known_test
    K = role == "known_test"
    yk = label[K]
    A = {}
    for v, s in RUNS:
        closed = cls_metrics(yk, known_pred[(v, s)][K], 5)
        rej = reject[(v, s)][K]
        open_pred = np.where(rej, 5, known_pred[(v, s)][K])
        opened = cls_metrics(yk, open_pred, 6)
        acc = ~rej
        A[f"{v}/seed_{s}"] = {
            "closed_set": closed,
            "open_set": {"false_rejection": wilson(int(rej.sum()), len(rej)), "false_rejected": int(rej.sum()),
                         "accepted_species_accuracy": wilson(int((known_pred[(v, s)][K][acc] == yk[acc]).sum()), int(acc.sum())),
                         "correct_and_accepted": wilson(int((open_pred == yk).sum()), len(yk)),
                         "per_class_false_rejected": {KNOWN5[c]: [int(rej[yk == c].sum()), int((yk == c).sum())] for c in range(5)},
                         "metrics_unknown_counted_as_error": {k: opened[k] for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1")},
                         "confusion_cols_5_classes_plus_unknown": opened["confusion"]},
        }
        if v == "specialist6":
            A[f"{v}/seed_{s}"]["top_class_other_on_known"] = wilson(int((top6[(v, s)][K] == 5).sum()), len(yk))
    stats = {}
    for s in SEEDS:
        c_ok_open = (np.where(reject[("control5", s)][K], 5, known_pred[("control5", s)][K]) == yk)
        s_ok_open = (np.where(reject[("specialist6", s)][K], 5, known_pred[("specialist6", s)][K]) == yk)
        stats[f"seed_{s}"] = {"open_set_correct_and_accepted": mcnemar(c_ok_open, s_ok_open),
                              "closed_set_correct": mcnemar(known_pred[("control5", s)][K] == yk,
                                                            known_pred[("specialist6", s)][K] == yk)}
    A["mcnemar_control5_vs_specialist6"] = stats
    A["seed_summary"] = {v: {
        "closed_set_accuracy": mean_range([A[f"{v}/seed_{s}"]["closed_set"]["accuracy"] for s in SEEDS]),
        "closed_set_macro_f1": mean_range([A[f"{v}/seed_{s}"]["closed_set"]["macro_f1"] for s in SEEDS]),
        "open_set_false_rejection_pct": mean_range([A[f"{v}/seed_{s}"]["open_set"]["false_rejection"][0] for s in SEEDS]),
        "open_set_accepted_species_accuracy_pct": mean_range([A[f"{v}/seed_{s}"]["open_set"]["accepted_species_accuracy"][0] for s in SEEDS]),
        "open_set_correct_and_accepted_pct": mean_range([A[f"{v}/seed_{s}"]["open_set"]["correct_and_accepted"][0] for s in SEEDS]),
    } for v in ("control5", "specialist6")}
    out["A_known_test"] = A

    # ------------------------------------------------- B and D: unknown sets
    def unknown_block(mask, name):
        res = {}
        sp = species[mask]
        for v, s in RUNS:
            rej = reject[(v, s)][mask]
            kp = known_pred[(v, s)][mask]
            from sklearn.metrics import roc_auc_score
            y_auc = np.r_[np.zeros(int(K.sum())), np.ones(int(mask.sum()))]
            s_auc = np.r_[score[(v, s)][K], score[(v, s)][mask]]
            r = {"rejected_as_unknown": wilson(int(rej.sum()), len(rej)),
                 "given_a_known_class": wilson(int((~rej).sum()), len(rej)),
                 "known_class_distribution": {KNOWN5[c]: int(((kp == c) & ~rej).sum()) for c in range(5)},
                 "per_species_rejected": {x: {"n": int((sp == x).sum()), "rejected": int(rej[sp == x].sum()),
                                              "rate_ci95": wilson(int(rej[sp == x].sum()), int((sp == x).sum()))}
                                          for x in sorted(set(sp))},
                 "supplementary_auroc_vs_known_test": round(float(roc_auc_score(y_auc, s_auc)), 4)}
            if v == "specialist6":
                t6 = top6[(v, s)][mask]
                r["top_class_prediction_distribution"] = {NAMES[v][c]: int((t6 == c).sum()) for c in range(6)}
                r["top_class_other_rate"] = wilson(int((t6 == 5).sum()), len(t6))
            res[f"{v}/seed_{s}"] = r
        boot = {}
        for s in SEEDS:
            boot[f"seed_{s}"] = species_bootstrap(sp, reject[("control5", s)][mask].astype(float),
                                                  reject[("specialist6", s)][mask].astype(float))
        boot["mean_of_seeds"] = species_bootstrap(
            sp, np.mean([reject[("control5", s)][mask] for s in SEEDS], axis=0),
            np.mean([reject[("specialist6", s)][mask] for s in SEEDS], axis=0))
        res["paired_species_bootstrap_specialist6_minus_control5"] = boot
        res["seed_summary_rejected_pct"] = {v: mean_range([res[f"{v}/seed_{s}"]["rejected_as_unknown"][0] for s in SEEDS])
                                            for v in ("control5", "specialist6")}
        res["n_images"], res["n_species"] = int(mask.sum()), len(set(sp))
        return res

    out["B_other_test"] = unknown_block(role == "other_test", "other_test")
    out["B_other_test"]["note"] = ("Specialist-level only (no gate). The Stage 3 gate was trained on these species as "
                                   "flowers, so this cannot establish end-to-end performance.")

    # --------------------------------------------------- C. source-bias check
    D = role == "diagnostic_permanent"
    C = {"rule": proto["failure_rule"], "status": proto["status"], "per_seed": {}}
    overall_rate, overall_prob = [], []
    for s in SEEDS:
        p = prob[("specialist6", s)]
        per = {}
        for ox, kg in DIAG_MATCH.items():
            mo = D & (species == ox)
            mk = K & (label == KNOWN5.index(kg))
            ro, rk = (top6[("specialist6", s)][mo] == 5), (top6[("specialist6", s)][mk] == 5)
            per[f"{ox} vs {kg}"] = {
                "n_oxford": int(mo.sum()), "n_kaggle": int(mk.sum()),
                "other_rate_oxford": wilson(int(ro.sum()), int(mo.sum())),
                "other_rate_kaggle": wilson(int(rk.sum()), int(mk.sum())),
                "other_rate_difference_pp": round(100 * float(ro.mean() - rk.mean()), 2),
                "mean_p_other_oxford": round(float(p[mo, 5].mean()), 4), "mean_p_other_kaggle": round(float(p[mk, 5].mean()), 4),
                "mean_p_other_difference": round(float(p[mo, 5].mean() - p[mk, 5].mean()), 4),
                "info_calibrated_rejection_oxford": wilson(int(reject[("specialist6", s)][mo].sum()), int(mo.sum())),
                "info_calibrated_rejection_kaggle": wilson(int(reject[("specialist6", s)][mk].sum()), int(mk.sum())),
                "info_control5_rejection_difference_pp": round(100 * float(reject[("control5", s)][mo].mean()
                                                                           - reject[("control5", s)][mk].mean()), 2),
            }
            per[f"{ox} vs {kg}"]["flag_rate"] = per[f"{ox} vs {kg}"]["other_rate_difference_pp"] > proto["thresholds"]["other_rate_difference_pp"]
            per[f"{ox} vs {kg}"]["flag_prob"] = per[f"{ox} vs {kg}"]["mean_p_other_difference"] > proto["thresholds"]["mean_other_probability_difference"]
        o_rate = float(np.mean([x["other_rate_difference_pp"] for x in per.values()]))
        o_prob = float(np.mean([x["mean_p_other_difference"] for x in per.values()]))
        overall_rate.append(o_rate)
        overall_prob.append(o_prob)
        C["per_seed"][f"seed_{s}"] = {"per_species": per, "overall_other_rate_difference_pp": round(o_rate, 2),
                                      "overall_mean_p_other_difference": round(o_prob, 4)}
    dec_rate, dec_prob = float(np.mean(overall_rate)), float(np.mean(overall_prob))
    C["decision"] = {"mean_over_seeds_other_rate_difference_pp": round(dec_rate, 2),
                     "mean_over_seeds_mean_p_other_difference": round(dec_prob, 4),
                     "threshold_other_rate_pp": proto["thresholds"]["other_rate_difference_pp"],
                     "threshold_mean_p_other": proto["thresholds"]["mean_other_probability_difference"],
                     "criterion_rate_exceeded": dec_rate > proto["thresholds"]["other_rate_difference_pp"],
                     "criterion_prob_exceeded": dec_prob > proto["thresholds"]["mean_other_probability_difference"]}
    C["decision"]["variant_A_fails"] = C["decision"]["criterion_rate_exceeded"] or C["decision"]["criterion_prob_exceeded"]
    out["C_source_bias_check"] = C

    # --------------------------------------------- D. unknown_test (second use)
    U = role == "unknown_test"
    Dres = unknown_block(U, "unknown_test")
    Dres["disclosure"] = ("unknown_test was used once in Stage 3 (test evaluation of the Stage 3 system); this is its "
                          "second use and not an untouched independent test.")
    e2e = {}
    gate_ok = gate >= gate_thr
    for v, s in RUNS:
        rej = reject[(v, s)]
        kp = known_pred[(v, s)]
        res = {}
        for name, m in (("known_test", K), ("unknown_test", U)):
            g, r, p_, y = gate_ok[m], rej[m], kp[m], label[m]
            res[name] = {"n": int(m.sum()), "gate_rejected": wilson(int((~g).sum()), int(m.sum())),
                         "labelled_unknown": wilson(int((g & r).sum()), int(m.sum())),
                         "given_a_species": wilson(int((g & ~r).sum()), int(m.sum()))}
            if name == "known_test":
                res[name]["correct_species"] = wilson(int((g & ~r & (p_ == y)).sum()), int(m.sum()))
                res[name]["wrong_species"] = wilson(int((g & ~r & (p_ != y)).sum()), int(m.sum()))
        e2e[f"{v}/seed_{s}"] = res
    Dres["end_to_end_with_stage3_gate"] = e2e
    try:
        s3 = json.loads(STAGE3_TEST.read_text())["end_to_end_test"]["entropy"]
        Dres["stage3_reference_end_to_end"] = {"unknown_flowers": s3["unknown_flowers"], "supported_flowers": s3["supported_flowers"]}
    except (OSError, KeyError):
        Dres["stage3_reference_end_to_end"] = None
    out["D_unknown_test_second_use"] = Dres

    # ------------------------------------------------------------ E. summary
    B = out["B_other_test"]
    out["E_summary"] = {
        "other_test_rejected_pct": B["seed_summary_rejected_pct"],
        "other_test_difference_mean_of_seeds": B["paired_species_bootstrap_specialist6_minus_control5"]["mean_of_seeds"],
        "known_test": A["seed_summary"],
        "unknown_test_rejected_pct": Dres["seed_summary_rejected_pct"],
        "source_bias_variant_A_fails": C["decision"]["variant_A_fails"],
    }
    out["created"] = datetime.datetime.now().isoformat(timespec="seconds")
    Path(results).write_text(json.dumps(out, indent=2))

    # ------------------------------------------------------------ tables
    f = lambda x: f"{x:.1f}"
    md.append("# Stage 4 evaluation tables (generated)\n")
    md.append("## A. known_test (647)\n")
    md.append("| Run | Closed acc | Closed macro F1 | Open FRR % | Accepted species acc % | Correct & accepted % |")
    md.append("|---|---|---|---|---|---|")
    for v, s in RUNS:
        a = A[f"{v}/seed_{s}"]
        md.append(f"| {v} / {s} | {a['closed_set']['accuracy']:.3f} | {a['closed_set']['macro_f1']:.3f} | "
                  f"{f(a['open_set']['false_rejection'][0])} | {f(a['open_set']['accepted_species_accuracy'][0])} | "
                  f"{f(a['open_set']['correct_and_accepted'][0])} |")
    md.append("\n| Seed | McNemar open-set (c5 only / s6 only / p) | McNemar closed-set (c5 only / s6 only / p) |\n|---|---|---|")
    for s in SEEDS:
        o, c = stats[f"seed_{s}"]["open_set_correct_and_accepted"], stats[f"seed_{s}"]["closed_set_correct"]
        md.append(f"| {s} | {o['control5_only_correct']} / {o['specialist6_only_correct']} / {o['exact_p']:.3g} | "
                  f"{c['control5_only_correct']} / {c['specialist6_only_correct']} / {c['exact_p']:.3g} |")
    for name, blk in (("B. other_test (665, 10 species)", B), ("D. unknown_test (1,383, 20 species; second use)", Dres)):
        md.append(f"\n## {name}\n\n| Run | Rejected as unknown % (CI) | Given a known class % | AUROC (suppl.) |\n|---|---|---|---|")
        for v, s in RUNS:
            r = blk[f"{v}/seed_{s}"]
            md.append(f"| {v} / {s} | {f(r['rejected_as_unknown'][0])} ({f(r['rejected_as_unknown'][1])}-{f(r['rejected_as_unknown'][2])}) | "
                      f"{f(r['given_a_known_class'][0])} | {r['supplementary_auroc_vs_known_test']:.3f} |")
        bt = blk["paired_species_bootstrap_specialist6_minus_control5"]
        md.append("\n| Paired difference (specialist6 - control5) | pp | 95% CI (species bootstrap) |\n|---|---|---|")
        for k, x in bt.items():
            md.append(f"| {k} | {x['difference_pct']:+.1f} | {x['ci95_pct'][0]:+.1f} to {x['ci95_pct'][1]:+.1f} |")
        sps = sorted(blk["specialist6/seed_42"]["per_species_rejected"])
        md.append("\n| Species (n) | control5 42/43/44 % | specialist6 42/43/44 % |\n|---|---|---|")
        for x in sps:
            n = blk["specialist6/seed_42"]["per_species_rejected"][x]["n"]
            cs = "/".join(f(blk[f'control5/seed_{s}']['per_species_rejected'][x]['rate_ci95'][0]) for s in SEEDS)
            ss = "/".join(f(blk[f'specialist6/seed_{s}']['per_species_rejected'][x]['rate_ci95'][0]) for s in SEEDS)
            md.append(f"| {x} ({n}) | {cs} | {ss} |")
    md.append("\n## C. Source-bias check (specialist6, top-class 'other')\n")
    md.append("| Seed | Species | n Ox / Kg | Other rate Ox % | Other rate Kg % | Diff pp | Mean P(other) Ox / Kg | Diff |\n|---|---|---|---|---|---|---|---|")
    for s in SEEDS:
        for k, x in C["per_seed"][f"seed_{s}"]["per_species"].items():
            md.append(f"| {s} | {k} | {x['n_oxford']} / {x['n_kaggle']} | {f(x['other_rate_oxford'][0])} | {f(x['other_rate_kaggle'][0])} | "
                      f"{x['other_rate_difference_pp']:+.1f}{' ⚑' if x['flag_rate'] else ''} | {x['mean_p_other_oxford']:.3f} / "
                      f"{x['mean_p_other_kaggle']:.3f} | {x['mean_p_other_difference']:+.3f}{' ⚑' if x['flag_prob'] else ''} |")
        o = C["per_seed"][f"seed_{s}"]
        md.append(f"| {s} | **overall** | | | | **{o['overall_other_rate_difference_pp']:+.2f}** | | **{o['overall_mean_p_other_difference']:+.4f}** |")
    d = C["decision"]
    md.append(f"\nDecision (mean of seeds): other-rate difference {d['mean_over_seeds_other_rate_difference_pp']:+.2f} pp "
              f"(threshold {d['threshold_other_rate_pp']}), mean P(other) difference {d['mean_over_seeds_mean_p_other_difference']:+.4f} "
              f"(threshold {d['threshold_mean_p_other']}) -> variant A {'FAILS' if d['variant_A_fails'] else 'passes'}.")
    md.append("\n## D. End to end through the Stage 3 gate\n\n| Run | Known: correct species % | Known: gate-rejected % | Known: labelled unknown % | "
              "Unknown: labelled unknown % | Unknown: gate-rejected % | Unknown: given a species % |\n|---|---|---|---|---|---|---|")
    for v, s in RUNS:
        e = e2e[f"{v}/seed_{s}"]
        md.append(f"| {v} / {s} | {f(e['known_test']['correct_species'][0])} | {f(e['known_test']['gate_rejected'][0])} | "
                  f"{f(e['known_test']['labelled_unknown'][0])} | {f(e['unknown_test']['labelled_unknown'][0])} | "
                  f"{f(e['unknown_test']['gate_rejected'][0])} | {f(e['unknown_test']['given_a_species'][0])} |")
    Path(tables).write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["predict", "analyse"])
    args = ap.parse_args()
    predict() if args.step == "predict" else analyse()


if __name__ == "__main__":
    main()
