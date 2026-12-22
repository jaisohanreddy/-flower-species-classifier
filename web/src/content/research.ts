/*
 * Research facts shown on the website.
 *
 * Every value here is copied from a committed file in the parent repository;
 * the `source` fields and comments name that file. Nothing is recomputed or
 * rounded differently on the website. Intervals are 95% intervals as
 * reported in the source.
 */

export interface Interval {
  value: number
  low: number
  high: number
}

/* ------------------------------------------------------------- the data */

/** README.md, flower_data.py */
export const KAGGLE = {
  total: 4317,
  split: { train: 3021, validation: 648, test: 648 },
}

/** README.md, FINAL_PROJECT_REPORT.md, open_set_data/README.md */
export const AUDIT = {
  nearDuplicatePairs: 23,
  testImagesInvolved: 12,
  byteIdenticalRoseTulip: 4,
}

/* ------------------------------------------------------ five-class models */

export interface ModelResult {
  id: string
  name: string
  /** What changed from the previous model, in a few words. */
  change: string
  file: string
  /** Parameters in the saved model. */
  parameters: number
  accuracy: Interval
  macroF1: number
  /** Per-class F1 on the 648-image test split. */
  f1: { daisy: number; dandelion: number; rose: number; sunflower: number; tulip: number }
  source: string
}

export const FIVE_CLASS_MODELS: readonly ModelResult[] = [
  {
    id: 'cnn', name: 'Initial CNN', change: 'Trained from scratch', file: 'flower_model.keras', parameters: 3305285,
    accuracy: { value: 0.679, low: 0.642, high: 0.714 }, macroF1: 0.672,
    f1: { daisy: 0.686, dandelion: 0.783, rose: 0.545, sunflower: 0.709, tulip: 0.634 },
    source: 'results/classification_report_cnn_baseline.txt',
  },
  {
    id: 'cnn-aug', name: 'Augmented CNN', change: 'Same CNN, augmented training images', file: 'flower_model_v2.keras', parameters: 3305285,
    accuracy: { value: 0.741, low: 0.706, high: 0.773 }, macroF1: 0.738,
    f1: { daisy: 0.745, dandelion: 0.81, rose: 0.653, sunflower: 0.784, tulip: 0.696 },
    source: 'results/classification_report_cnn_v2.txt',
  },
  {
    id: 'mnv2-frozen', name: 'Frozen MobileNetV2', change: 'ImageNet base frozen, new head', file: 'flower_mobilenet.keras', parameters: 2264389,
    accuracy: { value: 0.844, low: 0.814, high: 0.87 }, macroF1: 0.842,
    f1: { daisy: 0.844, dandelion: 0.903, rose: 0.793, sunflower: 0.853, tulip: 0.816 },
    source: 'results/classification_report_mobilenet.txt',
  },
  {
    id: 'mnv2-ft', name: 'Fine-tuned MobileNetV2', change: 'Top layers unfrozen, Adam 1e-5', file: 'flower_mobilenet_finetuned.keras', parameters: 2264389,
    accuracy: { value: 0.861, low: 0.832, high: 0.886 }, macroF1: 0.859,
    f1: { daisy: 0.852, dandelion: 0.911, rose: 0.833, sunflower: 0.861, tulip: 0.838 },
    source: 'results/classification_report_mobilenet_finetuned.txt',
  },
]

export const FINAL_MODEL = FIVE_CLASS_MODELS[3]!

export const RESULT_SOURCES = FIVE_CLASS_MODELS.map((m) => m.source)

/* ------------------------------------------------------------ flower gate */

/** gate_threshold.json, gate_report.json */
export const GATE = {
  threshold: 0.8841,
  testFrr: '4.78%',
  testFar: '0.24%',
}

/* ----------------------------------------------- Stage 3: unknown rejection */

/** open_set_data/stage3/STAGE3_REPORT.md, test_report.json, open_set_config.json */
export const STAGE3 = {
  entropyThreshold: 0.9291,
  testSpecies: 20,
  testRejected: '17.7%',
  /** Validation trade-off for entropy: known flowers rejected → unknowns rejected. */
  tradeOff20: { frr: '20%', rejected: '60%' },
}

/* ----------------------------------------------- Stage 4: outlier exposure */

/** Fresh unknown species (other_test, 665 images, 10 species), classifier level, no gate. Percent, seeds 42 / 43 / 44. */
export const STAGE4_OTHER_TEST = {
  control5: [19.4, 18.5, 22.9],
  specialist6: [93.7, 93.5, 94.3],
  meanDifference: { value: 73.6, low: 68.7, high: 78.3 },
}

/** Kaggle test, 647 images; mean of seeds (range). */
export const STAGE4_KNOWN = [
  { metric: 'Closed-set accuracy', control5: '0.864 (0.850–0.873)', specialist6: '0.869 (0.867–0.870)' },
  { metric: 'Known flowers wrongly rejected', control5: '6.3% (6.2–6.5)', specialist6: '5.7% (5.3–6.3)' },
  { metric: 'Species accuracy among accepted', control5: '90.1% (88.8–91.1)', specialist6: '87.6% (87.3–87.8)' },
  { metric: 'Known flowers correct and accepted', control5: '84.4% (83.2–85.5)', specialist6: '82.6% (81.8–83.2)' },
] as const

export const STAGE4 = {
  otherSpecies: 28,
  otherImages: 1947,
  mcnemarSeed44: '0.003',
  sources: ['open_set_data/stage4/evaluation_r2_results.json', 'open_set_data/stage4/EVALUATION_STAGE4_R2.md'],
}

/**
 * The Stage 4 checkpoint the live demo serves by default, and its frozen
 * operating point. One seed, never averaged across seeds, matching the
 * protocol's rule that thresholds are per seed.
 *
 * open_set_data/stage4/calibration_specialist6_r2.json
 */
export const SPECIALIST6_LIVE = {
  seed: 42,
  /** Rounded for display, like the other thresholds on this site. */
  pOtherThreshold: 0.0853,
  /** The value the API reads and compares against; never rounded in the decision. */
  pOtherThresholdExact: 0.08527981862425804,
  source: 'open_set_data/stage4/calibration_specialist6_r2.json',
}

/**
 * Stage 4 limitations, copied from EVALUATION_STAGE4_R2.md: the blockquote in
 * section 3 and the bullets of section 6. Wording follows the frozen report;
 * nothing here is derived or recalculated.
 */
export const STAGE4_LIMITATIONS: readonly string[] = [
  'Specialist-level only, without the gate. The Stage 3 gate was trained on these species as flowers, so this set can\u2019t establish end-to-end performance.',
  'Source confound remains. Every “other” training, validation and test image comes from Oxford, and every known image from Kaggle. High rejection on Oxford other_test could still partly reflect source; it can\u2019t be fully separated with this data.',
  'Lookalike species aren\u2019t rejected. Black-eyed susan and colt\u2019s foot pass as supported species, and the nine flagged look-alike species were held out of this experiment.',
  'known_val was used twice: for early stopping and for setting the threshold.',
  'unknown_test is a second use. other_test is specialist-only and has 10 species, 3 of them small (23\u201341 images).',
  'Three seeds; TensorFlow is not fully deterministic.',
] as const

export const STAGE4_LIMITATION_SOURCES = ['open_set_data/stage4/EVALUATION_STAGE4_R2.md']

/* ---------------------------------------------------------- code excerpts */

export interface CodeExcerpt {
  path: string
  lines: [number, number]
  code: string
}

/** Verbatim from open_set.py at commit 550aea9. */
export const DECIDE_EXCERPT: CodeExcerpt = {
  path: 'open_set.py',
  lines: [143, 159],
  code: `def decide(gate_score, gate_threshold, probabilities, unknown_score, unknown_threshold, class_names):
    """Combine gate and specialist outputs for one image into a decision."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    ranked = sorted(zip(class_names, probabilities.tolist()), key=lambda t: t[1], reverse=True)
    result = {"gate_score": float(gate_score), "gate_threshold": float(gate_threshold),
              "unknown_score": None, "unknown_threshold": float(unknown_threshold),
              "species": None, "class_scores": ranked}
    if gate_score < gate_threshold:          # same rule as train_gate.py: accept if score >= threshold
        result["decision"] = NON_FLOWER
        return result
    result["unknown_score"] = float(unknown_score)
    if is_unknown(unknown_score, unknown_threshold):
        result["decision"] = UNKNOWN_FLOWER
    else:
        result["decision"] = SUPPORTED
        result["species"] = ranked[0][0]
    return result`,
}
