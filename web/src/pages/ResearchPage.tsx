import { GithubLogoIcon } from '@phosphor-icons/react'
import { Link } from 'react-router'
import {
  AUDIT,
  DECIDE_EXCERPT,
  FINAL_MODEL,
  FIVE_CLASS_MODELS,
  GATE,
  KAGGLE,
  RESULT_SOURCES,
  STAGE3,
  STAGE4,
  STAGE4_KNOWN,
  STAGE4_OTHER_TEST,
} from '@/content/research'
import { pageTitle, REPOSITORY_URL, repositoryHref } from '@/lib/site'
import { PageIntro } from '@/components/content/PageIntro'
import { SourceNote } from '@/components/content/SourceNote'
import { Chapter } from '@/components/research/Chapter'
import { CodeExcerpt } from '@/components/research/CodeExcerpt'
import { DataTable } from '@/components/research/DataTable'
import { PipelineDiagram } from '@/components/research/Diagrams'
import { ResultBars } from '@/components/research/ResultBars'
import { Button } from '@/components/ui/Button'
import { Container } from '@/components/ui/Container'

const SECTIONS = [
  { id: 'architecture', title: 'Architecture' },
  { id: 'implementation', title: 'Implementation' },
  { id: 'results', title: 'Experiments and results' },
  { id: 'open-set', title: 'Open-set recognition' },
  { id: 'validation', title: 'Testing and code' },
] as const

const range = (values: readonly number[]) => `${Math.min(...values).toFixed(1)}–${Math.max(...values).toFixed(1)}%`

/* Each card: one decision, a few sentences, and the lines that implement it. */
const IMPLEMENTATION = [
  {
    title: 'Dataset preparation',
    body: `${KAGGLE.total.toLocaleString('en-GB')} Kaggle images in five classes, split once 70/15/15 (stratified, seed 42) into ${KAGGLE.split.train.toLocaleString('en-GB')} / ${KAGGLE.split.validation} / ${KAGGLE.split.test}. Every script imports this split, and evaluate_cnn.py checks it rebuilds the exact test set.`,
    code: ['flower_data.py#L59-L82'],
  },
  {
    title: 'Resizing and preprocessing',
    body: 'TensorFlow decodes to RGB and resizes to 128 × 128 (bilinear); pixels stay 0–255. Each model rescales inside itself, so training and inference can’t drift apart. predict.py uses the same decoder and adds EXIF rotation.',
    code: ['flower_data.py#L84-L90', 'predict.py#L66-L89'],
  },
  {
    title: 'Data augmentation',
    body: 'Training images only: horizontal flip, rotation (±0.1 turn), zoom (15%), translation (10%) and contrast (15%). The augmented CNN and both MobileNetV2 models share these layers, so each comparison changes one thing.',
    code: ['train.py#L38-L55'],
  },
  {
    title: 'CNN from scratch',
    body: 'Three Conv2D blocks (32, 64, 128 filters, 3 × 3) with max pooling, then Dense 128, Dropout 0.3 and a five-class softmax. I trained it once without augmentation and once with.',
    code: ['train.py#L86-L99'],
  },
  {
    title: 'MobileNetV2 transfer learning',
    body: 'ImageNet MobileNetV2 without its top, frozen, plus global average pooling, Dropout 0.2 and a new softmax head. Adam 1e-3, up to 30 epochs, early stopping on validation loss.',
    code: ['train_mobilenet.py#L50-L69'],
  },
  {
    title: 'Fine-tuning',
    body: 'Unfreezes the base from block_14_expand upward at Adam 1e-5, for up to 20 epochs. BatchNorm layers stay frozen so small flower batches don’t overwrite the ImageNet statistics.',
    code: ['train_mobilenet_finetune.py#L51-L70'],
  },
] as const

const VALIDATION = [
  {
    title: 'Test-set evaluation',
    body: `All four models are scored on the same ${KAGGLE.split.test} test images, with 95% Wilson intervals. evaluate_cnn.py re-scores the saved CNNs and records a checksum of the test file list.`,
    files: ['evaluate_cnn.py', 'results/evaluation_cnn.json'],
  },
  {
    title: 'Open-set evaluation',
    body: 'Methods and thresholds were chosen on validation data only; each test set was run once with everything frozen. Stage 4 followed a protocol written before training, and the scripts refuse to overwrite committed results.',
    files: ['evaluate_open_set.py', 'open_set_data/stage4/STAGE4_PROTOCOL.md'],
  },
  {
    title: 'Duplicate and leakage audit',
    body: `A perceptual-hash and feature-similarity scan found ${AUDIT.nearDuplicatePairs} candidate near-duplicate pairs crossing the original split (${AUDIT.testImagesInvolved} test images), and ${AUDIT.byteIdenticalRoseTulip} identical images in both the rose and tulip folders. Stages 3 and 4 exclude them, using versioned role lists with SHA-256 checksums.`,
    files: ['open_set_data/manifests/duplicate_pairs.csv', 'open_set_data/eligibility/v6/'],
  },
  {
    title: 'Automated tests',
    body: '78 pytest tests cover the data split, preprocessing, open-set decisions, prediction helpers and the Flask app. They generate their own images and stand-in models, so they run without the dataset or weights. Ruff for linting.',
    files: ['tests/', 'RELEASE_AUDIT.md'],
  },
] as const

const CODE_MAP = [
  { group: 'Data and preprocessing', files: [['flower_data.py', 'Split, decoding, datasets'], ['predict.py', 'Inference preprocessing and CLI']] },
  { group: 'Training', files: [['train.py', 'CNN and augmentation'], ['train_mobilenet.py', 'Frozen MobileNetV2'], ['train_mobilenet_finetune.py', 'Fine-tuning'], ['train_gate.py', 'Flower gate'], ['train_stage4.py', 'specialist6 and control5']] },
  { group: 'Open-set system', files: [['open_set.py', 'Scores and the three-way decision'], ['calibrate_open_set.py', 'Stage 3 calibration'], ['gate_threshold.json', 'Gate threshold']] },
  { group: 'Evaluation', files: [['evaluate_cnn.py', 'CNN test evaluation'], ['evaluate_open_set.py', 'Stage 3 test run'], ['open_set_data/stage4/evaluate_stage4_r2.py', 'Stage 4 evaluation'], ['results/', 'Classification reports']] },
  { group: 'Data audit', files: [['open_set_data/manifests/duplicate_pairs.csv', 'Near-duplicate pairs'], ['open_set_data/eligibility/v6/', 'Image roles and checksums'], ['open_set_data/README.md', 'How the data was built']] },
  { group: 'Tests and write-ups', files: [['tests/', 'pytest suite'], ['path.py', 'Local Flask app'], ['FINAL_PROJECT_REPORT.md', 'Full report']] },
] as const

function CodeLinks({ paths }: { paths: readonly string[] }) {
  return (
    <p className="type-caption flex flex-wrap gap-x-3 gap-y-1">
      {paths.map((p) => (
        <a
          key={p}
          href={repositoryHref(p)}
          target="_blank"
          rel="noopener noreferrer"
          className="font-mono [overflow-wrap:anywhere] text-ink-soft underline decoration-line-strong underline-offset-4 transition-colors duration-300 hover:text-accent-strong hover:decoration-accent"
        >
          {p.replace('#L', ' L').replace('-L', '–')}
          <span className="sr-only"> (opens in a new tab)</span>
        </a>
      ))}
    </p>
  )
}

export function ResearchPage() {
  return (
    <>
      <title>{pageTitle('Research')}</title>

      <PageIntro title="Research">
        <div className="flex flex-wrap items-center gap-x-6 gap-y-3">
          <Button href={REPOSITORY_URL} external variant="secondary" icon={<GithubLogoIcon className="size-4" />}>
            View the code on GitHub
          </Button>
          <nav aria-label="On this page">
            <ul className="flex flex-wrap gap-x-4 gap-y-1">
              {SECTIONS.map((s) => (
                <li key={s.id}>
                  <Link to={`#${s.id}`} className="inline-flex min-h-10 items-center text-sm text-ink-soft transition-colors duration-300 hover:text-accent-strong">
                    {s.title}
                  </Link>
                </li>
              ))}
            </ul>
          </nav>
        </div>
      </PageIntro>

      <Container className="pb-8">
        {/* ------------------------------------------------ A. architecture */}
        <Chapter
          first
          id="architecture"
          title="Architecture"
          summary="Outputs: not a flower, unknown flower, or one of five species."
        >
          <PipelineDiagram />
          <div className="max-w-[64ch] rounded-surface border border-line bg-paper-raised/60 p-5">
            <h3 className="type-small font-semibold text-ink">Why MobileNetV2</h3>
            <ul className="type-small mt-2 grid list-disc gap-1.5 pl-5 marker:text-rose">
              <li>Highest test accuracy of the four models: {(FINAL_MODEL.accuracy.value * 100).toFixed(1)}% (best CNN: 74.1%).</li>
              <li>Frozen ImageNet base alone: 84.4%.</li>
              <li>
                Fewer parameters than the CNN: {FINAL_MODEL.parameters.toLocaleString('en-GB')} vs{' '}
                {FIVE_CLASS_MODELS[0]!.parameters.toLocaleString('en-GB')}.
              </li>
            </ul>
          </div>
        </Chapter>

        {/* ------------------------------------------------ B. implementation */}
        <Chapter
          id="implementation"
          title="Implementation"
        >
          <ol className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
            {IMPLEMENTATION.map((item, i) => (
              <li key={item.title} className="flex flex-col rounded-surface border border-line bg-paper-raised/70 p-5">
                <p className="type-caption font-medium text-ink-muted tabular">{String(i + 1).padStart(2, '0')}</p>
                <h3 className="mt-1 font-semibold text-ink">{item.title}</h3>
                <p className="type-small mt-2 flex-1">{item.body}</p>
                <div className="mt-4 border-t border-line pt-3">
                  <CodeLinks paths={item.code} />
                </div>
              </li>
            ))}
          </ol>
        </Chapter>

        {/* ------------------------------------------------ C. results */}
        <Chapter
          id="results"
          title="Experiments and results"
          summary="648 test images. One training run per model."
        >
          <div id="baselines" className="scroll-mt-28">
            <ResultBars
              title="Test accuracy (bars from 0%; 95% Wilson interval beside each value)"
              models={FIVE_CLASS_MODELS}
              highlight={FINAL_MODEL.id}
              sources={['README.md', ...RESULT_SOURCES]}
            />
          </div>
          <div className="type-body grid max-w-[64ch] gap-3">
            <p>Augmentation: +6.2 points. Frozen MobileNetV2: +10.3. Fine-tuning: +1.7, with overlapping intervals.</p>
            <p>Selected: fine-tuned MobileNetV2, highest accuracy and macro F1 ({FINAL_MODEL.macroF1.toFixed(3)}).</p>
            <p className="type-caption text-ink-soft">
              This test split was reused by every later stage, and {AUDIT.testImagesInvolved} of its images are in candidate near-duplicate
              pairs that cross the split; these figures may be slightly optimistic.
            </p>
          </div>
        </Chapter>

        {/* ------------------------------------------------ D. open set */}
        <Chapter
          id="open-set"
          title="Open-set recognition"
        >
          <ol className="grid gap-4 lg:grid-cols-3">
            <li id="flower-gate" className="scroll-mt-28 rounded-surface border border-line bg-paper-raised/70 p-5">
              <p className="type-caption font-medium text-accent">Stage 2</p>
              <h3 className="mt-1 font-semibold text-ink">Flower gate</h3>
              <p className="type-small mt-2">
                A frozen MobileNetV2 with one sigmoid output, trained on flowers against Caltech-256 objects. Threshold {GATE.threshold}, set
                on validation for 5% flower rejection. Test: {GATE.testFrr} of flowers rejected, {GATE.testFar} of non-flowers accepted.
              </p>
              <div className="mt-4 border-t border-line pt-3">
                <CodeLinks paths={['train_gate.py', 'gate_report.json']} />
              </div>
            </li>
            <li id="unknown-flower-rejection" className="scroll-mt-28 rounded-surface border border-line bg-paper-raised/70 p-5">
              <p className="type-caption font-medium text-accent">Stage 3</p>
              <h3 className="mt-1 font-semibold text-ink">Entropy rejection</h3>
              <p className="type-small mt-2">
                Five scores compared on validation; softmax entropy selected. Unknown above {STAGE3.entropyThreshold}. Rejected{' '}
                {STAGE3.testRejected} of {STAGE3.testSpecies} unseen test species.
              </p>
              <div className="mt-4 border-t border-line pt-3">
                <CodeLinks paths={['open_set.py#L102-L127', 'open_set_data/stage3/STAGE3_REPORT.md']} />
              </div>
            </li>
            <li id="outlier-exposure" className="scroll-mt-28 rounded-surface border border-line bg-paper-raised/70 p-5">
              <p className="type-caption font-medium text-accent">Stage 4</p>
              <h3 className="mt-1 font-semibold text-ink">Outlier exposure</h3>
              <p className="type-small mt-2">
                specialist6: sixth class “other flower”, trained on {STAGE4.otherSpecies} Oxford species (
                {STAGE4.otherImages.toLocaleString('en-GB')} images). control5: same model without it. 3 seeds each; protocol fixed before
                training.
              </p>
              <div className="mt-4 border-t border-line pt-3">
                <CodeLinks paths={['train_stage4.py', 'open_set_data/stage4/evaluate_stage4_r2.py']} />
              </div>
            </li>
          </ol>

          <CodeExcerpt excerpt={DECIDE_EXCERPT} caption="open_set.decide(), used by predict.py --open-set." />

          <DataTable
            caption="specialist6 against control5 (both calibrated per seed to 5% known-flower rejection on validation)"
            columns={['Metric', 'control5', 'specialist6']}
            rows={[
              ['Fresh unseen species rejected', range(STAGE4_OTHER_TEST.control5), range(STAGE4_OTHER_TEST.specialist6)],
              ...STAGE4_KNOWN.map((k) => [k.metric, k.control5, k.specialist6]),
            ]}
            note={`First row: 665 images of 10 species never used before, range over seeds 42–44; paired difference +${STAGE4_OTHER_TEST.meanDifference.value} points (95% interval +${STAGE4_OTHER_TEST.meanDifference.low} to +${STAGE4_OTHER_TEST.meanDifference.high}, bootstrap by species). Other rows: Kaggle test, 647 images, mean of seeds (range). Classifier only, no gate.`}
            sources={STAGE4.sources}
          />

          <div className="type-body grid max-w-[64ch] gap-3">
            <h3 className="type-small font-semibold text-ink">Trade-off</h3>
            <p>
              Entropy alone (validation): rejecting {STAGE3.tradeOff20.rejected} of unknowns also rejects {STAGE3.tradeOff20.frr} of known
              flowers.
            </p>
            <p>
              specialist6: about 74 points more fresh unknowns rejected at the same calibration target; closed-set accuracy unchanged;
              species accuracy among accepted images about 2.5 points lower; McNemar’s test favours control5 for seed 44 (p ={' '}
              {STAGE4.mcnemarSeed44}).
            </p>
            <p className="type-caption text-ink-soft">
              Limitations: look-alike species such as black-eyed susan are never rejected. All “other” images are from Oxford and all known
              images from Kaggle; the predeclared source-bias check passed but can’t rule out a smaller effect.
            </p>
          </div>
        </Chapter>

        {/* ------------------------------------------------ E. validation and code */}
        <Chapter id="validation" title="Testing, validation and code">
          <dl className="grid gap-x-8 md:grid-cols-[12rem_minmax(0,1fr)]">
            {VALIDATION.map((v) => (
              <div key={v.title} className="contents">
                <dt className="type-small border-t border-line pt-4 font-semibold text-ink md:pb-4">{v.title}</dt>
                <dd className="grid gap-2 pt-1 pb-4 md:border-t md:border-line md:pt-4">
                  <p className="type-small max-w-[64ch]">{v.body}</p>
                  <CodeLinks paths={v.files} />
                </dd>
              </div>
            ))}
            <div className="contents">
              <dt className="type-small border-t border-line pt-4 font-semibold text-ink md:pb-4">Per-class performance</dt>
              <dd className="grid gap-2 pt-1 pb-4 md:border-t md:border-line md:pt-4">
                <p className="type-small">F1 on the test split, fine-tuned MobileNetV2. Rose is the weakest class for every model.</p>
                <ul className="flex flex-wrap gap-2" aria-label="Per-class F1">
                  {Object.entries(FINAL_MODEL.f1).map(([cls, f1]) => (
                    <li key={cls} className="type-small rounded-full border border-line bg-paper-raised/70 px-3 py-1 capitalize">
                      {cls} <span className="tabular font-medium text-ink">{f1.toFixed(3)}</span>
                    </li>
                  ))}
                </ul>
                <CodeLinks paths={[FINAL_MODEL.source]} />
              </dd>
            </div>
          </dl>

          <div className="flex flex-col gap-4 rounded-surface border border-accent/30 bg-accent-soft/40 p-5 sm:flex-row sm:items-center sm:justify-between sm:p-6">
            <div className="flex items-start gap-3">
              <GithubLogoIcon aria-hidden="true" className="mt-0.5 size-6 shrink-0 text-ink" />
              <div>
                <h3 className="font-semibold text-ink">GitHub</h3>
                <p className="type-small mt-0.5 font-mono [overflow-wrap:anywhere]">github.com/jaisohanreddy/-flower-species-classifier</p>
              </div>
            </div>
            <Button href={REPOSITORY_URL} external>
              Open repository
            </Button>
          </div>

          <div>
            <h3 className="type-small font-semibold text-ink">Source files</h3>
            <div className="mt-4 grid gap-x-8 gap-y-6 sm:grid-cols-2 lg:grid-cols-3">
              {CODE_MAP.map((g) => (
                <div key={g.group}>
                  <p className="type-caption font-medium text-ink-muted">{g.group}</p>
                  <ul className="mt-2 grid gap-1.5">
                    {g.files.map(([path, label]) => (
                      <li key={path} className="type-small">
                        <a
                          href={repositoryHref(path)}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="font-mono text-[0.8125rem] [overflow-wrap:anywhere] text-ink underline decoration-line-strong underline-offset-4 transition-colors duration-300 hover:text-accent-strong hover:decoration-accent"
                        >
                          {path}
                          <span className="sr-only"> (opens in a new tab)</span>
                        </a>
                        <span className="text-ink-soft"> · {label}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              ))}
            </div>
          </div>

          <div className="max-w-[64ch]">
            <h3 className="type-small font-semibold text-ink">Limitations</h3>
            <ul className="type-small mt-2 grid list-disc gap-1.5 pl-5 marker:text-rose">
              <li>The Kaggle test split was used in every stage, so it is no longer an untouched test set.</li>
              <li>One training run per five-class model; TensorFlow isn’t fully deterministic, and results come from TensorFlow 2.22.0rc0, a pre-release.</li>
              <li>Caltech-256 non-flowers were screened by machine-assisted review; a human spot check of 300 found none.</li>
              <li>Softmax outputs are scores, not calibrated probabilities.</li>
            </ul>
            <SourceNote paths={['README.md', 'FINAL_PROJECT_REPORT.md']} className="mt-2" />
          </div>
        </Chapter>
      </Container>
    </>
  )
}
