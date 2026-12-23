#!/usr/bin/env node
/**
 * Browser smoke test for the live demo. Zero dependencies.
 *
 * Drives real Chrome over the DevTools Protocol using Node's built-in
 * WebSocket and fetch, so nothing has to be installed beyond Chrome itself and
 * the project's existing dev setup. It starts the inference API and the Vite
 * dev server (reusing an API that is already running), exercises the demo the
 * way a visitor would, and asserts the behaviour that is easy to break and
 * hard to see: request cancellation, result ordering, the research/prediction
 * boundary, keyboard access and the botanical layout.
 *
 *   npm run smoke
 *
 * Prerequisites and troubleshooting are documented in web/README.md.
 *
 * Upload fixtures are the project's own licensed meadow photographs from
 * src/assets/meadow-flowers, never dataset images, so the test runs from a
 * clean checkout without Kaggle or Oxford data. Screenshots are written to a
 * temporary directory, never into the repository.
 */
import { spawn } from 'node:child_process'
import { existsSync, mkdtempSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { deflateSync } from 'node:zlib'
import { setTimeout as sleep } from 'node:timers/promises'
// The frozen-research module, loaded directly (Node strips the types). The
// Demo page is asserted against these values rather than against literals
// copied into this file, so the page and the research source cannot drift
// apart without failing here.
import { GATE, SPECIALIST6_LIVE, STAGE3, STAGE4_LIMITATIONS } from '../src/content/research.ts'

const WEB = resolve(fileURLToPath(new URL('..', import.meta.url)))
const ROOT = resolve(WEB, '..')
function port(name, fallback) {
  const raw = process.env[name]
  if (raw === undefined || raw === '') return fallback
  const value = Number(raw)
  if (!Number.isInteger(value) || value < 1 || value > 65535) {
    console.error(`${name} must be a port number between 1 and 65535, got ${JSON.stringify(raw)}`)
    process.exit(2)
  }
  return value
}

const API_PORT = port('SMOKE_API_PORT', 8000)   // vite.config.ts proxies here
const WEB_PORT = port('SMOKE_WEB_PORT', 5174)
const STATIC_WEB_PORT = port('SMOKE_STATIC_WEB_PORT', 5175)   // section 15: static deployment mode
const CDP_PORT = port('SMOKE_CDP_PORT', 9333)
const ORIGIN = `http://localhost:${WEB_PORT}`
const ARTIFACTS = mkdtempSync(join(tmpdir(), 'flower-ui-smoke-'))

const FLOWER = join(WEB, 'src/assets/meadow-flowers/white-cosmos-front.webp')   // -> species
const FLOWER_B = join(WEB, 'src/assets/meadow-flowers/pink-cosmos-front.webp')  // -> species
const UNKNOWN = join(WEB, 'src/assets/meadow-flowers/knautia-lavender-a.webp')  // -> unknown_flower

if (process.env.CHROME_PATH && !existsSync(process.env.CHROME_PATH)) {
  console.error(`CHROME_PATH is set to ${process.env.CHROME_PATH}, which does not exist.`)
  process.exit(2)
}

const CHROME_CANDIDATES = [
  process.env.CHROME_PATH,
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  '/Applications/Chromium.app/Contents/MacOS/Chromium',
  '/usr/bin/google-chrome',
  '/usr/bin/google-chrome-stable',
  '/usr/bin/chromium',
  '/usr/bin/chromium-browser',
].filter(Boolean)

// --------------------------------------------------------------- reporting

let passed = 0
const failures = []
const skipped = []

function check(label, condition, detail = '') {
  if (condition) {
    passed += 1
    console.log(`  ✓ ${label}`)
  } else {
    failures.push(label)
    console.log(`  ✗ ${label}${detail ? `  — ${detail}` : ''}`)
  }
}

function skip(label, reason) {
  skipped.push(`${label} (${reason})`)
  console.log(`  · SKIP ${label} — ${reason}`)
}

function section(title) {
  console.log(`\n${title}`)
}

// ------------------------------------------------------------ PNG fixtures

function crc32(buf) {
  let c
  const table = crc32.table ?? (crc32.table = Array.from({ length: 256 }, (_, n) => {
    c = n
    for (let k = 0; k < 8; k += 1) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1
    return c >>> 0
  }))
  let crc = 0xffffffff
  for (const byte of buf) crc = table[(crc ^ byte) & 0xff] ^ (crc >>> 8)
  return (crc ^ 0xffffffff) >>> 0
}

function chunk(type, data) {
  const length = Buffer.alloc(4)
  length.writeUInt32BE(data.length)
  const body = Buffer.concat([Buffer.from(type, 'ascii'), data])
  const crc = Buffer.alloc(4)
  crc.writeUInt32BE(crc32(body))
  return Buffer.concat([length, body, crc])
}

/** Minimal 8-bit greyscale PNG of a solid value. No image library needed. */
function greyPng(width, height, value) {
  const ihdr = Buffer.alloc(13)
  ihdr.writeUInt32BE(width, 0)
  ihdr.writeUInt32BE(height, 4)
  ihdr[8] = 8          // bit depth
  ihdr[9] = 0          // colour type: greyscale
  const row = Buffer.alloc(1 + width, value)
  row[0] = 0           // filter: none
  const raw = Buffer.concat(Array.from({ length: height }, () => row))
  return Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    chunk('IHDR', ihdr),
    chunk('IDAT', deflateSync(raw, { level: 6 })),
    chunk('IEND', Buffer.alloc(0)),
  ])
}

// ------------------------------------------------------------- CDP client

class CDP {
  constructor(ws) {
    this.ws = ws
    this.nextId = 0
    this.pending = new Map()
    this.handlers = new Map()
  }

  static async attach(port) {
    const info = await (await fetch(`http://127.0.0.1:${port}/json/version`)).json()
    const ws = new WebSocket(info.webSocketDebuggerUrl)
    await new Promise((res, rej) => {
      ws.onopen = res
      ws.onerror = () => rej(new Error('could not open the DevTools WebSocket'))
    })
    const cdp = new CDP(ws)
    ws.onmessage = (event) => cdp.#dispatch(JSON.parse(event.data))
    return cdp
  }

  #dispatch(message) {
    if (message.id !== undefined) {
      const waiter = this.pending.get(message.id)
      if (!waiter) return
      this.pending.delete(message.id)
      if (message.error) waiter.reject(new Error(message.error.message))
      else waiter.resolve(message.result)
      return
    }
    for (const handler of this.handlers.get(message.method) ?? []) handler(message.params)
  }

  send(method, params = {}, sessionId) {
    const id = (this.nextId += 1)
    this.ws.send(JSON.stringify({ id, method, params, ...(sessionId ? { sessionId } : {}) }))
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject })
      setTimeout(() => {
        if (this.pending.delete(id)) reject(new Error(`CDP timeout: ${method}`))
      }, 60000)
    })
  }

  on(event, handler) {
    if (!this.handlers.has(event)) this.handlers.set(event, [])
    this.handlers.get(event).push(handler)
  }

  async openPage(url) {
    const { targetId } = await this.send('Target.createTarget', { url })
    const { sessionId } = await this.send('Target.attachToTarget', { targetId, flatten: true })
    for (const domain of ['Page', 'Runtime', 'DOM', 'Network']) {
      await this.send(`${domain}.enable`, {}, sessionId)
    }
    return sessionId
  }

  async evaluate(session, expression) {
    const result = await this.send(
      'Runtime.evaluate',
      { expression, returnByValue: true, awaitPromise: true },
      session,
    )
    if (result.exceptionDetails) {
      throw new Error(`page evaluation failed: ${result.exceptionDetails.text}`)
    }
    return result.result.value
  }

  async waitFor(session, expression, { timeout = 30000, label = expression } = {}) {
    const started = Date.now()
    for (;;) {
      if (await this.evaluate(session, expression)) return true
      if (Date.now() - started > timeout) {
        throw new Error(`timed out after ${Math.round((Date.now() - started) / 1000)}s waiting for: ${label}`)
      }
      await sleep(100)
    }
  }

  async setFiles(session, selector, files) {
    const { root } = await this.send('DOM.getDocument', { depth: -1 }, session)
    const { nodeId } = await this.send('DOM.querySelector', { nodeId: root.nodeId, selector }, session)
    if (!nodeId) throw new Error(`no element matched ${selector}`)
    await this.send('DOM.setFileInputFiles', { files, nodeId }, session)
  }

  async pressKey(session, key, keyCode) {
    for (const type of ['keyDown', 'keyUp']) {
      await this.send('Input.dispatchKeyEvent', {
        type, key, code: key, windowsVirtualKeyCode: keyCode, nativeVirtualKeyCode: keyCode,
      }, session)
    }
  }

  async viewport(session, width, height, mobile = false) {
    await this.send('Emulation.setDeviceMetricsOverride',
      { width, height, deviceScaleFactor: 1, mobile }, session)
  }

  async screenshot(session, name) {
    const { data } = await this.send('Page.captureScreenshot', { format: 'png' }, session)
    const path = join(ARTIFACTS, `${name}.png`)
    writeFileSync(path, Buffer.from(data, 'base64'))
    return path
  }
}

// ------------------------------------------------------- process lifecycle

const children = []

function shutdown() {
  for (const child of children.splice(0)) {
    try { child.kill('SIGTERM') } catch { /* already gone */ }
  }
}

for (const signal of ['SIGINT', 'SIGTERM']) {
  process.on(signal, () => { shutdown(); process.exit(130) })
}
process.on('exit', shutdown)

async function reachable(url, timeoutMs, child) {
  const started = Date.now()
  for (;;) {
    try {
      await fetch(url)
      return true
    } catch {
      // No point waiting out the timeout if the process we started has died.
      if (child && child.exitCode !== null) return false
      if (Date.now() - started > timeoutMs) return false
      await sleep(400)
    }
  }
}

function pythonCommand() {
  if (process.env.PYTHON) return process.env.PYTHON
  const venv = join(ROOT, '.venv/bin/python')
  return existsSync(venv) ? venv : 'python3'
}

function track(child) {
  children.push(child)
  return child
}

// ------------------------------------------------------------------- main

async function main() {
  console.log(`Artifacts: ${ARTIFACTS}`)

  const chromePath = CHROME_CANDIDATES.find((candidate) => existsSync(candidate))
  if (!chromePath) {
    throw new Error(
      'Chrome or Chromium was not found. Install Chrome, or set CHROME_PATH to its executable.',
    )
  }

  for (const fixture of [FLOWER, FLOWER_B, UNKNOWN]) {
    if (!existsSync(fixture)) throw new Error(`missing upload fixture: ${fixture}`)
  }

  // The API: reuse one that is already running, otherwise start it.
  section('Starting services')
  const apiAlreadyUp = await reachable(`http://127.0.0.1:${API_PORT}/api/health`, 0)
  if (apiAlreadyUp) {
    console.log(`  reusing the API already listening on ${API_PORT}`)
  } else {
    const apiChild = track(spawn(pythonCommand(), ['-m', 'api.run', '--port', String(API_PORT)], {
      cwd: ROOT, stdio: 'ignore', env: { ...process.env, PYTHONPATH: ROOT },
    }))
    if (!(await reachable(`http://127.0.0.1:${API_PORT}/api/health`, 300000, apiChild))) {
      throw new Error(
        `the inference API did not start on ${API_PORT}. Check that the model checkpoints are ` +
        'present and that it runs with: python -m api.run',
      )
    }
    console.log(`  API started on ${API_PORT}`)
  }

  // Local mode must not inherit static mode from the parent shell. An empty
  // value (rather than deleting the key) also wins over any .env file, because
  // Vite never overrides variables already present in the environment.
  const viteChild = track(spawn('npm', ['run', 'dev', '--', '--port', String(WEB_PORT), '--strictPort'], {
    cwd: WEB, stdio: 'ignore', env: { ...process.env, VITE_STATIC_DEPLOYMENT: '' },
  }))
  if (!(await reachable(ORIGIN, 120000, viteChild))) {
    throw new Error(`the Vite dev server did not start on ${WEB_PORT} (is the port free?)`)
  }
  console.log(`  Vite started on ${WEB_PORT}`)

  const chromeChild = spawn(chromePath, [
    '--headless=new',
    `--remote-debugging-port=${CDP_PORT}`,
    `--user-data-dir=${join(ARTIFACTS, 'chrome-profile')}`,
    '--no-first-run', '--no-default-browser-check', '--disable-gpu', '--hide-scrollbars',
  ], { stdio: 'ignore' })
  track(chromeChild)
  if (!(await reachable(`http://127.0.0.1:${CDP_PORT}/json/version`, 60000, chromeChild))) {
    throw new Error(`Chrome did not expose a DevTools endpoint on ${CDP_PORT} (is the port free?)`)
  }
  console.log('  Chrome started')

  const cdp = await CDP.attach(CDP_PORT)
  const page = await cdp.openPage(ORIGIN)
  await cdp.viewport(page, 1440, 900)

  // Observing aborts directly, rather than inferring them from the UI.
  const net = { started: new Set(), finished: [], aborted: [] }
  const resetNet = () => { net.started.clear(); net.finished.length = 0; net.aborted.length = 0 }
  cdp.on('Network.requestWillBeSent', (p) => {
    if (p.request.url.includes('/api/predict')) net.started.add(p.requestId)
  })
  cdp.on('Network.loadingFinished', (p) => { if (net.started.has(p.requestId)) net.finished.push(p.requestId) })
  cdp.on('Network.loadingFailed', (p) => { if (net.started.has(p.requestId)) net.aborted.push(p.errorText) })
  const latency = (ms) => cdp.send('Network.emulateNetworkConditions',
    { offline: false, latency: ms, downloadThroughput: -1, uploadThroughput: -1 }, page)

  const RESULT = `!!document.querySelector('#result-title')`
  const HEADING = `(document.querySelector('#result-title') ? document.querySelector('#result-title').closest('section').querySelector('h3')?.textContent : null)`
  const MODEL = `(()=>{const p=[...document.querySelectorAll('p')].find(n=>n.textContent.startsWith('Model: '));return p?p.textContent.replace('Model: ','').split(' \\u00b7')[0]:null})()`
  const RADIOS = `document.querySelectorAll('[role=radio]')`
  // Finds the disclosure by what it controls, so the assertion holds whether it
  // currently reads "Test previous models" or "Hide previous models", and
  // checks it is actually rendered rather than merely present in the text.
  const SELECTOR_VISIBLE = `(()=>{const b=[...document.querySelectorAll('button[aria-controls]')]`
    + `.find(x=>document.getElementById(x.getAttribute('aria-controls'))?.getAttribute('role')==='radiogroup');`
    + `if(!b)return false;const r=b.getBoundingClientRect();return r.width>0&&r.height>0})()`
  const text = () => cdp.evaluate(page, 'document.body.innerText')
  const settled = () => cdp.waitFor(page, `${RESULT} && !document.body.innerText.includes('Classifying')`,
    { timeout: 60000, label: 'a settled result' })

  /**
   * Run `action` and wait for the prediction it triggers to finish.
   *
   * Waiting on the rendered result alone is not a barrier: the upload panel
   * reports a file only once the browser has decoded its preview, so for a
   * moment after choosing an image the previous result is still on screen and
   * nothing says 'Classifying' yet. Counting completed requests is exact.
   */
  const awaitPrediction = async (action, timeout = 90000) => {
    const before = net.finished.length
    await action()
    const started = Date.now()
    while (net.finished.length === before) {
      if (Date.now() - started > timeout) {
        throw new Error('timed out waiting for a prediction to complete')
      }
      await sleep(100)
    }
    await settled()
  }

  await cdp.waitFor(page, `!!document.querySelector('input[type=file]')`, { label: 'the app to mount' })

  // ------------------------------------------------- 1. upload and predict
  section('1. Upload and successful prediction')
  check('model selector is present and collapsed in the hero',
    (await text()).includes('Test previous models'))
  check('Specialist6 is the default model', (await cdp.evaluate(page, MODEL)) === 'Specialist6',
    String(await cdp.evaluate(page, MODEL)))
  await awaitPrediction(() => cdp.setFiles(page, 'input[type=file]', [FLOWER]))
  check('a prediction is rendered', (await cdp.evaluate(page, RESULT)) === true)
  check('the result section is labelled "Your image"',
    (await cdp.evaluate(page, `document.querySelector('#result-title')?.textContent`)) === 'Your image')
  check('the species is named', (await cdp.evaluate(page, HEADING)) === 'Daisy',
    String(await cdp.evaluate(page, HEADING)))
  check('Specialist6 shows six class scores',
    (await cdp.evaluate(page, `[...document.querySelectorAll('#result-title ~ * li')].length >= 6`)) === true)
  check('the live-prediction boundary is stated',
    (await text()).includes('not an evaluation result'))
  // Pixel dimensions are only rendered once the preview's load event has run,
  // which is also what releases the file to the page.
  check('the preview decoded before the prediction was requested',
    /\d+ × \d+ px/.test(await text()))
  await cdp.screenshot(page, '01-desktop-result')

  // ------------------------------------------------------ 2. model switching
  section('2. Switching between all three models')
  await cdp.evaluate(page, `[...document.querySelectorAll('button')].find(b=>b.textContent.includes('Test previous models')).click()`)
  await cdp.waitFor(page, `${RADIOS}.length===3`, { label: 'the radiogroup to open' })
  const labels = await cdp.evaluate(page, `[...${RADIOS}].map(r=>r.innerText.split('\\n')[0])`)
  check('three options with Specialist6 first',
    JSON.stringify(labels) === JSON.stringify(
      ['Specialist6', 'Fine-tuned MobileNetV2', 'Augmented CNN (five-class baseline)']),
    JSON.stringify(labels))
  check('no stage numbers in the selector', !/stage/i.test(labels.join(' ')))
  check('the Augmented CNN caution is shown before selection',
    (await cdp.evaluate(page, `[...${RADIOS}][2].innerText.includes('No flower gate and no rejection')`)) === true)
  for (const [index, name] of [[1, 'Fine-tuned MobileNetV2'], [2, 'Augmented CNN (five-class baseline)'], [0, 'Specialist6']]) {
    await cdp.evaluate(page, `${RADIOS}[${index}].click()`)
    await cdp.waitFor(page, `document.body.innerText.includes('Model: ${name}')`,
      { timeout: 60000, label: `a result from ${name}` })
    check(`switching to ${name} re-runs the prediction`,
      (await cdp.evaluate(page, `${RADIOS}[${index}].getAttribute('aria-checked')`)) === 'true')
  }
  await cdp.screenshot(page, '02-selector-open')

  // --------------------------------------------- 3. replace while in flight
  section('3. Replacing the image while inference is running')
  await latency(2500)
  resetNet()
  await cdp.setFiles(page, 'input[type=file]', [FLOWER])
  await cdp.waitFor(page, `document.body.innerText.includes('Classifying')`, { label: 'the loading state' })
  check('Replace stays enabled during inference',
    (await cdp.evaluate(page, `[...document.querySelectorAll('button')].find(b=>b.textContent.includes('Replace'))?.disabled`)) === false)
  check('Remove stays enabled during inference',
    (await cdp.evaluate(page, `[...document.querySelectorAll('button')].find(b=>b.textContent.includes('Remove'))?.disabled`)) === false)
  await cdp.setFiles(page, 'input[type=file]', [FLOWER_B])
  await sleep(6000)
  check('the superseded request was aborted', net.aborted.length >= 1, JSON.stringify(net.aborted))
  check('exactly one prediction completed', net.finished.length === 1,
    `finished=${net.finished.length} started=${net.started.size}`)
  check('a result is shown for the replacement', (await cdp.evaluate(page, RESULT)) === true)
  check('the panel shows the replacement image',
    (await text()).includes('pink-cosmos-front.webp'))

  // ---------------------------------------------- 4. remove while in flight
  section('4. Removing the image while inference is running')
  await latency(2500)
  resetNet()
  await cdp.setFiles(page, 'input[type=file]', [FLOWER])
  await cdp.waitFor(page, `document.body.innerText.includes('Classifying')`, { label: 'the loading state' })
  await cdp.evaluate(page, `[...document.querySelectorAll('button')].find(b=>b.textContent.includes('Remove')).click()`)
  await sleep(6000)
  check('the request was aborted on removal', net.aborted.length >= 1, JSON.stringify(net.aborted))
  check('no prediction completed', net.finished.length === 0, `finished=${net.finished.length}`)
  check('the result was cleared', (await cdp.evaluate(page, RESULT)) === false)

  // --------------------------------- 5. rapid switching, no stale result
  section('5. Rapid model switching and stale-result protection')
  await latency(0)
  await awaitPrediction(() => cdp.setFiles(page, 'input[type=file]', [FLOWER]))
  if (!(await cdp.evaluate(page, `${RADIOS}.length===3`))) {
    await cdp.evaluate(page, `[...document.querySelectorAll('button')].find(b=>b.textContent.includes('Test previous models'))?.click()`)
    await cdp.waitFor(page, `${RADIOS}.length===3`)
  }
  await latency(2000)
  resetNet()
  await cdp.evaluate(page, `${RADIOS}[1].click()`)
  await cdp.evaluate(page, `${RADIOS}[2].click()`)
  await cdp.evaluate(page, `${RADIOS}[1].click()`)
  await sleep(9000)
  check('the superseded switches were aborted', net.aborted.length >= 2, `aborted=${net.aborted.length}`)
  check('exactly one prediction completed', net.finished.length === 1,
    `finished=${net.finished.length} of started=${net.started.size}`)
  check('the result is the last model selected',
    (await cdp.evaluate(page, MODEL)) === 'Fine-tuned MobileNetV2', String(await cdp.evaluate(page, MODEL)))
  check('the selector and the result agree',
    (await cdp.evaluate(page, `[...${RADIOS}].findIndex(r=>r.getAttribute('aria-checked')==='true')`)) === 1)
  await sleep(3000)
  check('the result stays correct after everything settles',
    (await cdp.evaluate(page, MODEL)) === 'Fine-tuned MobileNetV2')

  // ----------------------------------------------- 6. keyboard accessibility
  section('6. Keyboard accessibility of the model selector')
  check('the disclosure exposes aria-expanded',
    (await cdp.evaluate(page, `[...document.querySelectorAll('button')].find(b=>b.textContent.includes('previous models'))?.getAttribute('aria-expanded')`)) === 'true')
  check('the radiogroup has an accessible name',
    (await cdp.evaluate(page, `document.querySelector('[role=radiogroup]')?.getAttribute('aria-label')`)) === 'Classification model')
  check('only the checked radio is tabbable',
    (await cdp.evaluate(page, `[...${RADIOS}].filter(r=>r.tabIndex===0).length`)) === 1)
  check('every radio is described by its description',
    (await cdp.evaluate(page, `[...${RADIOS}].every(r=>{const id=r.getAttribute('aria-describedby');return !!id && (document.getElementById(id)?.textContent.length ?? 0) > 10})`)) === true)
  await latency(0)
  await cdp.evaluate(page, `[...${RADIOS}].find(r=>r.getAttribute('aria-checked')==='true').focus()`)
  await cdp.pressKey(page, 'ArrowDown', 40)
  await sleep(2500)
  check('ArrowDown moves the selection',
    (await cdp.evaluate(page, `[...${RADIOS}].findIndex(r=>r.getAttribute('aria-checked')==='true')`)) === 2)
  check('focus follows the selection',
    (await cdp.evaluate(page, `document.activeElement===${RADIOS}[2]`)) === true)
  await cdp.pressKey(page, 'Home', 36)
  await sleep(2500)
  check('Home selects the first option',
    (await cdp.evaluate(page, `[...${RADIOS}].findIndex(r=>r.getAttribute('aria-checked')==='true')`)) === 0)

  // ------------------------------------------- 7. unknown-flower distinction
  section('7. Unknown-flower wording describes the actual mechanism')
  await awaitPrediction(() => cdp.setFiles(page, 'input[type=file]', [UNKNOWN]))
  const unknownText = await text()
  if (/not a supported species/i.test(unknownText)) {
    check('Specialist6 names an explicit other-flower class',
      unknownText.includes('Another flower species'))
    check('Specialist6 wording does not borrow the entropy explanation',
      !unknownText.includes('Uncertain — not confidently one of the five'))
  } else {
    skip('unknown-flower wording', 'this fixture was not rejected as unknown by the current model')
  }

  // ------------------------------------------------ 8. gate-rejection wording
  section('8. Gate-rejection wording and its frozen citation')
  const darkPath = join(ARTIFACTS, 'non-flower.png')
  writeFileSync(darkPath, greyPng(400, 300, 22))
  await awaitPrediction(() => cdp.setFiles(page, 'input[type=file]', [darkPath]))
  const gateText = await text()
  if (/rejected by the flower gate/i.test(gateText)) {
    check('the heading attributes the judgement to the gate',
      gateText.includes('The flower gate did not recognise a flower'))
    check('the definitive "does not look like a flower" wording is gone',
      !gateText.includes('This does not look like a flower'))
    check('it states that genuine flowers are sometimes missed',
      gateText.includes('Genuine flowers are sometimes missed'))
    check('it cites the frozen false-rejection rate',
      gateText.includes('4.78%'))
    check('it preserves the evaluation context',
      gateText.includes('frozen test set') && gateText.includes('not a statement about this image'))
    check('it links the frozen source files',
      gateText.includes('gate_report.json') && gateText.includes('gate_threshold.json'))
    check('no class scores are shown when the classifier never ran',
      gateText.includes('the flower gate rejected this image, so the classifier never ran'))
  } else {
    skip('gate-rejection wording', 'the synthetic non-flower was not rejected by the current gate')
  }
  await cdp.screenshot(page, '03-gate-rejection')

  // --------------------------------------------------- 9. error presentation
  section('9. Server error presentation')
  const hugePath = join(ARTIFACTS, 'oversized.png')
  writeFileSync(hugePath, greyPng(7000, 6000, 200))   // 42 MP: the browser decodes it, the API rejects it
  await cdp.setFiles(page, 'input[type=file]', [hugePath])
  await cdp.waitFor(page, `document.body.innerText.includes('could not be classified')`,
    { timeout: 60000, label: 'the error notice' })
  const errorText = await text()
  check("the server's own message is shown verbatim",
    errorText.includes("That image's dimensions are too large. Please choose an image under 40 megapixels."))
  check('the error is framed with a heading',
    errorText.includes('This image could not be classified'))
  check('a Try again control is offered',
    (await cdp.evaluate(page, `[...document.querySelectorAll('button')].some(b=>b.textContent.includes('Try again'))`)) === true)
  check('the image is kept so the visitor can retry',
    errorText.includes('oversized.png'))
  check('no traceback, path or exception name is leaked',
    !/Traceback|\/Users\/|KeyError|ImageTooLarge/.test(errorText))
  await cdp.screenshot(page, '04-error')


  // ------------------------------------------ 10. corrupt image, handled locally
  section('10. Corrupt image is rejected locally')
  const corruptPath = join(ARTIFACTS, 'corrupt.png')
  writeFileSync(corruptPath, 'this is not a PNG, only a filename that claims to be one')
  await latency(0)
  resetNet()
  await cdp.setFiles(page, 'input[type=file]', [corruptPath])
  await sleep(4000)
  const corruptText = await text()
  check('a corrupt image is refused locally, with the upload panel\u2019s own message',
    corruptText.includes('That file could not be read as an image. Please choose another one.'))
  // The file is reported to the page only once the browser has decoded the
  // preview, so a file it cannot decode never reaches the API at all.
  check('no prediction request is sent for a corrupt image',
    net.started.size === 0, `requests=${net.started.size}`)
  check('no prediction result or error is displayed for a corrupt image',
    (await cdp.evaluate(page, RESULT)) === false
    && !corruptText.includes('This image could not be classified'),
    `resultPanel=${await cdp.evaluate(page, RESULT)}`)

  // A corrupt preview's error must not reach the image chosen straight after
  // it. Whichever order the two events land in, the valid image must win.
  resetNet()
  await awaitPrediction(async () => {
    await cdp.setFiles(page, 'input[type=file]', [corruptPath])
    await cdp.setFiles(page, 'input[type=file]', [FLOWER])
  })
  check('a corrupt image replaced at once does not discard the valid one',
    (await cdp.evaluate(page, RESULT)) === true
    && (await text()).includes('white-cosmos-front.webp'))
  check('exactly one prediction ran, for the valid image',
    net.finished.length === 1, `started=${net.started.size} finished=${net.finished.length}`)

  // ------------------------------------------------- 11. responsive layout
  section('11. Responsive layout')
  await awaitPrediction(() => cdp.setFiles(page, 'input[type=file]', [FLOWER]))
  for (const [width, height, label] of [[390, 844, 'mobile 390x844'], [1440, 900, 'desktop 1440x900']]) {
    await cdp.viewport(page, width, height, width < 500)
    await sleep(900)
    const overflow = await cdp.evaluate(page,
      `document.documentElement.scrollWidth - document.documentElement.clientWidth`)
    check(`${label}: no horizontal overflow`, overflow <= 1, `overflow=${overflow}px`)
    check(`${label}: the model selector is visible`,
      (await cdp.evaluate(page, SELECTOR_VISIBLE)) === true)
    check(`${label}: the result is visible`, (await cdp.evaluate(page, RESULT)) === true)
    await cdp.screenshot(page, `05-${width}px`)
  }

  // ---------------------------------------------------- 12. reduced motion
  section('12. Reduced motion')
  await cdp.viewport(page, 1440, 900)
  await cdp.send('Emulation.setEmulatedMedia',
    { features: [{ name: 'prefers-reduced-motion', value: 'reduce' }] }, page)
  await cdp.send('Page.navigate', { url: ORIGIN }, page)
  await sleep(2000)
  await cdp.waitFor(page, `!!document.querySelector('input[type=file]')`, { label: 'the app to remount' })
  check('the page reports reduced motion',
    (await cdp.evaluate(page, `matchMedia('(prefers-reduced-motion: reduce)').matches`)) === true)
  check('no element is running a CSS animation',
    (await cdp.evaluate(page, `[...document.querySelectorAll('*')].every(el=>{const a=getComputedStyle(el).animationName;return a==='none'||a===''})`)) === true,
    await cdp.evaluate(page, `[...new Set([...document.querySelectorAll('*')].map(el=>getComputedStyle(el).animationName).filter(a=>a&&a!=='none'))].join(',')`))
  await awaitPrediction(() => cdp.setFiles(page, 'input[type=file]', [FLOWER]))
  check('prediction still works under reduced motion', (await cdp.evaluate(page, RESULT)) === true)
  await cdp.screenshot(page, '06-reduced-motion')

  // ------------------------------------------------- 13. the meadow survives
  section('13. The botanical hero still renders with the selector present')
  await cdp.send('Emulation.setEmulatedMedia', { features: [] }, page)
  await cdp.send('Page.navigate', { url: ORIGIN }, page)
  await sleep(2000)
  await cdp.waitFor(page, `!!document.querySelector('input[type=file]')`)
  check('the meadow photograph is painted behind the hero',
    (await cdp.evaluate(page, `[...document.querySelectorAll('img, picture source')].some(n=>/cosmos-field/.test(n.currentSrc||n.src||n.srcset||''))`)) === true)
  check('the hero still fills the viewport',
    (await cdp.evaluate(page, `(()=>{const h=document.querySelector('section');return h?h.getBoundingClientRect().height>=window.innerHeight*0.8:false})()`)) === true)
  check('the upload panel keeps its glass material',
    (await cdp.evaluate(page, `!!document.querySelector('.glass-panel')`)) === true)
  check('the selector sits inside the hero content block',
    (await cdp.evaluate(page, `(()=>{const b=[...document.querySelectorAll('button')].find(x=>x.textContent.includes('Test previous models'));return !!b && !!b.closest('section') && b.closest('section')===document.querySelector('section')})()`)) === true)
  await cdp.screenshot(page, '07-hero')

  // ---------------------- 14. the Demo page documents what the demo runs
  section('14. Demo page documents the three configurations')
  await cdp.send('Page.navigate', { url: `${ORIGIN}/demo` }, page)
  await cdp.waitFor(page, `!!document.querySelector('#demo-configurations')`,
    { timeout: 30000, label: 'the Demo page to load' })
  const demoText = await text()
  /** innerText of the configuration card naming `name`, or null. */
  const configCard = (name) => cdp.evaluate(page,
    `(()=>{const h=document.querySelector('#demo-configurations');if(!h)return null;`
    + `const li=[...h.closest('section').querySelectorAll('li')]`
    + `.find(n=>n.innerText.includes(${JSON.stringify(name)}));return li?li.innerText:null})()`)

  const pOther = String(SPECIALIST6_LIVE.pOtherThreshold)
  const entropy = String(STAGE3.entropyThreshold)
  const gate = String(GATE.threshold)

  check('the Demo page names Specialist6 as the default',
    /Specialist6[\s\S]{0,80}by default/i.test(demoText))

  const specialistCard = await configCard('Specialist6')
  const mobilenetCard = await configCard('Fine-tuned MobileNetV2')
  const cnnCard = await configCard('Augmented CNN')
  check('all three configurations are documented',
    Boolean(specialistCard && mobilenetCard && cnnCard))

  // The two rejecting models must never be described with each other's score.
  check(`Specialist6 is documented with P(other) > ${pOther} and not with entropy`,
    Boolean(specialistCard?.includes(pOther)) && !specialistCard?.includes(entropy),
    `card=${JSON.stringify(specialistCard)}`)
  check(`the fine-tuned MobileNetV2 is documented with entropy > ${entropy} and not with P(other)`,
    Boolean(mobilenetCard?.includes(entropy)) && !mobilenetCard?.includes(pOther),
    `card=${JSON.stringify(mobilenetCard)}`)
  check('the Augmented CNN is documented as rejecting nothing, with no threshold',
    Boolean(cnnCard?.toLowerCase().includes('nothing is ever rejected'))
    && !cnnCard?.includes(pOther) && !cnnCard?.includes(entropy),
    `card=${JSON.stringify(cnnCard)}`)
  check(`both gated configurations cite the gate threshold ${gate}`,
    Boolean(specialistCard?.includes(gate)) && Boolean(mobilenetCard?.includes(gate)))

  // Stage labels belong on this page (the selector keeps descriptive names).
  // innerText uppercases them through CSS, so match case-insensitively.
  check('the default is labelled Stage 4 and the older pipeline Stage 3',
    /stage 4/i.test(demoText) && /stage 3/i.test(demoText))
  check('the pipeline diagram is scoped to Stage 3',
    /stage 3 pipeline/i.test(demoText))

  // D1 regression guard: this claim was false once and must not return.
  check('the retracted "Stage 4 is evaluation only" claim is absent',
    !/evaluation only|not part of this pipeline/i.test(demoText))

  const missingLimitations = STAGE4_LIMITATIONS.filter((line) => !demoText.includes(line))
  check(`all ${STAGE4_LIMITATIONS.length} frozen Stage 4 limitations are shown`,
    missingLimitations.length === 0, `missing=${JSON.stringify(missingLimitations)}`)
  check('the second-use evaluation disclosure is shown',
    /unknown_test is a second use/i.test(demoText))

  check('the Stage 4 limitations cite their frozen evaluation report',
    (await cdp.evaluate(page, `[...document.querySelectorAll('a')].some(a=>`
      + `a.textContent.includes('EVALUATION_STAGE4_R2.md') && a.href.includes('github.com'))`)) === true)
  check('the Specialist6 threshold cites its frozen calibration file',
    (await cdp.evaluate(page, `[...document.querySelectorAll('a')].some(a=>`
      + `a.textContent.includes(${JSON.stringify(SPECIALIST6_LIVE.source)}) && a.href.includes('github.com'))`)) === true)
  await cdp.screenshot(page, '08-demo-page')

  // ------------------------------------------- 15. static deployment mode
  // A second dev server built with VITE_STATIC_DEPLOYMENT=true. Its /api proxy
  // still reaches the running API, so any request that slipped through would
  // succeed: counting requests, not failures, is what proves none was sent.
  section('15. Static deployment mode (VITE_STATIC_DEPLOYMENT=true)')
  const STATIC_ORIGIN = `http://localhost:${STATIC_WEB_PORT}`
  // Vite allows one dev server per project (its command lock), so the
  // local-mode server, no longer needed, is stopped first.
  viteChild.kill('SIGTERM')
  if (viteChild.exitCode === null) await new Promise((done) => viteChild.once('exit', done))
  for (const started = Date.now(); (await reachable(ORIGIN, 0)) && Date.now() - started < 15000;) await sleep(200)
  const staticVite = track(spawn('npm', ['run', 'dev', '--', '--port', String(STATIC_WEB_PORT), '--strictPort'], {
    cwd: WEB, stdio: 'ignore', env: { ...process.env, VITE_STATIC_DEPLOYMENT: 'true' },
  }))
  if (!(await reachable(STATIC_ORIGIN, 120000, staticVite))) {
    throw new Error(`the static-mode Vite dev server did not start on ${STATIC_WEB_PORT} (is the port free?)`)
  }
  const apiRequests = []
  cdp.on('Network.requestWillBeSent', (p) => {
    if (p.request.url.startsWith(`${STATIC_ORIGIN}/api/`)) apiRequests.push(`${p.request.method} ${p.request.url}`)
  })
  const sp = await cdp.openPage(STATIC_ORIGIN)
  await cdp.viewport(sp, 1440, 900)
  await cdp.waitFor(sp, `!!document.querySelector('input[type=file]')`, { label: 'the static app to mount' })
  await sleep(1000)   // time for any mount-time request (the selector used to fetch /api/models)

  const NOTICE = `[...document.querySelectorAll('p')].find(n=>n.innerText.startsWith('Live classification runs only on a local copy'))`
  check('the local-only notice is visible before any upload',
    (await cdp.evaluate(sp, `(()=>{const n=${NOTICE};if(!n)return false;const r=n.getBoundingClientRect();return r.width>0&&r.height>0})()`)) === true)
  check('the notice links to the local set-up instructions',
    (await cdp.evaluate(sp, `!!${NOTICE}?.querySelector('a[href$="/web/README.md#commands"]')`)) === true)
  check('the model selector is absent',
    (await cdp.evaluate(sp, SELECTOR_VISIBLE)) === false
    && !(await cdp.evaluate(sp, 'document.body.innerText')).includes('Test previous models')
    && (await cdp.evaluate(sp, `document.querySelectorAll('[role=radio]').length`)) === 0)
  check('the footer links to the third-party notices',
    (await cdp.evaluate(sp, `!!document.querySelector('footer a[href="/THIRD_PARTY_NOTICES.txt"]')`)) === true)

  await cdp.setFiles(sp, 'input[type=file]', [FLOWER])
  await cdp.waitFor(sp, `document.body.innerText.includes('Preview only: not classified on this public website.')`,
    { timeout: 15000, label: 'the preview-only caption' })
  check('an uploaded image is previewed and marked as preview only',
    (await cdp.evaluate(sp, `(()=>{const i=document.querySelector('img[alt="Preview of white-cosmos-front.webp"]');return !!i&&i.complete&&i.naturalWidth>0})()`)) === true)
  check('the screen-reader announcement says the image will not be classified',
    (await cdp.evaluate(sp, `[...document.querySelectorAll('[role=status]')].some(n=>n.textContent.includes('Preview only: it will not be classified on this public website.'))`)) === true)
  // The remaining interactions: replace the image, try every arrow key a model
  // radio group would answer to, then remove the image.
  await cdp.setFiles(sp, 'input[type=file]', [FLOWER_B])
  await cdp.waitFor(sp, `!!document.querySelector('img[alt="Preview of pink-cosmos-front.webp"]')?.complete`,
    { timeout: 15000, label: 'the replacement preview' })
  for (const [key, code] of [['ArrowDown', 40], ['ArrowRight', 39], ['End', 35], ['Home', 36]]) await cdp.pressKey(sp, key, code)
  await cdp.evaluate(sp, `[...document.querySelectorAll('button')].find(b=>b.textContent.includes('Remove'))?.click()`)
  await sleep(1500)
  check('no result or error is shown', (await cdp.evaluate(sp, RESULT)) === false)
  check('zero requests to /api/models or /api/predict after upload, replace, model keys and remove',
    apiRequests.length === 0, apiRequests.join(', '))

  await cdp.send('Page.navigate', { url: `${STATIC_ORIGIN}/demo` }, sp)
  await cdp.waitFor(sp, `!!document.querySelector('#demo-configurations')`, { label: 'the static Demo page' })
  const staticDemo = await cdp.evaluate(sp, 'document.body.innerText')
  check('the Demo page offers "See the upload panel" instead of "Classify an image"',
    staticDemo.includes('See the upload panel') && !staticDemo.includes('Classify an image'))
  check('the Demo page describes model comparison as local only',
    staticDemo.includes('Locally, the demo runs Specialist6 by default, and two earlier models can be selected for comparison.'))
  check('still zero /api/ requests after visiting the Demo page', apiRequests.length === 0, apiRequests.join(', '))
  await cdp.screenshot(sp, '09-static-demo')
}

const startedAt = Date.now()
try {
  await main()
} catch (error) {
  failures.push(`harness: ${error.message}`)
  console.log(`\n  ✗ harness error: ${error.message}`)
} finally {
  shutdown()
  const seconds = ((Date.now() - startedAt) / 1000).toFixed(0)
  console.log(`\n${'='.repeat(64)}`)
  console.log(`${passed} passed, ${failures.length} failed, ${skipped.length} skipped  (${seconds}s)`)
  if (skipped.length) for (const item of skipped) console.log(`  SKIPPED  ${item}`)
  if (failures.length) for (const item of failures) console.log(`  FAILED   ${item}`)
  console.log(`Screenshots: ${ARTIFACTS}`)
  process.exit(failures.length ? 1 : 0)
}
