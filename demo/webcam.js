/**
 * FaceAPI Demo for Browsers with Face Anti-Spoofing
 * Loaded via `webcam.html`
 *
 * Face detection: FaceAPI (TensorFlow/JS)
 * Anti-spoofing : AntiSpoofing_bin_1.5_128.onnx (onnxruntime-web)
 *                 ported from https://github.com/hairymax/Face-AntiSpoofing
 */
import * as faceapi from '../dist/face-api.esm.js'; // use when in dev mode
// import * as faceapi from '@vladmandic/face-api'; // use when downloading face-api as npm

// configuration options
const modelPath = '../model/'; // path to model folder that will be loaded using http
const antiSpoofModelPath = '../model/antispoof/AntiSpoofing_bin_1.5_128.onnx';
const antiSpoofOrtPath = './ort/'; // onnxruntime-web distribution (ort.min.js + wasm)
const minScore = 0.2; // minimum score
const maxResults = 5; // maximum number of results to return
const spoofInputSize = 128; // anti-spoof model input resolution
const spoofCropScales = [1.3, 1.7]; // ensemble of square crops around the face (upstream used 1.5)
const spoofDisplayScale = 1.5; // crop area drawn as the "hitbox"
const spoofMinFaceSize = 48; // skip anti-spoofing for faces smaller than this (too low-res)
const spoofThreshold = 0.5; // smoothed p(real) at/above which a face is REAL
const spoofFakeThreshold = 0.35; // smoothed p(real) below which a face is FAKE; in between is UNCERTAIN
const spoofEmaAlpha = 0.3; // temporal smoothing factor per face
const spoofMinSamples = 3; // frames before a verdict is shown
const spoofTrackerTtl = 1500; // ms a face may disappear before its smoothed state is dropped
const maxSpoofChecks = 2; // anti-spoof checks per frame (keeps FPS up with several faces)
let optionsSSDMobileNet;
let spoofSession;
const spoofTrackers = []; // per-face smoothed state, matched by position between frames
let lastProcessLog = 0; // throttle for per-frame process log

// helper function to pretty-print json object to string
function str(json) {
  let text = '<font color="lightblue">';
  text += json ? JSON.stringify(json).replace(/{|}|"|\[|\]/g, '').replace(/,/g, ', ') : '';
  text += '</font>';
  return text;
}

// helper function to print strings to html document as a log
function log(...txt) {
  console.log(...txt); // eslint-disable-line no-console
  const div = document.getElementById('log');
  if (div) {
    div.innerHTML += `<br>${txt}`;
    div.scrollTop = div.scrollHeight; // keep the latest line visible
  }
}

// ---------------------------------------------------------------------------
// Anti-spoofing (port of Face-AntiSpoofing preprocessing)
// ---------------------------------------------------------------------------

async function setupAntiSpoof() {
  if (typeof ort === 'undefined') {
    log('AntiSpoof Error: onnxruntime-web not loaded');
    return;
  }
  ort.env.wasm.wasmPaths = new URL(antiSpoofOrtPath, document.baseURI).href;
  ort.env.wasm.numThreads = 1; // no cross-origin isolation on a plain http(s) server
  spoofSession = await ort.InferenceSession.create(antiSpoofModelPath, { executionProviders: ['wasm'] });
  // warm-up so the first real frame is not slow
  const dummy = new ort.Tensor('float32', new Float32Array(3 * spoofInputSize * spoofInputSize), [1, 3, spoofInputSize, spoofInputSize]);
  await spoofSession.run({ input: dummy });
  log(`AntiSpoof model loaded: ${antiSpoofModelPath}`);
}

// Square region around the face box, same geometry as increased_crop() in Face-AntiSpoofing
function faceCropRect(box, inc) {
  const size = Math.max(1, Math.round(Math.max(box.width, box.height) * inc));
  const xc = box.x + box.width / 2;
  const yc = box.y + box.height / 2;
  return { x: Math.round(xc - size / 2), y: Math.round(yc - size / 2), size };
}

// Crop the face; areas outside the video stay black (cv2.copyMakeBorder equivalent)
function cropFace(video, box, inc) {
  const rect = faceCropRect(box, inc);
  const canvas = document.createElement('canvas');
  canvas.width = rect.size;
  canvas.height = rect.size;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.fillStyle = 'black';
  ctx.fillRect(0, 0, rect.size, rect.size);
  ctx.drawImage(video, -rect.x, -rect.y);
  return { canvas, rect };
}

// Resize keeping aspect ratio onto a black 128x128 square, then CHW float32 / 255
function canvasToTensor(canvas) {
  const size = spoofInputSize;
  const tmp = document.createElement('canvas');
  tmp.width = size;
  tmp.height = size;
  const ctx = tmp.getContext('2d', { willReadFrequently: true });
  ctx.fillStyle = 'black';
  ctx.fillRect(0, 0, size, size);
  const ratio = size / Math.max(canvas.width, canvas.height);
  const w = Math.max(1, Math.round(canvas.width * ratio));
  const h = Math.max(1, Math.round(canvas.height * ratio));
  ctx.drawImage(canvas, Math.floor((size - w) / 2), Math.floor((size - h) / 2), w, h);
  const { data } = ctx.getImageData(0, 0, size, size);
  const plane = size * size;
  const chw = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    chw[i] = data[i * 4] / 255; // R
    chw[plane + i] = data[i * 4 + 1] / 255; // G
    chw[2 * plane + i] = data[i * 4 + 2] / 255; // B
  }
  return new ort.Tensor('float32', chw, [1, 3, size, size]);
}

async function predictRealProbability(video, box, inc) {
  const { canvas } = cropFace(video, box, inc);
  const tensor = canvasToTensor(canvas);
  const output = await spoofSession.run({ input: tensor });
  const logits = output.output.data; // [real, fake] logits
  const max = Math.max(logits[0], logits[1]);
  const e0 = Math.exp(logits[0] - max);
  const e1 = Math.exp(logits[1] - max);
  return e0 / (e0 + e1);
}

// Average several crop scales so the result does not hinge on one bbox geometry
async function checkSpoof(video, box) {
  if (!spoofSession) return null;
  const scores = await Promise.all(spoofCropScales.map((inc) => predictRealProbability(video, box, inc)));
  const pReal = scores.reduce((a, b) => a + b, 0) / scores.length;
  return { pReal, rect: faceCropRect(box, spoofDisplayScale) };
}

// Match a detection to the smoothed state of the same face from previous frames
function trackerFor(box) {
  const cx = box.x + box.width / 2;
  const cy = box.y + box.height / 2;
  const maxDist = Math.max(box.width, box.height) * 0.75;
  let best = null;
  let bestDist = Infinity;
  for (const tracker of spoofTrackers) {
    const dist = Math.hypot(tracker.cx - cx, tracker.cy - cy);
    if (dist < maxDist && dist < bestDist) {
      best = tracker;
      bestDist = dist;
    }
  }
  if (!best) {
    best = { ema: null, count: 0, band: undefined };
    spoofTrackers.push(best);
  }
  best.cx = cx;
  best.cy = cy;
  best.lastSeen = performance.now();
  return best;
}

function pruneTrackers() {
  const now = performance.now();
  for (let i = spoofTrackers.length - 1; i >= 0; i--) {
    if (now - spoofTrackers[i].lastSeen > spoofTrackerTtl) spoofTrackers.splice(i, 1);
  }
}

// Three-way verdict: only a confidently low score is FAKE; the middle band is UNCERTAIN
function spoofBand(pReal) {
  if (pReal < spoofFakeThreshold) return 'fake';
  if (pReal < spoofThreshold) return 'uncertain';
  return 'real';
}

// EMA smoothing so a single bad frame cannot flip a real face to FAKE
function updateSpoofState(box, measurement) {
  const tracker = trackerFor(box);
  const prevBand = tracker.band;
  tracker.ema = tracker.ema === null ? measurement.pReal : spoofEmaAlpha * measurement.pReal + (1 - spoofEmaAlpha) * tracker.ema;
  tracker.count += 1;
  tracker.band = spoofBand(tracker.ema);
  return {
    pReal: tracker.ema,
    band: tracker.band,
    real: tracker.band === 'real',
    ready: tracker.count >= spoofMinSamples,
    changed: prevBand !== undefined && prevBand !== tracker.band,
    rect: measurement.rect,
  };
}

// Short human-readable verdict used for labels and logs
function spoofText(spoof) {
  if (!spoof) return 'NO CHECK';
  if (spoof.skipped) return 'TOO SMALL';
  if (!spoof.ready) return `ANALYZING ${Math.round(100 * spoof.pReal)}%`;
  if (spoof.band === 'real') return `REAL ${Math.round(100 * spoof.pReal)}%`;
  if (spoof.band === 'fake') return `FAKE ${Math.round(100 * (1 - spoof.pReal))}%`;
  return `UNCERTAIN ${Math.round(100 * spoof.pReal)}%`;
}

// ---------------------------------------------------------------------------
// Drawing
// ---------------------------------------------------------------------------

// 68-point face mesh from FaceAPI landmarks (iBUG layout)
function drawMesh(ctx, landmarks, mx) {
  if (!landmarks?.positions) return;
  const p = landmarks.positions;
  const range = (a, b) => Array.from({ length: b - a + 1 }, (_, i) => a + i);
  const line = (idx, closed = false) => {
    ctx.beginPath();
    idx.forEach((i, n) => (n === 0 ? ctx.moveTo(mx(p[i].x), p[i].y) : ctx.lineTo(mx(p[i].x), p[i].y)));
    if (closed) ctx.closePath();
    ctx.stroke();
  };
  ctx.save();
  ctx.lineWidth = 1;
  ctx.strokeStyle = 'rgba(0, 255, 200, 0.7)';
  line(range(0, 16)); // jaw outline
  line(range(17, 21)); // right eyebrow
  line(range(22, 26)); // left eyebrow
  line(range(27, 30)); // nose bridge
  line(range(31, 35)); // nose bottom
  line(range(36, 41), true); // right eye
  line(range(42, 47), true); // left eye
  line(range(48, 59), true); // outer lips
  line(range(60, 67), true); // inner lips
  ctx.fillStyle = 'rgba(0, 255, 200, 0.9)';
  for (const pt of p) {
    ctx.beginPath();
    ctx.arc(mx(pt.x), pt.y, 1.5, 0, 2 * Math.PI);
    ctx.fill();
  }
  ctx.restore();
}

// helper function to draw detected faces
function drawFaces(canvas, data, fps) {
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) return;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  // webcam preview is mirrored (selfie view): mirror x coordinates, keep text readable
  const mx = (x) => canvas.width - x;
  const mxr = (x, w) => canvas.width - x - w;
  // draw title
  ctx.font = 'small-caps 20px "Segoe UI"';
  ctx.fillStyle = 'white';
  ctx.fillText(`FPS: ${fps}`, 10, 25);
  for (const person of data) {
    const { box } = person.detection;
    const spoof = person.spoof;
    const analyzing = !spoof || spoof.skipped || !spoof.ready;
    const color = analyzing || spoof.band === 'uncertain' ? '#ffb300' : spoof.band === 'real' ? '#00e676' : '#ff1744';
    // face mesh (68 landmarks)
    drawMesh(ctx, person.landmarks, mx);
    // anti-spoof crop area ("hitbox" the model actually sees)
    if (spoof?.rect && !spoof.skipped) {
      ctx.save();
      ctx.setLineDash([6, 6]);
      ctx.lineWidth = 1;
      ctx.globalAlpha = 0.7;
      ctx.strokeStyle = color;
      ctx.strokeRect(mxr(spoof.rect.x, spoof.rect.size), spoof.rect.y, spoof.rect.size, spoof.rect.size);
      ctx.restore();
    }
    // face hitbox
    ctx.lineWidth = 4;
    ctx.strokeStyle = color;
    ctx.beginPath();
    ctx.rect(mxr(box.x, box.width), box.y, box.width, box.height);
    ctx.stroke();
    // anti-spoof label
    const label = spoofText(spoof);
    ctx.font = 'bold 18px monospace';
    const textWidth = ctx.measureText(label).width;
    ctx.fillStyle = color;
    ctx.globalAlpha = 0.85;
    ctx.fillRect(mxr(box.x, box.width), Math.max(0, box.y - 26), textWidth + 12, 22);
    ctx.globalAlpha = 1;
    ctx.fillStyle = 'black';
    ctx.fillText(label, mxr(box.x, box.width) + 6, Math.max(18, box.y - 9));
    // secondary info
    const expression = Object.entries(person.expressions || {}).sort((a, b) => b[1] - a[1]);
    ctx.font = '12px monospace';
    ctx.fillStyle = 'lightblue';
    const info = [
      expression.length ? `expr: ${Math.round(100 * expression[0][1])}% ${expression[0][0]}` : null,
      person.genderProbability !== undefined ? `gender: ${Math.round(100 * person.genderProbability)}% ${person.gender}` : null,
      person.age !== undefined ? `age: ${Math.round(person.age)}y` : null,
    ].filter(Boolean).join('  ');
    if (info) ctx.fillText(info, mxr(box.x, box.width), box.y + box.height + 16);
  }
}

// ---------------------------------------------------------------------------
// Detection loop
// ---------------------------------------------------------------------------

async function detectVideo(video, canvas) {
  if (!video || video.paused) return false;
  const t0 = performance.now();
  try {
    const result = await faceapi
      .detectAllFaces(video, optionsSSDMobileNet)
      .withFaceLandmarks()
      .withFaceExpressions()
      .withAgeAndGender();
    const detectMs = performance.now() - t0;
    pruneTrackers();
    let checks = 0;
    let spoofMs = 0;
    for (const person of result) {
      if (!spoofSession || checks >= maxSpoofChecks) continue;
      const { box } = person.detection;
      if (Math.min(box.width, box.height) < spoofMinFaceSize) {
        person.spoof = { skipped: true, rect: faceCropRect(box, spoofDisplayScale) };
        continue;
      }
      checks += 1;
      const tSpoof = performance.now();
      try {
        person.spoof = updateSpoofState(box, await checkSpoof(video, box));
      } catch (err) {
        person.spoof = null;
      }
      spoofMs += performance.now() - tSpoof;
    }
    const elapsed = performance.now() - t0;
    const fps = 1000 / elapsed;
    drawFaces(canvas, result, fps.toLocaleString());
    // process log (throttled so the log stays readable)
    for (const p of result) {
      if (p.spoof?.changed) log(`Verdict changed: ${spoofText(p.spoof)}`);
    }
    const now = performance.now();
    if (now - lastProcessLog >= 1000) {
      lastProcessLog = now;
      const verdicts = result.map((p, i) => `face${i + 1}: ${spoofText(p.spoof)}`).join(' | ');
      log(`Frame: ${result.length} face(s) | detect ${detectMs.toFixed(0)}ms | spoof ${spoofMs.toFixed(0)}ms | total ${elapsed.toFixed(0)}ms | fps ${fps.toFixed(1)}${verdicts ? ` | ${verdicts}` : ''}`);
    }
  } catch (err) {
    log(`Detect Error: ${str(err)}`);
  }
  if (!video.paused) requestAnimationFrame(() => detectVideo(video, canvas));
  return true;
}

// ---------------------------------------------------------------------------
// Setup
// ---------------------------------------------------------------------------

// just initialize everything and call main function
async function setupCamera() {
  const video = document.getElementById('video');
  const canvas = document.getElementById('canvas');
  if (!video || !canvas) return null;
  log('Setting up camera');
  // setup webcam. note that navigator.mediaDevices requires that page is accessed via https
  if (!navigator.mediaDevices) {
    log('Camera Error: access not supported');
    return null;
  }
  let stream;
  const constraints = { audio: false, video: { facingMode: 'user', resizeMode: 'crop-and-scale' } };
  if (window.innerWidth > window.innerHeight) constraints.video.width = { ideal: window.innerWidth };
  else constraints.video.height = { ideal: window.innerHeight };
  try {
    stream = await navigator.mediaDevices.getUserMedia(constraints);
  } catch (err) {
    if (err.name === 'PermissionDeniedError' || err.name === 'NotAllowedError') log(`Camera Error: camera permission denied: ${err.message || err}`);
    if (err.name === 'SourceUnavailableError') log(`Camera Error: camera not available: ${err.message || err}`);
    return null;
  }
  if (stream) {
    video.srcObject = stream;
  } else {
    log('Camera Error: stream empty');
    return null;
  }
  const track = stream.getVideoTracks()[0];
  const settings = track.getSettings();
  if (settings.deviceId) delete settings.deviceId;
  if (settings.groupId) delete settings.groupId;
  if (settings.aspectRatio) settings.aspectRatio = Math.trunc(100 * settings.aspectRatio) / 100;
  log(`Camera active: ${track.label}`);
  log(`Camera settings: ${str(settings)}`);
  canvas.addEventListener('click', () => {
    if (video && video.readyState >= 2) {
      if (video.paused) {
        video.play();
        detectVideo(video, canvas);
      } else {
        video.pause();
      }
    }
    log(`Camera state: ${video.paused ? 'paused' : 'playing'}`);
  });
  return new Promise((resolve) => {
    video.onloadeddata = async () => {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      video.play();
      detectVideo(video, canvas);
      resolve(true);
    };
  });
}

async function setupFaceAPI() {
  // load face-api models
  await faceapi.nets.ssdMobilenetv1.load(modelPath);
  await faceapi.nets.ageGenderNet.load(modelPath);
  await faceapi.nets.faceLandmark68Net.load(modelPath);
  await faceapi.nets.faceRecognitionNet.load(modelPath);
  await faceapi.nets.faceExpressionNet.load(modelPath);
  optionsSSDMobileNet = new faceapi.SsdMobilenetv1Options({ minConfidence: minScore, maxResults });
  // check tf engine state
  log(`Models loaded: ${str(faceapi.tf.engine().state.numTensors)} tensors`);
}

async function main() {
  // initialize tfjs
  log('FaceAPI WebCam Test + Anti-Spoofing');
  await faceapi.tf.setBackend('webgl');
  await faceapi.tf.ready();
  // tfjs optimizations
  if (faceapi.tf?.env().flagRegistry.CANVAS2D_WILL_READ_FREQUENTLY) faceapi.tf.env().set('CANVAS2D_WILL_READ_FREQUENTLY', true);
  if (faceapi.tf?.env().flagRegistry.WEBGL_EXP_CONV) faceapi.tf.env().set('WEBGL_EXP_CONV', true);
  // check version
  log(`Version: FaceAPI ${str(faceapi?.version || '(not loaded)')} TensorFlow/JS ${str(faceapi.tf?.version_core || '(not loaded)')} Backend: ${str(faceapi.tf?.getBackend() || '(not loaded)')}`);
  await setupFaceAPI();
  try {
    await setupAntiSpoof();
  } catch (err) {
    log(`AntiSpoof Error: ${err?.message || err}`);
    console.error(err); // eslint-disable-line no-console
  }
  await setupCamera();
}

// start processing as soon as page is loaded
window.onload = main;
