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
const spoofCropScale = 1.5; // square crop around face, matches increased_crop(bbox_inc=1.5)
const spoofThreshold = 0.5; // probability of "real" above which a face is considered live
const maxSpoofChecks = 2; // anti-spoof checks per frame (keeps FPS up with several faces)
let optionsSSDMobileNet;
let spoofSession;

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
  if (div) div.innerHTML += `<br>${txt}`;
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

async function checkSpoof(video, box) {
  if (!spoofSession) return null;
  const { canvas, rect } = cropFace(video, box, spoofCropScale);
  const tensor = canvasToTensor(canvas);
  const output = await spoofSession.run({ input: tensor });
  const logits = output.output.data; // [p_real, p_fake] logits
  const max = Math.max(logits[0], logits[1]);
  const e0 = Math.exp(logits[0] - max);
  const e1 = Math.exp(logits[1] - max);
  const pReal = e0 / (e0 + e1);
  return { real: pReal >= spoofThreshold, pReal, rect };
}

// ---------------------------------------------------------------------------
// Drawing
// ---------------------------------------------------------------------------

// helper function to draw detected faces
function drawFaces(canvas, data, fps) {
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) return;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  // draw title
  ctx.font = 'small-caps 20px "Segoe UI"';
  ctx.fillStyle = 'white';
  ctx.fillText(`FPS: ${fps}`, 10, 25);
  for (const person of data) {
    const { box } = person.detection;
    const spoof = person.spoof;
    const color = !spoof ? '#ffb300' : spoof.real ? '#00e676' : '#ff1744';
    // anti-spoof crop area ("hitbox" the model actually sees)
    if (spoof?.rect) {
      ctx.save();
      ctx.setLineDash([6, 6]);
      ctx.lineWidth = 1;
      ctx.globalAlpha = 0.7;
      ctx.strokeStyle = color;
      ctx.strokeRect(spoof.rect.x, spoof.rect.y, spoof.rect.size, spoof.rect.size);
      ctx.restore();
    }
    // face hitbox
    ctx.lineWidth = 4;
    ctx.strokeStyle = color;
    ctx.beginPath();
    ctx.rect(box.x, box.y, box.width, box.height);
    ctx.stroke();
    // anti-spoof label
    const label = !spoof ? 'CHECKING...' : `${spoof.real ? 'REAL' : 'FAKE'} ${Math.round((spoof.real ? spoof.pReal : 1 - spoof.pReal) * 100)}%`;
    ctx.font = 'bold 18px monospace';
    const textWidth = ctx.measureText(label).width;
    ctx.fillStyle = color;
    ctx.globalAlpha = 0.85;
    ctx.fillRect(box.x, Math.max(0, box.y - 26), textWidth + 12, 22);
    ctx.globalAlpha = 1;
    ctx.fillStyle = 'black';
    ctx.fillText(label, box.x + 6, Math.max(18, box.y - 9));
    // secondary info
    const expression = Object.entries(person.expressions || {}).sort((a, b) => b[1] - a[1]);
    ctx.font = '12px monospace';
    ctx.fillStyle = 'lightblue';
    const info = [
      expression.length ? `expr: ${Math.round(100 * expression[0][1])}% ${expression[0][0]}` : null,
      person.genderProbability !== undefined ? `gender: ${Math.round(100 * person.genderProbability)}% ${person.gender}` : null,
      person.age !== undefined ? `age: ${Math.round(person.age)}y` : null,
    ].filter(Boolean).join('  ');
    if (info) ctx.fillText(info, box.x, box.y + box.height + 16);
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
    let checks = 0;
    for (const person of result) {
      if (spoofSession && checks < maxSpoofChecks) {
        checks += 1;
        try {
          person.spoof = await checkSpoof(video, person.detection.box);
        } catch (err) {
          person.spoof = null;
        }
      }
    }
    const fps = 1000 / (performance.now() - t0);
    drawFaces(canvas, result, fps.toLocaleString());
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
