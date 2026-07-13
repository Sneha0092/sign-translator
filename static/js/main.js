/* SignBridge — main.js (TensorFlow.js HandPose in browser) */

// ── Tab switching ──
document.querySelectorAll(".tab").forEach(tab => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach(t => t.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));
    tab.classList.add("active");
    document.getElementById(`tab-${tab.dataset.tab}`).classList.add("active");
  });
});

// ── TAB 1: Hand → Text ──
const video        = document.getElementById("video");
const overlay      = document.getElementById("overlay");
const ctx          = overlay.getContext("2d");
const handStatus   = document.getElementById("handStatus");
const resultLetter = document.getElementById("resultLetter");
const resultConf   = document.getElementById("resultConf");
const wordDisplay  = document.getElementById("wordDisplay");
const sentenceDisplay = document.getElementById("sentenceDisplay");
const startBtn     = document.getElementById("startBtn");
const stopBtn      = document.getElementById("stopBtn");

let stream = null;
let detector = null;
let loopId = null;
let currentWord = "";
let sentence = "";
let lastLetter = null;
let sameCount = 0;
const CONFIRM_FRAMES = 8;

startBtn.addEventListener("click", startCamera);
stopBtn.addEventListener("click", stopCamera);

document.getElementById("addLetterBtn").addEventListener("click", () => {
  const l = resultLetter.textContent;
  if (l !== "—" && l !== "?") {
    currentWord += l;
    wordDisplay.textContent = currentWord || "_";
  }
});
document.getElementById("addSpaceBtn").addEventListener("click", () => {
  if (currentWord) {
    sentence += (sentence ? " " : "") + currentWord;
    sentenceDisplay.textContent = sentence;
    currentWord = "";
    wordDisplay.textContent = "_";
  }
});
document.getElementById("clearWordBtn").addEventListener("click", () => {
  currentWord = "";
  wordDisplay.textContent = "_";
});
document.getElementById("clearSentenceBtn").addEventListener("click", () => {
  sentence = ""; currentWord = "";
  sentenceDisplay.textContent = "";
  wordDisplay.textContent = "_";
});

async function loadDetector() {
  handStatus.textContent = "Loading hand model...";
  await tf.ready();
  detector = await handPoseDetection.createDetector(
    handPoseDetection.SupportedModels.MediaPipeHands,
    {
      runtime: "tfjs",
      modelType: "lite",
      maxHands: 1
    }
  );
  handStatus.textContent = "Hand model ready ✓";
}

async function startCamera() {
  try {
    if (!detector) await loadDetector();
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
    video.srcObject = stream;
    video.onloadedmetadata = () => {
      overlay.width  = video.videoWidth;
      overlay.height = video.videoHeight;
    };
    startBtn.disabled = true;
    stopBtn.disabled  = false;
    loopId = setInterval(predict, 150);
  } catch (e) {
    alert("Camera error: " + e.message);
  }
}

function stopCamera() {
  if (stream) stream.getTracks().forEach(t => t.stop());
  if (loopId) clearInterval(loopId);
  video.srcObject = null;
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  startBtn.disabled = false;
  stopBtn.disabled  = true;
  handStatus.textContent = "No hand detected";
  handStatus.classList.remove("detected");
  resultLetter.textContent = "—";
  resultConf.textContent   = "Confidence: —";
}

async function predict() {
  if (!detector || !video.videoWidth) return;

  const hands = await detector.estimateHands(video, { flipHorizontal: true });

  if (!hands.length) {
    handStatus.textContent = "No hand detected";
    handStatus.classList.remove("detected");
    ctx.clearRect(0, 0, overlay.width, overlay.height);
    lastLetter = null; sameCount = 0;
    return;
  }

  handStatus.textContent = "Hand detected ✓";
  handStatus.classList.add("detected");

  const keypoints3D = hands[0].keypoints3D;
  drawLandmarks(hands[0].keypoints);

  // Flatten to 63 floats [x,y,z * 21]
  const landmarks = keypoints3D.flatMap(k => [k.x, k.y, k.z ?? 0]);

  try {
    const resp = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ landmarks })
    });
    const data = await resp.json();

    if (data.letter && data.letter !== "?") {
      resultLetter.textContent = data.letter;
      resultConf.textContent   = `Confidence: ${(data.confidence * 100).toFixed(1)}%`;

      if (data.letter === lastLetter) {
        sameCount++;
        if (sameCount === CONFIRM_FRAMES) {
          currentWord += data.letter;
          wordDisplay.textContent = currentWord || "_";
        }
      } else {
        lastLetter = data.letter;
        sameCount  = 0;
      }
    } else {
      resultLetter.textContent = "?";
      resultConf.textContent   = data.message || "Model not trained";
    }
  } catch (e) {
    console.error(e);
  }
}

function drawLandmarks(keypoints) {
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  const connections = [
    [0,1],[1,2],[2,3],[3,4],
    [0,5],[5,6],[6,7],[7,8],
    [0,9],[9,10],[10,11],[11,12],
    [0,13],[13,14],[14,15],[15,16],
    [0,17],[17,18],[18,19],[19,20],
    [5,9],[9,13],[13,17]
  ];
  ctx.strokeStyle = "rgba(124,106,247,0.8)";
  ctx.lineWidth = 2;
  for (const [a, b] of connections) {
    const pA = keypoints[a], pB = keypoints[b];
    if (!pA || !pB) continue;
    ctx.beginPath();
    ctx.moveTo(pA.x, pA.y);
    ctx.lineTo(pB.x, pB.y);
    ctx.stroke();
  }
  ctx.fillStyle = "#3ecfcf";
  for (const kp of keypoints) {
    ctx.beginPath();
    ctx.arc(kp.x, kp.y, 4, 0, Math.PI * 2);
    ctx.fill();
  }
}

// ── TAB 2: Text → Sign ──
const textInput    = document.getElementById("textInput");
const translateBtn = document.getElementById("translateBtn");
const clearTextBtn = document.getElementById("clearTextBtn");
const signsOutput  = document.getElementById("signsOutput");
const speedSlider  = document.getElementById("speedSlider");
const speedVal     = document.getElementById("speedVal");

speedSlider.addEventListener("input", () => {
  speedVal.textContent = (speedSlider.value / 1000).toFixed(1) + "s";
});
clearTextBtn.addEventListener("click", () => {
  textInput.value = "";
  signsOutput.innerHTML = '<div class="signs-placeholder">Signs will appear here</div>';
});
translateBtn.addEventListener("click", async () => {
  const text = textInput.value.trim();
  if (!text) return;
  translateBtn.disabled = true;
  signsOutput.innerHTML = "";
  try {
    const resp = await fetch("/text-to-signs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text })
    });
    const data = await resp.json();
    renderSigns(data.signs);
  } catch (e) {
    signsOutput.innerHTML = `<div class="signs-placeholder" style="color:#f76a6a">Error: ${e.message}</div>`;
  } finally {
    translateBtn.disabled = false;
  }
});

function renderSigns(signs) {
  signsOutput.innerHTML = "";
  const speed = parseInt(speedSlider.value);
  signs.forEach((s, i) => {
    if (s.char === " ") {
      const sp = document.createElement("div");
      sp.className = "sign-space";
      sp.innerHTML = "<span>SPACE</span>";
      signsOutput.appendChild(sp);
      return;
    }
    const tile = document.createElement("div");
    tile.className = "sign-tile";
    const wrap = document.createElement("div");
    wrap.className = "sign-img-wrap";
    if (s.url) {
      const img = document.createElement("img");
      img.src = s.url; img.alt = s.char;
      img.onerror = () => { wrap.innerHTML = `<span class="sign-placeholder-char">${s.char}</span>`; };
      wrap.appendChild(img);
    } else {
      wrap.innerHTML = `<span class="sign-placeholder-char">${s.char}</span>`;
    }
    const label = document.createElement("div");
    label.className = "sign-char-label";
    label.textContent = s.char;
    tile.appendChild(wrap);
    tile.appendChild(label);
    signsOutput.appendChild(tile);
    setTimeout(() => tile.classList.add("visible"), i * 80);
  });
  animateSigns(speed);
}

function animateSigns(speed) {
  const tiles = document.querySelectorAll(".sign-tile");
  let i = 0;
  function next() {
    tiles.forEach(t => t.classList.remove("active"));
    if (i < tiles.length) {
      tiles[i].classList.add("active");
      i++;
      setTimeout(next, speed);
    }
  }
  setTimeout(next, 600);
}