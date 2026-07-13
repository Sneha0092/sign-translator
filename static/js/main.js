/* ── SignBridge — main.js ── */

// ── Tab switching ──
document.querySelectorAll(".tab").forEach(tab => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach(t => t.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));
    tab.classList.add("active");
    document.getElementById(`tab-${tab.dataset.tab}`).classList.add("active");
  });
});

// ─────────────────────────────────────────────
// TAB 1 — Hand Gesture → Text
// ─────────────────────────────────────────────

const video       = document.getElementById("video");
const overlay     = document.getElementById("overlay");
const ctx         = overlay.getContext("2d");
const handStatus  = document.getElementById("handStatus");
const resultLetter = document.getElementById("resultLetter");
const resultConf  = document.getElementById("resultConf");
const wordDisplay = document.getElementById("wordDisplay");
const sentenceDisplay = document.getElementById("sentenceDisplay");
const startBtn    = document.getElementById("startBtn");
const stopBtn     = document.getElementById("stopBtn");

let stream = null;
let predictionLoop = null;
let currentWord = "";
let sentence = "";
let lastLetter = null;
let sameLetterCount = 0;
const CONFIRM_FRAMES = 8; // hold gesture for 8 frames to confirm

startBtn.addEventListener("click", startCamera);
stopBtn.addEventListener("click", stopCamera);
document.getElementById("addLetterBtn").addEventListener("click", () => {
  if (resultLetter.textContent !== "—" && resultLetter.textContent !== "?") {
    currentWord += resultLetter.textContent;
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
  sentence = "";
  currentWord = "";
  sentenceDisplay.textContent = "";
  wordDisplay.textContent = "_";
});

async function startCamera() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
    video.srcObject = stream;
    video.onloadedmetadata = () => {
      overlay.width  = video.videoWidth;
      overlay.height = video.videoHeight;
    };
    startBtn.disabled = true;
    stopBtn.disabled  = false;
    startPredictionLoop();
  } catch (e) {
    alert("Camera access denied or not available: " + e.message);
  }
}

function stopCamera() {
  if (stream) stream.getTracks().forEach(t => t.stop());
  if (predictionLoop) clearInterval(predictionLoop);
  video.srcObject = null;
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  startBtn.disabled = false;
  stopBtn.disabled  = true;
  handStatus.textContent = "No hand detected";
  handStatus.classList.remove("detected");
  resultLetter.textContent = "—";
  resultConf.textContent   = "Confidence: —";
}

function captureFrame() {
  const canvas = document.createElement("canvas");
  canvas.width  = video.videoWidth  || 640;
  canvas.height = video.videoHeight || 480;
  canvas.getContext("2d").drawImage(video, 0, 0);
  return canvas.toDataURL("image/jpeg", 0.7);
}

function drawLandmarks(landmarks, w, h) {
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  if (!landmarks || landmarks.length === 0) return;

  // connections: simplified hand skeleton indices
  const connections = [
    [0,1],[1,2],[2,3],[3,4],
    [0,5],[5,6],[6,7],[7,8],
    [0,9],[9,10],[10,11],[11,12],
    [0,13],[13,14],[14,15],[15,16],
    [0,17],[17,18],[18,19],[19,20],
    [5,9],[9,13],[13,17]
  ];

  ctx.strokeStyle = "rgba(124, 106, 247, 0.7)";
  ctx.lineWidth = 2;
  for (const [a, b] of connections) {
    const lA = landmarks[a], lB = landmarks[b];
    if (!lA || !lB) continue;
    // mirror x since video is flipped
    ctx.beginPath();
    ctx.moveTo((1 - lA.x) * w, lA.y * h);
    ctx.lineTo((1 - lB.x) * w, lB.y * h);
    ctx.stroke();
  }

  ctx.fillStyle = "#3ecfcf";
  for (const lm of landmarks) {
    ctx.beginPath();
    ctx.arc((1 - lm.x) * w, lm.y * h, 4, 0, Math.PI * 2);
    ctx.fill();
  }
}

function startPredictionLoop() {
  predictionLoop = setInterval(async () => {
    if (!video.videoWidth) return;
    const imageData = captureFrame();
    try {
      const resp = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image: imageData })
      });
      const data = await resp.json();

      if (data.hand_detected) {
        handStatus.textContent = "Hand detected ✓";
        handStatus.classList.add("detected");
        drawLandmarks(data.landmarks, overlay.width, overlay.height);

        if (data.letter && data.letter !== "?") {
          resultLetter.textContent = data.letter;
          resultConf.textContent   = `Confidence: ${(data.confidence * 100).toFixed(1)}%`;

          // Auto-confirm: if same letter held for CONFIRM_FRAMES
          if (data.letter === lastLetter) {
            sameLetterCount++;
            if (sameLetterCount === CONFIRM_FRAMES) {
              currentWord += data.letter;
              wordDisplay.textContent = currentWord || "_";
              wordDisplay.classList.add("flash");
              setTimeout(() => wordDisplay.classList.remove("flash"), 300);
            }
          } else {
            lastLetter = data.letter;
            sameLetterCount = 0;
          }
        } else {
          resultLetter.textContent = "?";
          resultConf.textContent   = data.message || "Model not trained yet";
        }
      } else {
        handStatus.textContent = "No hand detected";
        handStatus.classList.remove("detected");
        ctx.clearRect(0, 0, overlay.width, overlay.height);
        lastLetter = null;
        sameLetterCount = 0;
      }
    } catch (e) {
      console.error("Prediction error:", e);
    }
  }, 150); // ~6-7 predictions per second (lighter than 30fps)
}

// ─────────────────────────────────────────────
// TAB 2 — Text → Sign Language
// ─────────────────────────────────────────────

const textInput   = document.getElementById("textInput");
const translateBtn = document.getElementById("translateBtn");
const clearTextBtn = document.getElementById("clearTextBtn");
const signsOutput = document.getElementById("signsOutput");
const speedSlider = document.getElementById("speedSlider");
const speedVal    = document.getElementById("speedVal");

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
      const space = document.createElement("div");
      space.className = "sign-space";
      space.innerHTML = "<span>SPACE</span>";
      signsOutput.appendChild(space);
      return;
    }

    const tile = document.createElement("div");
    tile.className = "sign-tile";

    const wrap = document.createElement("div");
    wrap.className = "sign-img-wrap";

    if (s.url) {
      const img = document.createElement("img");
      img.src = s.url;
      img.alt = s.char;
      img.onerror = () => {
        wrap.innerHTML = `<span class="sign-placeholder-char">${s.char}</span>`;
      };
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

    // Animate in with delay
    setTimeout(() => {
      tile.classList.add("visible");
    }, i * 80);
  });

  // Highlight each sign sequentially (animation playback)
  animateSigns(speed);
}

function animateSigns(speed) {
  const tiles = document.querySelectorAll(".sign-tile");
  let i = 0;

  function next() {
    tiles.forEach(t => t.classList.remove("active"));
    if (i < tiles.length) {
      tiles[i].classList.add("active");
      tiles[i].scrollIntoView({ behavior: "smooth", block: "nearest", inline: "nearest" });
      i++;
      setTimeout(next, speed);
    }
  }

  setTimeout(next, 600); // small delay before starting
}
