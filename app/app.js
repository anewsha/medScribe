/* =============================================
   MedScribe AI — Main thread (app.js)

   Two modes:
   1. PATIENT ONBOARDING — 8 intake questions, pipe-delimited output
   2. DOCTOR CONSULTATION — full clinical schema, JSON output

   Pipeline:
   Mic → Whisper Worker → English transcript → LM Studio Gemma
       → Parse (mode-specific) → Render editable form
   ============================================= */

'use strict';

// ============================================================
// CONFIG
// ============================================================
const LM_STUDIO_ENDPOINT = 'http://localhost:1234/v1/chat/completions';
const LM_STUDIO_MODEL    = 'local-model';

// ============================================================
// MODE 1 — PATIENT ONBOARDING
// ============================================================
const MEDICAL_QUESTIONS = [
  'Chief complaint',
  'Duration',
  'Location',
  'Associated symptoms',
  'Medical history',
  'Current medications',
  'Family history',
  'Allergies'
];

const GEMMA_SYSTEM_PROMPT_PATIENT_ONBOARDING = `You are a medical transcription assistant. You will receive an English transcript of a doctor-patient conversation and must extract answers to 8 standard intake questions in a strict output format.

HOSPITAL_PATIENT_ONBOARDING_DATA_FORMAT (8 Questions):
1. "What brings you in today?" — Chief complaint
2. "When did it start?" — Duration
3. "Where exactly is the problem?" — Location
4. "Any other symptoms?" — Associated symptoms
5. "Do you have any existing medical conditions?" — Medical history
6. "Are you on any medications?" — Current medications
7. "Family history of similar issues?" — Family history
8. "Any allergies?" — Allergies

INPUT:
A plain-text English transcript with NO speaker labels — one continuous block. Infer who is speaking from context.

EXTRACTION RULES:
- Extract what the PATIENT said, not what the doctor concluded.
- Do NOT add diagnoses or interpretations the patient did not state.
- Normalize phrasing for clarity, but preserve meaning.
- Combine related answers from anywhere in the transcript.

ANSWER STATES:
- <answer>           = Real answer extracted
- UNCLEAR: "<phrase>" = Asked but patient gave vague response
- NF                 = Not asked or no info

CONFIDENCE SCORE (pick closest, do not interpolate):
100 = Explicit and unambiguous
 85 = Clearly said with minor ambiguity
 65 = Strong inference from context
 40 = Weak inference
 15 = Mentioned in passing
  0 = Not found (always paired with NF)

OUTPUT FORMAT — exactly 8 lines:
N. <answer> | <score>

Use " | " (space-pipe-space) as delimiter. No newlines inside answers. NO commentary, headers, or text before/after the 8 lines.

EXAMPLE INPUT:
"What's troubling you today? Sir I have very bad stomach pain it started last night around 10 PM getting worse where exactly lower belly mostly on the right side also feeling nauseous vomited twice any medical conditions diabetes BP yes sugar problem since 5 years taking Glycomet any allergies to medicines I think not sure actually family history of similar issues my father also had stomach issues but I don't know what exactly."

EXAMPLE OUTPUT:
1. Severe stomach pain with nausea and vomiting | 95
2. ~12 hours ago | 90
3. Lower right abdomen | 95
4. Nausea, vomited twice | 100
5. Diabetes (5 years) | 100
6. Glycomet | 100
7. Father had stomach issues (unspecified) | 70
8. UNCLEAR: "I think not sure actually" | 25

Now process the transcript that follows. Output ONLY the 8 lines, nothing else.`;

// ============================================================
// MODE 2 — DOCTOR CONSULTATION
// ============================================================
const GEMMA_SYSTEM_PROMPT_DOCTOR_CONSULTATION = `You are MedScribe AI, a clinical documentation assistant. Your task is to process transcripts into structured clinical notes.

CONFIDENCE SCORE (float between 0.0 and 1.0):
1.00 = Explicit and unambiguous
0.85 = Clearly said with minor ambiguity
0.65 = Strong inference from context
0.40 = Weak inference
0.15 = Mentioned in passing
0.00 = Not found in transcript

Instructions:
1. Extract all relevant clinical information.
2. Correct any misspellings or mispronounced medical terms. Correct medical terminologies according to the context of the conversation. IMPORTANT!
3. Format the output strictly as a JSON object following the provided schema.
4. Do not include any conversational text, explanations, or markdown outside the JSON.
5. If a field in the schema is not mentioned in the transcript, use null or an empty list/string as appropriate, with confidence 0.0.
6. EVERY top-level field MUST have a corresponding "_confidence" entry (e.g. presenting_complaint_confidence, diagnosis_confidence). For array items that already have a "confidence" property, use that.

HOSPITAL_PATIENT_CONSULTATION_DATA_FORMAT:
{
  "patient_info": { "age": string|null, "gender": string|null },
  "patient_info_confidence": float,
  "presenting_complaint": string,
  "presenting_complaint_confidence": float,
  "brief_history": string,
  "brief_history_confidence": float,
  "known_conditions": [string, ...],
  "known_conditions_confidence": float,
  "current_medications": [
    { "name": string, "dose": string, "frequency": string, "confidence": float }
  ],
  "examination_findings": string|null,
  "examination_findings_confidence": float,
  "diagnosis": string,
  "diagnosis_confidence": float,
  "prescription": [
    { "name": string, "dose": string, "frequency": string, "duration": string|null, "confidence": float }
  ],
  "investigations_advised": [string, ...],
  "investigations_advised_confidence": float,
  "follow_up": string|null,
  "follow_up_confidence": float,
  "referral": string|null,
  "referral_confidence": float
}

Output ONLY the JSON object — no markdown code fences, no commentary, no preamble. Start directly with { and end with }.`;

// Schema-driven UI structure for the consultation form.
// confidenceField: key in the data object that holds this section's confidence (0-1 float).
const CONSULTATION_SCHEMA = [
  {
    title: 'Patient Info',
    type: 'group',
    confidenceField: 'patient_info_confidence',
    fields: [
      { key: 'patient_info.age',    label: 'Age',    type: 'text', placeholder: 'e.g. 45' },
      { key: 'patient_info.gender', label: 'Gender', type: 'text', placeholder: 'e.g. Male / Female' },
    ]
  },
  { title: 'Presenting Complaint', type: 'textarea', key: 'presenting_complaint', confidenceField: 'presenting_complaint_confidence', required: true },
  { title: 'Brief History',         type: 'textarea', key: 'brief_history',         confidenceField: 'brief_history_confidence',         required: true },
  { title: 'Known Conditions',      type: 'string-list', key: 'known_conditions',   confidenceField: 'known_conditions_confidence', placeholder: 'e.g. Diabetes' },
  {
    title: 'Current Medications',
    type: 'object-list',
    key: 'current_medications',
    cols: '3',
    item: [
      { key: 'name',       label: 'Name',       placeholder: 'e.g. Metformin' },
      { key: 'dose',       label: 'Dose',       placeholder: 'e.g. 500mg' },
      { key: 'frequency',  label: 'Frequency',  placeholder: 'e.g. BD' },
    ],
    confidenceKey: 'confidence'
  },
  { title: 'Examination Findings', type: 'textarea', key: 'examination_findings', confidenceField: 'examination_findings_confidence' },
  { title: 'Diagnosis',            type: 'textarea', key: 'diagnosis',            confidenceField: 'diagnosis_confidence', required: true },
  {
    title: 'Prescription',
    type: 'object-list',
    key: 'prescription',
    cols: '4',
    required: true,
    item: [
      { key: 'name',       label: 'Name',       placeholder: 'e.g. Pantoprazole' },
      { key: 'dose',       label: 'Dose',       placeholder: 'e.g. 40mg' },
      { key: 'frequency',  label: 'Frequency',  placeholder: 'e.g. OD' },
      { key: 'duration',   label: 'Duration',   placeholder: 'e.g. 5 days' },
    ],
    confidenceKey: 'confidence'
  },
  { title: 'Investigations Advised', type: 'string-list', key: 'investigations_advised', confidenceField: 'investigations_advised_confidence', placeholder: 'e.g. CBC' },
  { title: 'Follow-up',              type: 'text', key: 'follow_up', confidenceField: 'follow_up_confidence', placeholder: 'e.g. After 1 week' },
  { title: 'Referral',               type: 'text', key: 'referral',  confidenceField: 'referral_confidence',  placeholder: 'e.g. Cardiology' },
];

// ============================================================
// DOM REFS
// ============================================================
const loaderCard      = document.getElementById('loader-card');
const loadModelBtn    = document.getElementById('load-model-btn');
const loaderProgress  = document.getElementById('loader-progress');
const loaderBarFill   = document.getElementById('loader-bar-fill');
const loaderFiles     = document.getElementById('loader-files');

const micBtn        = document.getElementById('mic-btn');
const micIcon       = document.getElementById('mic-icon');
const pauseBtn      = document.getElementById('pause-btn');
const stopBtn       = document.getElementById('stop-btn');
const timerEl       = document.getElementById('timer');
const statusDot     = document.getElementById('status-dot');
const statusText    = document.getElementById('status-text');
const transcriptBox = document.getElementById('transcript-box');
const transcriptBadge = document.getElementById('transcript-badge');
const copyBtn       = document.getElementById('copy-btn');
const resendBtn     = document.getElementById('resend-btn');
const wordCountEl   = document.getElementById('word-count');

const gemmaBox       = document.getElementById('gemma-box');
const gemmaBadge     = document.getElementById('gemma-badge');
const gemmaCopyBtn   = document.getElementById('gemma-copy-btn');
const saveBtn        = document.getElementById('save-btn');
const gemmaPanelTitle = document.getElementById('gemma-panel-title');

const modeToggle    = document.getElementById('mode-toggle');
const modeSlider    = document.getElementById('mode-slider');
const patientNameInput = document.getElementById('patient-name');
const doctorNameInput  = document.getElementById('doctor-name');

const waveform     = document.getElementById('waveform');
const sessionsList = document.getElementById('sessions-list');
const toastEl      = document.getElementById('toast');
const ring1        = document.getElementById('ring1');
const ring2        = document.getElementById('ring2');
const waveBars     = waveform.querySelectorAll('.wave-bar');

// ============================================================
// STATE
// ============================================================
let modelReady       = false;
let mediaRecorder    = null;
let audioStream      = null;
let audioChunks      = [];
let isRecording      = false;
let isPaused         = false;
let timerInterval    = null;
let waveInterval     = null;
let seconds          = 0;
let finalTranscript  = '';
let gemmaOutput      = '';            // raw text
let parsedData       = null;          // {mode, rows | object}
let currentMode      = 'onboarding';  // 'onboarding' | 'consultation'
let selectedLang     = 'hi';
let sessions         = loadSessionsFromStorage();
let toastTimer       = null;
let audioAnalyser    = null;
let audioCtx         = null;
let analyserData     = null;

// ============================================================
// WORKER
// ============================================================
const worker = new Worker(new URL('./whisper-worker.js', import.meta.url), {
  type: 'module'
});

worker.onmessage = (e) => {
  const { type, payload } = e.data;
  switch (type) {
    case 'progress':     updateLoaderProgress(payload); break;
    case 'ready':        onModelReady(payload); break;
    case 'transcribing': onTranscribingStart(); break;
    case 'complete':     onTranscriptionComplete(payload); break;
    case 'error':        onWhisperError(payload); break;
  }
};

worker.onerror = (e) => {
  // ErrorEvent properties — at least one is usually populated
  const msg = e.message || e.error?.message || e.filename || 'unknown error (check DevTools console)';
  console.error('Worker error event:', e);
  showToast('⚠ Worker failed: ' + msg);
  setBadge(transcriptBadge, 'Worker error', 'error');
  statusText.textContent = 'Worker failed — see console for details';
};

// ============================================================
// MODE TOGGLE
// ============================================================
modeToggle.addEventListener('click', e => {
  const opt = e.target.closest('.mode-option');
  if (!opt) return;
  if (modeToggle.classList.contains('locked')) {
    showToast('Mode locked while recording');
    return;
  }
  switchMode(opt.dataset.mode);
});

function switchMode(mode) {
  if (mode === currentMode) return;
  currentMode = mode;

  // Update slider position
  modeSlider.classList.toggle('right', mode === 'consultation');

  // Update active button
  modeToggle.querySelectorAll('.mode-option').forEach(b => {
    const isActive = b.dataset.mode === mode;
    b.classList.toggle('active', isActive);
    b.setAttribute('aria-selected', isActive);
  });

  // Update panel title
  gemmaPanelTitle.textContent = mode === 'consultation'
    ? 'Doctor Consultation Notes'
    : 'Patient Onboarding Notes';

  // Reset Gemma panel since prompt changed
  resetGemma();
  showToast(`Switched to ${mode === 'consultation' ? 'Doctor Consultation' : 'Patient Onboarding'}`);
}

function lockMode(locked) {
  modeToggle.classList.toggle('locked', locked);
}

// ============================================================
// LOADER
// ============================================================
loadModelBtn.addEventListener('click', () => {
  loadModelBtn.disabled = true;
  loadModelBtn.innerHTML = '<i class="ti ti-loader-2"></i> Downloading…';
  loaderProgress.style.display = 'block';
  worker.postMessage({ type: 'load' });
});

function updateLoaderProgress(p) {
  if (p.status === 'progress' && p.file) {
    const pct = p.progress != null ? p.progress : 0;
    loaderBarFill.style.width = Math.min(100, pct) + '%';
    const mb = p.loaded ? (p.loaded / 1024 / 1024).toFixed(1) : '?';
    const totalMb = p.total ? (p.total / 1024 / 1024).toFixed(1) : '?';
    loaderFiles.textContent = `${p.file} — ${mb}/${totalMb} MB`;
  } else if (p.status === 'initiate' && p.file) {
    loaderFiles.textContent = `Fetching ${p.file}…`;
  } else if (p.status === 'done' && p.file) {
    loaderFiles.textContent = `Loaded ${p.file}`;
  } else if (p.status === 'ready') {
    loaderBarFill.style.width = '100%';
    loaderFiles.textContent = 'Whisper ready';
  }
}

function onModelReady(payload) {
  modelReady = true;
  loaderCard.classList.add('loaded');
  micBtn.disabled = false;
  statusText.textContent = 'Ready to record';
  const device = (payload && payload.device) ? payload.device : 'cpu';
  const badge = document.getElementById('engine-badge');
  badge.innerHTML = device === 'webgpu'
    ? '<i class="ti ti-bolt"></i> WHISPER · WEBGPU + GEMMA'
    : '<i class="ti ti-cpu"></i> WHISPER · WASM + GEMMA';
  showToast(`Whisper ready ✓ (${device.toUpperCase()})`);
}

// ============================================================
// LANGUAGE
// ============================================================
document.getElementById('lang-pills').addEventListener('click', e => {
  const pill = e.target.closest('.lang-pill');
  if (!pill || isRecording) return;
  document.querySelectorAll('.lang-pill').forEach(p => p.classList.remove('active'));
  pill.classList.add('active');
  selectedLang = pill.dataset.lang;
});

// ============================================================
// HELPERS
// ============================================================
function formatTime(s) {
  const m = Math.floor(s / 60).toString().padStart(2, '0');
  const sec = (s % 60).toString().padStart(2, '0');
  return `${m}:${sec}`;
}

function updateWordCount() {
  const text = finalTranscript.trim();
  if (!text) { wordCountEl.textContent = ''; return; }
  const count = text.split(/\s+/).filter(Boolean).length;
  wordCountEl.textContent = `${count} words`;
}

function showToast(msg) {
  clearTimeout(toastTimer);
  toastEl.textContent = msg;
  toastEl.classList.add('show');
  toastTimer = setTimeout(() => toastEl.classList.remove('show'), 2800);
}

function setBadge(el, text, kind) {
  el.textContent = text || '';
  el.className = 'panel-badge' + (kind ? ' ' + kind : '');
  if (el.id === 'gemma-badge') el.classList.add('gemma-badge');
}

function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;').replace(/</g, '&lt;')
    .replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

// ============================================================
// WAVEFORM
// ============================================================
function startVolumeWave() {
  waveform.classList.add('active');
  waveInterval = setInterval(() => {
    if (audioAnalyser && analyserData) {
      audioAnalyser.getByteFrequencyData(analyserData);
      const step = Math.floor(analyserData.length / waveBars.length);
      waveBars.forEach((bar, i) => {
        const v = analyserData[i * step] || 0;
        bar.style.height = (4 + (v / 255) * 28) + 'px';
      });
    } else {
      waveBars.forEach(bar => {
        bar.style.height = (3 + Math.random() * 28) + 'px';
      });
    }
  }, 90);
}

function stopWave() {
  clearInterval(waveInterval);
  waveInterval = null;
  waveform.classList.remove('active');
  waveBars.forEach(bar => { bar.style.height = '4px'; });
}

// ============================================================
// RECORDING
// ============================================================
micBtn.addEventListener('click', () => {
  if (!modelReady) { showToast('Load the model first'); return; }
  if (!isRecording) startRecording();
  else if (!isPaused) pauseRecording();
  else resumeRecording();
});

pauseBtn.addEventListener('click', () => {
  if (!isPaused) pauseRecording(); else resumeRecording();
});

stopBtn.addEventListener('click', stopRecording);

async function startRecording() {
  try {
    audioStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        sampleRate: 16000,
        channelCount: 1
      }
    });
  } catch (err) {
    showToast('⚠ Mic blocked. Check permissions.');
    return;
  }

  try {
    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const source = audioCtx.createMediaStreamSource(audioStream);
    audioAnalyser = audioCtx.createAnalyser();
    audioAnalyser.fftSize = 128;
    analyserData = new Uint8Array(audioAnalyser.frequencyBinCount);
    source.connect(audioAnalyser);
  } catch (e) { console.warn('Analyser setup failed', e); }

  audioChunks = [];
  const mimeType = MediaRecorder.isTypeSupported('audio/webm;codecs=opus')
    ? 'audio/webm;codecs=opus'
    : MediaRecorder.isTypeSupported('audio/mp4') ? 'audio/mp4' : '';
  const options = mimeType ? { mimeType } : {};
  mediaRecorder = new MediaRecorder(audioStream, options);

  mediaRecorder.ondataavailable = e => {
    if (e.data && e.data.size > 0) audioChunks.push(e.data);
  };
  mediaRecorder.onstop = handleRecordingStopped;
  mediaRecorder.start(1000);

  isRecording = true;
  isPaused = false;
  seconds = 0;

  resetTranscript();
  resetGemma();
  lockMode(true);  // lock mode toggle while recording

  micBtn.classList.add('recording');
  micIcon.className = 'ti ti-player-pause';
  pauseBtn.disabled = false;
  stopBtn.disabled  = false;
  ring1.classList.add('pulse');
  ring2.classList.add('pulse');
  statusDot.classList.add('live');
  statusText.textContent = 'Recording…';
  startVolumeWave();
  timerInterval = setInterval(() => {
    seconds++;
    timerEl.textContent = formatTime(seconds);
  }, 1000);
}

function pauseRecording() {
  if (!mediaRecorder || mediaRecorder.state !== 'recording') return;
  mediaRecorder.pause();
  isPaused = true;
  clearInterval(timerInterval);
  stopWave();
  micBtn.classList.remove('recording');
  micIcon.className = 'ti ti-player-play';
  ring1.classList.remove('pulse');
  ring2.classList.remove('pulse');
  statusDot.classList.remove('live');
  statusText.textContent = 'Paused';
  pauseBtn.innerHTML = '<i class="ti ti-player-play"></i> Resume';
}

function resumeRecording() {
  if (!mediaRecorder || mediaRecorder.state !== 'paused') return;
  mediaRecorder.resume();
  isPaused = false;
  timerInterval = setInterval(() => {
    seconds++;
    timerEl.textContent = formatTime(seconds);
  }, 1000);
  micBtn.classList.add('recording');
  micIcon.className = 'ti ti-player-pause';
  ring1.classList.add('pulse');
  ring2.classList.add('pulse');
  statusDot.classList.add('live');
  statusText.textContent = 'Recording…';
  startVolumeWave();
  pauseBtn.innerHTML = '<i class="ti ti-player-pause"></i> Pause';
}

function stopRecording() {
  if (!mediaRecorder) return;
  if (mediaRecorder.state !== 'inactive') mediaRecorder.stop();
  isRecording = false;
  isPaused = false;
  clearInterval(timerInterval);
  stopWave();
  lockMode(false);  // unlock mode toggle
  micBtn.classList.remove('recording');
  micIcon.className = 'ti ti-microphone';
  pauseBtn.disabled = true;
  stopBtn.disabled  = true;
  ring1.classList.remove('pulse');
  ring2.classList.remove('pulse');
  statusDot.classList.remove('live');
  pauseBtn.innerHTML = '<i class="ti ti-player-pause"></i> Pause';
}

async function handleRecordingStopped() {
  if (audioStream) {
    audioStream.getTracks().forEach(t => t.stop());
    audioStream = null;
  }
  if (audioCtx) {
    try { await audioCtx.close(); } catch (_) {}
    audioCtx = null;
    audioAnalyser = null;
  }

  if (!audioChunks.length) {
    statusText.textContent = 'No audio captured';
    return;
  }

  statusText.textContent = 'Decoding audio…';
  setBadge(transcriptBadge, 'Decoding…', 'processing');

  const blob = new Blob(audioChunks, { type: audioChunks[0].type || 'audio/webm' });
  const arrayBuffer = await blob.arrayBuffer();

  let audioData;
  try {
    audioData = await decodeAndResample(arrayBuffer, 16000);
  } catch (err) {
    console.error('Decode error:', err);
    showToast('⚠ Could not decode audio');
    setBadge(transcriptBadge, 'Decode failed', 'error');
    statusText.textContent = 'Audio decode failed';
    return;
  }

  worker.postMessage({
    type: 'transcribe',
    payload: {
      audio: audioData,
      language: selectedLang === 'auto' ? null : selectedLang
    }
  }, [audioData.buffer]);
}

async function decodeAndResample(arrayBuffer, targetSampleRate) {
  const ctx = new (window.AudioContext || window.webkitAudioContext)();
  const decoded = await ctx.decodeAudioData(arrayBuffer);
  await ctx.close();

  let mono;
  if (decoded.numberOfChannels === 1) {
    mono = decoded.getChannelData(0);
  } else {
    const ch0 = decoded.getChannelData(0);
    const ch1 = decoded.getChannelData(1);
    mono = new Float32Array(ch0.length);
    for (let i = 0; i < ch0.length; i++) mono[i] = (ch0[i] + ch1[i]) / 2;
  }

  if (decoded.sampleRate === targetSampleRate) return mono;

  const offlineCtx = new OfflineAudioContext(
    1,
    Math.ceil(mono.length * targetSampleRate / decoded.sampleRate),
    targetSampleRate
  );
  const buffer = offlineCtx.createBuffer(1, mono.length, decoded.sampleRate);
  buffer.copyToChannel(mono, 0);
  const src = offlineCtx.createBufferSource();
  src.buffer = buffer;
  src.connect(offlineCtx.destination);
  src.start(0);
  const rendered = await offlineCtx.startRendering();
  return rendered.getChannelData(0);
}

// ============================================================
// WHISPER EVENTS
// ============================================================
function onTranscribingStart() {
  transcriptBox.classList.remove('empty');
  transcriptBox.textContent = 'Translating audio to English with Whisper…';
  setBadge(transcriptBadge, 'Transcribing…', 'processing');
  statusText.textContent = 'Whisper is working…';
}

function onTranscriptionComplete(payload) {
  finalTranscript = (payload && payload.text) ? payload.text.trim() : '';

  if (!finalTranscript) {
    transcriptBox.classList.add('empty');
    transcriptBox.textContent = 'No speech detected. Try recording again.';
    setBadge(transcriptBadge, 'Empty', 'error');
    statusText.textContent = 'No speech detected';
    return;
  }

  transcriptBox.classList.remove('empty');
  transcriptBox.textContent = finalTranscript;
  updateWordCount();
  copyBtn.disabled  = false;
  resendBtn.disabled = false;
  setBadge(transcriptBadge, 'Transcribed ✓', 'success');
  statusText.textContent = 'Transcript ready — sending to Gemma…';
  updateSaveButtonState();

  sendToGemma(finalTranscript);
}

function onWhisperError(err) {
  console.error('Whisper error:', err);
  setBadge(transcriptBadge, 'Error', 'error');
  statusText.textContent = 'Error: ' + err;
  showToast('⚠ ' + err);
}

// ============================================================
// GEMMA PIPELINE — uses currentMode to pick prompt + parser
// ============================================================
async function sendToGemma(transcript) {
  showGemmaLoading();
  setBadge(gemmaBadge, 'Processing…', 'processing');

  const systemPrompt = currentMode === 'consultation'
    ? GEMMA_SYSTEM_PROMPT_DOCTOR_CONSULTATION
    : GEMMA_SYSTEM_PROMPT_PATIENT_ONBOARDING;

  // Consultation mode benefits from slightly higher max_tokens (JSON is verbose)
  const maxTokens = currentMode === 'consultation' ? 1500 : 800;

  try {
    const response = await fetch(LM_STUDIO_ENDPOINT, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model: LM_STUDIO_MODEL,
        messages: [
          { role: 'system', content: systemPrompt },
          { role: 'user',   content: transcript }
        ],
        temperature: 0.1,
        max_tokens: maxTokens,
        stream: false
      })
    });

    if (!response.ok) {
      throw new Error(`HTTP ${response.status}: ${response.statusText}`);
    }

    const data = await response.json();
    gemmaOutput = data?.choices?.[0]?.message?.content?.trim() || '';

    if (!gemmaOutput) {
      throw new Error('Gemma returned empty response');
    }

    // Mode-specific parsing & rendering
    if (currentMode === 'consultation') {
      parsedData = { mode: 'consultation', data: parseConsultationOutput(gemmaOutput) };
      renderConsultationForm(parsedData.data);
    } else {
      parsedData = { mode: 'onboarding', data: parseOnboardingOutput(gemmaOutput) };
      renderOnboardingForm(parsedData.data);
    }

    setBadge(gemmaBadge, 'Editable ✓', 'success');
    statusText.textContent = 'Pipeline complete — review and edit on the right';
    gemmaCopyBtn.disabled = false;
    updateSaveButtonState();
    showToast('Clinical notes generated ✓');
  } catch (err) {
    console.error('Gemma error:', err);
    showGemmaError(err);
    setBadge(gemmaBadge, 'Error', 'error');
    statusText.textContent = 'Gemma call failed';
  }
}

function showGemmaLoading() {
  gemmaBox.classList.remove('empty');
  gemmaBox.innerHTML = `
    <div class="gemma-loading">
      <div class="gemma-spinner"></div>
      <div class="gemma-loading-text">Sending to local Gemma model…</div>
      <div class="gemma-loading-sub">localhost:1234 · ${currentMode === 'consultation' ? 'consultation mode' : 'onboarding mode'}</div>
    </div>
  `;
  gemmaCopyBtn.disabled = true;
  saveBtn.disabled = true;
}

function showGemmaError(err) {
  gemmaBox.classList.remove('empty');
  let hint = '';
  if (err.message?.includes('Failed to fetch') || err.message?.includes('NetworkError')) {
    hint = `<br><br><strong>Likely fix:</strong> Make sure LM Studio is running on <code>localhost:1234</code> with a model loaded, and that <strong>CORS is enabled</strong> in LM Studio's Developer settings.`;
  }
  gemmaBox.innerHTML = `
    <div class="gemma-error">
      <strong>⚠ Could not reach Gemma</strong>
      ${escapeHtml(err.message || String(err))}${hint}
    </div>
  `;
}

// ============================================================
// MODE 1 PARSER & RENDERER — Onboarding
// ============================================================
function parseOnboardingOutput(raw) {
  const lines = raw.split('\n').map(l => l.trim()).filter(Boolean);
  const rows = [];

  for (const line of lines) {
    const match = line.match(/^(\d+)\.\s*(.+?)\s*\|\s*(\d+)\s*$/);
    if (!match) continue;
    const num = parseInt(match[1], 10);
    if (num < 1 || num > 8) continue;
    const answer = match[2].trim();
    const score  = parseInt(match[3], 10);

    let state = 'answered';
    if (answer === 'NF') state = 'nf';
    else if (/^UNCLEAR/i.test(answer)) state = 'unclear';

    rows.push({ num, answer, score, state });
  }

  // Fill any missing rows with NF
  const byNum = new Map(rows.map(r => [r.num, r]));
  const filled = [];
  for (let i = 1; i <= 8; i++) {
    if (byNum.has(i)) filled.push(byNum.get(i));
    else filled.push({ num: i, answer: 'NF', score: 0, state: 'nf' });
  }
  return filled;
}

function renderOnboardingForm(rows) {
  const html = `<div class="gemma-result">${rows.map((r, idx) => {
    const scoreClass =
      r.score >= 85 ? 'high' :
      r.score >= 50 ? 'med'  :
      r.score >  0  ? 'low'  : 'zero';
    const answerClass =
      r.state === 'nf'      ? 'nf' :
      r.state === 'unclear' ? 'unclear' : '';

    // For NF state, use empty value + placeholder so user can type cleanly
    // without first deleting "NF". For real answers, use value as-is.
    const isEmpty = r.state === 'nf' || !r.answer;
    const value = isEmpty ? '' : r.answer;
    const placeholder = isEmpty ? 'Not found — click to add manually' : '';

    return `
      <div class="gemma-row editable">
        <div class="gemma-row-num">${r.num}</div>
        <div class="gemma-row-body">
          <div class="gemma-row-question">${escapeHtml(MEDICAL_QUESTIONS[r.num - 1])}</div>
          <textarea
            class="gemma-row-answer-input ${answerClass}"
            data-onboarding-idx="${idx}"
            rows="1"
            placeholder="${escapeHtml(placeholder)}"
          >${escapeHtml(value)}</textarea>
        </div>
        <div class="gemma-row-score ${scoreClass}">${r.score}</div>
      </div>
    `;
  }).join('')}</div>`;
  gemmaBox.innerHTML = html;

  // Auto-grow textareas to fit content + sync edits to state
  gemmaBox.querySelectorAll('.gemma-row-answer-input').forEach(ta => {
    autoGrowTextarea(ta);
    ta.addEventListener('input', () => {
      ensureParsedDataInitialized();
      const idx = parseInt(ta.dataset.onboardingIdx, 10);
      if (parsedData?.data?.[idx]) {
        const row = parsedData.data[idx];
        row.answer = ta.value.trim() ? ta.value : 'NF';
        if (row.answer !== 'NF' && row.state === 'nf') {
          row.state = 'answered';
        } else if (row.answer === 'NF') {
          row.state = 'nf';
        }
      }
      autoGrowTextarea(ta);
    });
  });
}

function autoGrowTextarea(ta) {
  ta.style.height = 'auto';
  ta.style.height = ta.scrollHeight + 'px';
}

// ============================================================
// MODE 2 PARSER & RENDERER — Consultation (JSON form)
// ============================================================
function parseConsultationOutput(raw) {
  // Strip code fences if Gemma adds them despite the instruction
  let cleaned = raw
    .replace(/^```(?:json)?\s*/i, '')
    .replace(/\s*```\s*$/i, '')
    .trim();

  // Find first { and last } in case there's extra text
  const firstBrace = cleaned.indexOf('{');
  const lastBrace  = cleaned.lastIndexOf('}');
  if (firstBrace !== -1 && lastBrace > firstBrace) {
    cleaned = cleaned.slice(firstBrace, lastBrace + 1);
  }

  try {
    return JSON.parse(cleaned);
  } catch (err) {
    console.error('JSON parse failed:', err);
    console.log('Raw:', raw);
    return { _parse_error: err.message, _raw: raw };
  }
}

function renderConsultationForm(data) {
  if (data._parse_error) {
    gemmaBox.innerHTML = `
      <div class="gemma-error">
        <strong>⚠ Could not parse Gemma JSON output</strong>
        ${escapeHtml(data._parse_error)}<br><br>
        <strong>Raw output:</strong><br>
        <pre style="white-space:pre-wrap;font-size:11px;margin-top:6px;">${escapeHtml(data._raw)}</pre>
      </div>
    `;
    return;
  }

  const html = `<div class="consult-form">
    ${CONSULTATION_SCHEMA.map(section => renderSection(section, data)).join('')}
  </div>`;
  gemmaBox.innerHTML = html;

  // Wire up auto-grow on textareas + input change tracking.
  // Remove any previously-attached listeners first to avoid duplicates
  // when the form re-renders after add/remove a list item.
  gemmaBox.querySelectorAll('textarea').forEach(autoGrowTextarea);
  gemmaBox.removeEventListener('input', onConsultFieldChange);
  gemmaBox.removeEventListener('click', onConsultClick);
  gemmaBox.addEventListener('input', onConsultFieldChange);
  gemmaBox.addEventListener('click', onConsultClick);
}

function renderSection(section, data) {
  const reqStar = section.required ? ' <span class="req-star">*</span>' : '';

  // Section-level confidence badge (for non-array fields). Array fields use per-item confidence.
  let confBadgeHtml = '';
  if (section.confidenceField) {
    const conf = data[section.confidenceField];
    if (typeof conf === 'number') {
      const pct = Math.round(conf * 100);
      const cls = pct >= 85 ? 'high' : pct >= 50 ? 'med' : pct > 0 ? 'low' : 'zero';
      confBadgeHtml = `<span class="section-confidence ${cls}">${pct}%</span>`;
    }
  }

  const title = `<div class="consult-section-title">${escapeHtml(section.title)}${reqStar}${confBadgeHtml}</div>`;

  if (section.type === 'group') {
    const fieldsHtml = section.fields.map(f => {
      const val = getNestedValue(data, f.key) ?? '';
      return `
        <div class="consult-field">
          <label>${escapeHtml(f.label)}</label>
          <input type="text" data-key="${f.key}" value="${escapeHtml(val)}" placeholder="${escapeHtml(f.placeholder || '')}" />
        </div>
      `;
    }).join('');
    return `<div class="consult-section">${title}<div class="consult-row">${fieldsHtml}</div></div>`;
  }

  if (section.type === 'text' || section.type === 'textarea') {
    const val = data[section.key] ?? '';
    const tag = section.type === 'textarea' ? 'textarea' : 'input';
    const inputHtml = section.type === 'textarea'
      ? `<textarea data-key="${section.key}" placeholder="${escapeHtml(section.placeholder || '')}">${escapeHtml(val)}</textarea>`
      : `<input type="text" data-key="${section.key}" value="${escapeHtml(val)}" placeholder="${escapeHtml(section.placeholder || '')}" />`;
    return `<div class="consult-section">${title}<div class="consult-field">${inputHtml}</div></div>`;
  }

  if (section.type === 'string-list') {
    const list = Array.isArray(data[section.key]) ? data[section.key] : [];
    const itemsHtml = list.length
      ? `<div class="repeat-list">${list.map((item, i) => `
          <div class="repeat-row" data-cols="1" data-list-key="${section.key}" data-idx="${i}">
            <div class="repeat-row-fields" style="grid-template-columns:1fr;">
              <input type="text" data-list-field="value" value="${escapeHtml(item)}" placeholder="${escapeHtml(section.placeholder || '')}" />
            </div>
            <button class="repeat-row-remove" data-action="remove" title="Remove"><i class="ti ti-x"></i></button>
          </div>
        `).join('')}</div>`
      : '<div class="repeat-empty">(empty — click + to add)</div>';
    const addBtn = `<button class="repeat-add-btn" data-action="add-string" data-list-key="${section.key}"><i class="ti ti-plus"></i> Add</button>`;
    return `<div class="consult-section">${title}${itemsHtml}${addBtn}</div>`;
  }

  if (section.type === 'object-list') {
    const list = Array.isArray(data[section.key]) ? data[section.key] : [];
    const itemsHtml = list.length
      ? `<div class="repeat-list">${list.map((item, i) => {
          const conf = section.confidenceKey ? item[section.confidenceKey] : null;
          const confPct = conf != null ? Math.round(conf * 100) : null;
          let confClass = 'med';
          if (confPct != null) {
            if (confPct >= 85)      confClass = 'high';
            else if (confPct >= 50) confClass = 'med';
            else                    confClass = 'low';
          }
          const confBadge = confPct != null
            ? `<span class="repeat-row-confidence ${confClass}">${confPct}%</span>`
            : '';
          const fieldsHtml = section.item.map(f => `
            <div>
              <span class="micro-label">${escapeHtml(f.label)}</span>
              <input type="text" data-list-field="${f.key}" value="${escapeHtml(item[f.key] ?? '')}" placeholder="${escapeHtml(f.placeholder || '')}" />
            </div>
          `).join('');
          return `
            <div class="repeat-row" data-cols="${section.cols}" data-list-key="${section.key}" data-idx="${i}">
              <div class="repeat-row-fields">${fieldsHtml}</div>
              ${confBadge}
              <button class="repeat-row-remove" data-action="remove" title="Remove"><i class="ti ti-x"></i></button>
            </div>
          `;
        }).join('')}</div>`
      : '<div class="repeat-empty">(empty — click + to add)</div>';
    const addBtn = `<button class="repeat-add-btn" data-action="add-object" data-list-key="${section.key}"><i class="ti ti-plus"></i> Add</button>`;
    return `<div class="consult-section">${title}${itemsHtml}${addBtn}</div>`;
  }

  return '';
}

function getNestedValue(obj, path) {
  return path.split('.').reduce((acc, k) => acc?.[k], obj);
}

function setNestedValue(obj, path, value) {
  const parts = path.split('.');
  let cursor = obj;
  for (let i = 0; i < parts.length - 1; i++) {
    if (cursor[parts[i]] == null || typeof cursor[parts[i]] !== 'object') {
      cursor[parts[i]] = {};
    }
    cursor = cursor[parts[i]];
  }
  cursor[parts[parts.length - 1]] = value;
}

function onConsultFieldChange(e) {
  const target = e.target;
  ensureParsedDataInitialized();
  if (!parsedData?.data) return;

  // Top-level field
  if (target.dataset.key) {
    setNestedValue(parsedData.data, target.dataset.key, target.value);
    if (target.tagName === 'TEXTAREA') autoGrowTextarea(target);
    return;
  }

  // List field (string or object item)
  const row = target.closest('.repeat-row');
  if (row) {
    const listKey = row.dataset.listKey;
    const idx = parseInt(row.dataset.idx, 10);
    const fieldKey = target.dataset.listField;
    if (listKey && Number.isInteger(idx) && fieldKey) {
      const list = parsedData.data[listKey];
      if (Array.isArray(list) && list[idx] !== undefined) {
        if (typeof list[idx] === 'object' && list[idx] !== null) {
          list[idx][fieldKey] = target.value;
        } else {
          // string list
          list[idx] = target.value;
        }
      }
    }
  }
}

function onConsultClick(e) {
  const btn = e.target.closest('button[data-action]');
  if (!btn) return;
  ensureParsedDataInitialized();
  if (!parsedData?.data) return;
  const action = btn.dataset.action;

  if (action === 'remove') {
    const row = btn.closest('.repeat-row');
    const listKey = row.dataset.listKey;
    const idx = parseInt(row.dataset.idx, 10);
    const list = parsedData.data[listKey];
    if (Array.isArray(list)) {
      list.splice(idx, 1);
      renderConsultationForm(parsedData.data);
    }
  } else if (action === 'add-string') {
    const listKey = btn.dataset.listKey;
    if (!Array.isArray(parsedData.data[listKey])) parsedData.data[listKey] = [];
    parsedData.data[listKey].push('');
    renderConsultationForm(parsedData.data);
  } else if (action === 'add-object') {
    const listKey = btn.dataset.listKey;
    const section = CONSULTATION_SCHEMA.find(s => s.key === listKey);
    if (!section) return;
    if (!Array.isArray(parsedData.data[listKey])) parsedData.data[listKey] = [];
    const newItem = {};
    section.item.forEach(f => { newItem[f.key] = ''; });
    if (section.confidenceKey) newItem[section.confidenceKey] = 1.0;
    parsedData.data[listKey].push(newItem);
    renderConsultationForm(parsedData.data);
  }
}

// ============================================================
// SAVE BUTTON STATE (driven by name fields)
// ============================================================
function updateSaveButtonState() {
  const patient = patientNameInput.value.trim();
  const doctor  = doctorNameInput.value.trim();
  const haveTranscript = !!finalTranscript.trim();
  const haveData = !!parsedData;

  const missing = [];
  if (!patient) missing.push('Patient Name');
  if (!doctor)  missing.push('Doctor / Dept');

  // Save needs: transcript + Gemma output + both names
  if (!haveTranscript) {
    saveBtn.disabled = true;
    saveBtn.title = '';
    saveBtn.setAttribute('data-tooltip', 'Record audio first to generate a transcript');
    return;
  }

  if (!haveData) {
    saveBtn.disabled = true;
    saveBtn.title = '';
    saveBtn.setAttribute('data-tooltip', 'Wait for Gemma to process the transcript');
    return;
  }

  if (missing.length) {
    saveBtn.disabled = true;
    saveBtn.title = '';
    saveBtn.setAttribute('data-tooltip', `Required: ${missing.join(', ')}`);
  } else {
    saveBtn.disabled = false;
    saveBtn.title = '';
    saveBtn.removeAttribute('data-tooltip');
  }
}

patientNameInput.addEventListener('input', () => {
  patientNameInput.classList.remove('invalid');
  updateSaveButtonState();
});
doctorNameInput.addEventListener('input', () => {
  doctorNameInput.classList.remove('invalid');
  updateSaveButtonState();
});

// Track manual edits to the transcript so finalTranscript stays in sync
transcriptBox.addEventListener('input', () => {
  if (transcriptBox.classList.contains('empty')) return;
  finalTranscript = transcriptBox.textContent.trim();
  updateWordCount();
  updateSaveButtonState();
});

// ============================================================
// RESET HELPERS
// ============================================================
function resetTranscript() {
  finalTranscript = '';
  transcriptBox.textContent = 'English transcript will appear here…';
  transcriptBox.classList.add('empty');
  setBadge(transcriptBadge, '', '');
  copyBtn.disabled = true;
  resendBtn.disabled = true;
  wordCountEl.textContent = '';
}

function resetGemma() {
  gemmaOutput = '';
  parsedData = null;
  setBadge(gemmaBadge, '', '');
  gemmaCopyBtn.disabled = true;
  // Show empty editable form for visual consistency.
  // parsedData stays null until Gemma actually runs — Save will check for that.
  renderEmptyForm();
  updateSaveButtonState();
}

// Render an empty form skeleton (used on initial load and after save/reset)
function renderEmptyForm() {
  gemmaBox.classList.remove('empty');
  if (currentMode === 'consultation') {
    renderConsultationForm(makeEmptyConsultationData());
  } else {
    renderOnboardingForm(makeEmptyOnboardingRows());
  }
}

// Ensure parsedData exists so manual edits to the empty form aren't lost.
// This does NOT enable Save (Save still requires a transcript).
function ensureParsedDataInitialized() {
  if (parsedData) return;
  if (currentMode === 'consultation') {
    parsedData = { mode: 'consultation', data: makeEmptyConsultationData() };
  } else {
    parsedData = { mode: 'onboarding', data: makeEmptyOnboardingRows() };
  }
}

function makeEmptyOnboardingRows() {
  return Array.from({ length: 8 }, (_, i) => ({
    num: i + 1,
    answer: 'NF',
    score: 0,
    state: 'nf'
  }));
}

function makeEmptyConsultationData() {
  return {
    patient_info: { age: '', gender: '' },
    patient_info_confidence: 0,
    presenting_complaint: '',
    presenting_complaint_confidence: 0,
    brief_history: '',
    brief_history_confidence: 0,
    known_conditions: [],
    known_conditions_confidence: 0,
    current_medications: [],
    examination_findings: '',
    examination_findings_confidence: 0,
    diagnosis: '',
    diagnosis_confidence: 0,
    prescription: [],
    investigations_advised: [],
    investigations_advised_confidence: 0,
    follow_up: '',
    follow_up_confidence: 0,
    referral: '',
    referral_confidence: 0
  };
}

// ============================================================
// BUTTONS
// ============================================================
copyBtn.addEventListener('click', () => {
  if (!finalTranscript.trim()) return;
  navigator.clipboard.writeText(finalTranscript.trim())
    .then(() => showToast('Transcript copied ✓'))
    .catch(() => showToast('Copy failed'));
});

resendBtn.addEventListener('click', () => {
  const currentText = transcriptBox.textContent.trim();
  if (!currentText) return;
  finalTranscript = currentText;
  sendToGemma(currentText);
});

gemmaCopyBtn.addEventListener('click', () => {
  // Copy the *current* edited state, not the raw original
  let textToCopy = '';
  if (parsedData?.mode === 'onboarding') {
    textToCopy = parsedData.data.map(r => `${r.num}. ${r.answer} | ${r.score}`).join('\n');
  } else if (parsedData?.mode === 'consultation') {
    textToCopy = JSON.stringify(parsedData.data, null, 2);
  } else {
    textToCopy = gemmaOutput;
  }
  navigator.clipboard.writeText(textToCopy)
    .then(() => showToast('Output copied ✓'))
    .catch(() => showToast('Copy failed'));
});

saveBtn.addEventListener('click', saveSession);

function saveSession() {
  const patient = patientNameInput.value.trim();
  const doctor  = doctorNameInput.value.trim();

  // Defensive guard (button should already be disabled)
  if (!patient || !doctor) {
    if (!patient) patientNameInput.classList.add('invalid');
    if (!doctor)  doctorNameInput.classList.add('invalid');
    showToast('⚠ Patient and Doctor names are required');
    return;
  }

  if (!finalTranscript.trim() || !parsedData) {
    showToast('Generate notes before saving');
    return;
  }

  const langName = document.querySelector('.lang-pill.active')?.textContent?.replace(/^[^\s]+\s/, '') || selectedLang;
  const wordCount = finalTranscript.trim().split(/\s+/).filter(Boolean).length;
  const now = new Date();
  const timeStr = now.toLocaleTimeString('en-IN', { hour: '2-digit', minute: '2-digit' });
  const dateStr = now.toLocaleDateString('en-IN', { day: 'numeric', month: 'short', year: 'numeric' });

  // Snapshot the edited state
  const editedSnapshot = JSON.parse(JSON.stringify(parsedData));

  sessions.unshift({
    id: Date.now(),
    patient, doctor,
    lang: langName,
    duration: formatTime(seconds),
    words: wordCount,
    time: `${dateStr}, ${timeStr}`,
    text: finalTranscript,
    mode: currentMode,
    gemmaRaw: gemmaOutput,
    parsedData: editedSnapshot
  });

  saveSessionsToStorage();
  renderSessions();
  showToast(`Session saved ✓ — ready for next patient`);

  // Clean slate for next patient (per user spec: timer + transcript + form)
  // Patient/doctor names stay so the doctor can keep using their info
  finalTranscript = '';
  gemmaOutput = '';
  parsedData = null;
  seconds = 0;
  timerEl.textContent = '00:00';
  resetTranscript();
  resetGemma();  // this re-renders empty form
  statusText.textContent = 'Ready to record';
}

// ============================================================
// SESSIONS LIST
// ============================================================
function renderSessions() {
  if (!sessions.length) {
    sessionsList.innerHTML = '<div class="empty-sessions">No sessions yet — record your first consultation</div>';
    return;
  }
  sessionsList.innerHTML = sessions.map(s => {
    const modeBadge = s.mode === 'consultation' ? ' · 🩺 Consultation' : ' · 📋 Onboarding';
    return `
      <div class="session-item" data-id="${s.id}">
        <div class="session-icon"><i class="ti ti-notes"></i></div>
        <div class="session-meta">
          <div class="session-title">${escapeHtml(s.patient)}${s.doctor ? ' — ' + escapeHtml(s.doctor) : ''}</div>
          <div class="session-subtitle">${escapeHtml(s.time)} · ${escapeHtml(s.lang)} · ${s.duration} · ${s.words} words${modeBadge}</div>
        </div>
        <button class="session-dl-btn" data-action="download" data-id="${s.id}" title="Download" aria-label="Download">
          <i class="ti ti-download"></i>
        </button>
        <button class="session-dl-btn session-delete-btn" data-action="delete" data-id="${s.id}" title="Delete" aria-label="Delete">
          <i class="ti ti-trash"></i>
        </button>
      </div>
    `;
  }).join('');
}

sessionsList.addEventListener('click', e => {
  const dlBtn = e.target.closest('[data-action="download"]');
  if (dlBtn) {
    e.stopPropagation();
    downloadSession(parseInt(dlBtn.dataset.id, 10));
    return;
  }
  const delBtn = e.target.closest('[data-action="delete"]');
  if (delBtn) {
    e.stopPropagation();
    deleteSession(parseInt(delBtn.dataset.id, 10));
    return;
  }
  const item = e.target.closest('.session-item');
  if (item) loadSession(parseInt(item.dataset.id, 10));
});

// Delete with 5s undo via toast
let pendingDelete = null;  // { session, index, undoTimer }

function deleteSession(id) {
  const idx = sessions.findIndex(s => s.id === id);
  if (idx === -1) return;

  // Cancel any previous pending delete (commit it immediately)
  if (pendingDelete) {
    clearTimeout(pendingDelete.undoTimer);
    saveSessionsToStorage();
    pendingDelete = null;
  }

  const removed = sessions.splice(idx, 1)[0];
  renderSessions();

  // Show undo toast
  showUndoToast(`Deleted ${removed.patient}`, () => {
    // Undo: restore at original position
    sessions.splice(idx, 0, removed);
    renderSessions();
    pendingDelete = null;
    showToast('Restored ✓');
  });

  // Commit to storage after 5s if not undone
  const undoTimer = setTimeout(() => {
    saveSessionsToStorage();
    pendingDelete = null;
  }, 5000);

  pendingDelete = { session: removed, index: idx, undoTimer };
}

// Undo-capable toast (replaces the regular toast with action button)
function showUndoToast(msg, onUndo) {
  clearTimeout(toastTimer);
  toastEl.innerHTML = `
    <span>${escapeHtml(msg)}</span>
    <button class="toast-undo" type="button">Undo</button>
  `;
  toastEl.classList.add('show', 'with-action');

  const undoBtn = toastEl.querySelector('.toast-undo');
  const handler = () => {
    if (pendingDelete) clearTimeout(pendingDelete.undoTimer);
    onUndo();
    toastEl.classList.remove('show', 'with-action');
  };
  undoBtn.addEventListener('click', handler, { once: true });

  toastTimer = setTimeout(() => {
    toastEl.classList.remove('show', 'with-action');
  }, 5000);
}

function loadSession(id) {
  const s = sessions.find(x => x.id === id);
  if (!s) return;

  // Switch to the saved mode
  if (s.mode && s.mode !== currentMode) {
    switchMode(s.mode);
  }

  finalTranscript = s.text;
  transcriptBox.textContent = finalTranscript;
  transcriptBox.classList.remove('empty');
  setBadge(transcriptBadge, 'Loaded', 'success');
  updateWordCount();
  copyBtn.disabled = false;
  resendBtn.disabled = false;

  patientNameInput.value = s.patient;
  doctorNameInput.value = s.doctor;

  if (s.parsedData) {
    parsedData = JSON.parse(JSON.stringify(s.parsedData));
    gemmaOutput = s.gemmaRaw || '';
    if (parsedData.mode === 'consultation') {
      renderConsultationForm(parsedData.data);
    } else {
      renderOnboardingForm(parsedData.data);
    }
    gemmaBox.classList.remove('empty');
    setBadge(gemmaBadge, 'Loaded', 'success');
    gemmaCopyBtn.disabled = false;
  } else {
    resetGemma();
  }

  updateSaveButtonState();
  showToast(`Loaded: ${s.patient}`);
}

function downloadSession(id) {
  const s = sessions.find(x => x.id === id);
  if (!s) return;
  const divider = '='.repeat(50);
  const structured = s.parsedData?.mode === 'consultation'
    ? JSON.stringify(s.parsedData.data, null, 2)
    : (s.parsedData?.data || []).map(r => `${r.num}. ${r.answer} | ${r.score}`).join('\n');

  const lines = [
    'MEDSCRIBE AI — CONSULTATION RECORD',
    divider,
    `Patient  : ${s.patient}`,
    `Doctor   : ${s.doctor || 'N/A'}`,
    `Date     : ${s.time}`,
    `Language : ${s.lang}`,
    `Duration : ${s.duration}`,
    `Mode     : ${s.mode === 'consultation' ? 'Doctor Consultation' : 'Patient Onboarding'}`,
    divider,
    '',
    'TRANSCRIPT:',
    s.text,
    '',
    divider,
    '',
    'STRUCTURED NOTES (Gemma, edited):',
    structured || '(none)',
    '',
    divider,
    'Generated by MedScribe AI — Whisper + Gemma, on-device.',
  ];
  const blob = new Blob([lines.join('\n')], { type: 'text/plain;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `medscribe_${s.patient.replace(/\s+/g, '_')}_${s.id}.txt`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
  showToast('Downloaded ✓');
}

// ============================================================
// LOCALSTORAGE
// ============================================================
function saveSessionsToStorage() {
  try { localStorage.setItem('medscribe_sessions', JSON.stringify(sessions)); }
  catch (_) {}
}
function loadSessionsFromStorage() {
  try {
    const raw = localStorage.getItem('medscribe_sessions');
    return raw ? JSON.parse(raw) : [];
  } catch (_) { return []; }
}

// ============================================================
// INIT
// ============================================================
renderSessions();
renderEmptyForm();
updateSaveButtonState();
