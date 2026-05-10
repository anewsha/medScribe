<div align="center">

# 🩺 MedScribe AI

### Edge-AI clinical scribe for Indian healthcare

Listen → Translate → Structure → Edit → Save
**100% on-device. No cloud. Patient data never leaves the hospital.**

![Whisper](https://img.shields.io/badge/Whisper-Base-1D9E75?style=flat-square&logo=openai&logoColor=white)
![Gemma](https://img.shields.io/badge/Gemma-Local-378ADD?style=flat-square&logo=google&logoColor=white)
![Edge AI](https://img.shields.io/badge/Edge_AI-No_Cloud-0F6E56?style=flat-square)
![Status](https://img.shields.io/badge/Status-Hackathon_Build-BA7517?style=flat-square)

</div>

---

## 🎯 The problem

In India, a typical OPD physician sees **80–100 patients a day**.
More than **50% of their time** vanishes into paperwork — writing
notes, re-reading prescriptions, copying between forms.

Existing AI scribes solve this in the West, but they:

- Send patient audio to the cloud (privacy nightmare under DPDP Act)
- Charge per-minute API fees that don't fit a ₹200 OPD visit
- Don't speak Hindi, Tamil, Telugu, Bengali, or Hinglish
- Force a single rigid note format

**MedScribe AI is different.** Everything runs on the device. No audio
ever leaves the hospital premises. Hindi, Tamil, Bengali, and 9 other
languages are first-class. The clinical schema is configurable per
hospital.

---

## ✨ What it does

```
🎤 Doctor + patient talk in Hindi/English/Tamil/...
        │
        ▼
🧠 Whisper (on-device)  →  English transcript
        │
        ▼
🤖 Gemma (LM Studio, on-device)  →  Structured clinical notes
        │
        ▼
✏️  Doctor reviews, edits, saves
```

Two conversation modes, one pipeline:

| Mode | Used by | Output format |
|---|---|---|
| 📋 **Patient Onboarding** | Intake nurse | 8 standard intake fields, pipe-delimited |
| 🩺 **Doctor Consultation** | Main physician | Full OPD schema, JSON |

---

## 🚀 Quick start

You'll need:
- **Python 3** (or any static-file server)
- **Chrome or Edge** (WebGPU support recommended)
- **[LM Studio](https://lmstudio.ai)** with a Gemma model loaded

### 1. Start LM Studio

1. Download [LM Studio](https://lmstudio.ai) and install
2. Open the app → Models tab → search and download `Gemma 4` (or any Gemma variant)
3. Load the model
4. Open the **Developer** tab (the `</>` icon on the left)
5. Toggle **`Start Server`** ON (defaults to `localhost:1234`)
6. Toggle **`Enable CORS`** ON ← **critical for browser access**

### 2. Run the web app

```bash
cd app
python -m http.server 8000
```

Open `http://localhost:8000` in Chrome.

### 3. First-time setup

1. Click **"Download & load model"** — Whisper Base downloads (~150 MB, cached after)
2. Wait for `Whisper ready ✓` toast
3. Pick spoken language (Hindi by default)
4. Choose mode: **Onboarding** or **Consultation**
5. Click the mic, talk, click stop
6. Whisper transcribes → auto-sends to Gemma → editable form appears
7. Fill patient + doctor names → **Save session**

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                       Browser (Chrome/Edge)                 │
│                                                             │
│  ┌──────────────┐    audio    ┌────────────────────────┐    │
│  │  Main thread │ ──────────► │  Whisper Web Worker    │    │
│  │  (UI + REC)  │             │  (transformers.js)     │    │
│  │              │ ◄────────── │  Xenova/whisper-base   │    │
│  └──────┬───────┘  transcript └────────────────────────┘    │
│         │                                                   │
│         │ HTTP POST /v1/chat/completions                    │
│         ▼                                                   │
└─────────┼───────────────────────────────────────────────────┘
          │
          ▼
   ┌──────────────────┐
   │   LM Studio      │
   │   localhost:1234 │
   │   Gemma 4 model  │
   └──────────────────┘
          │
          ▼ structured JSON / pipe-delimited
   Editable form on screen
          │
          ▼
   localStorage (patient sessions)
```

### Why a Web Worker?

Whisper inference takes 5–30 seconds and pegs the CPU/GPU.
Running it on the main thread freezes the entire UI.
The worker keeps the recording UI responsive while transcription runs.

### Why LM Studio over a bundled LLM?

Gemma 4 is too large to ship in-browser today — even quantized.
LM Studio gives the doctor full control over which model to load,
runs natively on their hardware (CPU/GPU/MLX), and exposes a stable
OpenAI-compatible API. No cloud dependency, no model hosting headaches.

---

## 📁 Repo structure

```
medscribe-ai/
├── app/                    ← The web app 
│   ├── index.html
│   ├── style.css
│   ├── app.js
│   ├── whisper-worker.js
│   ├── gemma-prompt.md
│   └── test-transcripts.md
├── backend/                ← API layer
├── data/                   ← Sample medical conversation data
├── data_generation/        ← Scripts to synthesize training data
├── frontend/               ← (legacy)
├── inference/              ← Gemma inference utilities
├── scripts/                ← Pipeline orchestration
├── training/               ← Gemma fine-tuning code
├── requirements.txt
└── README.md               ← This file
```

---

## 🌐 Languages supported

Whisper Base handles 99 languages. The UI exposes the most-needed
Indian ones:

🇮🇳 Hindi · English · Tamil · Telugu · Bengali · Marathi · Gujarati ·
Kannada · Malayalam · Punjabi · Urdu · 🌐 Auto-detect

All of them translate **directly to English** in a single pass —
that's a built-in Whisper capability (`task: 'translate'`).
No separate translation model needed.

---

## 🎨 Features

### Smart UI
- ✅ **Always-editable forms** — every field is an input from the start
- ✅ **Confidence badges** — color-coded % per field/answer (teal ≥85%, blue ≥50%, amber <50%)
- ✅ **Empty form on load** — visual consistency before the first recording
- ✅ **Auto-save preparation** — patient/doctor names persist between consultations
- ✅ **Mode toggle locks during recording** — prevents accidents
- ✅ **Live waveform** — real volume from the mic, not a fake animation
- ✅ **5-second undo on delete** — saved sessions can be restored from the toast

### Pipeline robustness
- ✅ **Auto-restart Whisper** if Chrome's 60s timeout hits mid-recording
- ✅ **JSON cleaning** — strips code fences, slices to outer braces if Gemma adds preamble
- ✅ **Three answer states** in onboarding: `<answer>`, `UNCLEAR: "..."`, `NF` (Not Found)
- ✅ **Safety net** — re-runs Whisper if non-Latin script detected in supposedly-English output
- ✅ **Helpful error UI** — when LM Studio is unreachable, shows the exact fix in the panel

### Privacy
- ✅ **No outbound network calls** to anything except your own LM Studio server
- ✅ **Whisper model cached** in browser — works offline after first load
- ✅ **Sessions stored in localStorage** — never sent anywhere
- ✅ **Audio bytes never leave the device** — they're decoded in-memory and sent only to the local worker

---

## 🧠 Gemma output formats

The toggle dispatches one of two prompts. Each has a different output format.

### 📋 Onboarding mode — pipe-delimited text

8 lines, one per intake question. `N. <answer> | <confidence>`.

```
1. Severe stomach pain with nausea and vomiting | 95
2. ~12 hours ago | 90
3. Lower right abdomen | 95
4. Nausea, vomited twice | 100
5. Diabetes (5 years) | 100
6. Glycomet | 100
7. Father had stomach issues (unspecified) | 70
8. UNCLEAR: "I think not sure actually" | 25
```

**Schema:**

```
1. Chief complaint            | <0-100>
2. Duration                   | <0-100>
3. Location                   | <0-100>
4. Associated symptoms        | <0-100>
5. Medical history            | <0-100>
6. Current medications        | <0-100>
7. Family history             | <0-100>
8. Allergies                  | <0-100>
```

Confidence scores are discrete (0 / 15 / 40 / 65 / 85 / 100). Answers
that weren't asked or weren't found are marked `NF` with score 0.
Vague/deflected patient responses are marked `UNCLEAR: "<phrase>"`.

---

### 🩺 Consultation mode — JSON

Full clinical schema with per-field confidence (`0.0`–`1.0`).

```json
{
  "patient_info": {
    "age": "52",
    "gender": "Male"
  },
  "patient_info_confidence": 1.0,

  "presenting_complaint": "Severe burning urination, lower abdominal pain, fever, and increased urinary frequency since 4 days",
  "presenting_complaint_confidence": 1.0,

  "brief_history": "Symptoms started 4 days ago. Known case of hypothyroidism for 3 years on Thyronorm. Positive family history of nephrolithiasis.",
  "brief_history_confidence": 0.95,

  "known_conditions": ["Hypothyroidism (3 years)"],
  "known_conditions_confidence": 1.0,

  "current_medications": [
    {
      "name": "Thyronorm",
      "dose": "50 mcg",
      "frequency": "OD",
      "confidence": 1.0
    }
  ],

  "examination_findings": "Suprapubic tenderness present. No costovertebral angle tenderness. Temperature 99.8°F, pulse 88/min regular. Abdomen soft, no guarding.",
  "examination_findings_confidence": 1.0,

  "diagnosis": "Uncomplicated lower urinary tract infection — likely acute cystitis. Pyelonephritis to be ruled out.",
  "diagnosis_confidence": 0.95,

  "prescription": [
    {
      "name": "Nitrofurantoin",
      "dose": "100 mg",
      "frequency": "BD",
      "duration": "5 days",
      "confidence": 1.0
    },
    {
      "name": "Paracetamol",
      "dose": "650 mg",
      "frequency": "TDS",
      "duration": "PRN for fever",
      "confidence": 0.95
    }
  ],

  "investigations_advised": [
    "Urine routine and microscopy",
    "Urine culture and sensitivity",
    "Kidney ultrasound"
  ],
  "investigations_advised_confidence": 1.0,

  "follow_up": "Review in 5 days with reports. Return immediately if fever persists beyond 48 hours, or if flank pain or vomiting develops.",
  "follow_up_confidence": 1.0,

  "referral": "Urology — if symptoms do not improve completely",
  "referral_confidence": 0.85
}
```

---

## 🧪 Testing Gemma

Two synthetic transcripts are in [`app/test-transcripts.md`](app/test-transcripts.md):

| # | Mode | What it tests |
|---|---|---|
| 1 | Onboarding | Standard 8-question extraction with Indian context, family history depth |
| 2 | Consultation | **Auto-correction of 3 deliberate misspellings** (`systitis`→`cystitis`, `nitrofuranton`→`Nitrofurantoin`, `paracitamol`→`Paracetamol`) |

The misspelling test is the single most important quality bar —
real Whisper output will mangle medical terms, and Gemma needs to
fix them by context.

### Test workflow
1. Record any 3-second audio (just to populate the transcript box)
2. Edit the transcript box → paste a test transcript
3. Click **Re-process**
4. Compare output to the expected answer key

---

## 🤝 Built for

This was built during the **AMD × LabLab.ai Developer Hackathon**.

Originally trained Gemma 4 with AMD MI300X GPUs to bootstrap synthetic
medical conversation data, reasoning over real-world transcripts, and
interpreting old prescriptions with vision OCR.

This repo contains the **front-end + edge inference layer** in `app/`,
plus the training and data-generation pipeline in the sibling folders.

### Built by

- [Pajas Raj Kukreja](https://www.linkedin.com/in/pajas-raj-kukreja-77947324a/)
- [Anusha Parashar](https://www.linkedin.com/in/anusha-j-parashar/)
- [Rohan Singh](linkedin.com/in/rehunsi)

---

## 📜 License

Open source. Built for Indian healthcare. Use it, fork it, ship it.

---

<div align="center">

**Patient data sovereignty by design.**
**No cloud. No API keys. No surprises.**

🩺 ⚡ 🇮🇳

</div>