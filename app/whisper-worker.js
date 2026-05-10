/* =============================================
   MedScribe AI — Whisper Web Worker

   Runs Whisper Base entirely in the browser
   via transformers.js — no server, no cloud.

   Model: Xenova/whisper-base
   - 74M params, multilingual (99 languages)
   - Lightweight (~150 MB) — runs on most laptops
   - Auto-detects WebGPU, falls back to WASM
   ============================================= */

import {
  pipeline,
  env
} from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.0.1';

// ---- Config ----
env.allowLocalModels = false;
env.useBrowserCache  = true;

// Whisper Base: 150 MB, fast, runs anywhere.
const MODEL_ID = 'Xenova/whisper-base';

// Surface any uncaught errors from the worker so the main thread sees them
self.addEventListener('error', (e) => {
  self.postMessage({
    type: 'error',
    payload: 'Worker error: ' + (e.message || e.error?.message || 'unknown')
  });
});

self.addEventListener('unhandledrejection', (e) => {
  self.postMessage({
    type: 'error',
    payload: 'Worker promise rejection: ' + (e.reason?.message || String(e.reason))
  });
});

let transcriber = null;
let usingDevice = 'unknown';

// ---- Detect best backend ----
async function detectDevice() {
  // Prefer WebGPU (10-30x faster on supported hardware)
  if ('gpu' in navigator) {
    try {
      const adapter = await navigator.gpu.requestAdapter();
      if (adapter) return 'webgpu';
    } catch (_) { /* fall through */ }
  }
  return 'wasm';
}

// ---- Message handler ----
self.onmessage = async (e) => {
  const { type, payload } = e.data;
  switch (type) {
    case 'load':
      await loadModel();
      break;
    case 'transcribe':
      await runTranscription(payload);
      break;
  }
};

// ---- Load model ----
async function loadModel() {
  try {
    usingDevice = await detectDevice();

    // For WebGPU: use fp32 for accuracy (model is small enough)
    // For WASM: use q8 quantization for speed
    const dtype = usingDevice === 'webgpu'
      ? { encoder_model: 'fp32', decoder_model_merged: 'fp32' }
      : { encoder_model: 'q8',   decoder_model_merged: 'q8'   };

    self.postMessage({
      type: 'progress',
      payload: { status: 'initiate', file: `Detected backend: ${usingDevice.toUpperCase()}` }
    });

    transcriber = await pipeline(
      'automatic-speech-recognition',
      MODEL_ID,
      {
        device: usingDevice,
        dtype,
        progress_callback: (data) => {
          self.postMessage({ type: 'progress', payload: data });
        }
      }
    );

    self.postMessage({ type: 'progress', payload: { status: 'ready' } });
    self.postMessage({ type: 'ready', payload: { device: usingDevice } });
  } catch (err) {
    console.error('Model load failed:', err);
    self.postMessage({
      type: 'error',
      payload: 'Could not load Whisper Base: ' + (err.message || err)
    });
  }
}

// ---- Run transcription ----
async function runTranscription({ audio, language }) {
  if (!transcriber) {
    self.postMessage({ type: 'error', payload: 'Model not loaded yet' });
    return;
  }
  if (!audio || audio.length === 0) {
    self.postMessage({ type: 'error', payload: 'Empty audio buffer' });
    return;
  }

  self.postMessage({ type: 'transcribing' });

  try {
    // CRITICAL: To force English output we must:
    //   1. Set task: 'translate' (Whisper's X→English mode)
    //   2. Set language to source language (or null for auto-detect)
    //   3. Pass these inside `generate_kwargs` — at top-level they're
    //      ignored by transformers.js v3 in some configurations.
    //
    // This is the difference between Whisper "trying" to translate
    // and actually being forced to. The earlier version had the
    // params at top level which Whisper sometimes ignored, producing
    // Devanagari output for Hindi input.
    const opts = {
      chunk_length_s: 30,
      stride_length_s: 5,
      return_timestamps: false,
      // Force English translation via generate_kwargs (the reliable path)
      generate_kwargs: {
        task: 'translate',
        // language: source language hint (or null for auto-detect)
        language: language || null,
      },
    };

    let result = await transcriber(audio, opts);
    let text = (result && result.text) ? result.text.trim() : '';

    // Safety net: if output still contains non-Latin script
    // (Devanagari, Tamil, Telugu, Bengali, Gujarati, Kannada,
    // Malayalam, Gurmukhi, Arabic), force a re-run with auto-detect
    // and explicit English target.
    if (text && containsNonLatinScript(text)) {
      console.warn('Non-Latin output detected, retrying with forced translation:', text.slice(0, 50));

      result = await transcriber(audio, {
        chunk_length_s: 30,
        stride_length_s: 5,
        return_timestamps: false,
        generate_kwargs: {
          task: 'translate',
          language: null, // let Whisper re-detect
        },
      });
      text = (result && result.text) ? result.text.trim() : text;
    }

    self.postMessage({ type: 'complete', payload: { text } });
  } catch (err) {
    console.error('Transcription error:', err);
    self.postMessage({
      type: 'error',
      payload: 'Translation failed: ' + (err.message || err)
    });
  }
}

// Detects if text contains characters from non-Latin scripts that
// Indian languages use. If true, Whisper transcribed instead of translating.
function containsNonLatinScript(text) {
  // Unicode ranges for Indian scripts + Arabic (Urdu)
  const nonLatinRegex = /[\u0900-\u097F\u0980-\u09FF\u0A00-\u0A7F\u0A80-\u0AFF\u0B00-\u0B7F\u0B80-\u0BFF\u0C00-\u0C7F\u0C80-\u0CFF\u0D00-\u0D7F\u0600-\u06FF]/;
  return nonLatinRegex.test(text);
}
