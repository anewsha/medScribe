"""
ASR Pipeline — IndicWhisper / Whisper integration.
Handles audio transcription in multiple Indian languages.

Usage:
    from inference.asr_pipeline import ASRPipeline
    asr = ASRPipeline(model="indicwhisper")
    transcript = asr.transcribe("recording.wav", language="hi")
"""

import os
import tempfile
from pathlib import Path
from typing import Optional


class ASRPipeline:
    """Multi-language ASR using IndicWhisper or Whisper."""

    SUPPORTED_MODELS = {
        "indicwhisper": "ai4bharat/indicwhisper-large-v2",
        "whisper-large": "openai/whisper-large-v3-turbo",
        "whisper-medium": "openai/whisper-medium",
        "whisper-small": "openai/whisper-small",
    }

    LANGUAGE_MAP = {
        "en": "english", "hi": "hindi", "ta": "tamil",
        "te": "telugu", "bn": "bengali", "mr": "marathi",
        "gu": "gujarati", "kn": "kannada", "ml": "malayalam",
        "pa": "punjabi", "or": "odia", "ar": "arabic",
    }

    def __init__(self, model: str = "whisper-large", device: str = "auto"):
        self.model_key = model
        self.model_id = self.SUPPORTED_MODELS.get(model, model)
        self.device = device
        self._model = None
        self._processor = None

    def _load_model(self):
        """Lazy-load the ASR model."""
        if self._model is not None:
            return

        print(f"🎙️ Loading ASR model: {self.model_id}")

        try:
            # Try faster-whisper first (much faster inference)
            from faster_whisper import WhisperModel
            compute = "float16" if self.device != "cpu" else "int8"
            self._model = WhisperModel(
                self.model_id, device=self.device if self.device != "auto" else "cuda",
                compute_type=compute
            )
            self._backend = "faster_whisper"
            print("  Using faster-whisper backend")
        except (ImportError, Exception):
            # Fallback to HuggingFace transformers
            import torch
            from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

            device = "cuda" if torch.cuda.is_available() else "cpu"
            torch_dtype = torch.float16 if device == "cuda" else torch.float32

            self._processor = AutoProcessor.from_pretrained(self.model_id)
            model = AutoModelForSpeechSeq2Seq.from_pretrained(
                self.model_id, torch_dtype=torch_dtype
            ).to(device)

            self._model = pipeline(
                "automatic-speech-recognition",
                model=model,
                tokenizer=self._processor.tokenizer,
                feature_extractor=self._processor.feature_extractor,
                device=device,
                torch_dtype=torch_dtype,
            )
            self._backend = "transformers"
            print("  Using transformers backend")

        print("✅ ASR model loaded!")

    def transcribe(self, audio_path: str, language: str = "en") -> dict:
        """
        Transcribe an audio file.

        Args:
            audio_path: Path to audio file (wav, mp3, m4a, etc.)
            language: Language code (en, hi, ta, te, bn, mr, etc.)

        Returns:
            dict with keys: text, language, segments, duration
        """
        self._load_model()

        audio_path = str(audio_path)
        lang_name = self.LANGUAGE_MAP.get(language, language)

        print(f"🎙️ Transcribing: {Path(audio_path).name} ({lang_name})")

        if self._backend == "faster_whisper":
            segments, info = self._model.transcribe(
                audio_path,
                language=language,
                beam_size=5,
                word_timestamps=True,
            )
            segments_list = []
            full_text = []
            for seg in segments:
                segments_list.append({
                    "start": seg.start,
                    "end": seg.end,
                    "text": seg.text.strip(),
                })
                full_text.append(seg.text.strip())

            return {
                "text": " ".join(full_text),
                "language": info.language,
                "language_probability": info.language_probability,
                "duration": info.duration,
                "segments": segments_list,
            }
        else:
            # Transformers pipeline
            result = self._model(
                audio_path,
                generate_kwargs={"language": lang_name},
                return_timestamps=True,
            )
            return {
                "text": result["text"],
                "language": language,
                "segments": result.get("chunks", []),
                "duration": None,
            }

    def transcribe_with_chunks(self, audio_path: str, language: str = "en") -> str:
        """Transcribe and return just the text (convenience method)."""
        result = self.transcribe(audio_path, language)
        return result["text"]
