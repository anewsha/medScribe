"""
End-to-end pipeline: Audio → ASR → Gemma 4 → Structured Notes.

Usage:
    from inference.pipeline import MedScribePipeline
    pipe = MedScribePipeline(adapter_path="training/outputs/final_adapter")
    result = pipe.process_consultation("recording.wav", language="hi", schema="soap")
"""

import json
from pathlib import Path
from typing import Optional

from inference.asr_pipeline import ASRPipeline
from inference.gemma_inference import GemmaInference


class MedScribePipeline:
    """Full end-to-end MedScribe AI pipeline."""

    def __init__(self, adapter_path: str = None,
                 asr_model: str = "whisper-large",
                 base_model: str = "unsloth/gemma-4-E4B-it",
                 schema_dir: str = "data/schemas"):
        self.asr = ASRPipeline(model=asr_model)
        self.gemma = GemmaInference(adapter_path=adapter_path, base_model=base_model)
        self.schema_dir = Path(schema_dir)
        self._schemas = self._load_schemas()

    def _load_schemas(self) -> dict:
        """Load all available hospital schemas."""
        schemas = {}
        if self.schema_dir.exists():
            for f in self.schema_dir.glob("*.json"):
                with open(f) as fh:
                    schemas[f.stem.replace("_schema", "")] = json.load(fh)
        return schemas

    def get_available_schemas(self) -> list:
        """Return list of available schema names."""
        return list(self._schemas.keys())

    def process_consultation(self, audio_path: str, language: str = "en",
                              schema: str = "soap",
                              patient_history_path: str = None,
                              patient_history_text: str = None) -> dict:
        """
        Process a full consultation: audio → transcript → structured notes.

        Args:
            audio_path: Path to audio recording
            language: Language code (en, hi, ta, te, etc.)
            schema: Schema name (soap, systems_based, custom_opd)
            patient_history_path: Optional path to prescription/report image
            patient_history_text: Optional pre-extracted patient history text

        Returns:
            dict with transcript, structured_notes, and metadata
        """
        result = {"status": "processing", "steps": []}

        # Step 1: ASR Transcription
        print("\n━━━ Step 1: Audio Transcription ━━━")
        asr_result = self.asr.transcribe(audio_path, language=language)
        transcript = asr_result["text"]
        result["transcript"] = transcript
        result["asr_metadata"] = {
            "language": asr_result.get("language"),
            "duration": asr_result.get("duration"),
            "segments": len(asr_result.get("segments", [])),
        }
        result["steps"].append("ASR transcription complete")
        print(f"  📝 Transcript length: {len(transcript)} chars")

        # Step 2: Patient History OCR (if provided)
        patient_history = patient_history_text
        if patient_history_path:
            print("\n━━━ Step 2: Patient History OCR ━━━")
            history_result = self.gemma.extract_patient_history(
                image_path=patient_history_path
            )
            patient_history = json.dumps(history_result, indent=2)
            result["patient_history"] = history_result
            result["steps"].append("Patient history OCR complete")
            print(f"  📄 Extracted patient history")

        # Step 3: Clinical Reasoning
        print("\n━━━ Step 3: Clinical Reasoning ━━━")
        schema_data = self._schemas.get(schema, self._schemas.get("soap", {}))
        structured_notes = self.gemma.process_transcript(
            transcript=transcript,
            schema=schema_data,
            patient_history=patient_history,
        )
        result["structured_notes"] = structured_notes
        result["schema_used"] = schema
        result["steps"].append("Clinical reasoning complete")

        # Step 4: Add confidence analysis
        result["confidence_summary"] = self._analyze_confidence(structured_notes)
        result["status"] = "complete"

        print("\n✅ Consultation processed successfully!")
        return result

    def process_text_transcript(self, transcript: str, schema: str = "soap",
                                 patient_history_text: str = None) -> dict:
        """Process a pre-existing text transcript (skip ASR step)."""
        schema_data = self._schemas.get(schema, self._schemas.get("soap", {}))
        structured_notes = self.gemma.process_transcript(
            transcript=transcript,
            schema=schema_data,
            patient_history=patient_history_text,
        )

        return {
            "status": "complete",
            "transcript": transcript,
            "structured_notes": structured_notes,
            "schema_used": schema,
            "confidence_summary": self._analyze_confidence(structured_notes),
        }

    def _analyze_confidence(self, notes: dict) -> dict:
        """Analyze confidence scores in the structured notes."""
        if isinstance(notes, str):
            return {"status": "unable_to_analyze"}

        flagged = notes.get("flagged_items", [])
        meds = []
        for section in ["medications", "plan", "prescription", "treatment_plan"]:
            if section in notes:
                val = notes[section]
                if isinstance(val, list):
                    meds.extend(val)
                elif isinstance(val, dict) and "medications" in val:
                    meds.extend(val["medications"])

        high_risk = [f for f in flagged if f.get("confidence", 1.0) < 0.8]
        medium_risk = [f for f in flagged if 0.8 <= f.get("confidence", 1.0) < 0.95]

        return {
            "total_flagged": len(flagged),
            "high_risk_items": len(high_risk),
            "medium_risk_items": len(medium_risk),
            "medications_count": len(meds),
            "needs_review": len(high_risk) > 0,
        }
