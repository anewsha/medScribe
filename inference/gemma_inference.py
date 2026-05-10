import json
import re
from pathlib import Path
from typing import Optional


class GemmaInference:

    def __init__(self, adapter_path: str = None,
                 base_model: str = "unsloth/gemma-4-E4B-it",
                 load_in_4bit: bool = True):
        self.adapter_path = adapter_path
        self.base_model = base_model
        self.load_in_4bit = load_in_4bit
        self._model = None
        self._tokenizer = None

    def _load_model(self):
        if self._model is not None:
            return

        from unsloth import FastModel

        if self.adapter_path and Path(self.adapter_path).exists():
            print(f"📦 Loading fine-tuned model from {self.adapter_path}")
            self._model, self._tokenizer = FastModel.from_pretrained(
                model_name=self.adapter_path,
                max_seq_length=8192,
                dtype=None,
                load_in_4bit=self.load_in_4bit,
            )
        else:
            print(f"📦 Loading base model: {self.base_model}")
            self._model, self._tokenizer = FastModel.from_pretrained(
                model_name=self.base_model,
                max_seq_length=8192,
                dtype=None,
                load_in_4bit=self.load_in_4bit,
            )

        from unsloth import FastModel as FM
        FM.for_inference(self._model)
        print("✅ Model ready for inference!")

    def _generate(self, system: str, user: str, max_tokens: int = 2048,
                  temperature: float = 0.2) -> str:
        """Generate a response."""
        self._load_model()

        messages = [
            {"role": "user", "content": f"{system}\n\n{user}"}
        ]

        input_text = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._tokenizer(input_text, return_tensors="pt").to(self._model.device)

        outputs = self._model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=temperature,
            do_sample=temperature > 0,
            top_p=0.9,
        )

        response = self._tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        )
        return response.strip()

    def _extract_json(self, text: str) -> dict:
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        json_match = re.search(r'\{[\s\S]*\}', text)
        if json_match:
            try:
                return json.loads(json_match.group())
            except json.JSONDecodeError:
                pass

        return {"raw_output": text, "parse_error": True}

    def process_transcript(self, transcript: str, schema: dict,
                           patient_history: str = None) -> dict:
        system = (
            "You are MedScribe AI. You receive noisy ASR transcripts of doctor-patient "
            "consultations. These transcripts contain filler words, mispronounced medical "
            "terms, and missing details. Your job: extract all clinical information, correct "
            "medical terminology, and output structured clinical notes as JSON following "
            "the provided schema. Flag any items where confidence is below 0.95."
        )

        user_parts = [f"HOSPITAL SCHEMA: {schema.get('schema_name', 'Clinical Notes')}"]

        if patient_history:
            user_parts.append(f"\nPATIENT HISTORY CONTEXT:\n{patient_history}")

        user_parts.append(f"\nNOISY TRANSCRIPT:\n{transcript}")
        user_parts.append("\nGenerate structured clinical notes as JSON.")

        user = "\n".join(user_parts)

        response = self._generate(system, user, max_tokens=2048, temperature=0.1)
        return self._extract_json(response)

    def extract_patient_history(self, image_path: str = None,
                                document_text: str = None) -> dict:
        system = (
            "Extract all patient medical information from this document. "
            "Output as JSON with fields: patient_name, age, gender, diagnoses, "
            "medications (name, dose, frequency), lab_results, notes, "
            "confidence_issues (list any unclear or uncertain items)."
        )

        if document_text:
            user = f"DOCUMENT TEXT:\n{document_text}\n\nExtract patient information as JSON."
            response = self._generate(system, user, max_tokens=1024, temperature=0.1)
        elif image_path:
            # For vision, we need to use the multimodal pipeline
            user = "Extract patient information from this medical document image as JSON."
            response = self._generate_with_image(system, user, image_path)
        else:
            return {"error": "No document provided"}

        return self._extract_json(response)

    def _generate_with_image(self, system: str, user: str, image_path: str) -> str:
        self._load_model()

        from PIL import Image

        image = Image.open(image_path).convert("RGB")

        messages = [
            {"role": "user", "content": [
                {"type": "text", "text": f"{system}\n\n{user}"},
                {"type": "image", "image": image},
            ]}
        ]

        input_text = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        from transformers import AutoProcessor
        processor = AutoProcessor.from_pretrained(self.base_model)

        inputs = processor(text=input_text, images=image, return_tensors="pt")
        inputs = {k: v.to(self._model.device) for k, v in inputs.items()}

        outputs = self._model.generate(**inputs, max_new_tokens=1024, temperature=0.1)
        response = self._tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        )
        return response.strip()
