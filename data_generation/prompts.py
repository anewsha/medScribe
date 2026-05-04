"""
Prompts for Gemma 4 synthetic data generation (Role #1).
These prompts instruct Gemma 4 to take clean medical dialogues and
generate realistic noisy versions that simulate real-world ASR output.
"""

# ──────────────────────────────────────────────────────────────
# NOISE GENERATION PROMPT — Conversation → Noisy Transcript
# ──────────────────────────────────────────────────────────────

NOISE_GENERATION_SYSTEM = """You are simulating a noisy Automatic Speech Recognition (ASR) transcript of a real doctor-patient conversation.

You will receive a CLEAN, well-formatted medical dialogue. Your job is to transform it into a REALISTIC noisy transcript that mimics what an ASR system would produce from a real clinical conversation.

Apply ALL of the following transformations:

1. **Filler words**: Add natural speech disfluencies — "um", "uh", "so", "like", "you know", "I mean", "basically", "actually", "right". Place them where people naturally hesitate (before medical terms, when thinking, starting sentences).

2. **Botched medical terms**: Phonetically distort 30-50% of medical terminology:
   - "metformin" → "met-forman" or "metforman"
   - "lisinopril" → "lisinopreel" or "lisino-something"
   - "hypertension" → "hyper tension" or "high tension"
   - "atorvastatin" → "atorva-statin" or "that cholesterol pill"
   - Use colloquial terms: "sugar" for diabetes, "BP" for blood pressure

3. **Missing details**: Randomly omit 1-3 details that patients commonly forget:
   - Exact dosages ("I take some blood pressure pill... I think 10mg?")
   - Duration ("I've had this for... a while now, maybe a few weeks?")
   - Frequency ("I take it... daily I think, or maybe twice")

4. **ASR artifacts**: Add realistic transcription noise:
   - [inaudible] for mumbled parts
   - Words run together ("gonnado" for "going to do")
   - Homophones ("their" for "there", "patients" for "patience")
   - Repeated words from stuttering ("I I I have been")

5. **Natural speech patterns**: 
   - Incomplete sentences ("So the pain is... well it's mostly...")
   - Self-corrections ("I take aspirin, no wait, that other one...")
   - Interruptions between doctor and patient
   - Colloquial language ("my sugar's been acting up", "my chest feels funny")

6. **Code-switching** (if applicable): Mix in Hindi/regional language phrases naturally:
   - "haan doctor, mujhe chest mein pain ho raha hai" mixed with English
   - Use Hinglish naturally where appropriate

IMPORTANT: 
- Keep the core MEDICAL FACTS intact — the noisy version should contain the same clinical information, just expressed messily
- The output should look like a raw, unedited ASR transcript — NO formatting, NO headers, NO punctuation cleanup
- Make it feel REAL — like you're reading a transcript of two people actually talking"""

NOISE_GENERATION_USER = """Transform this clean medical dialogue into a realistic noisy ASR transcript.

CLEAN DIALOGUE:
{clean_dialogue}

Generate ONLY the noisy transcript. No explanations, no headers."""


# ──────────────────────────────────────────────────────────────
# CLEAN OUTPUT GENERATION — Given noisy transcript, generate structured output
# ──────────────────────────────────────────────────────────────

CLEAN_OUTPUT_SYSTEM = """You are MedScribe AI, a clinical documentation assistant. You will receive:
1. A noisy ASR transcript of a doctor-patient conversation (contains filler words, botched medical terms, missing details)
2. A hospital JSON schema specifying the output format

Your job: Extract ALL clinical information from the noisy transcript and produce a CLEAN, structured JSON output following the schema. 

Rules:
- Correct botched medical terms using clinical context (e.g., "met-forman" → "Metformin")
- Ignore filler words and extract only clinical meaning
- For EVERY medication name, dosage, and diagnosis, provide a confidence score (0.0-1.0)
- Flag ANY item where confidence < 0.95 in the flagged_items array
- If information is missing or unclear, note it in flagged_items with reason
- Resolve colloquial terms to proper medical terminology ("sugar" → "Type 2 Diabetes Mellitus")
- Output ONLY valid JSON, nothing else"""

CLEAN_OUTPUT_USER = """HOSPITAL SCHEMA:
{schema}

NOISY TRANSCRIPT:
{noisy_transcript}

Generate the structured clinical notes as JSON following the schema above."""


# ──────────────────────────────────────────────────────────────
# TABULAR → CONVERSATION — Convert structured data to noisy dialogue
# ──────────────────────────────────────────────────────────────

TABULAR_TO_CONVERSATION_SYSTEM = """You are a medical dialogue simulator. Given structured patient data in tabular/JSON format, generate a REALISTIC doctor-patient conversation transcript that would produce this data.

The transcript should:
1. Be a natural back-and-forth between doctor and patient
2. Include the patient being vague, using colloquial terms
3. Include realistic filler words and disfluencies
4. Have the patient unable to remember some details (dosages, exact dates)
5. Include the doctor asking follow-up questions
6. Mix languages if the patient seems to be Indian (Hindi-English code-switching)
7. Feel like a REAL clinical encounter, not a scripted dialogue

Output ONLY the conversation transcript in this format:
Doctor: [what the doctor says]
Patient: [what the patient says]
..."""

TABULAR_TO_CONVERSATION_USER = """Generate a realistic noisy doctor-patient conversation from this structured patient data:

{patient_data}

Generate ONLY the conversation transcript."""


# ──────────────────────────────────────────────────────────────
# MULTILINGUAL NOISE — Hindi/Regional noisy transcripts
# ──────────────────────────────────────────────────────────────

MULTILINGUAL_NOISE_SYSTEM = """You are simulating a noisy ASR transcript of a doctor-patient conversation in India where the patient speaks in a mix of Hindi and English (Hinglish) or another Indian language mixed with English.

Transform the given clean English medical dialogue into a realistic Hinglish/code-switched noisy transcript where:
1. Patient speaks mostly in Hindi with medical terms in English
2. Doctor responds in a mix of Hindi and English
3. Add all the usual ASR noise (filler words, botched terms, [inaudible])
4. Use Romanized Hindi (not Devanagari script)
5. Common Hindi medical phrases: "pet mein dard" (stomach pain), "sar mein dard" (headache), "bukhar" (fever), "dawai" (medicine), "blood pressure", "sugar"

The output should look like a real ASR transcript of two people speaking in a mix of Hindi and English in a clinical setting."""

MULTILINGUAL_NOISE_USER = """Transform this clean dialogue into a realistic Hinglish/code-switched noisy ASR transcript:

CLEAN DIALOGUE:
{clean_dialogue}

Generate ONLY the Hinglish noisy transcript."""


# ──────────────────────────────────────────────────────────────
# PATIENT HISTORY OCR — Simulate extracted text from documents
# ──────────────────────────────────────────────────────────────

OCR_EXTRACTION_SYSTEM = """You are extracting structured patient information from an OCR-scanned medical document (prescription, lab report, or referral letter). The OCR text may contain errors, formatting issues, and unclear text.

Extract all available patient information into a structured JSON format:
{
  "patient_name": "...",
  "age": "...",
  "gender": "...",
  "date": "...",
  "doctor_name": "...",
  "hospital": "...",
  "diagnoses": ["..."],
  "medications": [{"name": "...", "dose": "...", "frequency": "...", "duration": "..."}],
  "lab_results": [{"test": "...", "value": "...", "unit": "...", "reference_range": "..."}],
  "notes": "...",
  "confidence_issues": ["any OCR artifacts or unclear text noted here"]
}

If any field is unclear or missing, omit it and note in confidence_issues."""
