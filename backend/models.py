"""Pydantic models for API request/response schemas."""

from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any


class TranscribeRequest(BaseModel):
    language: str = Field(default="en", description="Language code (en, hi, ta, te, etc.)")
    schema_name: str = Field(default="soap", description="Hospital schema to use")
    patient_history_text: Optional[str] = Field(default=None)


class TranscribeTextRequest(BaseModel):
    transcript: str = Field(..., description="Raw text transcript")
    language: str = Field(default="en")
    schema_name: str = Field(default="soap")
    patient_history_text: Optional[str] = Field(default=None)


class FlaggedItem(BaseModel):
    text: str
    resolved_to: Optional[str] = None
    reason: str
    confidence: float


class ConfidenceSummary(BaseModel):
    total_flagged: int = 0
    high_risk_items: int = 0
    medium_risk_items: int = 0
    medications_count: int = 0
    needs_review: bool = True


class ProcessingResult(BaseModel):
    status: str
    transcript: Optional[str] = None
    structured_notes: Optional[Dict[str, Any]] = None
    patient_history: Optional[Dict[str, Any]] = None
    schema_used: str = "soap"
    confidence_summary: Optional[ConfidenceSummary] = None
    asr_metadata: Optional[Dict[str, Any]] = None
    steps: List[str] = []


class SchemaInfo(BaseModel):
    name: str
    description: str
    fields: List[str]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    asr_loaded: bool
    available_schemas: List[str]
