/* ──────────────────────────────────────────────────────────
   MedScribe AI — Frontend Application Logic
   ────────────────────────────────────────────────────────── */

const API_BASE = '';  // Same origin

// ── State ──
let isRecording = false;
let mediaRecorder = null;
let audioChunks = [];
let recordingStartTime = null;
let timerInterval = null;
let currentResult = null;

// ── Init ──
document.addEventListener('DOMContentLoaded', () => {
    checkHealth();
    loadSchemas();
});

// ── Health Check ──
async function checkHealth() {
    try {
        const res = await fetch(`${API_BASE}/health`);
        const data = await res.json();
        const dot = document.querySelector('.status-dot');
        const text = document.querySelector('.status-text');
        dot.className = 'status-dot online';
        text.textContent = 'Connected';
    } catch (e) {
        const dot = document.querySelector('.status-dot');
        const text = document.querySelector('.status-text');
        dot.className = 'status-dot offline';
        text.textContent = 'Server offline';
    }
}

// ── Load Schemas ──
async function loadSchemas() {
    try {
        const res = await fetch(`${API_BASE}/schemas`);
        const data = await res.json();
        const select = document.getElementById('schemaSelect');
        select.innerHTML = '';
        data.schemas.forEach(s => {
            const opt = document.createElement('option');
            opt.value = s.name;
            opt.textContent = s.display_name;
            select.appendChild(opt);
        });
    } catch (e) {
        console.log('Using default schemas');
    }
}

// ── Consent ──
function acknowledgeConsent() {
    const banner = document.getElementById('consentBanner');
    const controls = document.getElementById('controlsArea');
    banner.classList.add('acknowledged');
    banner.innerHTML = `
        <div class="consent-icon">✅</div>
        <div class="consent-text">
            <strong>Consent Acknowledged</strong>
            <p>Recording controls are now active.</p>
        </div>
    `;
    controls.style.display = 'block';
}

// ── Recording ──
async function toggleRecording() {
    if (!isRecording) {
        await startRecording();
    } else {
        stopRecording();
    }
}

async function startRecording() {
    try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        mediaRecorder = new MediaRecorder(stream);
        audioChunks = [];

        mediaRecorder.ondataavailable = (e) => {
            if (e.data.size > 0) audioChunks.push(e.data);
        };

        mediaRecorder.onstop = () => {
            const blob = new Blob(audioChunks, { type: 'audio/wav' });
            processAudioBlob(blob);
            stream.getTracks().forEach(t => t.stop());
        };

        mediaRecorder.start(1000);
        isRecording = true;

        const btn = document.getElementById('recordBtn');
        btn.classList.add('recording');
        btn.querySelector('.record-text').textContent = 'STOP Recording';
        btn.querySelector('.record-icon').textContent = '⏹';

        // Start timer
        recordingStartTime = Date.now();
        document.getElementById('recordingTimer').style.display = 'flex';
        timerInterval = setInterval(updateTimer, 1000);

    } catch (e) {
        alert('Microphone access denied. Please allow microphone access.');
    }
}

function stopRecording() {
    if (mediaRecorder && mediaRecorder.state !== 'inactive') {
        mediaRecorder.stop();
    }
    isRecording = false;

    const btn = document.getElementById('recordBtn');
    btn.classList.remove('recording');
    btn.querySelector('.record-text').textContent = 'START Recording';
    btn.querySelector('.record-icon').textContent = '⏺';

    clearInterval(timerInterval);
    document.getElementById('recordingTimer').style.display = 'none';
}

function updateTimer() {
    const elapsed = Math.floor((Date.now() - recordingStartTime) / 1000);
    const mins = String(Math.floor(elapsed / 60)).padStart(2, '0');
    const secs = String(elapsed % 60).padStart(2, '0');
    document.getElementById('timerDisplay').textContent = `${mins}:${secs}`;
}

// ── Audio Processing ──
async function processAudioBlob(blob) {
    const language = document.getElementById('languageSelect').value;
    const schema = document.getElementById('schemaSelect').value;

    const formData = new FormData();
    formData.append('audio', blob, 'recording.wav');
    formData.append('language', language);
    formData.append('schema_name', schema);

    // Check for patient history
    const historyInput = document.getElementById('historyUpload');
    if (historyInput.files.length > 0) {
        formData.append('patient_history', historyInput.files[0]);
    }

    await sendToAPI('/process/audio', formData);
}

function handleAudioUpload(event) {
    const file = event.target.files[0];
    if (!file) return;

    const language = document.getElementById('languageSelect').value;
    const schema = document.getElementById('schemaSelect').value;

    const formData = new FormData();
    formData.append('audio', file);
    formData.append('language', language);
    formData.append('schema_name', schema);

    const historyInput = document.getElementById('historyUpload');
    if (historyInput.files.length > 0) {
        formData.append('patient_history', historyInput.files[0]);
    }

    sendToAPI('/process/audio', formData);
}

// ── Text Transcript Processing ──
async function processTextTranscript() {
    const transcript = document.getElementById('manualTranscript').value.trim();
    if (!transcript) {
        alert('Please paste a transcript first.');
        return;
    }

    const schema = document.getElementById('schemaSelect').value;
    const body = {
        transcript: transcript,
        schema_name: schema,
        language: document.getElementById('languageSelect').value,
    };

    await sendToAPI('/process/text', JSON.stringify(body), true);
}

// ── API Communication ──
async function sendToAPI(endpoint, body, isJson = false) {
    showProcessing();

    try {
        const headers = isJson ? { 'Content-Type': 'application/json' } : {};
        const res = await fetch(`${API_BASE}${endpoint}`, {
            method: 'POST',
            headers,
            body,
        });

        if (!res.ok) {
            const err = await res.json();
            throw new Error(err.detail || 'Processing failed');
        }

        const result = await res.json();
        currentResult = result;
        displayResults(result);

    } catch (e) {
        hideProcessing();
        alert(`Error: ${e.message}`);
    }
}

// ── Display ──
function showProcessing() {
    document.getElementById('emptyState').style.display = 'none';
    document.getElementById('resultsArea').style.display = 'none';
    document.getElementById('processingState').style.display = 'flex';
    document.getElementById('processingSteps').innerHTML = `
        <p>🎙️ Transcribing audio with IndicWhisper...</p>
    `;
}

function hideProcessing() {
    document.getElementById('processingState').style.display = 'none';
}

function displayResults(result) {
    hideProcessing();
    document.getElementById('emptyState').style.display = 'none';
    document.getElementById('resultsArea').style.display = 'block';

    // Update schema badge
    document.getElementById('schemaBadge').textContent = result.schema_used || 'SOAP';

    // Update confidence bar
    const conf = result.confidence_summary || {};
    document.getElementById('highRiskCount').querySelector('span:last-child').previousElementSibling.textContent = conf.high_risk_items || 0;
    document.getElementById('medRiskCount').querySelector('span:last-child').previousElementSibling.textContent = conf.medium_risk_items || 0;

    // Render transcript
    document.getElementById('transcriptContent').textContent = result.transcript || 'No transcript available';

    // Render JSON
    document.getElementById('jsonContent').textContent = JSON.stringify(result.structured_notes, null, 2);

    // Render structured notes
    renderNotes(result.structured_notes);

    // Render flagged items
    renderFlagged(result.structured_notes);
}

function renderNotes(notes) {
    const container = document.getElementById('notesContent');
    if (!notes || notes.parse_error) {
        container.innerHTML = '<p>Unable to parse structured notes. Check JSON tab.</p>';
        return;
    }

    let html = '';
    for (const [key, value] of Object.entries(notes)) {
        if (key === 'flagged_items') continue;

        const label = key.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase());
        html += `<h3>${label}</h3>`;

        if (Array.isArray(value)) {
            value.forEach(item => {
                if (typeof item === 'object' && item !== null) {
                    // Medication or similar object
                    const conf = item.confidence || 1.0;
                    const riskClass = conf < 0.8 ? 'high-risk' : conf < 0.95 ? 'medium-risk' : 'low-risk';
                    const dot = conf < 0.8 ? '🔴' : conf < 0.95 ? '🟡' : '🟢';
                    const name = item.name || item.text || JSON.stringify(item);
                    const dose = item.dose ? ` ${item.dose}` : '';
                    const freq = item.frequency ? ` ${item.frequency}` : '';
                    html += `<span class="med-item ${riskClass}">${dot} ${name}${dose}${freq} (${(conf*100).toFixed(0)}%)</span> `;
                } else {
                    html += `<p>• ${item}</p>`;
                }
            });
        } else if (typeof value === 'object' && value !== null) {
            for (const [subKey, subVal] of Object.entries(value)) {
                html += `<p><strong>${subKey.replace(/_/g, ' ')}:</strong> ${
                    typeof subVal === 'object' ? JSON.stringify(subVal) : subVal
                }</p>`;
            }
        } else {
            html += `<p>${value}</p>`;
        }
    }

    container.innerHTML = html;
}

function renderFlagged(notes) {
    const container = document.getElementById('flaggedContent');
    const flagged = notes?.flagged_items || [];

    if (flagged.length === 0) {
        container.innerHTML = '<p style="text-align:center;color:var(--accent-green);padding:20px;">✅ No items flagged — all confidence scores above threshold.</p>';
        return;
    }

    let html = '';
    flagged.forEach(item => {
        const level = (item.confidence || 0) < 0.8 ? 'high' : 'medium';
        html += `
            <div class="flagged-item ${level}">
                <div class="flagged-original">"${item.text}"</div>
                ${item.resolved_to ? `<div class="flagged-resolved">→ ${item.resolved_to}</div>` : ''}
                <div class="flagged-reason">${item.reason} • Confidence: ${((item.confidence || 0) * 100).toFixed(0)}%</div>
            </div>
        `;
    });

    container.innerHTML = html;
}

// ── Tabs ──
function switchTab(tabName) {
    document.querySelectorAll('.tab-content').forEach(t => t.style.display = 'none');
    document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));

    document.getElementById(`${tabName}Tab`).style.display = 'block';
    event.target.classList.add('active');
}

// ── Patient History ──
function handleHistoryUpload(event) {
    const file = event.target.files[0];
    if (!file) return;

    const preview = document.getElementById('historyPreview');
    preview.style.display = 'block';
    preview.innerHTML = `📄 <strong>${file.name}</strong> (${(file.size/1024).toFixed(1)} KB) — will be processed with Gemma 4 Vision OCR`;
}

// ── Actions ──
function approveNotes() {
    if (!currentResult) return;
    alert('✅ Notes approved and saved! (In production, this would save to the hospital EHR system)');
}

function editNotes() {
    const notesContent = document.getElementById('notesContent');
    notesContent.contentEditable = notesContent.contentEditable === 'true' ? 'false' : 'true';
    notesContent.focus();
    if (notesContent.contentEditable === 'true') {
        notesContent.style.border = '2px solid var(--accent-blue)';
        notesContent.style.borderRadius = 'var(--radius-sm)';
        notesContent.style.padding = '12px';
    } else {
        notesContent.style.border = 'none';
        notesContent.style.padding = '0';
    }
}

function exportNotes() {
    if (!currentResult) return;
    const blob = new Blob([JSON.stringify(currentResult, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `medscribe_notes_${new Date().toISOString().slice(0,10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
}
