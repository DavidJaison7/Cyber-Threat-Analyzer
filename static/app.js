/* ==========================================================
   Cyber Threat Analyzer V4 — Frontend Logic
   ========================================================== */

// --- DOM Elements ---
const uploadZone = document.getElementById('upload-zone');
const uploadContent = document.getElementById('upload-content');
const fileSelected = document.getElementById('file-selected');
const fileInput = document.getElementById('file-input');
const fileName = document.getElementById('file-name');
const fileSize = document.getElementById('file-size');
const fileRemove = document.getElementById('file-remove');
const btnAnalyze = document.getElementById('btn-analyze');

const uploadSection = document.getElementById('upload-section');
const progressSection = document.getElementById('progress-section');
const resultsSection = document.getElementById('results-section');

const progressFill = document.getElementById('progress-fill');
const progressPercent = document.getElementById('progress-percent');
const stepList = document.getElementById('step-list');
const statFrames = document.getElementById('stat-frames');
const statTime = document.getElementById('stat-time');
const statThreats = document.getElementById('stat-threats');

let selectedFile = null;

// --- Analysis Pipeline Steps ---
const ANALYSIS_STEPS = [
    'Extracting video frames',
    'Running OCR text extraction',
    'CLIP visual classification',
    'Pattern matching & threat detection',
    'UI region analysis',
    'Application detection',
    'Behavioral sequence analysis',
    'Threat fusion & scoring',
    'Generating report'
];

// --- File Upload ---
uploadZone.addEventListener('click', () => fileInput.click());

uploadZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadZone.classList.add('drag-over');
});

uploadZone.addEventListener('dragleave', () => {
    uploadZone.classList.remove('drag-over');
});

uploadZone.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadZone.classList.remove('drag-over');
    const files = e.dataTransfer.files;
    if (files.length > 0 && files[0].type.startsWith('video/')) {
        selectFile(files[0]);
    }
});

fileInput.addEventListener('change', () => {
    if (fileInput.files.length > 0) {
        selectFile(fileInput.files[0]);
    }
});

fileRemove.addEventListener('click', (e) => {
    e.stopPropagation();
    clearFile();
});

function selectFile(file) {
    selectedFile = file;
    fileName.textContent = file.name;
    fileSize.textContent = formatSize(file.size);
    uploadContent.style.display = 'none';
    fileSelected.style.display = 'flex';
    btnAnalyze.disabled = false;
}

function clearFile() {
    selectedFile = null;
    fileInput.value = '';
    uploadContent.style.display = 'block';
    fileSelected.style.display = 'none';
    btnAnalyze.disabled = true;
}

function formatSize(bytes) {
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1048576) return (bytes / 1024).toFixed(1) + ' KB';
    return (bytes / 1048576).toFixed(1) + ' MB';
}

// --- Analyze ---
btnAnalyze.addEventListener('click', startAnalysis);

async function startAnalysis() {
    if (!selectedFile) return;

    // Show progress
    uploadSection.style.display = 'none';
    progressSection.style.display = 'block';
    resultsSection.style.display = 'none';

    // Build step list
    stepList.innerHTML = ANALYSIS_STEPS.map((step, i) => `
        <div class="step-item" id="step-${i}">
            <div class="step-dot"></div>
            <span>${step}</span>
        </div>
    `).join('');

    // Upload and analyze
    const formData = new FormData();
    formData.append('video', selectedFile);

    try {
        const response = await fetch('/api/analyze', {
            method: 'POST',
            body: formData
        });

        // Poll for progress
        if (response.ok) {
            const result = await response.json();
            if (result.task_id) {
                pollProgress(result.task_id);
            } else {
                // Direct result (no polling needed)
                showResults(result);
            }
        } else {
            const err = await response.json();
            alert('Analysis failed: ' + (err.error || 'Unknown error'));
            resetUI();
        }
    } catch (e) {
        // If server isn't running, simulate for demo
        simulateAnalysis();
    }
}

// --- Poll Progress ---
async function pollProgress(taskId) {
    const interval = setInterval(async () => {
        try {
            const resp = await fetch(`/api/progress/${taskId}`);
            const data = await resp.json();

            updateProgress(data.progress, data.current_step, data.stats);

            if (data.status === 'complete') {
                clearInterval(interval);
                const resultResp = await fetch(`/api/result/${taskId}`);
                const result = await resultResp.json();
                showResults(result);
            } else if (data.status === 'error') {
                clearInterval(interval);
                alert('Analysis error: ' + data.error);
                resetUI();
            }
        } catch (e) {
            clearInterval(interval);
        }
    }, 1000);
}

// --- Simulate (when server not running) ---
function simulateAnalysis() {
    let step = 0;
    const totalSteps = ANALYSIS_STEPS.length;

    const interval = setInterval(() => {
        const progress = Math.round((step / totalSteps) * 100);
        updateProgress(progress, step, {
            frames: step * 3 + 2,
            time: (step * 1.5).toFixed(1) + 's',
            threats: step > 4 ? Math.floor(step / 2) : 0
        });

        step++;
        if (step > totalSteps) {
            clearInterval(interval);
            // Show demo results
            showResults(getDemoResults());
        }
    }, 800);
}

function updateProgress(percent, currentStep, stats) {
    progressFill.style.width = percent + '%';
    progressPercent.textContent = percent + '%';

    // Update steps
    ANALYSIS_STEPS.forEach((_, i) => {
        const el = document.getElementById(`step-${i}`);
        if (i < currentStep) {
            el.className = 'step-item done';
        } else if (i === currentStep) {
            el.className = 'step-item active';
        } else {
            el.className = 'step-item';
        }
    });

    // Update stats
    if (stats) {
        statFrames.textContent = stats.frames || '--';
        statTime.textContent = stats.time || '--';
        statThreats.textContent = stats.threats || '0';
    }
}

// --- Show Results ---
function showResults(data) {
    progressSection.style.display = 'none';
    resultsSection.style.display = 'block';

    // Verdict — 3 levels: threat, suspicious, safe
    const card = document.getElementById('verdict-card');
    const score = data.max_score || 0;
    const level = (data.threat_level || '').toLowerCase();

    let verdictClass, verdictIcon, verdictTitle, verdictSubtitle;

    if (level === 'critical' || level === 'high' || score > 0.7) {
        // DEFINITE THREAT
        verdictClass = 'threat';
        verdictIcon = '⚠';
        verdictTitle = 'Threats Detected';
        verdictSubtitle = `${data.threat_count || 0} threat(s) identified across ${data.total_frames || 0} frames`;
    } else if (level === 'medium' || score > 0.25 || data.threat_count > 0) {
        // SUSPICIOUS — needs manual review
        verdictClass = 'suspicious';
        verdictIcon = '⚡';
        verdictTitle = 'Potential Threats — Manual Review Recommended';
        verdictSubtitle = `${data.threat_count || 0} suspicious indicator(s) found in ${data.total_frames || 0} frames. Further manual analysis is needed.`;
    } else {
        // SAFE
        verdictClass = 'safe';
        verdictIcon = '✓';
        verdictTitle = 'No Threats Found';
        verdictSubtitle = `Video appears safe — ${data.total_frames || 0} frames analyzed`;
    }

    card.className = 'verdict-card ' + verdictClass;
    document.getElementById('verdict-icon').textContent = verdictIcon;
    document.getElementById('verdict-title').textContent = verdictTitle;
    document.getElementById('verdict-subtitle').textContent = verdictSubtitle;
    document.getElementById('verdict-score').textContent =
        (score * 100).toFixed(0) + '%';

    const isThreat = verdictClass === 'threat' || verdictClass === 'suspicious';

    // Metrics
    const metricsGrid = document.getElementById('metrics-grid');
    const metrics = [
        { label: 'Frames Analyzed', value: data.total_frames || 0 },
        { label: 'Processing Time', value: (data.processing_time || 0).toFixed(1) + 's' },
        { label: 'Max Threat Score', value: ((data.max_score || 0) * 100).toFixed(1) + '%' },
        { label: 'Threat Frames', value: data.threat_count || 0 },
        { label: 'Video Duration', value: (data.duration || 0).toFixed(1) + 's' },
        { label: 'Detection Model', value: data.modalities || 'Multi-Modal' },
    ];

    metricsGrid.innerHTML = metrics.map(m => `
        <div class="metric-card">
            <div class="metric-label">${m.label}</div>
            <div class="metric-value">${m.value}</div>
        </div>
    `).join('');

    // Timeline
    const timeline = document.getElementById('timeline');
    if (data.timeline && data.timeline.length > 0) {
        timeline.innerHTML = data.timeline.map(t => {
            const cls = t.is_threat ? 'threat' : 'safe';
            const tip = `${t.time}s — ${t.is_threat ? t.type || 'Threat' : 'Safe'}`;
            return `<div class="timeline-block ${cls}" data-tooltip="${tip}"></div>`;
        }).join('');
    }

    // Threats list
    const threatsList = document.getElementById('threats-list');
    if (data.threats && data.threats.length > 0) {
        threatsList.innerHTML = '<h3>Detected Threats</h3>' +
            data.threats.map(t => `
                <div class="threat-item">
                    <span class="threat-time">${t.timestamp_range || t.time + 's'}</span>
                    <div class="threat-detail">
                        <h4>${t.type || 'Unknown Threat'}</h4>
                        <p>${t.description || ''}</p>
                        <span class="threat-tag">${t.category || 'THREAT'}</span>
                        ${t.mitre ? `<span class="threat-tag" style="margin-left:4px">${t.mitre}</span>` : ''}
                        ${t.occurrences > 1 ? `<span class="threat-tag" style="margin-left:4px;background:rgba(245,197,24,0.15);color:#F5C518">×${t.occurrences}</span>` : ''}
                    </div>
                </div>
            `).join('');
    } else {
        threatsList.innerHTML = '';
    }

    // --- Analysis Summary ---
    const summarySection = document.getElementById('summary-section');
    const summaryText = document.getElementById('summary-text');

    if (data.summary_text) {
        summaryText.textContent = data.summary_text;
        summarySection.style.display = 'block';
    } else {
        // Build a default summary from available data
        const riskLabel = isThreat ? `Risk level: ${(data.threat_level || 'unknown').toUpperCase()}` : 'No threats detected';
        const frameSummary = `Analyzed ${data.total_frames || 0} frames in ${(data.processing_time || 0).toFixed(1)}s`;
        const threatSummary = data.threat_count > 0
            ? `Found ${data.threat_count} unique threat(s): ${data.threats.map(t => t.type).join(', ')}.`
            : 'The video appears to contain safe, routine activity.';
        summaryText.textContent = `${riskLabel}. ${frameSummary}. ${threatSummary}`;
        summarySection.style.display = 'block';
    }

    // Detected applications
    const appsDiv = document.getElementById('summary-apps');
    const appsTags = document.getElementById('apps-tags');
    if (data.apps_detected && data.apps_detected.length > 0) {
        appsTags.innerHTML = data.apps_detected.map(app =>
            `<span class="app-tag">${app}</span>`
        ).join('');
        appsDiv.style.display = 'block';
    } else {
        appsDiv.style.display = 'none';
    }

    // Fusion summary
    const fusionDiv = document.getElementById('summary-fusion');
    const fusionText = document.getElementById('fusion-text');
    if (data.fusion && data.fusion.summary) {
        fusionText.textContent = data.fusion.summary;
        fusionDiv.style.display = 'block';
    } else {
        fusionDiv.style.display = 'none';
    }

    // --- Frame-by-Frame Captions ---
    const captionsSection = document.getElementById('captions-section');
    const captionsList = document.getElementById('captions-list');

    if (data.timeline && data.timeline.length > 0) {
        const hasAnyCaptions = data.timeline.some(t => t.caption);

        if (hasAnyCaptions) {
            captionsList.innerHTML = data.timeline.map(t => {
                const frameClass = t.is_threat ? 'threat-frame' : 'safe-frame';
                const timeStr = t.time_fmt || (t.time.toFixed ? t.time.toFixed(1) + 's' : t.time + 's');

                let badges = '';
                if (t.scene) {
                    badges += `<span class="caption-badge scene">${t.scene}</span>`;
                }
                if (t.content_type) {
                    badges += `<span class="caption-badge scene">${t.content_type}</span>`;
                }
                if (t.is_threat) {
                    badges += `<span class="caption-badge threat-badge">${t.type}</span>`;
                    if (t.threat_count > 0) {
                        badges += `<span class="caption-badge threat-badge">${t.threat_count} threat(s)</span>`;
                    }
                } else {
                    badges += `<span class="caption-badge safe-badge">SAFE</span>`;
                }

                return `
                    <div class="caption-item ${frameClass}">
                        <span class="caption-time">${timeStr}</span>
                        <div class="caption-content">
                            <p class="caption-text">${t.caption || 'Frame analyzed'}</p>
                            <div class="caption-badges">${badges}</div>
                        </div>
                    </div>
                `;
            }).join('');
            captionsSection.style.display = 'block';
        } else {
            captionsSection.style.display = 'none';
        }
    }

    // Download links
    if (data.json_url) {
        document.getElementById('btn-download-json').href = data.json_url;
    }
    if (data.report_url) {
        document.getElementById('btn-download-report').href = data.report_url;
    }

    // Scroll to results
    resultsSection.scrollIntoView({ behavior: 'smooth' });
}

// --- Reset UI ---
function resetUI() {
    uploadSection.style.display = 'block';
    progressSection.style.display = 'none';
    resultsSection.style.display = 'none';
    clearFile();
    progressFill.style.width = '0%';
    progressPercent.textContent = '0%';
    window.scrollTo({ top: 0, behavior: 'smooth' });
}

// --- Demo Results (when server not available) ---
function getDemoResults() {
    return {
        threat_level: 'high',
        max_score: 0.85,
        total_frames: 12,
        threat_count: 4,
        processing_time: 8.3,
        duration: 35.0,
        timeline: [
            { time: 0, is_threat: false },
            { time: 3, is_threat: false },
            { time: 6, is_threat: false },
            { time: 9, is_threat: true, type: 'Network Scan' },
            { time: 12, is_threat: true, type: 'Exploitation' },
            { time: 15, is_threat: true, type: 'Data Theft' },
            { time: 18, is_threat: true, type: 'Privilege Escalation' },
            { time: 21, is_threat: false },
            { time: 24, is_threat: false },
            { time: 27, is_threat: false },
            { time: 30, is_threat: false },
            { time: 33, is_threat: false },
        ],
        threats: [
            { time: 9, type: 'Network Scan', description: 'nmap scanning detected on 192.168.1.0/24', category: 'RECONNAISSANCE' },
            { time: 12, type: 'Exploitation', description: 'Metasploit EternalBlue exploit launched', category: 'EXPLOITATION' },
            { time: 15, type: 'Data Theft', description: 'Sensitive files downloaded via meterpreter', category: 'DATA THEFT' },
            { time: 18, type: 'Privilege Escalation', description: 'Hidden admin account created', category: 'PERSISTENCE' },
        ],
        json_url: '#',
        report_url: '#',
    };
}
