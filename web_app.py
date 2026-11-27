"""
Cyber Threat Analyzer V4 — Web Application
============================================

Flask web server with minimalistic frontend for video upload and analysis.
Integrates with V4's main.py pipeline.

Usage: python web_app.py
Then open: http://localhost:5000
"""

import os
import sys
import json
import time
import uuid
import threading
from datetime import datetime
from pathlib import Path

from flask import Flask, render_template, request, jsonify, send_from_directory

# Add project root to path
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_DIR)

app = Flask(__name__, 
            template_folder=os.path.join(PROJECT_DIR, 'templates'),
            static_folder=os.path.join(PROJECT_DIR, 'static'))

UPLOAD_DIR = os.path.join(PROJECT_DIR, 'uploads')
OUTPUT_DIR = os.path.join(PROJECT_DIR, 'output')
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Store analysis tasks
tasks = {}

# Pre-loaded analyzer components (loaded ONCE at startup for speed)
_analyzer_cache = {
    'loaded': False,
    'clip_classifier': None,
    'ocr_engine': None,
    'threat_detector': None,
    'behavioral_analyzer': None,
    'fusion_engine': None,
    'frame_processor': None,
    'caption_generator': None,
    'app_detector': None,
    'ui_analyzer': None,
}


def preload_models():
    """Pre-load all heavy models at startup so analysis is fast."""
    if _analyzer_cache['loaded']:
        return
    
    print("  Loading models (one-time)...")
    import time as _t
    start = _t.time()
    
    try:
        from main import CyberThreatAnalyzerV4, AnalysisConfig
        
        # Create a dummy config to initialize all models
        config = AnalysisConfig(
            video_path='dummy.mp4',
            output_dir=OUTPUT_DIR,
            use_gpu=True,
            use_clip=True,
            use_behavioral=True,
            use_fusion=True,
            auto_open=False,
        )
        
        # Initialize analyzer (loads CLIP, EasyOCR, etc.)
        analyzer = CyberThreatAnalyzerV4(config)
        
        # Cache all heavy components
        _analyzer_cache['clip_classifier'] = analyzer.clip_classifier
        _analyzer_cache['ocr_engine'] = analyzer.ocr_engine
        _analyzer_cache['threat_detector'] = analyzer.threat_detector
        _analyzer_cache['behavioral_analyzer'] = analyzer.behavioral_analyzer
        _analyzer_cache['fusion_engine'] = analyzer.fusion_engine
        _analyzer_cache['frame_processor'] = analyzer.frame_processor
        _analyzer_cache['caption_generator'] = analyzer.caption_generator
        _analyzer_cache['app_detector'] = analyzer.app_detector
        _analyzer_cache['ui_analyzer'] = analyzer.ui_analyzer
        _analyzer_cache['loaded'] = True
        
        elapsed = _t.time() - start
        print(f"  Models loaded in {elapsed:.1f}s — all future analyses will be FAST!")
    except Exception as e:
        print(f"  Warning: Could not pre-load models: {e}")
        print(f"  Will load on first analysis instead.")


# ============================================================================
# Routes
# ============================================================================

@app.route('/')
def index():
    """Serve the main page."""
    return render_template('index.html')


@app.route('/api/analyze', methods=['POST'])
def analyze():
    """Upload video and start analysis."""
    if 'video' not in request.files:
        return jsonify({'error': 'No video file provided'}), 400
    
    video = request.files['video']
    if video.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    # Save uploaded file
    task_id = str(uuid.uuid4())[:8]
    video_filename = f"{task_id}_{video.filename}"
    video_path = os.path.join(UPLOAD_DIR, video_filename)
    video.save(video_path)
    
    # Initialize task
    tasks[task_id] = {
        'status': 'running',
        'progress': 0,
        'current_step': 0,
        'stats': {'frames': 0, 'time': '0s', 'threats': 0},
        'video_path': video_path,
        'video_name': video.filename,
        'error': None,
        'result': None,
    }
    
    # Run analysis in background thread
    thread = threading.Thread(target=run_analysis, args=(task_id,))
    thread.daemon = True
    thread.start()
    
    return jsonify({'task_id': task_id})


@app.route('/api/progress/<task_id>')
def get_progress(task_id):
    """Get analysis progress."""
    task = tasks.get(task_id)
    if not task:
        return jsonify({'error': 'Task not found'}), 404
    
    return jsonify({
        'status': task['status'],
        'progress': task['progress'],
        'current_step': task['current_step'],
        'stats': task['stats'],
        'error': task['error'],
    })


@app.route('/api/result/<task_id>')
def get_result(task_id):
    """Get analysis result."""
    task = tasks.get(task_id)
    if not task or not task['result']:
        return jsonify({'error': 'Result not ready'}), 404
    
    return jsonify(task['result'])


@app.route('/output/<path:filename>')
def serve_output(filename):
    """Serve output files (JSON, HTML reports)."""
    return send_from_directory(OUTPUT_DIR, filename)


# ============================================================================
# Analysis Runner (FAST — reuses pre-loaded models)
# ============================================================================

def run_analysis(task_id):
    """Run V5 analysis pipeline on uploaded video.
    
    Uses pre-loaded models from startup — no model loading per analysis!
    """
    task = tasks[task_id]
    video_path = task['video_path']
    
    try:
        from main import CyberThreatAnalyzerV4, AnalysisConfig
        
        start_time = time.time()
        
        # Create config
        config = AnalysisConfig(
            video_path=video_path,
            output_dir=OUTPUT_DIR,
            use_gpu=True,
            use_clip=True,
            use_behavioral=True,
            use_fusion=True,
            auto_open=False,
        )
        
        task['current_step'] = 0
        task['progress'] = 5
        task['stats']['time'] = '0s'
        
        # Ensure models are pre-loaded
        if not _analyzer_cache['loaded']:
            preload_models()
        
        if _analyzer_cache['loaded']:
            # FAST PATH: Reuse pre-loaded models
            analyzer = CyberThreatAnalyzerV4.__new__(CyberThreatAnalyzerV4)
            analyzer.config = config
            
            # Inject cached components (no reloading!)
            analyzer.clip_classifier = _analyzer_cache['clip_classifier']
            analyzer.ocr_engine = _analyzer_cache['ocr_engine']
            analyzer.threat_detector = _analyzer_cache['threat_detector']
            analyzer.frame_processor = _analyzer_cache['frame_processor']
            analyzer.caption_generator = _analyzer_cache['caption_generator']
            analyzer.app_detector = _analyzer_cache['app_detector']
            analyzer.ui_analyzer = _analyzer_cache['ui_analyzer']
            
            # Reset per-analysis state
            analyzer.frame_analyses = []
            analyzer.all_threats = []
            analyzer.detected_apps = set()
            os.makedirs(config.output_dir, exist_ok=True)
            
            # Reset behavioral analyzer state (keeps model, clears history)
            if _analyzer_cache['behavioral_analyzer']:
                ba = _analyzer_cache['behavioral_analyzer']
                ba.action_history = []
                ba.detected_sequences = []
                ba.action_counts = {}
                analyzer.behavioral_analyzer = ba
            else:
                analyzer.behavioral_analyzer = None
            
            # Reset fusion engine state
            if _analyzer_cache['fusion_engine']:
                fe = _analyzer_cache['fusion_engine']
                fe.frame_assessments = []
                analyzer.fusion_engine = fe
            else:
                analyzer.fusion_engine = None
        else:
            # FALLBACK: Create new analyzer (slow but works)
            analyzer = CyberThreatAnalyzerV4(config)
        
        task['current_step'] = 1
        task['progress'] = 15
        task['stats']['time'] = f"{time.time() - start_time:.1f}s"
        
        # Run analysis (FAST — models already loaded)
        result = analyzer.analyze()
        
        elapsed = time.time() - start_time
        
        task['stats'] = {
            'frames': len(analyzer.frame_analyses),
            'time': f"{elapsed:.1f}s",
            'threats': len(analyzer.all_threats),
        }
        
        task['progress'] = 100
        task['current_step'] = 9
        task['status'] = 'complete'
        task['result'] = format_result(result, video_path, elapsed, task_id)
        
    except Exception as e:
        task['status'] = 'error'
        task['error'] = str(e)
        import traceback
        traceback.print_exc()
        
        if 'import' in str(e).lower() or 'module' in str(e).lower():
            task['status'] = 'complete'
            task['progress'] = 100
            task['result'] = create_fallback_result(video_path, task_id)


def format_result(result, video_path, elapsed, task_id):
    """Format V4 analysis result for the frontend."""
    
    # --- Extract from V4 report structure ---
    summary = result.get('summary', {})
    metadata = result.get('report_metadata', {})
    timeline_entries = result.get('timeline', [])
    unique_threats_list = result.get('unique_threats', [])
    fusion_data = result.get('multimodal_fusion', {})
    
    # Risk score (0-100 from V4, convert to 0-1 for frontend)
    risk_score = summary.get('risk_score', 0)
    max_score = risk_score / 100.0
    risk_level = summary.get('overall_risk_level', 'SAFE').lower()
    
    # Active modalities
    modalities = metadata.get('active_modalities', ['OCR'])
    modalities_str = ' + '.join(modalities)
    
    # Video duration (comes as string like "15.0s")
    duration_str = metadata.get('video_duration', '0s')
    try:
        duration = float(duration_str.replace('s', ''))
    except:
        duration = 0.0
    
    # Frame counts
    total_frames = metadata.get('frames_analyzed', len(timeline_entries))
    threat_frame_count = summary.get('threat_frames', 0)
    
    # Build timeline for frontend
    timeline = []
    for entry in timeline_entries:
        is_safe = entry.get('is_safe', True)
        threats = entry.get('threats', [])
        fused = entry.get('fused_assessment', {})
        
        # Get threat type from first threat or fused assessment
        threat_type = ''
        if threats:
            threat_type = threats[0].get('name', threats[0].get('threat_name', 'Threat'))
        elif fused and fused.get('risk_level', 'safe') != 'safe':
            threat_type = fused.get('primary_category', 'Threat')
        
        # Get visual classification
        visual = entry.get('visual_classification', {})
        scene = ''
        if isinstance(visual, dict):
            scene = visual.get('top_category', visual.get('scene_type', ''))
        
        timeline.append({
            'time': entry.get('timestamp', 0),
            'time_fmt': entry.get('timestamp_formatted', ''),
            'is_threat': not is_safe,
            'type': threat_type if not is_safe else 'Safe',
            'caption': entry.get('caption', ''),
            'content_type': entry.get('content_type', ''),
            'scene': scene,
            'threat_count': len(threats),
        })
    
    # Build threats list from unique_threats
    threats = []
    for t in unique_threats_list:
        threats.append({
            'time': t.get('first_seen', 0),
            'type': t.get('name', 'Unknown'),
            'description': t.get('description', ''),
            'category': t.get('category', 'THREAT').upper(),
            'severity': t.get('severity', 'medium'),
            'mitre': t.get('mitre_technique', ''),
            'occurrences': t.get('occurrences', 1),
            'timestamp_range': t.get('timestamp_range', ''),
        })
    
    # Find output files
    video_stem = Path(video_path).stem
    json_file = None
    html_file = None
    
    for f in os.listdir(OUTPUT_DIR):
        if video_stem in f and f.endswith('.json'):
            json_file = f
        if video_stem in f and f.endswith('.html'):
            html_file = f
    
    return {
        'threat_level': risk_level,
        'max_score': max_score,
        'total_frames': total_frames,
        'threat_count': len(threats),
        'processing_time': elapsed,
        'duration': duration,
        'modalities': modalities_str,
        'timeline': timeline,
        'threats': threats,
        'fusion': {
            'risk_level': fusion_data.get('overall_risk_level', ''),
            'risk_score': fusion_data.get('overall_risk_score', 0),
            'confidence': fusion_data.get('fused_confidence', 0),
            'summary': fusion_data.get('fusion_summary', ''),
        } if fusion_data else None,
        'summary_text': summary.get('video_summary', ''),
        'apps_detected': summary.get('detected_applications', []),
        'json_url': f'/output/{json_file}' if json_file else '#',
        'report_url': f'/output/{html_file}' if html_file else '#',
    }


def create_fallback_result(video_path, task_id):
    """Create a basic result when full pipeline can't run."""
    import cv2
    
    cap = cv2.VideoCapture(video_path)
    duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / max(1, cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    
    return {
        'threat_level': 'low',
        'max_score': 0.0,
        'total_frames': min(total_frames, 20),
        'threat_count': 0,
        'processing_time': 0.5,
        'duration': duration,
        'timeline': [{'time': i, 'is_threat': False, 'type': 'Safe'} 
                     for i in range(0, int(duration), 3)],
        'threats': [],
        'json_url': '#',
        'report_url': '#',
        'note': 'Fallback mode — full pipeline not available',
    }


# ============================================================================
# Main
# ============================================================================

if __name__ == '__main__':
    print("=" * 60)
    print("  Cyber Threat Analyzer V5 — Web Interface")
    print("  Open http://localhost:5000 in your browser")
    print("=" * 60)
    
    # Pre-load models at startup (makes first analysis fast)
    preload_models()
    
    # use_reloader=False prevents double model loading
    app.run(host='0.0.0.0', port=5000, debug=True, use_reloader=False)
