"""
Cyber Threat Analyzer V4 - Multi-Modal Forensic Analysis
=========================================================

A multi-modal forensic threat detection system for screen recordings.

V4 Multi-Modal Architecture:
1. OCR + Pattern Matching (text-based  threat detection)
2. CLIP Zero-Shot Visual Classification (visual scene understanding)
3. Behavioral Sequence Analysis (temporal attack patterns)
4. Threat Fusion Engine (multi-modal signal combination)

Key Improvements over V3:
- CLIP visual scene classification (no training needed)
- Temporal behavioral sequence detection
- Multi-modal fusion with cross-modal confirmation
- Enhanced threat reporting with modality breakdowns

Usage:
    python main.py --video recording.mp4
    python main.py --video recording.mp4 --style forensic
    python main.py --video recording.mp4 --output-dir ./evidence
    python main.py --video recording.mp4 --no-clip  (disable CLIP)
"""

import argparse
import logging
import os
import sys
import json
import webbrowser
import subprocess
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Add modules to path
sys.path.insert(0, os.path.dirname(__file__))

# Core modules
from modules.optimized_frame_processor import (
    OptimizedFrameProcessor, 
    ProcessingConfig, 
    SamplingStrategy,
    VideoMetrics
)
from modules.ui_region_excluder import UIRegionAnalyzer
from modules.advanced_threat_detector import (
    AdvancedThreatDetector, 
    DetectedThreat,
    ThreatSeverity
)
from modules.nlp_caption_generator import (
    NLPCaptionGenerator, 
    CaptionStyle,
    ForensicCaption,
    EvidenceReport
)
from modules.application_detector import ApplicationDetector

# V4 Multi-Modal modules
from modules.clip_visual_classifier import CLIPVisualClassifier, VisualSceneType
from modules.behavioral_sequence_analyzer import BehavioralSequenceAnalyzer
from modules.threat_fusion_engine import ThreatFusionEngine

# OCR engine
try:
    from modules.ocr_engine import OCREngine
except ImportError:
    # Create minimal OCR wrapper
    import easyocr
    
    class OCREngine:
        def __init__(self, languages=['en'], gpu=True):
            self.reader = easyocr.Reader(languages, gpu=gpu)
        
        def extract_text(self, image):
            results = self.reader.readtext(image)
            return ' '.join([r[1] for r in results])


@dataclass
class AnalysisConfig:
    """Configuration for V4 multi-modal analyzer"""
    # Input/Output
    video_path: str
    output_dir: str = "output"
    
    # Processing
    sampling_strategy: SamplingStrategy = SamplingStrategy.ADAPTIVE_SCENE
    exclude_ui: bool = True
    use_gpu: bool = True
    
    # Detection
    min_confidence: float = 0.6
    
    # Captioning
    caption_style: CaptionStyle = CaptionStyle.FORENSIC
    use_llm: bool = True
    
    # V4 Multi-Modal settings
    use_clip: bool = True              # Enable CLIP visual classification
    use_behavioral: bool = True        # Enable behavioral sequence analysis
    use_fusion: bool = True            # Enable multi-modal fusion
    
    # Output formats
    generate_json: bool = True
    generate_captions: bool = True
    generate_timeline: bool = True
    generate_html: bool = True
    auto_open: bool = True


@dataclass
class FrameAnalysis:
    """Analysis result for a single frame (V4: multi-modal)"""
    timestamp: float
    frame_number: int
    content_type: str
    detected_text: str
    threats: List[DetectedThreat]
    caption: ForensicCaption
    evidence: EvidenceReport
    is_safe: bool
    # V4 Multi-Modal fields
    visual_classification: Optional[Dict] = None
    behavioral_actions: Optional[List[Dict]] = None
    fused_assessment: Optional[Dict] = None


class CyberThreatAnalyzerV4:
    """
    Version 4 of the Cyber Threat Analyzer.
    
    Multi-Modal Architecture:
    - OCR + Pattern Matching (text-based threats)
    - CLIP Visual Classification (visual scene understanding)
    - Behavioral Sequence Analysis (temporal attack patterns)
    - Threat Fusion Engine (multi-modal signal combination)
    """
    
    VERSION = "4.0.0"
    
    def __init__(self, config: AnalysisConfig):
        self.config = config
        
        # Initialize components
        logger.info("Initializing Cyber Threat Analyzer V4 (Multi-Modal)...")
        
        # Frame processor - more aggressive sampling for terminal content
        proc_config = ProcessingConfig(
            strategy=config.sampling_strategy,
            use_gpu=config.use_gpu,
            ssim_threshold=0.85,
            max_interval=2.0,
            scene_threshold=15.0
        )
        self.frame_processor = OptimizedFrameProcessor(proc_config)
        
        # UI Region Analyzer (labels regions instead of cropping)
        self.ui_analyzer = UIRegionAnalyzer()
        
        # Threat detector (initialized after CLIP so CLIP model can be shared)
        self.threat_detector = None  # Deferred to after CLIP init
        
        # Caption generator
        self.caption_generator = NLPCaptionGenerator(
            use_llm=config.use_llm,
            style=config.caption_style
        )
        
        # OCR engine
        self.ocr_engine = OCREngine(languages=['en'], gpu=config.use_gpu)
        
        # Application detector (for context)
        self.app_detector = ApplicationDetector()
        logger.info(f"[APP] Loaded {len(self.app_detector.APPLICATIONS)} application patterns")
        
        # ============================================
        # V4 Multi-Modal Components
        # ============================================
        
        # CLIP Visual Classifier (zero-shot scene classification)
        self.clip_classifier = None
        if config.use_clip:
            try:
                self.clip_classifier = CLIPVisualClassifier(use_gpu=config.use_gpu)
                if self.clip_classifier.is_available:
                    logger.info(f"[CLIP] Visual classifier loaded: "
                               f"{len(self.clip_classifier.categories)} categories, "
                               f"CoOp={'ON' if self.clip_classifier.novelty_features_active else 'OFF'}")
                else:
                    logger.warning("[CLIP] Visual classifier NOT available - continuing without it")
                    self.clip_classifier = None
            except Exception as e:
                logger.warning(f"[CLIP] Failed to initialize: {e}")
                self.clip_classifier = None
        else:
            logger.info("[CLIP] Visual classification disabled by config")
        
        # Now initialize threat detector WITH CLIP model for semantic scoring
        clip_model = self.clip_classifier.model if self.clip_classifier else None
        clip_processor = self.clip_classifier.processor if self.clip_classifier else None
        clip_device = self.clip_classifier.device if self.clip_classifier else "cpu"
        self.threat_detector = AdvancedThreatDetector(
            clip_model=clip_model,
            clip_processor=clip_processor,
            device=clip_device
        )
        logger.info(f"[OCR] Loaded {len(self.threat_detector.patterns)} threat patterns, "
                   f"semantic_scorer={'ON' if self.threat_detector.novelty_features_active else 'OFF'}")
        
        # Behavioral Sequence Analyzer
        self.behavioral_analyzer = None
        if config.use_behavioral:
            self.behavioral_analyzer = BehavioralSequenceAnalyzer()
            logger.info(f"[BEHAVIORAL] Sequence analyzer loaded: "
                       f"{len(self.behavioral_analyzer.attack_patterns)} attack patterns")
        else:
            logger.info("[BEHAVIORAL] Sequence analysis disabled by config")
        
        # Threat Fusion Engine
        self.fusion_engine = None
        if config.use_fusion:
            self.fusion_engine = ThreatFusionEngine()
            logger.info(f"[FUSION] Multi-modal fusion engine loaded: "
                       f"weights={self.fusion_engine.weights}")
        else:
            logger.info("[FUSION] Fusion engine disabled by config")
        
        # Results storage
        self.frame_analyses = []
        self.all_threats = []
        self.detected_apps = set()
        
        # Create output directory
        os.makedirs(config.output_dir, exist_ok=True)
        
        # Log initialized modalities
        modalities = ["OCR"]
        if self.clip_classifier:
            modalities.append("CLIP")
        if self.behavioral_analyzer:
            modalities.append("Behavioral")
        if self.fusion_engine:
            modalities.append("Fusion")
        
        logger.info(f"V4 Analyzer initialized: modalities = {' + '.join(modalities)}")
    
    def analyze(self) -> Dict:
        """
        Perform complete multi-modal analysis on the video.
        
        Pipeline:
            1. Extract frames from video
            2. For each frame: OCR + CLIP + Behavioral action detection + Fusion
            3. After all frames: Behavioral sequence analysis
            4. Generate multi-modal report
        
        Returns:
            Analysis report dictionary with multi-modal results
        """
        start_time = datetime.now()
        
        # Get video info
        video_metrics = VideoMetrics.analyze_video(self.config.video_path)
        logger.info(f"Video: {video_metrics.get('resolution')}, "
                   f"{video_metrics.get('duration', 0):.1f}s")
        
        # Process frames
        logger.info("Extracting and analyzing frames (multi-modal)...")
        
        frame_count = 0
        threat_count = 0
        
        for frame_info in self.frame_processor.extract_frames(self.config.video_path):
            frame_count += 1
            
            # Analyze frame (OCR + CLIP + Behavioral + Fusion)
            analysis = self._analyze_frame(frame_info)
            self.frame_analyses.append(analysis)
            
            if not analysis.is_safe:
                threat_count += len(analysis.threats)
                self.all_threats.extend(analysis.threats)
                
                # Log critical threats immediately
                for threat in analysis.threats:
                    if threat.severity == ThreatSeverity.CRITICAL:
                        logger.warning(f"CRITICAL THREAT at {frame_info.timestamp:.1f}s: "
                                      f"{threat.threat_name}")
            
            # Progress logging
            if frame_count % 10 == 0:
                logger.info(f"Processed {frame_count} frames, {threat_count} threats found")
        
        # ============================================
        # V4: Post-processing - Behavioral Sequence Analysis
        # ============================================
        behavioral_summary = None
        if self.behavioral_analyzer:
            logger.info("[BEHAVIORAL] Analyzing action sequences across all frames...")
            sequences = self.behavioral_analyzer.analyze_sequences()
            behavioral_summary = self.behavioral_analyzer.get_summary()
            
            if sequences:
                logger.info(f"[BEHAVIORAL] Detected {len(sequences)} attack sequence(s):")
                for seq in sequences:
                    logger.warning(f"  >> {seq.sequence_name} "
                                  f"(severity={seq.severity}, "
                                  f"confidence={seq.sequence_confidence:.0%})")
            else:
                logger.info("[BEHAVIORAL] No attack sequences detected")
        
        # V4: Generate video-level fusion assessment
        video_assessment = None
        if self.fusion_engine:
            video_assessment = self.fusion_engine.generate_video_assessment(
                behavioral_summary=behavioral_summary,
                total_frames=frame_count
            )
            logger.info(f"[FUSION] Video assessment: risk={video_assessment.overall_risk_level}, "
                       f"score={video_assessment.overall_risk_score:.0%}")
        
        # Generate outputs
        report = self._generate_report(
            video_metrics, start_time,
            behavioral_summary=behavioral_summary,
            video_assessment=video_assessment
        )
        
        # Save outputs
        self._save_outputs(report)
        
        # Summary
        elapsed = (datetime.now() - start_time).total_seconds()
        logger.info(f"Analysis complete: {frame_count} frames, "
                   f"{threat_count} threats, {elapsed:.1f}s")
        
        return report
    
    def _analyze_frame(self, frame_info) -> FrameAnalysis:
        """Analyze a single frame using multi-modal pipeline"""
        frame = frame_info.frame
        timestamp = frame_info.timestamp
        frame_number = frame_info.frame_number
        
        # Step 1: Analyze UI regions (label, don't crop)
        region_analysis = self.ui_analyzer.analyze_regions(frame)
        
        # Step 2: Extract text with OCR on FULL frame (preserves all evidence)
        try:
            raw_ocr_results = self.ocr_engine.reader.readtext(frame) if self.ocr_engine.reader else []
            
            # Label OCR text by UI region
            labeled_ocr = self.ui_analyzer.label_ocr_results(
                raw_ocr_results, region_analysis
            )
            
            # Content text → for threat detection (excludes UI false positives)
            detected_text = labeled_ocr.content_text
            
            # Full text → for app detection and captioning
            all_detected_text = labeled_ocr.all_text
            
            # Forensic context from UI regions
            forensic_context = self.ui_analyzer.get_forensic_context(labeled_ocr)
            
        except Exception as e:
            logger.warning(f"OCR error at {timestamp}s: {e}")
            detected_text = ""
            all_detected_text = ""
            forensic_context = {}
        
        # Step 3: Detect application/website context (uses ALL text)
        app_context = self.app_detector.get_context_summary(all_detected_text)
        detected_app = app_context.get("primary_app")
        if detected_app:
            self.detected_apps.add(detected_app)
        
        # Enrich app context with forensic evidence from UI regions
        if forensic_context.get("urls_visited"):
            app_context["urls_visited"] = forensic_context["urls_visited"]
        if forensic_context.get("running_apps"):
            app_context["running_apps"] = forensic_context["running_apps"]
        if forensic_context.get("window_title"):
            app_context["window_title"] = forensic_context["window_title"]
        
        # Step 4: Detect content type (enhanced with forensic context)
        content_type = self._detect_content_type(all_detected_text, app_context)
        
        # Step 5: Detect threats (OCR pattern matching)
        threats = self.threat_detector.analyze(detected_text)
        threats = [t for t in threats if t.confidence >= self.config.min_confidence]
        
        # ============================================
        # V4 Step 6: CLIP Visual Classification
        # ============================================
        visual_result = None
        visual_dict = {}
        if self.clip_classifier:
            try:
                clip_result = self.clip_classifier.classify_frame(frame)
                visual_dict = {
                    "scene_type": clip_result.scene_type.value,
                    "threat_level": clip_result.threat_level,
                    "confidence": clip_result.confidence,
                    "description": clip_result.description,
                    "top_scores": dict(list(clip_result.all_scores.items())[:5])
                }
                visual_result = clip_result
            except Exception as e:
                logger.warning(f"[CLIP] Error at {timestamp}s: {e}")
        
        # ============================================
        # V4 Step 7: Behavioral Action Detection
        # ============================================
        behavioral_actions = []
        behavioral_action_dicts = []
        if self.behavioral_analyzer:
            visual_scene = visual_dict.get("scene_type") if visual_dict else None
            actions = self.behavioral_analyzer.detect_actions(
                text=detected_text,
                timestamp=timestamp,
                frame_number=frame_number,
                visual_scene=visual_scene
            )
            behavioral_action_dicts = [
                {
                    "action_type": a.action_type.value,
                    "confidence": a.confidence,
                    "source": a.source,
                    "details": a.details
                }
                for a in actions
            ]
            behavioral_actions = actions
        
        # ============================================
        # V4 Step 8: Multi-Modal Fusion
        # ============================================
        fused_dict = {}
        if self.fusion_engine:
            threat_dicts = [self._threat_to_dict(t) for t in threats]
            fused = self.fusion_engine.fuse_frame(
                ocr_threats=threat_dicts,
                visual_classification=visual_dict,
                behavioral_actions=behavioral_action_dicts,
                timestamp=timestamp
            )
            fused_dict = {
                "fused_threat_score": fused.fused_threat_score,
                "fused_confidence": fused.fused_confidence,
                "risk_level": fused.risk_level,
                "ocr_score": fused.ocr_score,
                "visual_score": fused.visual_score,
                "behavioral_score": fused.behavioral_score,
                "modality_agreement": fused.modality_agreement,
                "confirmation_bonus": fused.confirmation_bonus,
                "explanation": fused.explanation,
                "contributing_factors": fused.contributing_factors
            }
        
        # Step 9: Generate caption (with app context)
        caption = self.caption_generator.generate_caption(
            timestamp=timestamp,
            content_type=content_type,
            detected_text=detected_text,
            threats=[self._threat_to_dict(t) for t in threats],
            frame_number=frame_number,
            application=detected_app
        )
        
        # Step 10: Generate evidence report
        evidence = self.caption_generator.generate_evidence_report(
            timestamp=timestamp,
            frame_number=frame_number,
            detected_text=detected_text,
            threats=[self._threat_to_dict(t) for t in threats]
        )
        
        # Determine is_safe using all available modality signals.
        #
        # Priority: Fusion > CLIP-independent > OCR-only
        #
        # When fusion is ON: use fused_threat_score (combines all modalities)
        # When fusion is OFF but CLIP is ON: CLIP independently influences is_safe
        # When only OCR: use OCR threats only
        
        SAFE_THRESHOLD = 0.5
        
        if fused_dict and "fused_threat_score" in fused_dict:
            # Path 1: Fusion available — use fused score (best accuracy)
            is_safe = fused_dict["fused_threat_score"] < SAFE_THRESHOLD
        else:
            # Path 2: No fusion — OCR + optional CLIP independent influence
            actual_threats = [t for t in threats if t.severity != ThreatSeverity.INFO]
            ocr_says_threat = len(actual_threats) > 0
            
            # CLIP independent influence (V5 enhancement)
            clip_says_threat = False
            clip_says_safe = False
            clip_threat_score = 0.0
            
            if visual_result and self.clip_classifier:
                clip_threat_score = self.clip_classifier.get_threat_score(visual_result)
                scene = visual_result.scene_type
                conf = visual_result.confidence
                
                # CLIP threat scene types that independently signal danger
                THREAT_SCENES = {
                    VisualSceneType.HACKING_TERMINAL,
                    VisualSceneType.PHISHING_PAGE,
                    VisualSceneType.RANSOMWARE_SCREEN,
                    VisualSceneType.DARK_WEB,
                    VisualSceneType.NETWORK_SCANNER,
                    VisualSceneType.HACKING_OS_DESKTOP,
                }
                
                SAFE_SCENES = {
                    VisualSceneType.NORMAL_DESKTOP,
                    VisualSceneType.NORMAL_TERMINAL,
                    VisualSceneType.NORMAL_APPLICATION,
                    VisualSceneType.BROWSER,
                    VisualSceneType.CODE_EDITOR,
                    VisualSceneType.SOCIAL_MEDIA,
                }
                
                # CLIP says threat: scene is a threat type with decent confidence
                if scene in THREAT_SCENES and conf >= 0.55:
                    clip_says_threat = True
                    logger.debug(f"[CLIP-INDEPENDENT] Threat scene: {scene.value} "
                                f"(conf={conf:.2f}, threat_score={clip_threat_score:.2f})")
                
                # CLIP says safe: scene is clearly safe with high confidence
                if scene in SAFE_SCENES and conf >= 0.65:
                    clip_says_safe = True
            
            # Combine OCR + CLIP signals
            if ocr_says_threat and clip_says_safe:
                # OCR found threat text but CLIP says scene looks safe
                # Trust CLIP to suppress false positives (e.g., normal terminal
                # with benign commands that match threat patterns)
                is_safe = True
                logger.debug(f"[CLIP-OVERRIDE] CLIP suppressed OCR FP at {timestamp:.1f}s")
            elif clip_says_threat and not ocr_says_threat:
                # CLIP sees threat scene but OCR found nothing
                # Trust CLIP to catch visual-only threats
                is_safe = False
                logger.debug(f"[CLIP-INDEPENDENT] CLIP detected threat at {timestamp:.1f}s "
                            f"(OCR missed)")
            else:
                # Default: OCR decides
                is_safe = not ocr_says_threat

        return FrameAnalysis(
            timestamp=timestamp,
            frame_number=frame_number,
            content_type=content_type,
            detected_text=detected_text,
            threats=threats,
            caption=caption,
            evidence=evidence,
            is_safe=is_safe,
            visual_classification=visual_dict if visual_dict else None,
            behavioral_actions=behavioral_action_dicts if behavioral_action_dicts else None,
            fused_assessment=fused_dict if fused_dict else None
        )
    
    def _detect_content_type(self, text: str, app_context: dict = None) -> str:
        """Detect the type of content in the frame using text and app context"""
        text_lower = text.lower()
        
        # Use app context if available (only set when confidence is high enough)
        if app_context and app_context.get("category"):
            category = app_context["category"]
            app_name = app_context.get("primary_app", "")
            
            # Map app categories to content types
            category_map = {
                "email": "email",
                "social_media": "social_media",
                "banking": "banking",
                "enterprise": "enterprise",
                "development": "code_editor",
                "entertainment": "entertainment",
                "ecommerce": "ecommerce",
                "gaming": "gaming",
                "news": "website",
                "security": "security",
                "education": "website",
            }
            
            if category in category_map:
                return f"{category_map[category]} ({app_name})" if app_name else category_map[category]
        
        # Fallback to text-based detection
        if any(kw in text_lower for kw in ['$', 'terminal', 'bash', 'cmd', 'powershell']):
            return "terminal"
        elif any(kw in text_lower for kw in ['from:', 'to:', 'subject:', 'inbox']):
            return "email"
        elif any(kw in text_lower for kw in ['http', 'www.', '.com', '.org', '.net', 'browser']):
            return "website"
        elif any(kw in text_lower for kw in ['def ', 'function', 'class ', 'import ']):
            return "code_editor"
        elif any(kw in text_lower for kw in ['file', 'folder', 'explorer']):
            return "file_manager"
        else:
            return "application"
    
    def _threat_to_dict(self, threat: DetectedThreat) -> Dict:
        """Convert DetectedThreat to dictionary"""
        return {
            "type": threat.threat_name.lower().replace(" ", "_"),
            "category": threat.category.value,
            "severity": threat.severity.value,
            "description": threat.description,
            "matched_text": threat.matched_text,
            "confidence": threat.confidence,
            "mitre_technique": threat.mitre_technique
        }
    
    def _generate_report(self, video_metrics: Dict, start_time: datetime,
                         behavioral_summary: Dict = None,
                         video_assessment=None) -> Dict:
        """Generate final analysis report with multi-modal data"""
        elapsed = (datetime.now() - start_time).total_seconds()
        
        # Count UNIQUE threats (deduplicate by threat name)
        unique_threats = {}
        unique_info = {}
        threat_occurrences = {}
        
        for threat in self.all_threats:
            name = threat.threat_name
            is_info = threat.severity == ThreatSeverity.INFO
            
            if name not in threat_occurrences:
                threat_occurrences[name] = 1
                if is_info:
                    unique_info[name] = threat
                else:
                    unique_threats[name] = threat
            else:
                threat_occurrences[name] += 1
        
        # Count by category
        threat_breakdown = {}
        severity_breakdown = {}
        
        for threat in unique_threats.values():
            cat = threat.category.value
            sev = threat.severity.value
            threat_breakdown[cat] = threat_breakdown.get(cat, 0) + 1
            severity_breakdown[sev] = severity_breakdown.get(sev, 0) + 1
        
        # Determine overall risk level.
        # Primary: use fused scores when fusion is active.
        # Fallback: use OCR severity_breakdown when fusion is disabled.
        fused_scores = [f.fused_assessment.get("fused_threat_score", 0.0)
                        for f in self.frame_analyses
                        if f.fused_assessment]
        max_fused = max(fused_scores) if fused_scores else 0.0
        avg_fused = sum(fused_scores) / len(fused_scores) if fused_scores else 0.0

        if fused_scores:
            # Fusion-based risk level
            if max_fused >= 0.8:
                risk_level = "CRITICAL"
                risk_score = int(max_fused * 100)
            elif max_fused >= 0.6:
                risk_level = "HIGH"
                risk_score = int(max_fused * 100)
            elif max_fused >= 0.4:
                risk_level = "MEDIUM"
                risk_score = int(max_fused * 100)
            elif max_fused >= 0.2:
                risk_level = "LOW"
                risk_score = int(max_fused * 100)
            else:
                risk_level = "SAFE"
                risk_score = 0
        else:
            # Fallback: use OCR severity breakdown (for when fusion is disabled)
            if severity_breakdown.get("critical", 0) > 0:
                risk_level = "CRITICAL"
                risk_score = 95
            elif severity_breakdown.get("high", 0) > 0:
                risk_level = "HIGH"
                risk_score = 75
            elif severity_breakdown.get("medium", 0) > 0:
                risk_level = "MEDIUM"
                risk_score = 50
            elif severity_breakdown.get("low", 0) > 0:
                risk_level = "LOW"
                risk_score = 25
            else:
                risk_level = "SAFE"
                risk_score = 0
        
        # Build unique threats list with timestamps
        def format_time(seconds):
            mins = int(seconds // 60)
            secs = int(seconds % 60)
            return f"{mins}:{secs:02d}"
        
        unique_threat_list = []
        for t in unique_threats.values():
            first_seen = None
            last_seen = None
            for f in self.frame_analyses:
                for ft in f.threats:
                    if ft.threat_name == t.threat_name:
                        if first_seen is None:
                            first_seen = f.timestamp
                        last_seen = f.timestamp
            
            if first_seen is not None:
                if first_seen == last_seen or abs(first_seen - last_seen) < 1:
                    timestamp_str = format_time(first_seen)
                else:
                    timestamp_str = f"{format_time(first_seen)}-{format_time(last_seen)}"
            else:
                timestamp_str = "N/A"
            
            unique_threat_list.append({
                "type": t.threat_name.lower().replace(" ", "_"),
                "name": t.threat_name,
                "category": t.category.value,
                "severity": t.severity.value,
                "description": t.description,
                "mitre_technique": t.mitre_technique,
                "occurrences": threat_occurrences[t.threat_name],
                "first_seen": first_seen or 0,
                "last_seen": last_seen or 0,
                "timestamp_range": timestamp_str
            })
        unique_threat_list.sort(key=lambda x: (-threat_occurrences.get(x['name'], 0), x['severity']))
        
        # Generate summary
        video_summary = self.caption_generator.generate_video_summary(
            total_frames=len(self.frame_analyses),
            safe_frames=sum(1 for f in self.frame_analyses if f.is_safe),
            unique_threats=len(unique_threats),
            severities=severity_breakdown,
            threat_types=[t.threat_name.lower() for t in unique_threats.values()]
        )
        
        # Determine active modalities
        active_modalities = ["OCR"]
        if self.clip_classifier:
            active_modalities.append("CLIP")
        if self.behavioral_analyzer:
            active_modalities.append("Behavioral")
        if self.fusion_engine:
            active_modalities.append("Fusion")
        
        # Build report
        report = {
            "report_metadata": {
                "generated_at": datetime.now().isoformat(),
                "analyzer_version": self.VERSION,
                "architecture": "multi-modal",
                "active_modalities": active_modalities,
                "video_file": self.config.video_path,
                "video_duration": f"{video_metrics.get('duration', 0):.1f}s",
                "video_resolution": video_metrics.get('resolution'),
                "processing_time": f"{elapsed:.1f}s",
                "frames_analyzed": len(self.frame_analyses)
            },
            "summary": {
                "overall_risk_level": risk_level,
                "risk_score": risk_score,
                "video_summary": video_summary,
                "unique_threats": len(unique_threats),
                "total_occurrences": len(self.all_threats),
                "detected_applications": list(self.detected_apps),
                "threat_breakdown": threat_breakdown,
                "severity_breakdown": severity_breakdown,
                "safe_frames": sum(1 for f in self.frame_analyses if f.is_safe),
                "threat_frames": sum(1 for f in self.frame_analyses if not f.is_safe)
            },
            "unique_threats": unique_threat_list,
            "timeline": [
                {
                    "timestamp": f.timestamp,
                    "timestamp_formatted": f.caption.timestamp_formatted,
                    "content_type": f.content_type,
                    "is_safe": f.is_safe,
                    "threats": [self._threat_to_dict(t) for t in f.threats],
                    "caption": f.caption.caption_text,
                    "evidence_markers": f.caption.evidence_markers,
                    # V4 Multi-Modal per-frame data
                    "visual_classification": f.visual_classification,
                    "behavioral_actions": f.behavioral_actions,
                    "fused_assessment": f.fused_assessment
                }
                for f in self.frame_analyses
            ],
            "critical_findings": [
                {
                    "timestamp": f.timestamp,
                    "threat": t.threat_name,
                    "severity": t.severity.value,
                    "indicator": t.matched_text[:100],
                    "mitre": t.mitre_technique
                }
                for f in self.frame_analyses
                for t in f.threats
                if t.severity == ThreatSeverity.CRITICAL
            ],
            "recommendations": self._generate_recommendations()
        }
        
        # ============================================
        # V4: Add multi-modal analysis sections
        # ============================================
        
        # Behavioral sequence analysis results
        if behavioral_summary:
            report["behavioral_analysis"] = behavioral_summary
        
        # Multi-modal fusion assessment
        if video_assessment:
            report["multimodal_fusion"] = {
                "overall_risk_level": video_assessment.overall_risk_level,
                "overall_risk_score": video_assessment.overall_risk_score,
                "fused_confidence": video_assessment.fused_confidence,
                "modality_contributions": {
                    "ocr": video_assessment.ocr_contribution,
                    "visual": video_assessment.visual_contribution,
                    "behavioral": video_assessment.behavioral_contribution
                },
                "modality_agreement": video_assessment.modality_agreement,
                "attack_sequences_detected": video_assessment.attack_sequences_detected,
                "visual_threats_detected": video_assessment.visual_threats_detected,
                "text_threats_detected": video_assessment.text_threats_detected,
                "fusion_summary": video_assessment.summary,
                "modality_details": video_assessment.modality_details
            }
        
        return report
    
    def _generate_recommendations(self) -> List[str]:
        """Generate security recommendations based on findings"""
        recommendations = []
        
        # Check for specific threat types
        threat_types = set(t.category.value for t in self.all_threats)
        
        if "malware" in threat_types:
            recommendations.append(
                "CRITICAL: Malware activity detected. Immediately isolate the system "
                "and perform full antivirus scan."
            )
        
        if "network_attack" in threat_types:
            recommendations.append(
                "HIGH: Network-based attack detected. Review firewall logs and "
                "check for unauthorized connections."
            )
        
        if "phishing" in threat_types:
            recommendations.append(
                "MEDIUM: Phishing content detected. Verify all URLs and sender "
                "addresses before clicking links."
            )
        
        if "data_theft" in threat_types:
            recommendations.append(
                "HIGH: Data exfiltration indicators found. Audit sensitive data "
                "access and review outbound traffic."
            )
        
        if not self.all_threats:
            recommendations.append(
                "No threats detected. Continue following security best practices."
            )
        
        return recommendations
    
    def _save_outputs(self, report: Dict):
        """Save all output files"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = Path(self.config.video_path).stem
        html_path = None  # Track HTML path for auto-open
        
        # JSON report
        if self.config.generate_json:
            json_path = os.path.join(
                self.config.output_dir, 
                f"analysis_{base_name}_{timestamp}.json"
            )
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(report, f, indent=2, default=str)
            logger.info(f"Saved JSON report: {json_path}")
        
        # Text captions
        if self.config.generate_captions:
            txt_path = os.path.join(
                self.config.output_dir,
                f"captions_{base_name}_{timestamp}.txt"
            )
            self._save_captions(txt_path)
            logger.info(f"Saved captions: {txt_path}")
        
        # Timeline log
        if self.config.generate_timeline:
            log_path = os.path.join(
                self.config.output_dir,
                f"timeline_{base_name}_{timestamp}.log"
            )
            self._save_timeline(log_path, report)
            logger.info(f"Saved timeline: {log_path}")
        
        # HTML report (NEW)
        if self.config.generate_html:
            html_path = os.path.join(
                self.config.output_dir,
                f"report_{base_name}_{timestamp}.html"
            )
            self._save_html_report(html_path, report)
            logger.info(f"Saved HTML report: {html_path}")
        
        # Auto-open output (NEW)
        if self.config.auto_open:
            self._auto_open_output(html_path)
    
    def _save_captions(self, path: str):
        """Save forensic captions to text file"""
        with open(path, 'w', encoding='utf-8') as f:
            f.write("=" * 70 + "\n")
            f.write("CYBER THREAT ANALYZER V3 - FORENSIC CAPTION REPORT\n")
            f.write(f"Video: {self.config.video_path}\n")
            f.write(f"Generated: {datetime.now().isoformat()}\n")
            f.write("=" * 70 + "\n\n")
            
            for frame in self.frame_analyses:
                f.write(f"[{frame.caption.timestamp_formatted}] ")
                f.write(f"{frame.caption.caption_text}\n")
                
                if frame.caption.evidence_markers:
                    f.write(f"  Evidence: {', '.join(frame.caption.evidence_markers)}\n")
                
                f.write("\n")
    
    def _save_timeline(self, path: str, report: Dict):
        """Save timeline log"""
        with open(path, 'w', encoding='utf-8') as f:
            f.write("CYBER THREAT ANALYZER V3 - TIMELINE LOG\n")
            f.write("=" * 50 + "\n\n")
            
            for event in report['timeline']:
                status = "THREAT" if not event['is_safe'] else "SAFE"
                f.write(f"[{event['timestamp_formatted']}] [{status}] ")
                f.write(f"{event['content_type']}\n")
                
                for threat in event['threats']:
                    f.write(f"  ! {threat['type']}: {threat['matched_text'][:50]}\n")
                
                f.write("\n")
    
    def _save_html_report(self, path: str, report: Dict):
        """Generate beautiful HTML report"""
        risk_colors = {
            "CRITICAL": "#dc2626",
            "HIGH": "#ea580c",
            "MEDIUM": "#ca8a04",
            "LOW": "#16a34a",
            "SAFE": "#22c55e"
        }
        
        risk_level = report['summary']['overall_risk_level']
        risk_color = risk_colors.get(risk_level, "#64748b")
        
        # Generate threat rows from UNIQUE threats (not per-frame duplicates)
        threat_rows = ""
        for threat in report.get('unique_threats', []):
            severity_color = risk_colors.get(threat['severity'].upper(), "#94a3b8")
            threat_rows += f"""
                    <tr>
                        <td style="font-family: monospace; color: #60a5fa;">{threat.get('timestamp_range', 'N/A')}</td>
                        <td>{threat['name']}</td>
                        <td><span style="color: {severity_color}; font-weight: 600;">{threat['severity'].upper()}</span></td>
                        <td>{threat['occurrences']}x</td>
                        <td>{threat['description']}</td>
                        <td>{threat.get('mitre_technique', '') or 'N/A'}</td>
                    </tr>"""
        
        if not threat_rows:
            threat_rows = "<tr><td colspan='6' style='text-align: center; color: #22c55e;'>✓ No threats detected - video appears safe</td></tr>"
        
        html_content = f'''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Cyber Threat Analysis Report</title>
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{ 
            font-family: 'Inter', sans-serif; 
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
            color: #e2e8f0;
            min-height: 100vh;
            padding: 40px;
        }}
        .container {{ max-width: 1200px; margin: 0 auto; }}
        .header {{ 
            text-align: center; 
            margin-bottom: 40px;
            padding: 30px;
            background: rgba(255,255,255,0.05);
            border-radius: 16px;
            border: 1px solid rgba(255,255,255,0.1);
        }}
        .header h1 {{ 
            font-size: 2.5rem; 
            background: linear-gradient(90deg, #3b82f6, #8b5cf6);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 10px;
        }}
        .header p {{ color: #94a3b8; }}
        .risk-badge {{
            display: inline-block;
            padding: 12px 32px;
            border-radius: 50px;
            font-weight: 700;
            font-size: 1.5rem;
            background: {risk_color};
            color: white;
            margin: 20px 0;
        }}
        .stats-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
            margin-bottom: 40px;
        }}
        .stat-card {{
            background: rgba(255,255,255,0.05);
            border-radius: 12px;
            padding: 24px;
            text-align: center;
            border: 1px solid rgba(255,255,255,0.1);
        }}
        .stat-card .value {{
            font-size: 2.5rem;
            font-weight: 700;
            color: #3b82f6;
        }}
        .stat-card .label {{ color: #94a3b8; margin-top: 8px; }}
        .section {{
            background: rgba(255,255,255,0.05);
            border-radius: 16px;
            padding: 24px;
            margin-bottom: 24px;
            border: 1px solid rgba(255,255,255,0.1);
        }}
        .section h2 {{
            font-size: 1.25rem;
            margin-bottom: 20px;
            color: #f1f5f9;
            border-bottom: 2px solid #3b82f6;
            padding-bottom: 10px;
        }}
        table {{ width: 100%; border-collapse: collapse; }}
        th, td {{ 
            padding: 12px 16px; 
            text-align: left; 
            border-bottom: 1px solid rgba(255,255,255,0.1);
        }}
        th {{ 
            background: rgba(59, 130, 246, 0.2); 
            font-weight: 600;
            color: #f1f5f9;
        }}
        tr:hover {{ background: rgba(255,255,255,0.02); }}
        .footer {{
            text-align: center;
            padding: 20px;
            color: #64748b;
            font-size: 0.875rem;
        }}
        .recommendation {{
            background: rgba(34, 197, 94, 0.1);
            border-left: 4px solid #22c55e;
            padding: 16px;
            border-radius: 0 8px 8px 0;
            margin-bottom: 12px;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🛡️ Cyber Threat Analysis Report</h1>
            <p>Generated: {report['report_metadata']['generated_at']}</p>
            <p>Video: {report['report_metadata']['video_file']}</p>
            <div class="risk-badge">{risk_level}</div>
        </div>
        
        <div class="section">
            <h2>📋 Analysis Summary</h2>
            <div style="background: rgba(59, 130, 246, 0.1); border-radius: 12px; padding: 20px; margin-bottom: 20px;">
                <p style="font-size: 1.1rem; line-height: 1.6; margin: 0;">
                    {report['summary']['video_summary'].replace(chr(10), '</p><p style="font-size: 1rem; line-height: 1.6; margin: 10px 0 0 0; color: #94a3b8;">')}
                </p>
            </div>
        </div>
        
        <div class="stats-grid">
            <div class="stat-card">
                <div class="value">{report['summary']['unique_threats']}</div>
                <div class="label">Suspicious Indicators</div>
            </div>
            <div class="stat-card">
                <div class="value">{report['summary']['safe_frames']}/{report['report_metadata']['frames_analyzed']}</div>
                <div class="label">Safe Frames</div>
            </div>
            <div class="stat-card">
                <div class="value">{report['summary']['threat_frames']}</div>
                <div class="label">Flagged Frames</div>
            </div>
            <div class="stat-card">
                <div class="value">{report['report_metadata']['processing_time']}</div>
                <div class="label">Processing Time</div>
            </div>
        </div>
        
        <div class="section">
            <h2>{'⚠️ Indicators Detected' if report['summary']['unique_threats'] > 0 else '✅ No Threats Detected'}</h2>
            <table>
                <thead>
                    <tr>
                        <th>Timestamp</th>
                        <th>Indicator Type</th>
                        <th>Severity</th>
                        <th>Count</th>
                        <th>Description</th>
                        <th>MITRE Reference</th>
                    </tr>
                </thead>
                <tbody>
                    {threat_rows}
                </tbody>
            </table>
        </div>
        
        <div class="section">
            <h2>📋 Recommendations</h2>
            {"".join(f'<div class="recommendation">{r}</div>' for r in report['recommendations'])}
        </div>
        
        <div class="footer">
            <p>Generated by Cyber Threat Analyzer V{self.VERSION}</p>
            <p>For forensic investigation purposes</p>
        </div>
    </div>
</body>
</html>'''
        
        with open(path, 'w', encoding='utf-8') as f:
            f.write(html_content)
    
    def _auto_open_output(self, html_path: str = None):
        """Automatically open the output folder or HTML report"""
        try:
            if html_path and os.path.exists(html_path):
                # Open HTML report in default browser
                abs_path = os.path.abspath(html_path)
                webbrowser.open(f'file:///{abs_path}')
                logger.info(f"Opened report in browser: {abs_path}")
            else:
                # Open output folder in file explorer
                abs_dir = os.path.abspath(self.config.output_dir)
                if sys.platform == 'win32':
                    subprocess.run(['explorer', abs_dir], check=False)
                elif sys.platform == 'darwin':
                    subprocess.run(['open', abs_dir], check=False)
                else:
                    subprocess.run(['xdg-open', abs_dir], check=False)
                logger.info(f"Opened output folder: {abs_dir}")
        except Exception as e:
            logger.warning(f"Could not auto-open output: {e}")


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="Cyber Threat Analyzer V4 - Multi-Modal Forensic Threat Detection"
    )
    
    parser.add_argument(
        "--video", "-v",
        required=True,
        help="Path to video file to analyze"
    )
    
    parser.add_argument(
        "--output-dir", "-o",
        default="output",
        help="Output directory for results"
    )
    
    parser.add_argument(
        "--style", "-s",
        choices=["forensic", "technical", "legal", "executive"],
        default="forensic",
        help="Caption style"
    )
    
    parser.add_argument(
        "--no-ui-exclude",
        action="store_true",
        help="Disable UI region exclusion"
    )
    
    parser.add_argument(
        "--no-gpu",
        action="store_true",
        help="Disable GPU acceleration"
    )
    
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Disable LLM-based captioning"
    )
    
    parser.add_argument(
        "--no-clip",
        action="store_true",
        help="Disable CLIP visual classification"
    )
    
    parser.add_argument(
        "--no-behavioral",
        action="store_true",
        help="Disable behavioral sequence analysis"
    )
    
    parser.add_argument(
        "--no-fusion",
        action="store_true",
        help="Disable multi-modal fusion engine"
    )
    
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Fast mode: extract fewer frames, skip LLM (recommended for quick analysis)"
    )
    
    parser.add_argument(
        "--no-auto-open",
        action="store_true",
        help="Disable automatic opening of report after analysis"
    )
    
    args = parser.parse_args()
    
    # Apply fast mode settings
    if args.fast:
        args.no_llm = True
    
    # Validate input
    if not os.path.exists(args.video):
        print(f"Error: Video file not found: {args.video}")
        sys.exit(1)
    
    # Create config
    style_map = {
        "forensic": CaptionStyle.FORENSIC,
        "technical": CaptionStyle.TECHNICAL,
        "legal": CaptionStyle.LEGAL,
        "executive": CaptionStyle.EXECUTIVE
    }
    
    config = AnalysisConfig(
        video_path=args.video,
        output_dir=args.output_dir,
        exclude_ui=not args.no_ui_exclude,
        use_gpu=not args.no_gpu,
        caption_style=style_map[args.style],
        use_llm=not args.no_llm,
        use_clip=not args.no_clip,
        use_behavioral=not args.no_behavioral,
        use_fusion=not args.no_fusion,
        auto_open=not args.no_auto_open
    )
    
    # Run analysis
    print("=" * 60)
    print("  CYBER THREAT ANALYZER V4")
    print("  Multi-Modal Forensic Threat Detection")
    print("  [OCR + CLIP + Behavioral + Fusion]")
    print("=" * 60)
    print(f"\nAnalyzing: {args.video}")
    print(f"Style: {args.style}")
    modalities = ["OCR"]
    if not args.no_clip:
        modalities.append("CLIP")
    if not args.no_behavioral:
        modalities.append("Behavioral")
    if not args.no_fusion:
        modalities.append("Fusion")
    print(f"Modalities: {' + '.join(modalities)}")
    if args.fast:
        print("Mode: FAST (fewer frames, no LLM)")
    print(f"Output: {args.output_dir}/")
    print()
    
    try:
        analyzer = CyberThreatAnalyzerV4(config)
        report = analyzer.analyze()
        
        # Print summary
        print("\n" + "=" * 60)
        print("  ANALYSIS SUMMARY (Multi-Modal)")
        print("=" * 60)
        
        # Show natural language summary first
        print(f"\n[SUMMARY] {report['summary']['video_summary'].split(chr(10))[0]}")
        
        print(f"\nRisk Level: {report['summary']['overall_risk_level']}")
        print(f"Unique Threats: {report['summary']['unique_threats']}")
        print(f"Safe Frames: {report['summary']['safe_frames']}/{report['report_metadata']['frames_analyzed']}")
        print(f"Processing Time: {report['report_metadata']['processing_time']}")
        
        # Show detected applications
        detected_apps = report['summary'].get('detected_applications', [])
        if detected_apps:
            print(f"\n[APPS] Applications Detected: {', '.join(detected_apps[:5])}")
            if len(detected_apps) > 5:
                print(f"   ... and {len(detected_apps) - 5} more")
        
        # Show unique threats list
        if report.get('unique_threats') and len(report['unique_threats']) > 0:
            print("\nINDICATORS DETECTED:")
            for threat in report['unique_threats'][:5]:
                ts = threat.get('timestamp_range', 'N/A')
                print(f"  * [{ts}] {threat['name']} ({threat['occurrences']}x) - {threat['severity'].upper()}")
                print(f"    +-- {threat['description']}")
        else:
            print(f"\n[SAFE] No threats detected. Video appears to show normal activity.")
        
        if report['critical_findings']:
            print("\n[CRITICAL] CRITICAL FINDINGS:")
            for finding in report['critical_findings'][:5]:
                print(f"  - [{finding['timestamp']:.1f}s] {finding['threat']}")
        
        # V4: Show multi-modal analysis summary
        if 'behavioral_analysis' in report:
            ba = report['behavioral_analysis']
            seq_count = ba.get('sequences_detected', 0)
            if seq_count > 0:
                print(f"\n[BEHAVIORAL] Attack Sequences Detected: {seq_count}")
                for seq in ba.get('sequences', []):
                    print(f"  >> {seq['name']} ({seq['severity'].upper()}, "
                          f"confidence={seq['confidence']:.0%})")
            print(f"[BEHAVIORAL] Actions tracked: {ba.get('total_actions_detected', 0)}")
        
        if 'multimodal_fusion' in report:
            fusion = report['multimodal_fusion']
            print(f"\n[FUSION] Multi-Modal Assessment:")
            print(f"  Overall Risk: {fusion['overall_risk_level'].upper()} "
                  f"(score: {fusion['overall_risk_score']:.0%})")
            print(f"  Modality Contributions:")
            mc = fusion['modality_contributions']
            print(f"    OCR: {mc['ocr']:.0%}  |  Visual: {mc['visual']:.0%}  |  "
                  f"Behavioral: {mc['behavioral']:.0%}")
            print(f"  Cross-Modal Agreement: {fusion['modality_agreement']:.0%}")
        
        print(f"\nOutputs saved to: {args.output_dir}/")
        
    except Exception as e:
        logger.error(f"Analysis failed: {e}")
        raise


if __name__ == "__main__":
    main()
