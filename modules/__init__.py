"""
Modules package for Cyber Threat Analyzer V4

V4 Multi-Modal Architecture:
    - OptimizedFrameProcessor:      Adaptive frame extraction
    - UIRegionAnalyzer:              Region-aware UI labeling (preserves evidence)
    - OCREngine:                    Text extraction (EasyOCR)
    - AdvancedThreatDetector:       Regex-based pattern matching
    - NLPCaptionGenerator:          Forensic caption generation
    - ApplicationDetector:          App/website identification
    - CLIPVisualClassifier:         Zero-shot visual scene classification (NEW)
    - BehavioralSequenceAnalyzer:   Temporal attack pattern detection (NEW)
    - ThreatFusionEngine:           Multi-modal signal fusion (NEW)
"""

from .optimized_frame_processor import OptimizedFrameProcessor
from .ui_region_excluder import UIRegionAnalyzer
from .advanced_threat_detector import AdvancedThreatDetector
from .nlp_caption_generator import NLPCaptionGenerator
from .application_detector import ApplicationDetector
from .clip_visual_classifier import CLIPVisualClassifier
from .behavioral_sequence_analyzer import BehavioralSequenceAnalyzer
from .threat_fusion_engine import ThreatFusionEngine

__all__ = [
    'OptimizedFrameProcessor',
    'UIRegionAnalyzer',
    'AdvancedThreatDetector',
    'NLPCaptionGenerator',
    'ApplicationDetector',
    'CLIPVisualClassifier',
    'BehavioralSequenceAnalyzer',
    'ThreatFusionEngine',
]
