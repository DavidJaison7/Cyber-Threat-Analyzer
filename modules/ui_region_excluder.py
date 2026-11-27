"""
UI Region Analyzer V4
======================

Region-aware UI analyzer that LABELS regions instead of cropping them.
Preserves forensic evidence from browser address bars, taskbar app
indicators, and window titles while preventing false positives.

Previous approach (V3): Crop out UI → lose evidence
New approach (V4): Label UI regions → OCR full frame → tag text by region
  - Content text → threat pattern matching
  - Toolbar text → URL evidence extraction
  - Taskbar text → running apps context
  - Title bar text → window/document identification
"""

import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class UIRegionType(Enum):
    """Types of UI regions detected on screen"""
    TASKBAR = "taskbar"
    BROWSER_TOOLBAR = "browser_toolbar"
    TITLE_BAR = "title_bar"
    SIDEBAR = "sidebar"
    CONTENT_AREA = "content_area"


@dataclass
class UIRegion:
    """A detected UI region with its boundaries and type"""
    x: int
    y: int
    width: int
    height: int
    region_type: UIRegionType
    confidence: float


@dataclass
class RegionAnalysis:
    """
    Complete region-aware analysis result for a frame.
    
    Instead of cropping, this labels every pixel of the frame
    so text can be tagged by which region it belongs to.
    """
    regions: List[UIRegion]
    content_area: UIRegion
    frame_height: int
    frame_width: int
    
    def classify_text_position(self, text_x: int, text_y: int, 
                                text_w: int = 0, text_h: int = 0) -> UIRegionType:
        """
        Determine which UI region a text bounding box belongs to.
        
        Uses the CENTER of the text bounding box for classification.
        
        Args:
            text_x, text_y: Top-left corner of text bounding box
            text_w, text_h: Width and height of text bounding box
            
        Returns:
            UIRegionType indicating where this text is located
        """
        # Use center point of text bounding box
        cx = text_x + text_w // 2
        cy = text_y + text_h // 2
        
        for region in self.regions:
            if (region.x <= cx <= region.x + region.width and
                region.y <= cy <= region.y + region.height):
                return region.region_type
        
        return UIRegionType.CONTENT_AREA


@dataclass
class LabeledText:
    """OCR text tagged with its UI region source"""
    text: str
    region_type: UIRegionType
    confidence: float
    bbox: Tuple[int, int, int, int]  # x, y, w, h


@dataclass
class RegionAwareOCRResult:
    """
    Full frame OCR result with text separated by region.
    
    Attributes:
        content_text: Text from the main content area (for threat detection)
        toolbar_text: Text from browser toolbar (URLs, search terms)
        taskbar_text: Text from system taskbar (running apps, time)
        titlebar_text: Text from window title bar (app name, document)
        all_text: Complete text from all regions combined
        all_labeled: List of all text items with their region labels
        url_evidence: Extracted URLs from toolbar region
        running_apps: App names detected from taskbar region
    """
    content_text: str = ""
    toolbar_text: str = ""
    taskbar_text: str = ""
    titlebar_text: str = ""
    all_text: str = ""
    all_labeled: List[LabeledText] = field(default_factory=list)
    url_evidence: List[str] = field(default_factory=list)
    running_apps: List[str] = field(default_factory=list)


class UIRegionAnalyzer:
    """
    Region-aware UI analyzer for forensic screen recording analysis.
    
    Replaces the old UIRegionExcluder with a labeling approach that
    PRESERVES all text for forensic evidence while separating content
    text from UI text to prevent false positives in threat detection.
    
    Detection Methods:
    1. Color-based detection (dark taskbars, gray toolbars)
    2. Position-based detection (top/bottom/left edges)
    3. Color transition analysis (UI element boundaries)
    
    Usage:
        analyzer = UIRegionAnalyzer()
        region_analysis = analyzer.analyze_regions(frame)
        labeled_ocr = analyzer.label_ocr_results(ocr_regions, region_analysis)
    """
    
    # Common UI heights (pixels at 1080p, scaled proportionally)
    TASKBAR_HEIGHT_RANGE = (35, 60)
    TITLE_BAR_HEIGHT_RANGE = (25, 45)
    BROWSER_TOOLBAR_HEIGHT = (60, 150)
    
    def __init__(self):
        self._last_analysis = None
    
    def analyze_regions(self, frame: np.ndarray) -> RegionAnalysis:
        """
        Analyze frame and label all UI regions.
        
        Does NOT crop anything — just identifies where UI elements are.
        
        Args:
            frame: Full video frame (BGR, numpy array)
            
        Returns:
            RegionAnalysis with all detected regions and content area
        """
        height, width = frame.shape[:2]
        regions = []
        
        # Detect each UI element
        taskbar = self._detect_taskbar(frame)
        if taskbar:
            regions.append(taskbar)
        
        title_bar = self._detect_title_bar(frame)
        if title_bar:
            regions.append(title_bar)
        
        browser_toolbar = self._detect_browser_toolbar(frame)
        if browser_toolbar:
            regions.append(browser_toolbar)
        
        sidebar = self._detect_sidebar(frame)
        if sidebar:
            regions.append(sidebar)
        
        # Calculate content area (everything not UI)
        content_area = self._calculate_content_area(height, width, regions)
        regions.append(content_area)
        
        analysis = RegionAnalysis(
            regions=regions,
            content_area=content_area,
            frame_height=height,
            frame_width=width
        )
        
        self._last_analysis = analysis
        return analysis
    
    def label_ocr_results(self, ocr_regions: list, 
                           region_analysis: RegionAnalysis) -> RegionAwareOCRResult:
        """
        Label OCR text results by their UI region.
        
        Takes raw OCR output (list of (bbox, text, confidence) tuples from
        EasyOCR) and tags each text item with the UI region it belongs to.
        
        Args:
            ocr_regions: Raw OCR results [(bbox, text, confidence), ...]
            region_analysis: Result from analyze_regions()
            
        Returns:
            RegionAwareOCRResult with text separated by region
        """
        content_parts = []
        toolbar_parts = []
        taskbar_parts = []
        titlebar_parts = []
        all_parts = []
        all_labeled = []
        
        for bbox, text, confidence in ocr_regions:
            if confidence < 0.3:  # Min confidence threshold
                continue
            
            # Calculate bounding box
            x_coords = [p[0] for p in bbox]
            y_coords = [p[1] for p in bbox]
            x = int(min(x_coords))
            y = int(min(y_coords))
            w = int(max(x_coords) - x)
            h = int(max(y_coords) - y)
            
            # Classify which region this text belongs to
            region_type = region_analysis.classify_text_position(x, y, w, h)
            
            labeled = LabeledText(
                text=text,
                region_type=region_type,
                confidence=confidence,
                bbox=(x, y, w, h)
            )
            all_labeled.append(labeled)
            all_parts.append(text)
            
            # Sort into region buckets
            if region_type == UIRegionType.CONTENT_AREA:
                content_parts.append(text)
            elif region_type == UIRegionType.BROWSER_TOOLBAR:
                toolbar_parts.append(text)
            elif region_type == UIRegionType.TASKBAR:
                taskbar_parts.append(text)
            elif region_type == UIRegionType.TITLE_BAR:
                titlebar_parts.append(text)
        
        # Build result
        result = RegionAwareOCRResult(
            content_text=' '.join(content_parts),
            toolbar_text=' '.join(toolbar_parts),
            taskbar_text=' '.join(taskbar_parts),
            titlebar_text=' '.join(titlebar_parts),
            all_text=' '.join(all_parts),
            all_labeled=all_labeled,
        )
        
        # Extract URL evidence from toolbar text
        result.url_evidence = self._extract_urls(result.toolbar_text)
        
        # Extract running apps from taskbar text
        result.running_apps = self._extract_app_names(result.taskbar_text)
        
        return result
    
    def get_forensic_context(self, labeled_result: RegionAwareOCRResult) -> Dict:
        """
        Generate forensic context from labeled OCR results.
        
        Returns a dictionary of forensic evidence extracted from UI regions.
        
        Args:
            labeled_result: Result from label_ocr_results()
            
        Returns:
            Dict with forensic context (URLs visited, apps open, etc.)
        """
        context = {
            "urls_visited": labeled_result.url_evidence,
            "running_apps": labeled_result.running_apps,
            "window_title": labeled_result.titlebar_text.strip(),
            "taskbar_info": labeled_result.taskbar_text.strip(),
            "has_browser_open": len(labeled_result.url_evidence) > 0,
            "text_by_region": {
                "content": len(labeled_result.content_text),
                "toolbar": len(labeled_result.toolbar_text),
                "taskbar": len(labeled_result.taskbar_text),
                "titlebar": len(labeled_result.titlebar_text),
            }
        }
        return context
    
    # =========================================================================
    # UI Element Detection (same heuristics, used for labeling not cropping)
    # =========================================================================
    
    def _detect_taskbar(self, frame: np.ndarray) -> Optional[UIRegion]:
        """Detect Windows/Mac taskbar at bottom of screen"""
        height, width = frame.shape[:2]
        
        # Sample bottom region
        bottom_region = frame[height-50:height, :]
        color_variance = np.var(bottom_region, axis=(0, 1))
        
        # Taskbar has low color variance (solid/near-solid color)
        if np.mean(color_variance) < 500:
            taskbar_height = self._find_color_transition(frame, from_bottom=True)
            
            if 30 <= taskbar_height <= 60:
                return UIRegion(
                    x=0,
                    y=height - taskbar_height,
                    width=width,
                    height=taskbar_height,
                    region_type=UIRegionType.TASKBAR,
                    confidence=0.9
                )
        return None
    
    def _detect_title_bar(self, frame: np.ndarray) -> Optional[UIRegion]:
        """Detect window title bar at top of screen"""
        height, width = frame.shape[:2]
        
        top_region = frame[0:40, :]
        color_variance = np.var(top_region, axis=(0, 1))
        
        if np.mean(color_variance) < 800:
            title_height = self._find_color_transition(frame, from_bottom=False)
            
            if 25 <= title_height <= 45:
                return UIRegion(
                    x=0,
                    y=0,
                    width=width,
                    height=title_height,
                    region_type=UIRegionType.TITLE_BAR,
                    confidence=0.85
                )
        return None
    
    def _detect_browser_toolbar(self, frame: np.ndarray) -> Optional[UIRegion]:
        """Detect browser address bar and toolbar"""
        height, width = frame.shape[:2]
        
        toolbar_region = frame[30:150, :]
        gray = cv2.cvtColor(toolbar_region, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        
        horizontal_edges = np.sum(edges, axis=1)
        
        for i, edge_count in enumerate(horizontal_edges):
            if edge_count > width * 0.5:
                toolbar_height = 30 + i + 10
                
                if 60 <= toolbar_height <= 150:
                    return UIRegion(
                        x=0,
                        y=30,
                        width=width,
                        height=toolbar_height - 30,
                        region_type=UIRegionType.BROWSER_TOOLBAR,
                        confidence=0.7
                    )
                break
        return None
    
    def _detect_sidebar(self, frame: np.ndarray) -> Optional[UIRegion]:
        """Detect sidebar (common in file managers, IDEs)"""
        height, width = frame.shape[:2]
        
        for strip_width in [200, 180, 160, 140]:
            strip = frame[:, 0:strip_width]
            color_variance_vertical = np.var(strip, axis=0)
            avg_variance = np.mean(color_variance_vertical)
            
            if avg_variance < 300:
                return UIRegion(
                    x=0,
                    y=0,
                    width=strip_width,
                    height=height,
                    region_type=UIRegionType.SIDEBAR,
                    confidence=0.6
                )
        return None
    
    def _find_color_transition(self, frame: np.ndarray, 
                                from_bottom: bool = True) -> int:
        """Find color transition boundary (edge of UI element)"""
        height, width = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        if from_bottom:
            for i in range(min(100, height)):
                row_idx = height - 1 - i
                current_row = gray[row_idx, :]
                if row_idx > 0:
                    prev_row = gray[row_idx - 1, :]
                    diff = np.mean(np.abs(
                        current_row.astype(float) - prev_row.astype(float)
                    ))
                    if diff > 20:
                        return i
        else:
            for i in range(min(100, height)):
                current_row = gray[i, :]
                if i < height - 1:
                    next_row = gray[i + 1, :]
                    diff = np.mean(np.abs(
                        current_row.astype(float) - next_row.astype(float)
                    ))
                    if diff > 20:
                        return i + 1
        
        return 40  # Default
    
    def _calculate_content_area(self, height: int, width: int,
                                 ui_regions: List[UIRegion]) -> UIRegion:
        """Calculate content area boundaries after identifying UI regions"""
        content_top = 0
        content_bottom = height
        content_left = 0
        
        for region in ui_regions:
            if region.region_type == UIRegionType.TASKBAR:
                content_bottom = min(content_bottom, region.y)
            elif region.region_type in (UIRegionType.TITLE_BAR, 
                                        UIRegionType.BROWSER_TOOLBAR):
                content_top = max(content_top, region.y + region.height)
            elif region.region_type == UIRegionType.SIDEBAR:
                content_left = max(content_left, region.x + region.width)
        
        return UIRegion(
            x=content_left,
            y=content_top,
            width=width - content_left,
            height=max(content_bottom - content_top, 1),
            region_type=UIRegionType.CONTENT_AREA,
            confidence=1.0
        )
    
    # =========================================================================
    # Evidence Extraction
    # =========================================================================
    
    def _extract_urls(self, toolbar_text: str) -> List[str]:
        """Extract URLs from browser toolbar text"""
        import re
        urls = []
        
        # Match common URL patterns
        url_patterns = [
            r'https?://[^\s<>"{}|\\^`\[\]]+',
            r'www\.[^\s<>"{}|\\^`\[\]]+',
            r'[a-zA-Z0-9-]+\.(com|org|net|edu|gov|io|co)\b[/\w.-]*',
        ]
        
        for pattern in url_patterns:
            matches = re.findall(pattern, toolbar_text, re.IGNORECASE)
            if isinstance(matches, list) and matches:
                if isinstance(matches[0], tuple):
                    urls.extend([m[0] if isinstance(m, tuple) else m 
                                for m in matches])
                else:
                    urls.extend(matches)
        
        return list(set(urls))
    
    def _extract_app_names(self, taskbar_text: str) -> List[str]:
        """Extract application names from taskbar text"""
        known_apps = [
            "Chrome", "Firefox", "Edge", "Safari", "Opera", "Brave",
            "Visual Studio", "VS Code", "Terminal", "PowerShell", "CMD",
            "Outlook", "Gmail", "Teams", "Slack", "Discord", "Zoom",
            "Word", "Excel", "PowerPoint", "Notepad",
            "File Explorer", "Task Manager", "Settings",
            "Wireshark", "Nmap", "Burp Suite", "Metasploit",
        ]
        
        found = []
        text_lower = taskbar_text.lower()
        for app in known_apps:
            if app.lower() in text_lower:
                found.append(app)
        
        return found
    
    # =========================================================================
    # Backward Compatibility
    # =========================================================================
    
    def extract_content_region(self, frame: np.ndarray) -> np.ndarray:
        """
        Legacy method for backward compatibility.
        
        Returns full frame (no cropping) since we now label instead of crop.
        """
        return frame
    
    def visualize_regions(self, frame: np.ndarray) -> np.ndarray:
        """Visualize detected UI regions with color coding"""
        result = frame.copy()
        
        analysis = self.analyze_regions(frame)
        
        colors = {
            UIRegionType.TASKBAR: (0, 165, 255),        # Orange
            UIRegionType.TITLE_BAR: (255, 0, 255),       # Magenta
            UIRegionType.BROWSER_TOOLBAR: (0, 255, 255),  # Yellow
            UIRegionType.SIDEBAR: (255, 165, 0),          # Blue
            UIRegionType.CONTENT_AREA: (0, 255, 0),       # Green
        }
        
        for region in analysis.regions:
            color = colors.get(region.region_type, (255, 255, 255))
            cv2.rectangle(
                result,
                (region.x, region.y),
                (region.x + region.width, region.y + region.height),
                color, 2
            )
            label = f"{region.region_type.value} ({region.confidence:.0%})"
            cv2.putText(result, label,
                       (region.x + 5, region.y + 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        return result
