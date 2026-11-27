"""
OCR Engine V4
==============

Optimized text extraction with:
- GPU-accelerated EasyOCR
- Batch processing support
- Text region detection
- Confidence scoring
"""

import cv2
import numpy as np
from typing import List, Tuple
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)

try:
    import easyocr
    HAS_EASYOCR = True
except ImportError:
    HAS_EASYOCR = False
    logger.warning("EasyOCR not installed. OCR will be disabled.")


@dataclass
class TextRegion:
    """A detected text region with coordinates"""
    text: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # x, y, width, height
    center: Tuple[int, int]


@dataclass
class OCRResult:
    """Complete OCR result for a frame"""
    full_text: str
    regions: List[TextRegion]
    average_confidence: float
    processing_time: float


class OCREngine:
    """
    GPU-accelerated OCR engine using EasyOCR.
    
    Features:
    - Multi-language support
    - Batch processing
    - Region-level confidence scores
    - GPU acceleration
    """
    
    def __init__(
        self, 
        languages: List[str] = ['en'], 
        gpu: bool = True,
        confidence_threshold: float = 0.3
    ):
        """
        Initialize OCR engine.
        
        Args:
            languages: List of language codes (e.g., ['en', 'es'])
            gpu: Enable GPU acceleration
            confidence_threshold: Minimum confidence to include text
        """
        self.languages = languages
        self.use_gpu = gpu and self._check_gpu()
        self.confidence_threshold = confidence_threshold
        self.reader = None
        
        if HAS_EASYOCR:
            self._initialize_reader()
    
    def _check_gpu(self) -> bool:
        """Check if GPU is available"""
        try:
            import torch
            return torch.cuda.is_available()
        except ImportError:
            return False
    
    def _initialize_reader(self):
        """Initialize EasyOCR reader"""
        try:
            logger.info(f"Initializing EasyOCR (GPU={self.use_gpu})...")
            self.reader = easyocr.Reader(
                self.languages, 
                gpu=self.use_gpu,
                verbose=False
            )
            logger.info("EasyOCR initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize EasyOCR: {e}")
            self.reader = None
    
    def extract_text(self, image: np.ndarray) -> str:
        """
        Extract all text from image as a single string.
        
        Args:
            image: OpenCV image (BGR format)
        
        Returns:
            Extracted text as string
        """
        result = self.extract_detailed(image)
        return result.full_text
    
    def extract_detailed(self, image: np.ndarray) -> OCRResult:
        """
        Extract text with detailed region information.
        
        Args:
            image: OpenCV image (BGR format)
        
        Returns:
            OCRResult with regions and confidence scores
        """
        import time
        start = time.time()
        
        if self.reader is None:
            return OCRResult("", [], 0.0, 0.0)
        
        try:
            # Run OCR
            results = self.reader.readtext(image)
            
            # Process results
            regions = []
            all_text = []
            
            for bbox, text, confidence in results:
                if confidence >= self.confidence_threshold:
                    # Calculate bounding box
                    x_coords = [p[0] for p in bbox]
                    y_coords = [p[1] for p in bbox]
                    x = int(min(x_coords))
                    y = int(min(y_coords))
                    w = int(max(x_coords) - x)
                    h = int(max(y_coords) - y)
                    
                    region = TextRegion(
                        text=text,
                        confidence=confidence,
                        bbox=(x, y, w, h),
                        center=(x + w // 2, y + h // 2)
                    )
                    regions.append(region)
                    all_text.append(text)
            
            # Calculate average confidence
            avg_conf = np.mean([r.confidence for r in regions]) if regions else 0.0
            
            elapsed = time.time() - start
            
            return OCRResult(
                full_text=' '.join(all_text),
                regions=regions,
                average_confidence=avg_conf,
                processing_time=elapsed
            )
            
        except Exception as e:
            logger.error(f"OCR error: {e}")
            return OCRResult("", [], 0.0, time.time() - start)
    
    def extract_batch(self, images: List[np.ndarray]) -> List[OCRResult]:
        """
        Process multiple images in batch for better performance.
        
        Args:
            images: List of OpenCV images
        
        Returns:
            List of OCRResult objects
        """
        results = []
        
        for image in images:
            result = self.extract_detailed(image)
            results.append(result)
        
        return results
    
    def visualize_regions(self, image: np.ndarray, result: OCRResult) -> np.ndarray:
        """
        Draw text regions on image for visualization.
        
        Args:
            image: Original image
            result: OCR result
        
        Returns:
            Image with text regions highlighted
        """
        output = image.copy()
        
        for region in result.regions:
            x, y, w, h = region.bbox
            
            # Color code by confidence
            if region.confidence >= 0.8:
                color = (0, 255, 0)  # Green - high confidence
            elif region.confidence >= 0.5:
                color = (0, 255, 255)  # Yellow - medium
            else:
                color = (0, 128, 255)  # Orange - low
            
            cv2.rectangle(output, (x, y), (x + w, y + h), color, 2)
            cv2.putText(
                output,
                f"{region.confidence:.0%}",
                (x, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                color,
                1
            )
        
        return output
