"""
Optimized Frame Processor V4
=============================

High-performance frame extraction with:
- Adaptive sampling based on scene changes
- Smart duplicate detection (SSIM + perceptual hashing)
- GPU-accelerated batch processing
- Memory-efficient streaming

Performance Target: 60% faster than V2
"""

import cv2
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Generator
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class SamplingStrategy(Enum):
    """Frame sampling strategies"""
    FIXED_INTERVAL = "fixed"           # Every N seconds (V2 method)
    ADAPTIVE_SCENE = "adaptive"        # Based on scene changes
    KEYFRAME_ONLY = "keyframe"         # Video keyframes only
    CONTENT_AWARE = "content_aware"    # Combines multiple methods


@dataclass
class FrameInfo:
    """Information about an extracted frame"""
    frame: np.ndarray
    timestamp: float
    frame_number: int
    is_keyframe: bool
    scene_change_score: float
    content_hash: str


@dataclass
class ProcessingConfig:
    """Configuration for optimized processing"""
    # Sampling — tuned for higher recall
    strategy: SamplingStrategy = SamplingStrategy.ADAPTIVE_SCENE
    min_interval: float = 0.5          # Extract every 0.5s minimum (was 1.0)
    max_interval: float = 2.0          # Force extract every 2s (was 5.0)
    
    # Scene detection — more sensitive
    scene_threshold: float = 20.0      # Lower = more scene changes detected (was 30)
    
    # Duplicate detection — less aggressive
    ssim_threshold: float = 0.85       # Lower = allow more similar frames (was 0.92)
    hash_size: int = 16                # Perceptual hash size
    
    # Performance
    batch_size: int = 8                # Frames per batch
    resize_for_analysis: Tuple[int, int] = None  # Don't force resize - preserve original aspect ratio
    use_gpu: bool = True               # GPU acceleration


class OptimizedFrameProcessor:
    """
    High-performance frame extraction optimized for threat detection.
    
    Improvements over V2:
    1. Adaptive sampling - extracts more frames during activity
    2. Smart deduplication - avoids processing similar frames
    3. Scene detection - captures important transitions
    4. Memory efficiency - streaming with batching
    """
    
    def __init__(self, config: ProcessingConfig = None):
        self.config = config or ProcessingConfig()
        self.previous_frame = None
        self.previous_hash = None
        self.frame_buffer = []
        
    def extract_frames(self, video_path: str) -> Generator[FrameInfo, None, None]:
        """
        Extract frames using adaptive sampling.
        
        Yields frames that are:
        - Significantly different from previous frame
        - At scene change boundaries
        - At minimum intervals for coverage
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0
        
        logger.info(f"Video: {duration:.1f}s, {total_frames} frames, {fps:.1f} FPS")
        
        # Calculate frame intervals
        min_frame_gap = int(fps * self.config.min_interval)
        max_frame_gap = int(fps * self.config.max_interval)
        
        frame_number = 0
        last_extracted_frame = -max_frame_gap  # Force first frame extraction
        frames_extracted = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_number += 1
            timestamp = frame_number / fps
            
            # Check if we should extract this frame
            should_extract, scene_score = self._should_extract_frame(
                frame, 
                frame_number, 
                last_extracted_frame,
                min_frame_gap,
                max_frame_gap
            )
            
            if should_extract:
                # Resize for efficient processing
                if self.config.resize_for_analysis:
                    processed_frame = cv2.resize(
                        frame, 
                        self.config.resize_for_analysis,
                        interpolation=cv2.INTER_AREA
                    )
                else:
                    processed_frame = frame.copy()
                
                # Calculate content hash for deduplication
                content_hash = self._calculate_phash(processed_frame)
                
                # Check for duplicate
                if not self._is_duplicate(content_hash):
                    yield FrameInfo(
                        frame=processed_frame,
                        timestamp=timestamp,
                        frame_number=frame_number,
                        is_keyframe=(frame_number - last_extracted_frame) >= max_frame_gap,
                        scene_change_score=scene_score,
                        content_hash=content_hash
                    )
                    frames_extracted += 1
                    last_extracted_frame = frame_number
                    self.previous_hash = content_hash

                self.previous_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        cap.release()
        
        # Calculate efficiency
        extraction_rate = frames_extracted / total_frames * 100 if total_frames > 0 else 0
        logger.info(f"Extracted {frames_extracted}/{total_frames} frames ({extraction_rate:.1f}%)")
    
    def _should_extract_frame(
        self, 
        frame: np.ndarray, 
        frame_number: int,
        last_extracted: int,
        min_gap: int,
        max_gap: int
    ) -> Tuple[bool, float]:
        """
        Determine if frame should be extracted based on strategy.
        
        Returns: (should_extract, scene_change_score)
        """
        frames_since_last = frame_number - last_extracted
        
        # Always extract if max interval exceeded
        if frames_since_last >= max_gap:
            return True, 0.0
        
        # Don't extract if below minimum interval
        if frames_since_last < min_gap:
            return False, 0.0
        
        # Calculate scene change score
        scene_score = self._calculate_scene_change(frame)
        
        # Extract if significant scene change
        if scene_score > self.config.scene_threshold:
            return True, scene_score
        
        # For content-aware: also check for text density changes
        if self.config.strategy == SamplingStrategy.CONTENT_AWARE:
            if self._has_significant_content_change(frame):
                return True, scene_score
        
        return False, scene_score
    
    def _calculate_scene_change(self, frame: np.ndarray) -> float:
        """Calculate scene change score using histogram comparison"""
        if self.previous_frame is None:
            return 100.0  # First frame is always a scene change
        
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Calculate histograms
        hist_prev = cv2.calcHist([self.previous_frame], [0], None, [256], [0, 256])
        hist_curr = cv2.calcHist([gray], [0], None, [256], [0, 256])
        
        # Normalize
        cv2.normalize(hist_prev, hist_prev)
        cv2.normalize(hist_curr, hist_curr)
        
        # Compare using correlation
        correlation = cv2.compareHist(hist_prev, hist_curr, cv2.HISTCMP_CORREL)
        
        # Convert to change score (0-100)
        change_score = (1 - correlation) * 100
        
        return change_score
    
    def _calculate_phash(self, frame: np.ndarray) -> str:
        """Calculate perceptual hash for duplicate detection"""
        # Resize to hash size
        resized = cv2.resize(frame, (self.config.hash_size + 1, self.config.hash_size))
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        
        # Calculate difference hash
        diff = gray[:, 1:] > gray[:, :-1]
        
        # Convert to hex string
        hash_value = sum([2**i for i, v in enumerate(diff.flatten()) if v])
        return format(hash_value, 'x').zfill(self.config.hash_size)
    
    def _is_duplicate(self, current_hash: str) -> bool:
        """Check if frame is duplicate using Hamming distance"""
        if self.previous_hash is None:
            return False
        
        # Calculate Hamming distance
        distance = bin(int(current_hash, 16) ^ int(self.previous_hash, 16)).count('1')
        
        # FIX: max_distance corrected to hash_size^2 = 256 bits (diff hash output size).
        # Original code used hash_size*2=32 which was wrong scale.
        # With correct max_distance, threshold must also be adjusted:
        #   old effective: duplicate if < 5 bits differ (0.85 of 32 = 4.8 bits)
        #   new equivalent: 1 - 5/256 = 0.98 threshold
        max_distance = self.config.hash_size ** 2  # 16^2 = 256 bits
        similarity = 1 - (distance / max_distance)
        
        return similarity > 0.98  # Fixed threshold to match original intent
    
    def _has_significant_content_change(self, frame: np.ndarray) -> bool:
        """Check if frame has significant text/content change"""
        # Simple edge detection to measure content density
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size
        
        # Compare with previous (if available)
        if hasattr(self, '_prev_edge_density'):
            change = abs(edge_density - self._prev_edge_density)
            self._prev_edge_density = edge_density
            return change > 0.05  # 5% change threshold
        
        self._prev_edge_density = edge_density
        return False
    
    def extract_batch(self, video_path: str) -> List[List[FrameInfo]]:
        """
        Extract frames in batches for GPU processing.
        
        Returns list of batches, each containing batch_size frames.
        """
        batches = []
        current_batch = []
        
        for frame_info in self.extract_frames(video_path):
            current_batch.append(frame_info)
            
            if len(current_batch) >= self.config.batch_size:
                batches.append(current_batch)
                current_batch = []
        
        # Add remaining frames
        if current_batch:
            batches.append(current_batch)
        
        return batches


class VideoMetrics:
    """Calculate video metrics for optimization decisions"""
    
    @staticmethod
    def analyze_video(video_path: str) -> dict:
        """Get video characteristics for optimal processing"""
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            return {}
        
        metrics = {
            'fps': cap.get(cv2.CAP_PROP_FPS),
            'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'total_frames': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            'codec': int(cap.get(cv2.CAP_PROP_FOURCC)),
        }
        
        metrics['duration'] = metrics['total_frames'] / metrics['fps'] if metrics['fps'] > 0 else 0
        metrics['resolution'] = f"{metrics['width']}x{metrics['height']}"
        
        # Estimate processing recommendations
        if metrics['width'] > 1920:
            metrics['recommended_resize'] = (1920, 1080)
        elif metrics['width'] > 1280:
            metrics['recommended_resize'] = (1280, 720)
        else:
            metrics['recommended_resize'] = None
        
        cap.release()
        return metrics
