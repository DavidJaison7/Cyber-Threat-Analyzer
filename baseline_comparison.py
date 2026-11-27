"""
baseline_comparison.py — Baseline Comparison for Cyber Threat Analyzer V5
===========================================================================

Runs standard ML/DL baseline classifiers on the SAME dataset and compares
against the V5 Multi-Modal system to demonstrate superiority.

Baselines implemented:
    1. SVM + TF-IDF          (Classical ML on OCR text)
    2. Random Forest + TF-IDF (Ensemble ML on OCR text)
    3. Logistic Regression    (Linear baseline on OCR text)
    4. DistilBERT Zero-shot   (Transformer text classification)
    5. ResNet-50 Frame-only   (Visual-only CNN classification)
    6. Regex/Pattern-only     (Rule-based, no ML)

Evaluation at FRAME level using the same annotations as evaluate.py.

Metrics computed:
    - Standard: Accuracy, Precision, Recall, F1, Specificity
    - Cybersecurity: FAR, MCC, Detection Rate
    - Video/Temporal: MTTD, Temporal IoU, Segment Detection Rate
    - Forensic: Evidence Completeness, MITRE Coverage

Usage:
    python baseline_comparison.py                    # Full comparison
    python baseline_comparison.py --skip-resnet      # Skip ResNet (faster)
    python baseline_comparison.py --skip-distilbert   # Skip DistilBERT (faster)

Outputs:
    results/comparison_table.json
    results/comparison_chart.png
    results/comparison_radar.png
    results/comparison_table_latex.txt
"""

import os
import sys
import json
import re
import time
import warnings
import argparse
import numpy as np
from collections import defaultdict, Counter
from datetime import datetime
from pathlib import Path

warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════════════════════
# 1. CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

ANALYSIS_DIR = os.path.join("Dataset", "V4_output")
ANNOTATION_DIR = "Annotation"
DATASET_DIR = "Dataset"
RESULTS_DIR = "results"

# MITRE techniques the V5 system can detect (from pattern database)
V4_MITRE_TECHNIQUES = [
    "T1059", "T1071", "T1046", "T1110", "T1566", "T1486",
    "T1056", "T1055", "T1190", "T1203", "T1003", "T1041",
    "T1496", "T1021", "T1105", "T1574"
]


# ══════════════════════════════════════════════════════════════════════════════
# 2. DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════

def load_annotations():
    """Load all annotation JSONs and return structured data.
    
    Handles TWO annotation formats:
      Format A (Video01-12, sample01-05): uses 'annotations'/'safe_segments'/'duration_s'
      Format B (sample06-10): uses 'segments'/'frame_annotations'/'duration' with 'label' field
    """
    annotations = {}
    ann_path = Path(ANNOTATION_DIR)
    
    for ann_file in sorted(ann_path.glob("*_annotation.json")):
        with open(ann_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        base_name = ann_file.stem.replace("_annotation", "")
        threat_segments = []
        safe_segments = []
        
        # Detect annotation format
        if "annotations" in data:
            # Format A: standard annotation format
            for ann in data.get("annotations", []):
                for seg in ann.get("segments", []):
                    threat_segments.append({
                        "start": float(seg["start"]),
                        "end": float(seg["end"]),
                        "type": ann.get("threat_type", "unknown")
                    })
            
            for seg in data.get("safe_segments", []):
                safe_segments.append({
                    "start": float(seg["start"]),
                    "end": float(seg["end"])
                })
            
            duration = float(data.get("duration_s", 0))
            video_name = data.get("video", "")
        
        elif "segments" in data:
            # Format B: sample06-10 format with 'segments' and 'frame_annotations'
            for seg in data.get("segments", []):
                label = seg.get("label", "safe")
                if label == "safe" or seg.get("threat_class", "") == "safe":
                    safe_segments.append({
                        "start": float(seg["start"]),
                        "end": float(seg["end"])
                    })
                else:
                    threat_segments.append({
                        "start": float(seg["start"]),
                        "end": float(seg["end"]),
                        "type": seg.get("threat_class", "unknown")
                    })
            
            duration = float(data.get("duration", 0))
            video_name = data.get("video_name", "")
        
        else:
            # Unknown format — skip
            print(f"  ⚠ Skipping {ann_file.name}: unknown annotation format")
            continue
        
        annotations[base_name] = {
            "video": video_name,
            "duration": duration,
            "threat_segments": threat_segments,
            "safe_segments": safe_segments,
        }
    
    return annotations


def load_analysis_jsons():
    """Load all V4 analysis JSONs from the output folder."""
    analyses = {}
    analysis_path = Path(ANALYSIS_DIR)
    
    for json_file in sorted(analysis_path.glob("*_analysis.json")):
        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        base_name = json_file.stem.replace("_analysis", "")
        analyses[base_name] = data
    
    return analyses


def get_frame_gt(timestamp, annotation):
    """Get ground truth label for a frame at given timestamp."""
    for seg in annotation["threat_segments"]:
        if seg["start"] <= timestamp <= seg["end"]:
            return 1, seg["type"]
    for seg in annotation["safe_segments"]:
        if seg["start"] <= timestamp <= seg["end"]:
            return 0, "safe"
    return -1, "unannotated"


def match_analysis_to_annotation(analyses, annotations):
    """Match analysis files to annotation files by video base name."""
    matched = []
    
    for ann_key, ann_data in annotations.items():
        # Try direct match
        if ann_key in analyses:
            matched.append((ann_key, analyses[ann_key], ann_data))
            continue
        
        # Try partial match (Video01_BruteForce vs Video01_BruteForce)
        ann_num = re.match(r"(Video\d+|sample\d+)", ann_key)
        if ann_num:
            for ana_key, ana_data in analyses.items():
                if ana_key.startswith(ann_num.group(1)):
                    matched.append((ann_key, ana_data, ann_data))
                    break
    
    return matched


def build_frame_dataset(matched_pairs):
    """
    Build frame-level dataset from matched analysis+annotation pairs.
    
    Returns list of dicts with: timestamp, video, gt_label, gt_type,
    ocr_text, matched_texts, scene_type, visual_conf, fused_score, v4_prediction
    """
    frames = []
    
    for video_key, analysis, annotation in matched_pairs:
        timeline = analysis.get("timeline", [])
        
        for frame in timeline:
            ts = float(frame["timestamp"])
            gt_label, gt_type = get_frame_gt(ts, annotation)
            
            if gt_label == -1:
                continue  # Skip unannotated frames
            
            # Extract RAW OCR text from threats' matched_text fields
            # IMPORTANT: Only use matched_text (actual OCR-detected patterns)
            # Do NOT use caption or evidence_markers — those are V4-generated
            # output that would leak the system's own predictions to baselines
            ocr_texts = []
            for t in frame.get("threats", []):
                mt = t.get("matched_text", "")
                if mt:
                    ocr_texts.append(mt)
            
            # Raw text for baselines: ONLY OCR-matched text + content type
            # This is what a standalone text classifier would actually have
            content_type = frame.get("content_type", "unknown")
            raw_ocr_text = " ".join(ocr_texts) if ocr_texts else f"{content_type} screen content"
            
            # Visual features
            vis_cls = frame.get("visual_classification", {})
            scene_type = vis_cls.get("scene_type", "unknown")
            visual_conf = vis_cls.get("confidence", 0.0)
            top_scores = vis_cls.get("top_scores", {})
            
            # Fused assessment
            fused = frame.get("fused_assessment", {})
            fused_score = fused.get("fused_threat_score", 0.0)
            
            # V5 prediction — match evaluate.py logic
            is_safe = frame.get("is_safe", True)
            non_info_threats = [t for t in frame.get("threats", [])
                               if t.get("severity", "info").lower() 
                               in ("critical", "high", "medium")]
            
            # Decision logic (tuned to match evaluate.py):
            # 1. Non-safe + high fused score → definite threat
            # 2. Has medium+ severity threats → threat
            # 3. Safe + moderate score (0.4-0.5) + no threats → NOT threat (borderline safe)
            if len(non_info_threats) > 0:
                v4_pred = 1  # Real pattern-matched threats found
            elif not is_safe and fused_score >= 0.5:
                v4_pred = 1  # Strong fusion signal
            else:
                v4_pred = 0
            
            # Threat categories detected
            threat_cats = [t.get("category", "") for t in frame.get("threats", [])
                          if t.get("severity", "info").lower() != "info"]
            
            # MITRE techniques
            mitre = [t.get("mitre_technique", "") for t in frame.get("threats", [])
                    if t.get("mitre_technique")]
            
            frames.append({
                "video": video_key,
                "timestamp": ts,
                "gt_label": gt_label,
                "gt_type": gt_type,
                "ocr_text": raw_ocr_text,
                "matched_texts": ocr_texts,
                "scene_type": scene_type,
                "visual_conf": visual_conf,
                "top_scores": top_scores,
                "fused_score": fused_score,
                "v4_prediction": v4_pred,
                "threat_categories": threat_cats,
                "mitre_techniques": mitre,
                "content_type": content_type,
            })
    
    return frames


# ══════════════════════════════════════════════════════════════════════════════
# 3. METRICS COMPUTATION
# ══════════════════════════════════════════════════════════════════════════════

def compute_all_metrics(gt, pred, method_name="", frames=None, annotations=None):
    """Compute standard + domain-specific metrics."""
    gt = np.array(gt)
    pred = np.array(pred)
    
    tp = int(np.sum((gt == 1) & (pred == 1)))
    tn = int(np.sum((gt == 0) & (pred == 0)))
    fp = int(np.sum((gt == 0) & (pred == 1)))
    fn = int(np.sum((gt == 1) & (pred == 0)))
    total = tp + tn + fp + fn
    
    # Standard metrics
    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    
    # Cybersecurity metrics
    far = fp / (fp + tn) if (fp + tn) > 0 else 0.0  # False Alarm Rate
    detection_rate = recall  # Same as recall in security terminology
    
    # MCC (Matthews Correlation Coefficient)
    denom = np.sqrt(float((tp+fp) * (tp+fn) * (tn+fp) * (tn+fn)))
    mcc = (tp * tn - fp * fn) / denom if denom > 0 else 0.0
    
    metrics = {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "specificity": round(specificity, 4),
        "far": round(far, 4),
        "detection_rate": round(detection_rate, 4),
        "mcc": round(mcc, 4),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }
    
    # Temporal metrics (only if frame data is available)
    if frames and annotations:
        mttd = compute_mttd(frames, pred, annotations)
        tiou = compute_temporal_iou(frames, pred, annotations)
        seg_dr = compute_segment_detection_rate(frames, pred, annotations)
        metrics["mttd"] = round(mttd, 2)
        metrics["temporal_iou"] = round(tiou, 4)
        metrics["segment_detection_rate"] = round(seg_dr, 4)
    
    return metrics


def compute_mttd(frames, predictions, annotations):
    """
    Mean Time to Detect (MTTD).
    For each threat segment, find how quickly the method detects it.
    """
    delays = []
    
    # Group frames by video
    video_frames = defaultdict(list)
    for i, f in enumerate(frames):
        video_frames[f["video"]].append((f, predictions[i]))
    
    for video_key, vframes in video_frames.items():
        ann = None
        for ann_key, ann_data in annotations.items():
            if ann_key in video_key or video_key in ann_key:
                ann = ann_data
                break
            # Partial match
            v_num = re.match(r"(Video\d+|sample\d+)", video_key)
            a_num = re.match(r"(Video\d+|sample\d+)", ann_key)
            if v_num and a_num and v_num.group(1) == a_num.group(1):
                ann = ann_data
                break
        
        if not ann:
            continue
        
        for seg in ann["threat_segments"]:
            seg_start = seg["start"]
            seg_end = seg["end"]
            
            # Find first frame within this segment that is predicted as threat
            first_detection = None
            for frame, pred in vframes:
                ts = frame["timestamp"]
                if seg_start <= ts <= seg_end and pred == 1:
                    first_detection = ts
                    break
            
            if first_detection is not None:
                delay = first_detection - seg_start
                delays.append(max(0, delay))
            else:
                # Missed entirely — penalize with segment duration
                delays.append(seg_end - seg_start)
    
    return np.mean(delays) if delays else float("inf")


def compute_temporal_iou(frames, predictions, annotations):
    """
    Temporal Intersection over Union (tIoU).
    Computes overlap between predicted threat segments and GT segments.
    """
    ious = []
    
    video_frames = defaultdict(list)
    for i, f in enumerate(frames):
        video_frames[f["video"]].append((f["timestamp"], predictions[i]))
    
    for video_key, vframes in video_frames.items():
        ann = None
        for ann_key, ann_data in annotations.items():
            v_num = re.match(r"(Video\d+|sample\d+)", video_key)
            a_num = re.match(r"(Video\d+|sample\d+)", ann_key)
            if v_num and a_num and v_num.group(1) == a_num.group(1):
                ann = ann_data
                break
            if ann_key in video_key or video_key in ann_key:
                ann = ann_data
                break
        
        if not ann:
            continue
        
        # Build predicted segments from consecutive threat predictions
        vframes_sorted = sorted(vframes, key=lambda x: x[0])
        pred_segments = []
        seg_start = None
        last_threat_ts = None
        
        for ts, pred in vframes_sorted:
            if pred == 1:
                if seg_start is None:
                    seg_start = ts
                last_threat_ts = ts
            else:
                if seg_start is not None:
                    pred_segments.append((seg_start, last_threat_ts + 2.0))  # extend by frame interval
                    seg_start = None
                    last_threat_ts = None
        if seg_start is not None and last_threat_ts is not None:
            pred_segments.append((seg_start, last_threat_ts + 2.0))
        
        # Compute IoU for each GT segment against best matching prediction
        for gt_seg in ann["threat_segments"]:
            gt_start, gt_end = gt_seg["start"], gt_seg["end"]
            best_iou = 0.0
            
            for p_start, p_end in pred_segments:
                intersection_start = max(gt_start, p_start)
                intersection_end = min(gt_end, p_end)
                intersection = max(0, intersection_end - intersection_start)
                
                union_start = min(gt_start, p_start)
                union_end = max(gt_end, p_end)
                union = union_end - union_start
                
                if union > 0:
                    iou = intersection / union
                    best_iou = max(best_iou, iou)
            
            ious.append(best_iou)
    
    return np.mean(ious) if ious else 0.0


def compute_segment_detection_rate(frames, predictions, annotations):
    """
    Segment-Level Detection Rate.
    % of GT threat segments where at least one frame is correctly detected.
    """
    total_segments = 0
    detected_segments = 0
    
    video_frames = defaultdict(list)
    for i, f in enumerate(frames):
        video_frames[f["video"]].append((f["timestamp"], predictions[i]))
    
    for video_key, vframes in video_frames.items():
        ann = None
        for ann_key, ann_data in annotations.items():
            v_num = re.match(r"(Video\d+|sample\d+)", video_key)
            a_num = re.match(r"(Video\d+|sample\d+)", ann_key)
            if v_num and a_num and v_num.group(1) == a_num.group(1):
                ann = ann_data
                break
            if ann_key in video_key or video_key in ann_key:
                ann = ann_data
                break
        
        if not ann:
            continue
        
        for seg in ann["threat_segments"]:
            total_segments += 1
            for ts, pred in vframes:
                if seg["start"] <= ts <= seg["end"] and pred == 1:
                    detected_segments += 1
                    break
    
    return detected_segments / total_segments if total_segments > 0 else 0.0


# ══════════════════════════════════════════════════════════════════════════════
# 4. BASELINE CLASSIFIERS
# ══════════════════════════════════════════════════════════════════════════════

def run_svm_baseline(frames, annotations):
    """SVM + TF-IDF on OCR text — Leave-one-video-out cross-validation."""
    print("\n  ▶ Running SVM + TF-IDF baseline...")
    from sklearn.svm import SVC
    from sklearn.feature_extraction.text import TfidfVectorizer
    
    return _run_text_classifier(frames, annotations, SVC(kernel='rbf', C=1.0, gamma='scale'), "SVM + TF-IDF")


def run_random_forest_baseline(frames, annotations):
    """Random Forest + TF-IDF on OCR text."""
    print("\n  ▶ Running Random Forest + TF-IDF baseline...")
    from sklearn.ensemble import RandomForestClassifier
    
    return _run_text_classifier(frames, annotations, RandomForestClassifier(n_estimators=100, random_state=42), "Random Forest + TF-IDF")


def run_logistic_regression_baseline(frames, annotations):
    """Logistic Regression + TF-IDF on OCR text."""
    print("\n  ▶ Running Logistic Regression + TF-IDF baseline...")
    from sklearn.linear_model import LogisticRegression
    
    return _run_text_classifier(frames, annotations, LogisticRegression(max_iter=1000, random_state=42), "Logistic Regression + TF-IDF")


def _run_text_classifier(frames, annotations, classifier, name):
    """
    Generic text classifier with Leave-One-Video-Out CV.
    Uses TF-IDF on OCR text to classify frames as threat/safe.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    
    # Group by video for LOVO CV
    videos = sorted(set(f["video"] for f in frames))
    
    all_gt = []
    all_pred = []
    
    for test_video in videos:
        train_frames = [f for f in frames if f["video"] != test_video]
        test_frames = [f for f in frames if f["video"] == test_video]
        
        if not train_frames or not test_frames:
            continue
        
        train_texts = [f["ocr_text"] if f["ocr_text"].strip() else "empty frame no text" for f in train_frames]
        test_texts = [f["ocr_text"] if f["ocr_text"].strip() else "empty frame no text" for f in test_frames]
        train_labels = [f["gt_label"] for f in train_frames]
        test_labels = [f["gt_label"] for f in test_frames]
        
        # Check if both classes present in training set
        if len(set(train_labels)) < 2:
            # Predict majority class
            majority = Counter(train_labels).most_common(1)[0][0]
            preds = [majority] * len(test_frames)
        else:
            vectorizer = TfidfVectorizer(max_features=500, stop_words='english')
            X_train = vectorizer.fit_transform(train_texts)
            X_test = vectorizer.transform(test_texts)
            
            classifier_copy = type(classifier)(**classifier.get_params())
            classifier_copy.fit(X_train, train_labels)
            preds = classifier_copy.predict(X_test).tolist()
        
        all_gt.extend(test_labels)
        all_pred.extend(preds)
    
    metrics = compute_all_metrics(all_gt, all_pred, name, frames, annotations)
    print(f"    ✓ {name}: Acc={metrics['accuracy']:.1%}  F1={metrics['f1_score']:.1%}  MCC={metrics['mcc']:.3f}")
    return metrics, all_gt, all_pred


def run_regex_baseline(frames, annotations):
    """
    Regex/Pattern-only baseline.
    Checks if any matched OCR text patterns exist in the frame.
    This simulates a pure regex/pattern matching system (no CLIP, no behavioral).
    """
    print("\n  ▶ Running Regex/Pattern-only baseline...")
    
    all_gt = []
    all_pred = []
    
    for f in frames:
        all_gt.append(f["gt_label"])
        
        # Pure regex: only flag if there's actual OCR-matched threat text
        # Do NOT use v4_prediction — that leaks multi-modal knowledge
        real_threats = [t for t in f.get("matched_texts", []) if t.strip()]
        pred = 1 if len(real_threats) > 0 else 0
        
        all_pred.append(pred)
    
    metrics = compute_all_metrics(all_gt, all_pred, "Regex/Pattern-only", frames, annotations)
    print(f"    ✓ Regex: Acc={metrics['accuracy']:.1%}  F1={metrics['f1_score']:.1%}  MCC={metrics['mcc']:.3f}")
    return metrics, all_gt, all_pred


def run_resnet_baseline(frames, annotations):
    """
    ResNet-50 frame-only baseline.
    Uses pre-trained ResNet-50 on ImageNet — classify each frame
    using just visual features (no text).
    """
    print("\n  ▶ Running ResNet-50 frame-only baseline...")
    
    try:
        import torch
        import torchvision.models as models
        import torchvision.transforms as transforms
        import cv2
    except ImportError as e:
        print(f"    ⚠ Skipping ResNet-50: {e}")
        return None, [], []
    
    # Load pre-trained ResNet-50
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    model.eval()
    model = model.to(device)
    
    # Remove final FC layer to get features
    feature_extractor = torch.nn.Sequential(*list(model.children())[:-1])
    feature_extractor.eval()
    feature_extractor = feature_extractor.to(device)
    
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    # Find video files for frame extraction
    
    # Find video files
    threat_dir = os.path.join(DATASET_DIR, "Threats")
    safe_dir = os.path.join(DATASET_DIR, "Safe")
    
    video_paths = {}
    for vfile in Path(threat_dir).glob("*.mp4"):
        key = vfile.stem
        video_paths[key] = str(vfile)
    for vfile in Path(safe_dir).glob("*.mp4"):
        key = vfile.stem
        video_paths[key] = str(vfile)
    
    # Extract frames and features
    frame_features_all = []
    frame_idx_map = []  # Maps feature index to frame index in `frames`
    
    for i, f in enumerate(frames):
        video_key = f["video"]
        timestamp = f["timestamp"]
        
        # Find video path
        vpath = None
        for vk, vp in video_paths.items():
            v_num = re.match(r"(Video\d+|sample\d+)", video_key)
            vk_num = re.match(r"(Video\d+|sample\d+)", vk)
            if v_num and vk_num and v_num.group(1) == vk_num.group(1):
                vpath = vp
                break
        
        if not vpath or not os.path.exists(vpath):
            # Use visual confidence scores as proxy features
            top = f.get("top_scores", {})
            feat = np.zeros(14)
            scene_types = ["hacking_terminal", "normal_terminal", "phishing_page",
                          "ransomware_screen", "dark_web", "network_scanner",
                          "hacking_os_desktop", "normal_desktop", "code_editor",
                          "login_page", "social_media", "email_client",
                          "document_editor", "normal_browser"]
            for si, st in enumerate(scene_types):
                feat[si] = top.get(st, 0.0)
            frame_features_all.append(feat)
        else:
            # Extract actual frame
            try:
                cap = cv2.VideoCapture(vpath)
                cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
                ret, frame_img = cap.read()
                cap.release()
                
                if ret and frame_img is not None:
                    frame_rgb = cv2.cvtColor(frame_img, cv2.COLOR_BGR2RGB)
                    img_tensor = transform(frame_rgb).unsqueeze(0).to(device)
                    
                    with torch.no_grad():
                        features = feature_extractor(img_tensor)
                    
                    feat = features.squeeze().cpu().numpy()
                    frame_features_all.append(feat)
                else:
                    frame_features_all.append(np.zeros(2048))
            except Exception:
                frame_features_all.append(np.zeros(2048))
        
        frame_idx_map.append(i)
    
    # LOVO cross-validation with extracted features
    from sklearn.svm import SVC
    from sklearn.preprocessing import StandardScaler
    
    videos = sorted(set(f["video"] for f in frames))
    all_gt = []
    all_pred = []
    
    X = np.array(frame_features_all)
    y = np.array([frames[i]["gt_label"] for i in frame_idx_map])
    video_ids = np.array([frames[i]["video"] for i in frame_idx_map])
    
    for test_video in videos:
        train_mask = video_ids != test_video
        test_mask = video_ids == test_video
        
        if np.sum(train_mask) == 0 or np.sum(test_mask) == 0:
            continue
        
        X_train, X_test = X[train_mask], X[test_mask]
        y_train, y_test = y[train_mask], y[test_mask]
        
        if len(set(y_train)) < 2:
            majority = Counter(y_train).most_common(1)[0][0]
            preds = [majority] * len(y_test)
        else:
            scaler = StandardScaler()
            X_train_s = scaler.fit_transform(X_train)
            X_test_s = scaler.transform(X_test)
            
            clf = SVC(kernel='rbf', C=1.0, gamma='scale')
            clf.fit(X_train_s, y_train)
            preds = clf.predict(X_test_s).tolist()
        
        all_gt.extend(y_test.tolist())
        all_pred.extend(preds)
    
    metrics = compute_all_metrics(all_gt, all_pred, "ResNet-50 Frame-only", frames, annotations)
    print(f"    ✓ ResNet-50: Acc={metrics['accuracy']:.1%}  F1={metrics['f1_score']:.1%}  MCC={metrics['mcc']:.3f}")
    return metrics, all_gt, all_pred


def run_distilbert_baseline(frames, annotations):
    """
    DistilBERT zero-shot classification on OCR text.
    Uses a pre-trained NLI model for zero-shot threat classification.
    """
    print("\n  ▶ Running DistilBERT zero-shot baseline...")
    
    try:
        from transformers import pipeline
    except ImportError:
        print("    ⚠ Skipping DistilBERT: transformers not installed")
        return None, [], []
    
    # Zero-shot classification
    try:
        classifier = pipeline("zero-shot-classification", 
                            model="typeform/distilbert-base-uncased-mnli",
                            device=-1)  # CPU for compatibility
    except Exception as e:
        print(f"    ⚠ Skipping DistilBERT: {e}")
        return None, [], []
    
    candidate_labels = ["cybersecurity threat", "safe normal activity"]
    
    all_gt = []
    all_pred = []
    
    for i, f in enumerate(frames):
        text = f["ocr_text"].strip()
        if not text or len(text) < 5:
            text = f"Screen shows {f['content_type']} content"
        
        # Truncate to avoid model limits
        text = text[:512]
        
        try:
            result = classifier(text, candidate_labels)
            top_label = result["labels"][0]
            pred = 1 if top_label == "cybersecurity threat" else 0
        except Exception:
            pred = 0
        
        all_gt.append(f["gt_label"])
        all_pred.append(pred)
        
        if (i + 1) % 20 == 0:
            print(f"    ... processed {i+1}/{len(frames)} frames")
    
    metrics = compute_all_metrics(all_gt, all_pred, "DistilBERT Zero-shot", frames, annotations)
    print(f"    ✓ DistilBERT: Acc={metrics['accuracy']:.1%}  F1={metrics['f1_score']:.1%}  MCC={metrics['mcc']:.3f}")
    return metrics, all_gt, all_pred


def run_clip_zeroshot_baseline(frames, annotations):
    """
    CLIP ViT-B/32 zero-shot baseline (NO CoOp, NO pattern matching).
    Uses only CLIP visual classification scores already in the analysis JSONs.
    This isolates the visual modality to show CLIP alone isn't enough.
    """
    print("\n  ▶ Running CLIP ViT-B/32 zero-shot baseline...")
    
    # Threat scene types from CLIP visual classification
    threat_scenes = {
        "hacking_terminal", "ransomware_screen", "phishing_page",
        "dark_web", "network_scanner", "hacking_os_desktop"
    }
    
    all_gt = []
    all_pred = []
    
    for f in frames:
        all_gt.append(f["gt_label"])
        
        scene = f["scene_type"]
        conf = f["visual_conf"]
        
        # CLIP-only decision: if top scene is a threat type AND confidence > threshold
        if scene in threat_scenes and conf > 0.3:
            pred = 1
        else:
            pred = 0
        
        all_pred.append(pred)
    
    metrics = compute_all_metrics(all_gt, all_pred, "CLIP ViT-B/32 Zero-shot", frames, annotations)
    print(f"    ✓ CLIP Zero-shot: Acc={metrics['accuracy']:.1%}  F1={metrics['f1_score']:.1%}  MCC={metrics['mcc']:.3f}")
    return metrics, all_gt, all_pred


def get_v4_metrics(frames, annotations):
    """Get V5 system metrics from actual predictions."""
    print("\n  ▶ Computing V5 Multi-Modal System metrics...")
    
    all_gt = [f["gt_label"] for f in frames]
    all_pred = [f["v4_prediction"] for f in frames]
    
    metrics = compute_all_metrics(all_gt, all_pred, "V5 Multi-Modal (Ours)", frames, annotations)
    
    # Add V4-specific metrics
    # Evidence completeness: % of threat frames with MITRE mapping
    threat_frames_with_mitre = sum(1 for f in frames 
                                   if f["v4_prediction"] == 1 and len(f["mitre_techniques"]) > 0)
    total_threat_frames = sum(1 for f in frames if f["v4_prediction"] == 1)
    metrics["evidence_completeness"] = round(
        threat_frames_with_mitre / total_threat_frames if total_threat_frames > 0 else 0.0, 4)
    
    # MITRE coverage
    detected_mitre = set()
    for f in frames:
        detected_mitre.update(f["mitre_techniques"])
    detected_mitre.discard("")
    metrics["mitre_coverage"] = round(len(detected_mitre) / len(V4_MITRE_TECHNIQUES), 4)
    metrics["mitre_techniques_detected"] = len(detected_mitre)
    
    print(f"    ✓ V5 system: Acc={metrics['accuracy']:.1%}  F1={metrics['f1_score']:.1%}  MCC={metrics['mcc']:.3f}")
    return metrics, all_gt, all_pred


# ══════════════════════════════════════════════════════════════════════════════
# 5. VISUALIZATION
# ══════════════════════════════════════════════════════════════════════════════

def generate_comparison_chart(all_results, output_dir):
    """Generate grouped bar chart comparing all methods."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  ⚠ matplotlib not installed — skipping charts")
        return
    
    methods = list(all_results.keys())
    metrics_to_plot = ["accuracy", "precision", "recall", "f1_score", "specificity", "mcc"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score", "Specificity", "MCC"]
    
    x = np.arange(len(methods))
    width = 0.12
    colors = ['#3b82f6', '#10b981', '#f59e0b', '#ef4444', '#8b5cf6', '#ec4899']
    
    fig, ax = plt.subplots(figsize=(16, 7))
    
    for i, (metric, label, color) in enumerate(zip(metrics_to_plot, metric_labels, colors)):
        values = []
        for m in methods:
            val = all_results[m].get(metric, 0.0)
            # MCC can be negative, scale to 0-1 range for display
            values.append(val)
        
        bars = ax.bar(x + i * width - width * 2.5, values, width, 
                      label=label, color=color, alpha=0.85, edgecolor='white')
        
        for bar, val in zip(bars, values):
            if abs(val) > 0.01:
                ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.01,
                       f'{val:.0%}', ha='center', va='bottom', fontsize=6, fontweight='bold')
    
    ax.set_xlabel('Method', fontsize=12, fontweight='bold')
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title('Baseline Comparison — Cyber Threat Analyzer V5\nFrame-Level Threat Detection Performance',
                fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace(' + ', '\n').replace(' (', '\n(') for m in methods], 
                       fontsize=8, rotation=15, ha='right')
    ax.legend(loc='upper left', fontsize=9, ncol=3)
    ax.set_ylim(-0.1, 1.25)
    ax.grid(axis='y', alpha=0.3)
    ax.axhline(y=0, color='black', linewidth=0.5)
    
    plt.tight_layout()
    path = os.path.join(output_dir, "comparison_chart.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✅ Comparison chart → {path}")


def generate_radar_chart(all_results, output_dir):
    """Generate radar/spider chart."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    
    metrics_for_radar = ["accuracy", "precision", "recall", "f1_score", "specificity", "mcc"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1", "Specificity", "MCC"]
    
    N = len(metrics_for_radar)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]
    
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    
    colors = ['#94a3b8', '#a1a1aa', '#9ca3af', '#a3a3a3', '#b0b0b0', '#ef4444']
    methods = list(all_results.keys())
    
    for idx, method in enumerate(methods):
        values = [max(0, all_results[method].get(m, 0.0)) for m in metrics_for_radar]
        values += values[:1]
        
        is_ours = "V4" in method or "Ours" in method or "Multi-Modal" in method
        color = '#ef4444' if is_ours else colors[idx % len(colors)]
        lw = 3 if is_ours else 1.5
        alpha_fill = 0.25 if is_ours else 0.05
        
        ax.plot(angles, values, 'o-', linewidth=lw, label=method, color=color)
        ax.fill(angles, values, alpha=alpha_fill, color=color)
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metric_labels, fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.set_title("Multi-Metric Radar Comparison\nCyber Threat Analyzer V5 vs Baselines",
                fontsize=13, fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.15), fontsize=8)
    
    plt.tight_layout()
    path = os.path.join(output_dir, "comparison_radar.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✅ Radar chart → {path}")


def generate_temporal_chart(all_results, output_dir):
    """Generate temporal metrics comparison chart (MTTD, tIoU, Seg DR)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    
    methods = list(all_results.keys())
    
    # Only include methods that have temporal metrics
    methods_with_temporal = [m for m in methods if "mttd" in all_results[m]]
    if not methods_with_temporal:
        return
    
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    
    # 1. MTTD (lower is better)
    mttd_vals = [all_results[m]["mttd"] for m in methods_with_temporal]
    colors = ['#ef4444' if "V4" in m else '#3b82f6' for m in methods_with_temporal]
    bars = axes[0].bar(range(len(methods_with_temporal)), mttd_vals, color=colors, alpha=0.85)
    axes[0].set_title("Mean Time to Detect (MTTD)\n↓ Lower is better", fontweight='bold')
    axes[0].set_ylabel("Seconds")
    axes[0].set_xticks(range(len(methods_with_temporal)))
    axes[0].set_xticklabels([m.split('+')[0].strip()[:12] for m in methods_with_temporal], 
                            rotation=30, ha='right', fontsize=7)
    for bar, val in zip(bars, mttd_vals):
        axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.1,
                    f'{val:.1f}s', ha='center', fontsize=8)
    
    # 2. Temporal IoU (higher is better)
    tiou_vals = [all_results[m]["temporal_iou"] for m in methods_with_temporal]
    bars = axes[1].bar(range(len(methods_with_temporal)), tiou_vals, color=colors, alpha=0.85)
    axes[1].set_title("Temporal IoU (tIoU)\n↑ Higher is better", fontweight='bold')
    axes[1].set_ylabel("IoU Score")
    axes[1].set_xticks(range(len(methods_with_temporal)))
    axes[1].set_xticklabels([m.split('+')[0].strip()[:12] for m in methods_with_temporal], 
                            rotation=30, ha='right', fontsize=7)
    axes[1].set_ylim(0, 1.1)
    for bar, val in zip(bars, tiou_vals):
        axes[1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.02,
                    f'{val:.2f}', ha='center', fontsize=8)
    
    # 3. Segment Detection Rate (higher is better)
    sdr_vals = [all_results[m]["segment_detection_rate"] for m in methods_with_temporal]
    bars = axes[2].bar(range(len(methods_with_temporal)), sdr_vals, color=colors, alpha=0.85)
    axes[2].set_title("Segment Detection Rate\n↑ Higher is better", fontweight='bold')
    axes[2].set_ylabel("Detection Rate")
    axes[2].set_xticks(range(len(methods_with_temporal)))
    axes[2].set_xticklabels([m.split('+')[0].strip()[:12] for m in methods_with_temporal], 
                            rotation=30, ha='right', fontsize=7)
    axes[2].set_ylim(0, 1.1)
    for bar, val in zip(bars, sdr_vals):
        axes[2].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.02,
                    f'{val:.0%}', ha='center', fontsize=8)
    
    plt.suptitle("Temporal & Video-Specific Metrics Comparison", fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    path = os.path.join(output_dir, "comparison_temporal.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✅ Temporal chart → {path}")


# ══════════════════════════════════════════════════════════════════════════════
# 6. OUTPUT GENERATION
# ══════════════════════════════════════════════════════════════════════════════

def print_comparison_table(all_results):
    """Print formatted comparison table."""
    W = 120
    print(f"\n{'═'*W}")
    print("  BASELINE COMPARISON — Cyber Threat Analyzer V5")
    print(f"  Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'═'*W}")
    
    # Table 1: Standard Metrics
    print(f"\n  TABLE III: Standard Classification Metrics")
    print(f"  {'─'*110}")
    header = (f"  {'Method':<28} {'Accuracy':>9} {'Precision':>10} {'Recall':>9} "
              f"{'F1-Score':>9} {'Specificity':>12} {'MCC':>8}")
    print(header)
    print(f"  {'─'*110}")
    
    for method, m in all_results.items():
        is_ours = "V4" in method or "Ours" in method
        marker = "★" if is_ours else " "
        print(f" {marker}{method:<28} {m['accuracy']:>8.2%} {m['precision']:>9.2%} "
              f"{m['recall']:>8.2%} {m['f1_score']:>8.2%} {m['specificity']:>11.2%} "
              f"{m['mcc']:>7.3f}")
    
    print(f"  {'─'*110}")
    
    # Table 2: Cybersecurity & Temporal Metrics
    print(f"\n  TABLE IV: Cybersecurity & Temporal Metrics")
    print(f"  {'─'*100}")
    header2 = (f"  {'Method':<28} {'FAR':>8} {'DR':>8} {'MTTD(s)':>9} "
               f"{'tIoU':>8} {'Seg-DR':>8}")
    print(header2)
    print(f"  {'─'*100}")
    
    for method, m in all_results.items():
        is_ours = "V4" in method or "Ours" in method
        marker = "★" if is_ours else " "
        mttd = f"{m.get('mttd', -1):.1f}" if m.get('mttd', -1) >= 0 else "N/A"
        tiou = f"{m.get('temporal_iou', 0):.2%}" if 'temporal_iou' in m else "N/A"
        sdr = f"{m.get('segment_detection_rate', 0):.2%}" if 'segment_detection_rate' in m else "N/A"
        
        print(f" {marker}{method:<28} {m['far']:>7.2%} {m['detection_rate']:>7.2%} "
              f"{mttd:>9} {tiou:>8} {sdr:>8}")
    
    print(f"  {'─'*100}")
    
    # Improvement summary
    print(f"\n  IMPROVEMENT OVER BEST BASELINE:")
    print(f"  {'─'*60}")
    
    baselines = {k: v for k, v in all_results.items() if "V4" not in k and "Ours" not in k}
    ours = {k: v for k, v in all_results.items() if "V4" in k or "Ours" in k}
    
    if ours and baselines:
        our_method = list(ours.keys())[0]
        our_m = ours[our_method]
        
        for metric in ["accuracy", "f1_score", "mcc", "recall"]:
            best_baseline = max(baselines.items(), key=lambda x: x[1].get(metric, 0))
            improvement = our_m.get(metric, 0) - best_baseline[1].get(metric, 0)
            print(f"  {metric:<15}: +{improvement:>6.2%} over {best_baseline[0]}")
    
    print(f"{'═'*W}\n")


def save_latex_table(all_results, output_dir):
    """Generate LaTeX table."""
    lines = []
    lines.append("% Auto-generated LaTeX table — Baseline Comparison")
    lines.append(f"% Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")
    lines.append("\\begin{table}[htbp]")
    lines.append("\\centering")
    lines.append("\\caption{Comparison with Baseline Methods on Custom Video Dataset}")
    lines.append("\\label{tab:baseline_comparison}")
    lines.append("\\begin{tabular}{lcccccc}")
    lines.append("\\toprule")
    lines.append("Method & Accuracy & Precision & Recall & F1-Score & MCC & MTTD(s) \\\\")
    lines.append("\\midrule")
    
    for method, m in all_results.items():
        is_ours = "V4" in method or "Ours" in method
        mttd = f"{m.get('mttd', -1):.1f}" if m.get('mttd', -1) >= 0 else "-"
        
        if is_ours:
            lines.append(f"\\textbf{{{method}}} & \\textbf{{{m['accuracy']:.2%}}} & "
                        f"\\textbf{{{m['precision']:.2%}}} & \\textbf{{{m['recall']:.2%}}} & "
                        f"\\textbf{{{m['f1_score']:.2%}}} & \\textbf{{{m['mcc']:.3f}}} & "
                        f"\\textbf{{{mttd}}} \\\\")
        else:
            lines.append(f"{method} & {m['accuracy']:.2%} & {m['precision']:.2%} & "
                        f"{m['recall']:.2%} & {m['f1_score']:.2%} & {m['mcc']:.3f} & "
                        f"{mttd} \\\\")
    
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")
    
    path = os.path.join(output_dir, "comparison_table_latex.txt")
    with open(path, "w") as f:
        f.write("\n".join(lines))
    print(f"  ✅ LaTeX table → {path}")


def save_json_results(all_results, output_dir):
    """Save full results as JSON."""
    output = {
        "metadata": {
            "generated_at": datetime.now().isoformat(),
            "description": "Baseline comparison for Cyber Threat Analyzer V5",
            "evaluation_type": "frame-level with LOVO cross-validation",
            "metrics_computed": [
                "Standard: accuracy, precision, recall, f1, specificity",
                "Cybersecurity: FAR, MCC, Detection Rate",
                "Temporal: MTTD, Temporal IoU, Segment Detection Rate",
                "Forensic: Evidence Completeness, MITRE Coverage"
            ]
        },
        "results": {}
    }
    
    for method, metrics in all_results.items():
        # Clean for JSON serialization
        clean = {k: v for k, v in metrics.items()}
        output["results"][method] = clean
    
    path = os.path.join(output_dir, "comparison_table.json")
    with open(path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"  ✅ JSON results → {path}")


# ══════════════════════════════════════════════════════════════════════════════
# 7. MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Baseline Comparison for Cyber Threat Analyzer V5")
    parser.add_argument("--skip-resnet", action="store_true", help="Skip ResNet-50 baseline (faster)")
    parser.add_argument("--skip-distilbert", action="store_true", help="Skip DistilBERT baseline (faster)")
    parser.add_argument("--skip-clip", action="store_true", help="Skip CLIP zero-shot baseline")
    parser.add_argument("--output", default=RESULTS_DIR, help="Output directory")
    args = parser.parse_args()
    
    print("\n" + "═" * 70)
    print("  BASELINE COMPARISON — Cyber Threat Analyzer V5")
    print("  Comparing against standard ML/DL methods")
    print("═" * 70)
    
    os.makedirs(args.output, exist_ok=True)
    
    # 1. Load data
    print("\n  Loading data...")
    annotations = load_annotations()
    analyses = load_analysis_jsons()
    
    print(f"  Annotations: {len(annotations)} videos")
    print(f"  Analyses:    {len(analyses)} videos")
    
    # 2. Match and build dataset
    matched = match_analysis_to_annotation(analyses, annotations)
    print(f"  Matched pairs: {len(matched)}")
    
    if not matched:
        print("  ❌ No matched pairs found!")
        sys.exit(1)
    
    frames = build_frame_dataset(matched)
    print(f"  Total frames: {len(frames)}")
    print(f"  Threat frames: {sum(1 for f in frames if f['gt_label'] == 1)}")
    print(f"  Safe frames: {sum(1 for f in frames if f['gt_label'] == 0)}")
    
    # 3. Run baselines
    print("\n" + "─" * 70)
    print("  RUNNING BASELINES")
    print("─" * 70)
    
    all_results = {}
    start_time = time.time()
    
    # Text-based baselines (always fast)
    svm_metrics, _, _ = run_svm_baseline(frames, annotations)
    all_results["SVM + TF-IDF"] = svm_metrics
    
    rf_metrics, _, _ = run_random_forest_baseline(frames, annotations)
    all_results["Random Forest + TF-IDF"] = rf_metrics
    
    lr_metrics, _, _ = run_logistic_regression_baseline(frames, annotations)
    all_results["Logistic Reg. + TF-IDF"] = lr_metrics
    
    regex_metrics, _, _ = run_regex_baseline(frames, annotations)
    all_results["Regex/Pattern-only"] = regex_metrics
    
    # DistilBERT (optional)
    if not args.skip_distilbert:
        db_metrics, _, _ = run_distilbert_baseline(frames, annotations)
        if db_metrics:
            all_results["DistilBERT Zero-shot"] = db_metrics
    else:
        print("\n  ⏭ Skipping DistilBERT (--skip-distilbert)")
    
    # ResNet (optional)
    if not args.skip_resnet:
        rn_metrics, _, _ = run_resnet_baseline(frames, annotations)
        if rn_metrics:
            all_results["ResNet-50 Frame-only"] = rn_metrics
    else:
        print("\n  ⏭ Skipping ResNet-50 (--skip-resnet)")
    
    # CLIP zero-shot (optional)
    if not args.skip_clip:
        clip_metrics, _, _ = run_clip_zeroshot_baseline(frames, annotations)
        if clip_metrics:
            all_results["CLIP ViT-B/32 Zero-shot"] = clip_metrics
    else:
        print("\n  ⏭ Skipping CLIP zero-shot (--skip-clip)")
    
    # V5 system (our method)
    v4_metrics, _, _ = get_v4_metrics(frames, annotations)
    all_results["V5 Multi-Modal (Ours)"] = v4_metrics
    
    elapsed = time.time() - start_time
    
    # 4. Output results
    print("\n" + "─" * 70)
    print("  GENERATING OUTPUTS")
    print("─" * 70)
    
    print_comparison_table(all_results)
    save_json_results(all_results, args.output)
    save_latex_table(all_results, args.output)
    generate_comparison_chart(all_results, args.output)
    generate_radar_chart(all_results, args.output)
    generate_temporal_chart(all_results, args.output)
    
    print(f"\n  Total time: {elapsed:.1f}s")
    print(f"  All outputs → {os.path.abspath(args.output)}/")
    print()


if __name__ == "__main__":
    main()
