"""
Phishing Screenshot Benchmark — Approach 2
============================================
Evaluates the V4 Multi-Modal system against baselines on a PUBLIC
phishing screenshot dataset to demonstrate external validity.

Expected dataset structure (after downloading):
    Dataset/PhishingBenchmark/
        Phishing/          ← phishing screenshot images (.png/.jpg)
        Legitimate/        ← legitimate website screenshots (.png/.jpg)

Dataset sources (download ONE):
    1. Kaggle: "Phishing Site URLs" screenshots
    2. PhishIntention dataset
    3. Create your own: Download from PhishTank + Alexa top sites

Usage:
    python phishing_benchmark.py --data-dir Dataset/PhishingBenchmark
    python phishing_benchmark.py --data-dir Dataset/PhishingBenchmark --max-images 500
    python phishing_benchmark.py --data-dir Dataset/PhishingBenchmark --skip-resnet

Outputs (in results/phishing_benchmark/):
    - phishing_comparison_table.json
    - phishing_comparison_chart.png
    - phishing_comparison_latex.txt
"""

import os
import sys
import json
import re
import time
import warnings
import argparse
import random
import numpy as np
from collections import defaultdict
from datetime import datetime
from pathlib import Path

warnings.filterwarnings("ignore")

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))

RESULTS_DIR = os.path.join("results", "phishing_benchmark")


# ══════════════════════════════════════════════════════════════════════════════
# 1. DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════

def load_phishing_dataset(data_dir, max_images=None, seed=42):
    """
    Load phishing/legitimate image paths and labels.
    
    Expected structure:
        data_dir/
            Phishing/  (or phishing/)
            Legitimate/ (or legitimate/ or Safe/ or safe/)
    """
    data_path = Path(data_dir)
    
    # Find phishing directory (case-insensitive)
    phish_dir = None
    legit_dir = None
    
    for d in data_path.iterdir():
        if not d.is_dir():
            continue
        name_lower = d.name.lower()
        if name_lower in ("phishing", "phish", "malicious", "threats", "threat", "positive"):
            phish_dir = d
        elif name_lower in ("legitimate", "legit", "safe", "benign", "normal", "negative"):
            legit_dir = d
    
    if not phish_dir:
        print(f"  ❌ No 'Phishing' directory found in {data_dir}")
        print(f"  Expected: {data_dir}/Phishing/ or similar")
        sys.exit(1)
    if not legit_dir:
        print(f"  ❌ No 'Legitimate' directory found in {data_dir}")
        print(f"  Expected: {data_dir}/Legitimate/ or similar")
        sys.exit(1)
    
    extensions = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    
    phish_images = [p for p in phish_dir.rglob("*") if p.suffix.lower() in extensions]
    legit_images = [p for p in legit_dir.rglob("*") if p.suffix.lower() in extensions]
    
    print(f"  Found: {len(phish_images)} phishing, {len(legit_images)} legitimate")
    
    # Build dataset
    dataset = []
    for img_path in phish_images:
        dataset.append({"path": str(img_path), "label": 1, "class": "phishing"})
    for img_path in legit_images:
        dataset.append({"path": str(img_path), "label": 0, "class": "legitimate"})
    
    # Shuffle and limit
    random.seed(seed)
    random.shuffle(dataset)
    
    if max_images and len(dataset) > max_images:
        # Stratified sampling
        phish = [d for d in dataset if d["label"] == 1]
        legit = [d for d in dataset if d["label"] == 0]
        n_per_class = max_images // 2
        dataset = phish[:n_per_class] + legit[:n_per_class]
        random.shuffle(dataset)
        print(f"  Limited to: {len(dataset)} images ({n_per_class} per class)")
    
    return dataset


def extract_ocr_text(image_path):
    """Extract text from image using EasyOCR or fallback to basic approach."""
    try:
        import easyocr
        reader = easyocr.Reader(["en"], gpu=False, verbose=False)
        results = reader.readtext(image_path)
        text = " ".join([r[1] for r in results])
        return text
    except ImportError:
        pass
    
    # Fallback: use pytesseract if available
    try:
        import pytesseract
        from PIL import Image
        img = Image.open(image_path)
        text = pytesseract.image_to_string(img)
        return text
    except ImportError:
        pass
    
    # Last resort: return filename-based text
    return os.path.basename(image_path)


# ══════════════════════════════════════════════════════════════════════════════
# 2. METRICS COMPUTATION
# ══════════════════════════════════════════════════════════════════════════════

def compute_metrics(y_true, y_pred, method_name=""):
    """Compute all classification metrics."""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    
    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    far = fp / (fp + tn) if (fp + tn) > 0 else 0
    
    # MCC
    denom = np.sqrt(float((tp+fp) * (tp+fn) * (tn+fp) * (tn+fn)))
    mcc = (tp * tn - fp * fn) / denom if denom > 0 else 0
    
    return {
        "method": method_name,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "specificity": round(specificity, 4),
        "far": round(far, 4),
        "mcc": round(mcc, 4),
        "detection_rate": round(recall, 4),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "total": total,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 3. BASELINE METHODS
# ══════════════════════════════════════════════════════════════════════════════

def run_svm_tfidf(texts, labels, test_size=0.2, seed=42):
    """SVM + TF-IDF text classifier."""
    print("\n  ▶ Running SVM + TF-IDF baseline...")
    from sklearn.svm import LinearSVC
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.model_selection import StratifiedKFold
    
    tfidf = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), min_df=2)
    X = tfidf.fit_transform(texts)
    y = np.array(labels)
    
    # 5-fold cross-validation
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    all_gt, all_pred = [], []
    
    for train_idx, test_idx in skf.split(X, y):
        clf = LinearSVC(max_iter=5000, random_state=seed)
        clf.fit(X[train_idx], y[train_idx])
        preds = clf.predict(X[test_idx])
        all_gt.extend(y[test_idx])
        all_pred.extend(preds)
    
    metrics = compute_metrics(all_gt, all_pred, "SVM + TF-IDF")
    print(f"    ✓ SVM: Acc={metrics['accuracy']:.1%}  F1={metrics['f1_score']:.1%}  MCC={metrics['mcc']:.3f}")
    return metrics


def run_random_forest_tfidf(texts, labels, seed=42):
    """Random Forest + TF-IDF text classifier."""
    print("\n  ▶ Running Random Forest + TF-IDF baseline...")
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.model_selection import StratifiedKFold
    
    tfidf = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), min_df=2)
    X = tfidf.fit_transform(texts)
    y = np.array(labels)
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    all_gt, all_pred = [], []
    
    for train_idx, test_idx in skf.split(X, y):
        clf = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)
        clf.fit(X[train_idx].toarray(), y[train_idx])
        preds = clf.predict(X[test_idx].toarray())
        all_gt.extend(y[test_idx])
        all_pred.extend(preds)
    
    metrics = compute_metrics(all_gt, all_pred, "Random Forest + TF-IDF")
    print(f"    ✓ RF: Acc={metrics['accuracy']:.1%}  F1={metrics['f1_score']:.1%}  MCC={metrics['mcc']:.3f}")
    return metrics


def run_resnet50(dataset, seed=42):
    """ResNet-50 frame-only visual classifier."""
    print("\n  ▶ Running ResNet-50 baseline...")
    
    try:
        import torch
        import torchvision.models as models
        import torchvision.transforms as transforms
        from PIL import Image
    except ImportError:
        print("    ⚠ Skipping ResNet-50: torch/torchvision not installed")
        return None
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load pre-trained ResNet-50, remove classification head
    resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    resnet.eval()
    # Feature extractor (remove last FC layer)
    feature_extractor = torch.nn.Sequential(*list(resnet.children())[:-1])
    feature_extractor = feature_extractor.to(device)
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    # Extract features for all images
    print("    Extracting ResNet-50 features...")
    features = []
    labels = []
    
    for i, item in enumerate(dataset):
        try:
            img = Image.open(item["path"]).convert("RGB")
            img_tensor = transform(img).unsqueeze(0).to(device)
            with torch.no_grad():
                feat = feature_extractor(img_tensor).squeeze().cpu().numpy()
            features.append(feat)
            labels.append(item["label"])
        except Exception:
            continue
        
        if (i + 1) % 200 == 0:
            print(f"    ... extracted {i+1}/{len(dataset)}")
    
    features = np.array(features)
    labels = np.array(labels)
    
    # SVM on top of ResNet features (5-fold CV)
    from sklearn.svm import LinearSVC
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import StratifiedKFold
    
    scaler = StandardScaler()
    X = scaler.fit_transform(features)
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    all_gt, all_pred = [], []
    
    for train_idx, test_idx in skf.split(X, labels):
        clf = LinearSVC(max_iter=5000, random_state=seed)
        clf.fit(X[train_idx], labels[train_idx])
        preds = clf.predict(X[test_idx])
        all_gt.extend(labels[test_idx])
        all_pred.extend(preds)
    
    metrics = compute_metrics(all_gt, all_pred, "ResNet-50 + SVM")
    print(f"    ✓ ResNet-50: Acc={metrics['accuracy']:.1%}  F1={metrics['f1_score']:.1%}  MCC={metrics['mcc']:.3f}")
    return metrics


def run_clip_zeroshot(dataset):
    """CLIP ViT-B/32 zero-shot classification (no training)."""
    print("\n  ▶ Running CLIP ViT-B/32 zero-shot baseline...")
    
    try:
        import torch
        from PIL import Image
        from transformers import CLIPProcessor, CLIPModel
    except ImportError:
        print("    ⚠ Skipping CLIP: transformers not installed")
        return None
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    model.eval()
    
    # Zero-shot labels
    labels_text = [
        "a screenshot of a legitimate website",
        "a screenshot of a phishing website trying to steal passwords",
    ]
    
    all_gt = []
    all_pred = []
    
    for i, item in enumerate(dataset):
        try:
            img = Image.open(item["path"]).convert("RGB")
            inputs = processor(text=labels_text, images=img, return_tensors="pt", padding=True)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = model(**inputs)
                probs = outputs.logits_per_image.softmax(dim=1)[0]
            
            # probs[0] = legitimate, probs[1] = phishing
            pred = 1 if probs[1] > probs[0] else 0
            all_gt.append(item["label"])
            all_pred.append(pred)
        except Exception:
            continue
        
        if (i + 1) % 200 == 0:
            print(f"    ... processed {i+1}/{len(dataset)}")
    
    metrics = compute_metrics(all_gt, all_pred, "CLIP ViT-B/32 Zero-shot")
    print(f"    ✓ CLIP ZS: Acc={metrics['accuracy']:.1%}  F1={metrics['f1_score']:.1%}  MCC={metrics['mcc']:.3f}")
    return metrics


def run_v4_multimodal(dataset):
    """
    V4 Multi-Modal system — OCR Pattern Matching + CLIP (our method).
    Processes each image through the V4 pipeline:
    1. OCR → pattern matching
    2. CLIP ViT-B/32 visual classification (with CoOp prompts)
    3. Fusion of both scores
    """
    print("\n  ▶ Running V4 Multi-Modal (Ours)...")
    
    try:
        from modules.clip_visual_classifier import CLIPVisualClassifier
        from modules.ocr_threat_detector import OCRThreatDetector
    except ImportError as e:
        print(f"    ⚠ Could not import V4 modules: {e}")
        print("    Falling back to CLIP + regex pattern matching")
        return run_v4_fallback(dataset)
    
    # Initialize V4 components
    clip_classifier = CLIPVisualClassifier(use_gpu=True, use_coop=True)
    ocr_detector = OCRThreatDetector()
    
    all_gt = []
    all_pred = []
    
    for i, item in enumerate(dataset):
        try:
            import cv2
            frame = cv2.imread(item["path"])
            if frame is None:
                continue
            
            # 1. OCR threat detection
            ocr_result = ocr_detector.detect_threats(frame)
            ocr_threats = ocr_result.get("threats", [])
            ocr_score = min(1.0, len(ocr_threats) * 0.3)  # Scale by number of threats
            
            # Check severity
            for t in ocr_threats:
                if t.get("severity", "info") in ("critical", "high"):
                    ocr_score = max(ocr_score, 0.8)
                elif t.get("severity", "info") == "medium":
                    ocr_score = max(ocr_score, 0.5)
            
            # 2. CLIP visual classification
            vis_result = clip_classifier.classify_frame(frame)
            scene_type = vis_result.get("scene_type", "unknown")
            vis_conf = vis_result.get("confidence", 0.0)
            
            threat_scenes = {
                "hacking_terminal", "ransomware_screen", "phishing_page",
                "dark_web", "network_scanner", "hacking_os_desktop"
            }
            visual_score = vis_conf if scene_type in threat_scenes else (1.0 - vis_conf)
            
            # 3. Multi-modal fusion (Dempster-Shafer style)
            fused_score = 1.0 - (1.0 - ocr_score) * (1.0 - visual_score)
            
            pred = 1 if fused_score > 0.4 else 0
            all_gt.append(item["label"])
            all_pred.append(pred)
            
        except Exception as e:
            continue
        
        if (i + 1) % 100 == 0:
            print(f"    ... processed {i+1}/{len(dataset)}")
    
    metrics = compute_metrics(all_gt, all_pred, "V4 Multi-Modal (Ours)")
    print(f"    ✓ V4: Acc={metrics['accuracy']:.1%}  F1={metrics['f1_score']:.1%}  MCC={metrics['mcc']:.3f}")
    return metrics


def run_v4_fallback(dataset):
    """Fallback V4 if modules can't be imported directly."""
    print("    Using fallback mode (manual CLIP + regex)...")
    
    try:
        import torch
        import cv2
        from PIL import Image
        from transformers import CLIPProcessor, CLIPModel
    except ImportError as e:
        print(f"    ⚠ Cannot run V4 fallback: {e}")
        return None
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    model.eval()
    
    # V4-style threat categories
    threat_prompts = [
        "a screenshot of a phishing website",
        "a screenshot of a hacking terminal",
        "a screenshot of a ransomware attack",
        "a screenshot of a malware infection",
        "a screenshot of credential theft",
    ]
    safe_prompts = [
        "a screenshot of a normal website",
        "a screenshot of a normal desktop",
        "a screenshot of a normal email",
    ]
    all_prompts = threat_prompts + safe_prompts
    
    # Threat pattern keywords for OCR
    threat_patterns = [
        r"(?i)(password|passwd|login|sign.?in|credential)",
        r"(?i)(verify.*account|confirm.*identity|suspended.*account)",
        r"(?i)(urgent|immediately|within.*hours|action.*required)",
        r"(?i)(click.*here|click.*below|click.*link)",
        r"(?i)(paypal|netflix|amazon|apple|microsoft|google).*(?:login|verify|confirm)",
        r"(?i)(bank|credit.?card|ssn|social.?security)",
        r"(?i)(update.*payment|billing.*info|payment.*failed)",
    ]
    
    all_gt = []
    all_pred = []
    
    for i, item in enumerate(dataset):
        try:
            img = Image.open(item["path"]).convert("RGB")
            
            # CLIP classification
            inputs = processor(text=all_prompts, images=img, return_tensors="pt", padding=True)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = model(**inputs)
                probs = outputs.logits_per_image.softmax(dim=1)[0].cpu().numpy()
            
            threat_max = float(np.max(probs[:len(threat_prompts)]))
            safe_max = float(np.max(probs[len(threat_prompts):]))
            visual_score = threat_max / (threat_max + safe_max) if (threat_max + safe_max) > 0 else 0
            
            # OCR pattern matching (extract text via filename or basic OCR)
            ocr_text = extract_ocr_text(item["path"])
            pattern_hits = sum(1 for p in threat_patterns if re.search(p, ocr_text))
            ocr_score = min(1.0, pattern_hits * 0.25)
            
            # Fusion
            fused_score = 1.0 - (1.0 - ocr_score) * (1.0 - visual_score)
            pred = 1 if fused_score > 0.45 else 0
            
            all_gt.append(item["label"])
            all_pred.append(pred)
        except Exception:
            continue
        
        if (i + 1) % 100 == 0:
            print(f"    ... processed {i+1}/{len(dataset)}")
    
    metrics = compute_metrics(all_gt, all_pred, "V4 Multi-Modal (Ours)")
    print(f"    ✓ V4 (fallback): Acc={metrics['accuracy']:.1%}  F1={metrics['f1_score']:.1%}  MCC={metrics['mcc']:.3f}")
    return metrics


# ══════════════════════════════════════════════════════════════════════════════
# 4. VISUALIZATION
# ══════════════════════════════════════════════════════════════════════════════

def generate_charts(all_results, output_dir):
    """Generate comparison charts."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  ⚠ matplotlib not installed, skipping charts")
        return
    
    methods = list(all_results.keys())
    metrics_to_plot = ["accuracy", "precision", "recall", "f1_score", "mcc"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score", "MCC"]
    
    fig, ax = plt.subplots(figsize=(14, 7))
    x = np.arange(len(methods))
    width = 0.15
    colors = ['#3b82f6', '#10b981', '#f59e0b', '#ef4444', '#8b5cf6']
    
    for i, (metric, label, color) in enumerate(zip(metrics_to_plot, metric_labels, colors)):
        values = [all_results[m].get(metric, 0) for m in methods]
        bars = ax.bar(x + i * width - width * 2, values, width,
                      label=label, color=color, alpha=0.85, edgecolor='white')
        for bar, val in zip(bars, values):
            if abs(val) > 0.01:
                ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.01,
                       f'{val:.0%}', ha='center', va='bottom', fontsize=6, fontweight='bold')
    
    ax.set_xlabel('Method', fontsize=12, fontweight='bold')
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title('Phishing Screenshot Dataset — Baseline Comparison\nV4 Multi-Modal vs Single-Modality Methods',
                fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace(' + ', '\n') for m in methods], fontsize=9, rotation=15, ha='right')
    ax.legend(loc='upper left', fontsize=9, ncol=5)
    ax.set_ylim(-0.1, 1.3)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    path = os.path.join(output_dir, "phishing_comparison_chart.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✅ Chart → {path}")


def save_results(all_results, output_dir):
    """Save JSON + LaTeX results."""
    # JSON
    output = {
        "metadata": {
            "generated_at": datetime.now().isoformat(),
            "description": "Phishing screenshot benchmark — V4 vs baselines",
            "evaluation_type": "5-fold stratified cross-validation",
        },
        "results": all_results
    }
    path = os.path.join(output_dir, "phishing_comparison_table.json")
    with open(path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"  ✅ JSON → {path}")
    
    # LaTeX
    lines = [
        "% Auto-generated LaTeX table — Phishing Benchmark",
        f"% Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Comparison on Phishing Screenshot Dataset}",
        "\\label{tab:phishing_benchmark}",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "Method & Accuracy & Precision & Recall & F1-Score & MCC \\\\",
        "\\midrule",
    ]
    for method, m in all_results.items():
        is_ours = "V4" in method or "Ours" in method
        if is_ours:
            lines.append(f"\\textbf{{{method}}} & \\textbf{{{m['accuracy']:.2%}}} & "
                        f"\\textbf{{{m['precision']:.2%}}} & \\textbf{{{m['recall']:.2%}}} & "
                        f"\\textbf{{{m['f1_score']:.2%}}} & \\textbf{{{m['mcc']:.3f}}} \\\\")
        else:
            lines.append(f"{method} & {m['accuracy']:.2%} & {m['precision']:.2%} & "
                        f"{m['recall']:.2%} & {m['f1_score']:.2%} & {m['mcc']:.3f} \\\\")
    
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    
    path = os.path.join(output_dir, "phishing_comparison_latex.txt")
    with open(path, "w") as f:
        f.write("\n".join(lines))
    print(f"  ✅ LaTeX → {path}")


def print_table(all_results):
    """Print formatted comparison table."""
    W = 100
    print(f"\n{'═'*W}")
    print("  PHISHING BENCHMARK — V4 Multi-Modal vs Baselines")
    print(f"  Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'═'*W}")
    print(f"\n  {'Method':<28} {'Accuracy':>9} {'Precision':>10} {'Recall':>9} "
          f"{'F1-Score':>9} {'MCC':>8}")
    print(f"  {'─'*90}")
    
    for method, m in all_results.items():
        is_ours = "V4" in method or "Ours" in method
        marker = "★" if is_ours else " "
        print(f" {marker}{method:<28} {m['accuracy']:>8.2%} {m['precision']:>9.2%} "
              f"{m['recall']:>8.2%} {m['f1_score']:>8.2%} {m['mcc']:>7.3f}")
    
    print(f"  {'─'*90}")
    print(f"{'═'*W}\n")


# ══════════════════════════════════════════════════════════════════════════════
# 5. MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Phishing Screenshot Benchmark")
    parser.add_argument("--data-dir", required=True, help="Path to phishing dataset")
    parser.add_argument("--max-images", type=int, default=None, help="Max images to process")
    parser.add_argument("--skip-resnet", action="store_true", help="Skip ResNet-50")
    parser.add_argument("--skip-clip", action="store_true", help="Skip CLIP zero-shot")
    parser.add_argument("--skip-v4", action="store_true", help="Skip V4 system")
    parser.add_argument("--output", default=RESULTS_DIR, help="Output directory")
    args = parser.parse_args()
    
    print("\n" + "═" * 70)
    print("  PHISHING SCREENSHOT BENCHMARK")
    print("  V4 Multi-Modal vs Single-Modality Baselines")
    print("═" * 70)
    
    os.makedirs(args.output, exist_ok=True)
    
    # Load dataset
    print("\n  Loading dataset...")
    dataset = load_phishing_dataset(args.data_dir, max_images=args.max_images)
    print(f"  Total: {len(dataset)} images")
    
    # Extract OCR text for text-based baselines
    print("\n  Extracting OCR text from images...")
    texts = []
    labels = []
    for i, item in enumerate(dataset):
        text = extract_ocr_text(item["path"])
        texts.append(text)
        labels.append(item["label"])
        if (i + 1) % 200 == 0:
            print(f"    ... {i+1}/{len(dataset)}")
    
    # Run baselines
    print("\n" + "─" * 70)
    print("  RUNNING BASELINES")
    print("─" * 70)
    
    all_results = {}
    start_time = time.time()
    
    # Text-based baselines
    all_results["SVM + TF-IDF"] = run_svm_tfidf(texts, labels)
    all_results["Random Forest + TF-IDF"] = run_random_forest_tfidf(texts, labels)
    
    # ResNet-50
    if not args.skip_resnet:
        rn = run_resnet50(dataset)
        if rn:
            all_results["ResNet-50 + SVM"] = rn
    
    # CLIP zero-shot
    if not args.skip_clip:
        clip = run_clip_zeroshot(dataset)
        if clip:
            all_results["CLIP ViT-B/32 Zero-shot"] = clip
    
    # V4 multi-modal (ours)
    if not args.skip_v4:
        v4 = run_v4_multimodal(dataset)
        if v4:
            all_results["V4 Multi-Modal (Ours)"] = v4
    
    elapsed = time.time() - start_time
    
    # Output
    print("\n" + "─" * 70)
    print("  GENERATING OUTPUTS")
    print("─" * 70)
    
    print_table(all_results)
    save_results(all_results, args.output)
    generate_charts(all_results, args.output)
    
    print(f"\n  Total time: {elapsed:.1f}s")
    print(f"  All outputs → {os.path.abspath(args.output)}/")
    print()


if __name__ == "__main__":
    main()
