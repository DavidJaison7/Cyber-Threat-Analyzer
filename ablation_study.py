"""
Ablation Study for Cyber Threat Analyzer V4
=============================================

Systematically enables/disables modalities to measure individual
contributions to video-level threat classification accuracy.

Ground Truth:
    - Videos in Dataset/Threats/ -> label = 1 (threat)
    - Videos in Dataset/Safe/   -> label = 0 (safe)

Prediction:
    - System output risk_level in {CRITICAL, HIGH, MEDIUM} -> predicted = 1
    - System output risk_level in {LOW, SAFE}               -> predicted = 0

Configurations tested:
    1. ocr_only              — OCR + pattern matching baseline
    2. ocr_clip              — + CLIP visual classification
    3. ocr_behavioral        — + Behavioral sequence analysis
    4. ocr_clip_behavioral   — All modalities, no fusion

Usage:
    python ablation_study.py                              # Full run (all 25 videos, 4 configs)
    python ablation_study.py --max-videos 2               # Quick test (2 per class)
    python ablation_study.py --configs ocr_only ocr_clip  # Specific configs only
    python ablation_study.py --gpu                        # Enable GPU
"""

import os
import sys
import json
import time
import logging
import argparse
from datetime import datetime
from pathlib import Path

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))

from main import CyberThreatAnalyzerV4, AnalysisConfig, CaptionStyle

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("ablation_study")


# =============================================================================
# Ablation Configurations
# =============================================================================

ABLATION_CONFIGS = {
    "ocr_only": {
        "use_clip": False,
        "use_behavioral": False,
        "use_fusion": False,
        "description": "OCR + Pattern Matching (baseline)"
    },
    "ocr_clip": {
        "use_clip": True,
        "use_behavioral": False,
        "use_fusion": False,
        "description": "OCR + CLIP Visual Classification"
    },
    "ocr_behavioral": {
        "use_clip": False,
        "use_behavioral": True,
        "use_fusion": False,
        "description": "OCR + Behavioral Sequence Analysis"
    },
    "ocr_clip_behavioral": {
        "use_clip": True,
        "use_behavioral": True,
        "use_fusion": False,
        "description": "OCR + CLIP + Behavioral (no fusion)"
    },
}


# =============================================================================
# Dataset Loader
# =============================================================================

def load_dataset(dataset_dir: str, max_videos: int = None):
    """
    Load video paths with ground truth labels from folder structure.
    
    Args:
        dataset_dir: Path to Dataset/ folder with Threats/ and Safe/ subfolders
        max_videos: Max videos per class (None = all)
    
    Returns:
        List of {"path": str, "label": int, "label_name": str, "filename": str}
    """
    dataset_path = Path(dataset_dir)
    videos = []
    
    for label, label_name, folder_name in [(1, "threat", "Threats"), (0, "safe", "Safe")]:
        folder = dataset_path / folder_name
        if not folder.exists():
            logger.warning(f"Folder not found: {folder}")
            continue
        
        video_files = sorted(folder.glob("*.mp4")) + sorted(folder.glob("*.avi"))
        
        if max_videos is not None:
            video_files = video_files[:max_videos]
        
        for vf in video_files:
            videos.append({
                "path": str(vf),
                "label": label,
                "label_name": label_name,
                "filename": vf.name
            })
    
    threat_count = sum(1 for v in videos if v["label"] == 1)
    safe_count = sum(1 for v in videos if v["label"] == 0)
    logger.info(f"Dataset loaded: {len(videos)} videos ({threat_count} threat, {safe_count} safe)")
    
    return videos


# =============================================================================
# Metrics Computation
# =============================================================================

def compute_metrics(results):
    """
    Compute classification metrics from per-video results.
    
    Args:
        results: List of {"label": int, "predicted": int, ...}
    
    Returns:
        Dict with TP, TN, FP, FN, accuracy, precision, recall, F1, FPR
    """
    tp = sum(1 for r in results if r["label"] == 1 and r["predicted"] == 1)
    tn = sum(1 for r in results if r["label"] == 0 and r["predicted"] == 0)
    fp = sum(1 for r in results if r["label"] == 0 and r["predicted"] == 1)
    fn = sum(1 for r in results if r["label"] == 1 and r["predicted"] == 0)
    
    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    
    avg_time = sum(r["processing_time"] for r in results) / len(results) if results else 0.0
    
    return {
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "false_positive_rate": round(fpr, 4),
        "avg_processing_time": round(avg_time, 2),
        "total_videos": total
    }


# =============================================================================
# Risk Level to Binary Prediction
# =============================================================================

def risk_to_prediction(risk_level: str) -> int:
    """
    Convert risk level string to binary prediction.
    
    CRITICAL, HIGH, MEDIUM -> 1 (threat)
    LOW, SAFE              -> 0 (safe)
    """
    return 1 if risk_level.upper() in ("CRITICAL", "HIGH", "MEDIUM") else 0


# =============================================================================
# Run Single Configuration
# =============================================================================

def run_config(config_name: str, config_settings: dict, videos: list, use_gpu: bool = False):
    """
    Run a single ablation configuration across all videos.
    
    Returns:
        List of per-video result dicts
    """
    logger.info(f"\n{'='*60}")
    logger.info(f"ABLATION: {config_name}")
    logger.info(f"  {config_settings['description']}")
    logger.info(f"  Videos: {len(videos)}")
    logger.info(f"{'='*60}")
    
    results = []
    
    for i, video in enumerate(videos):
        video_path = video["path"]
        ground_truth = video["label"]
        
        logger.info(f"  [{i+1}/{len(videos)}] {video['filename']} (ground_truth={video['label_name']})")
        
        start_time = time.time()
        
        try:
            # Create config for this ablation setting
            analysis_config = AnalysisConfig(
                video_path=video_path,
                output_dir=f"output/ablation_{config_name}",
                caption_style=CaptionStyle.FORENSIC,
                use_gpu=use_gpu,
                use_llm=False,  # Skip LLM for speed
                use_clip=config_settings["use_clip"],
                use_behavioral=config_settings["use_behavioral"],
                use_fusion=config_settings["use_fusion"],
                generate_html=False,   # Skip HTML for speed
                auto_open=False
            )
            
            # Run analysis
            analyzer = CyberThreatAnalyzerV4(analysis_config)
            report = analyzer.analyze()
            
            elapsed = time.time() - start_time
            
            # Extract prediction
            risk_level = report["summary"]["overall_risk_level"]
            predicted = risk_to_prediction(risk_level)
            unique_threats = report["summary"]["unique_threats"]
            risk_score = report["summary"]["risk_score"]
            
            result = {
                "video": video["filename"],
                "label": ground_truth,
                "label_name": video["label_name"],
                "predicted": predicted,
                "risk_level": risk_level,
                "risk_score": risk_score,
                "unique_threats": unique_threats,
                "processing_time": round(elapsed, 2),
                "correct": predicted == ground_truth,
                "error": None
            }
            
            status = "OK" if result["correct"] else "WRONG"
            logger.info(f"    [{status}] risk={risk_level}, threats={unique_threats}, "
                       f"predicted={'threat' if predicted else 'safe'}, time={elapsed:.1f}s")
            
        except Exception as e:
            elapsed = time.time() - start_time
            logger.error(f"    [ERROR]: {e}")
            
            result = {
                "video": video["filename"],
                "label": ground_truth,
                "label_name": video["label_name"],
                "predicted": -1,  # Error
                "risk_level": "ERROR",
                "risk_score": -1,
                "unique_threats": 0,
                "processing_time": round(elapsed, 2),
                "correct": False,
                "error": str(e)
            }
        
        results.append(result)
    
    return results


# =============================================================================
# Generate Summary Table
# =============================================================================

def generate_summary_table(all_metrics: dict) -> str:
    """Generate a formatted summary table."""
    lines = []
    lines.append("=" * 100)
    lines.append("ABLATION STUDY RESULTS -- Cyber Threat Analyzer V4")
    lines.append(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("=" * 100)
    lines.append("")
    
    # Header
    header = f"{'Configuration':<25} {'Acc':>7} {'Prec':>7} {'Rec':>7} {'F1':>7} {'FPR':>7} {'TP':>4} {'TN':>4} {'FP':>4} {'FN':>4} {'Time':>7}"
    lines.append(header)
    lines.append("-" * len(header))
    
    for config_name, metrics in all_metrics.items():
        desc = ABLATION_CONFIGS[config_name]["description"]
        row = (
            f"{config_name:<25} "
            f"{metrics['accuracy']:>6.1%} "
            f"{metrics['precision']:>6.1%} "
            f"{metrics['recall']:>6.1%} "
            f"{metrics['f1_score']:>6.1%} "
            f"{metrics['false_positive_rate']:>6.1%} "
            f"{metrics['TP']:>4} "
            f"{metrics['TN']:>4} "
            f"{metrics['FP']:>4} "
            f"{metrics['FN']:>4} "
            f"{metrics['avg_processing_time']:>6.1f}s"
        )
        lines.append(row)
    
    lines.append("-" * len(header))
    lines.append("")
    lines.append("Legend:")
    for config_name in all_metrics:
        lines.append(f"  {config_name:<25} = {ABLATION_CONFIGS[config_name]['description']}")
    lines.append("")
    lines.append("Ground Truth: Dataset/Threats/ -> threat (1), Dataset/Safe/ -> safe (0)")
    lines.append("Prediction:   risk_level in {CRITICAL, HIGH, MEDIUM} -> threat, {LOW, SAFE} -> safe")
    lines.append("")
    
    return "\n".join(lines)


# =============================================================================
# Generate Chart
# =============================================================================

def generate_chart(all_metrics: dict, output_path: str):
    """Generate a matplotlib bar chart comparing configurations."""
    try:
        import matplotlib
        matplotlib.use('Agg')  # Non-interactive backend
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        logger.warning("matplotlib not available -- skipping chart generation")
        return
    
    configs = list(all_metrics.keys())
    metrics_to_plot = ["accuracy", "precision", "recall", "f1_score"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1 Score"]
    
    x = np.arange(len(configs))
    width = 0.18
    
    fig, ax = plt.subplots(figsize=(14, 7))
    
    colors = ['#2196F3', '#4CAF50', '#FF9800', '#E91E63']
    
    for i, (metric, label, color) in enumerate(zip(metrics_to_plot, metric_labels, colors)):
        values = [all_metrics[c][metric] for c in configs]
        bars = ax.bar(x + i * width, values, width, label=label, color=color, alpha=0.85)
        
        # Add value labels on bars
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.01,
                   f'{val:.0%}', ha='center', va='bottom', fontsize=8, fontweight='bold')
    
    ax.set_xlabel('Ablation Configuration', fontsize=12, fontweight='bold')
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title('Cyber Threat Analyzer V4 -- Ablation Study\nVideo-Level Threat Classification', 
                fontsize=14, fontweight='bold')
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels([c.replace('_', '\n') for c in configs], fontsize=9)
    ax.legend(loc='lower right', fontsize=10)
    ax.set_ylim(0, 1.15)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Chart saved: {output_path}")


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Ablation Study for Cyber Threat Analyzer V4"
    )
    parser.add_argument(
        "--dataset-dir", type=str, default="Dataset",
        help="Path to dataset directory (default: Dataset)"
    )
    parser.add_argument(
        "--output-dir", type=str, default="output",
        help="Output directory for results (default: output)"
    )
    parser.add_argument(
        "--max-videos", type=int, default=None,
        help="Max videos per class for quick testing (default: all)"
    )
    parser.add_argument(
        "--configs", nargs="+", default=None,
        choices=list(ABLATION_CONFIGS.keys()),
        help="Specific configs to run (default: all 4)"
    )
    parser.add_argument(
        "--gpu", action="store_true",
        help="Enable GPU acceleration (default: CPU for consistent benchmarking)"
    )
    
    args = parser.parse_args()
    
    # Select configs
    configs_to_run = args.configs or list(ABLATION_CONFIGS.keys())
    
    print("=" * 60)
    print("  ABLATION STUDY -- Cyber Threat Analyzer V4")
    print("  Video-Level Threat Classification")
    print("=" * 60)
    print(f"  Configs:  {', '.join(configs_to_run)}")
    print(f"  Dataset:  {args.dataset_dir}")
    print(f"  GPU:      {'ON' if args.gpu else 'OFF'}")
    if args.max_videos:
        print(f"  Max/class: {args.max_videos}")
    print("=" * 60)
    print()
    
    # Load dataset
    videos = load_dataset(args.dataset_dir, max_videos=args.max_videos)
    
    if not videos:
        print("ERROR: No videos found in dataset directory!")
        sys.exit(1)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Run each configuration
    all_results = {}
    all_metrics = {}
    total_start = time.time()
    
    for config_name in configs_to_run:
        config_settings = ABLATION_CONFIGS[config_name]
        
        # Run analysis for all videos
        results = run_config(config_name, config_settings, videos, use_gpu=args.gpu)
        
        # Filter out errors for metrics computation
        valid_results = [r for r in results if r["predicted"] != -1]
        
        # Compute metrics
        metrics = compute_metrics(valid_results)
        
        all_results[config_name] = results
        all_metrics[config_name] = metrics
        
        logger.info(f"\n  {config_name} METRICS:")
        logger.info(f"    Accuracy:  {metrics['accuracy']:.1%}")
        logger.info(f"    Precision: {metrics['precision']:.1%}")
        logger.info(f"    Recall:    {metrics['recall']:.1%}")
        logger.info(f"    F1 Score:  {metrics['f1_score']:.1%}")
        logger.info(f"    TP={metrics['TP']} TN={metrics['TN']} FP={metrics['FP']} FN={metrics['FN']}")
    
    total_elapsed = time.time() - total_start
    
    # =========================================================================
    # Save Results
    # =========================================================================
    
    # 1. Full JSON results
    json_path = os.path.join(args.output_dir, "ablation_results.json")
    output_data = {
        "metadata": {
            "timestamp": datetime.now().isoformat(),
            "dataset_dir": args.dataset_dir,
            "total_videos": len(videos),
            "configs_tested": configs_to_run,
            "gpu_enabled": args.gpu,
            "total_time_seconds": round(total_elapsed, 2)
        },
        "metrics": all_metrics,
        "per_video_results": all_results
    }
    with open(json_path, "w") as f:
        json.dump(output_data, f, indent=2)
    logger.info(f"\nResults saved: {json_path}")
    
    # 2. Summary table
    summary = generate_summary_table(all_metrics)
    summary_path = os.path.join(args.output_dir, "ablation_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(summary)
    print("\n" + summary)
    logger.info(f"Summary saved: {summary_path}")
    
    # 3. Bar chart
    chart_path = os.path.join(args.output_dir, "ablation_chart.png")
    generate_chart(all_metrics, chart_path)
    
    print(f"\nTotal ablation time: {total_elapsed:.1f}s")
    print(f"Outputs saved to: {args.output_dir}/")


if __name__ == "__main__":
    main()
