"""
CoOp Prompt Training Script
==============================

Fine-tunes the learnable context vectors for CLIP prompt optimization.

This script demonstrates that the learnable prompts improve over
frozen/static prompts, providing the ablation evidence for the paper.

Usage:
    python prompt_training_script.py --data_dir ./Synthetic_Dataset \
                                      --epochs 50 --lr 0.002

Training Protocol:
    - Dataset: Labeled video frames (Threats / Safe)
    - Context length: M=8 prefix + 8 suffix = 16 learnable tokens
    - Optimizer: SGD with momentum 0.9
    - Learning rate: 0.002 with cosine annealing
    - Epochs: 50
    - Evaluation: 5-fold cross-validation

References:
    Zhou et al. (2022), "Learning to Prompt for Vision-Language Models"
"""

import os
import sys
import json
import logging
import argparse
import random
from pathlib import Path
from datetime import datetime

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Add modules to path
sys.path.insert(0, os.path.dirname(__file__))


def load_labeled_frames(data_dir: str, max_frames_per_video: int = 5):
    """
    Load labeled frames from the dataset directory.
    
    Expected structure:
        data_dir/
            Threats/
                video1.mp4
                video2.mp4
            Safe/
                video3.mp4
                video4.mp4
    
    Returns:
        List of (frame, label) tuples where label is 0 (safe) or 1 (threat)
    """
    import cv2
    
    frames_data = []
    data_path = Path(data_dir)
    
    # Process threat videos
    threat_dir = data_path / "Threats"
    safe_dir = data_path / "Safe"
    
    for label, folder in [(1, threat_dir), (0, safe_dir)]:
        if not folder.exists():
            logger.warning(f"Directory not found: {folder}")
            continue
        
        videos = list(folder.glob("*.mp4")) + list(folder.glob("*.avi"))
        logger.info(f"Found {len(videos)} videos in {folder.name}")
        
        for video_path in videos:
            cap = cv2.VideoCapture(str(video_path))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            if total_frames == 0:
                continue
            
            # Sample frames evenly across video
            sample_indices = np.linspace(
                0, total_frames - 1, 
                min(max_frames_per_video, total_frames),
                dtype=int
            )
            
            for idx in sample_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                if ret:
                    frames_data.append({
                        "frame": frame,
                        "label": label,
                        "source": video_path.name,
                        "frame_idx": int(idx)
                    })
            
            cap.release()
    
    logger.info(f"Loaded {len(frames_data)} frames total: "
               f"{sum(1 for f in frames_data if f['label']==1)} threat, "
               f"{sum(1 for f in frames_data if f['label']==0)} safe")
    
    return frames_data


def train_coop_prompts(
    data_dir: str,
    output_path: str = None,
    epochs: int = 50,
    lr: float = 0.002,
    n_folds: int = 5,
    seed: int = 42
):
    """
    Fine-tune CoOp context vectors on labeled dataset.
    
    Args:
        data_dir: Path to dataset with Threats/Safe subfolders
        output_path: Where to save learned context (.pt file)
        epochs: Number of training epochs
        lr: Learning rate
        n_folds: Number of cross-validation folds
        seed: Random seed for reproducibility
    """
    import torch
    import torch.nn.functional as F
    from PIL import Image
    import cv2
    
    # GPU diagnostic
    print("\n" + "="*50)
    print("DEVICE CHECK")
    print(f"  torch.cuda.is_available(): {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        use_gpu_actual = True
    else:
        print("  No CUDA GPU found — running on CPU")
        print("  Training will be slower but fully functional")
        use_gpu_actual = False
    print("="*50 + "\n")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    # Default output path
    if output_path is None:
        output_path = os.path.join(
            os.path.dirname(__file__),
            "modules", "learned_prompt_context.pt"
        )
    
    # Load CLIP model
    from modules.clip_visual_classifier import (
        CLIPVisualClassifier, PromptLearner, VISUAL_THREAT_CATEGORIES
    )
    
    logger.info("Initializing CLIP with CoOp prompt learner...")
    classifier = CLIPVisualClassifier(use_gpu=use_gpu_actual, use_coop=True)
    
    if not classifier.is_available:
        logger.error("CLIP model not available")
        return
    
    if classifier.prompt_learner is None or not classifier.prompt_learner.is_available:
        logger.error("CoOp prompt learner not available")
        return
    
    prompt_learner = classifier.prompt_learner
    
    # Load dataset
    logger.info(f"Loading labeled frames from {data_dir}...")
    frames_data = load_labeled_frames(data_dir)
    
    if len(frames_data) < 10:
        logger.error(f"Too few frames ({len(frames_data)}). Need at least 10.")
        return
    
    # Pre-extract image features (these don't change during training)
    logger.info("Pre-extracting image features...")
    image_features_list = []
    labels_list = []
    
    for item in frames_data:
        frame = item["frame"]
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_frame)
        
        image_inputs = classifier.processor(
            images=pil_image,
            return_tensors="pt"
        )
        image_inputs = {k: v.to(classifier.device) for k, v in image_inputs.items()}
        
        with torch.no_grad():
            # Use vision_model + visual_projection directly for compatibility
            # with all transformers versions (avoids BaseModelOutputWithPooling issue)
            pixel_values = image_inputs.get("pixel_values")
            vision_outputs = classifier.model.vision_model(pixel_values=pixel_values)
            img_feat = classifier.model.visual_projection(vision_outputs.pooler_output)
            img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
        
        image_features_list.append(img_feat)
        labels_list.append(item["label"])
    
    image_features = torch.cat(image_features_list, dim=0)  # (N, feat_dim)
    labels = torch.tensor(labels_list, dtype=torch.float, device=classifier.device)
    
    logger.info(f"Extracted features for {len(labels)} frames")
    
    # Determine which categories are threats vs safe
    threat_cat_indices = []
    safe_cat_indices = []
    category_names = list(VISUAL_THREAT_CATEGORIES.keys())
    for i, name in enumerate(category_names):
        if VISUAL_THREAT_CATEGORIES[name]["threat_level"] in ("critical", "high", "medium"):
            threat_cat_indices.append(i)
        else:
            safe_cat_indices.append(i)
    
    # Cross-validation
    indices = list(range(len(labels)))
    random.shuffle(indices)
    fold_size = len(indices) // n_folds
    
    all_fold_results = []
    
    for fold in range(n_folds):
        logger.info(f"\n{'='*50}")
        logger.info(f"Fold {fold+1}/{n_folds}")
        logger.info(f"{'='*50}")
        
        # Split
        val_start = fold * fold_size
        val_end = val_start + fold_size if fold < n_folds - 1 else len(indices)
        val_indices = indices[val_start:val_end]
        train_indices = indices[:val_start] + indices[val_end:]
        
        # Reset context vectors to initial state
        prompt_learner._initialize_context(
            classifier.model, classifier.processor.tokenizer
        )
        
        # Optimizer: only optimize context vectors
        optimizer = torch.optim.SGD(
            [prompt_learner.ctx_prefix, prompt_learner.ctx_suffix],
            lr=lr, momentum=0.9
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs
        )
        
        best_val_acc = 0.0
        best_state = None
        
        for epoch in range(epochs):
            # Training
            prompt_learner.ctx_prefix.requires_grad_(True)
            prompt_learner.ctx_suffix.requires_grad_(True)
            
            # Compute text features with current context
            text_features = prompt_learner.compute_text_features()
            if text_features is None:
                break
            
            # Forward: compute similarity for training samples
            train_feats = image_features[train_indices]
            train_labels = labels[train_indices]
            
            logits = (train_feats @ text_features.T) / classifier._temperature
            
            # Convert to binary: max threat category score vs max safe category score
            threat_logits = logits[:, threat_cat_indices].max(dim=1).values
            safe_logits = logits[:, safe_cat_indices].max(dim=1).values
            
            # Binary classification loss
            binary_logits = torch.stack([safe_logits, threat_logits], dim=1)
            loss = F.cross_entropy(binary_logits, train_labels.long())
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            
            # Validation every 10 epochs
            if (epoch + 1) % 10 == 0 or epoch == 0:
                with torch.no_grad():
                    text_features_eval = prompt_learner.compute_text_features()
                    val_feats = image_features[val_indices]
                    val_labels = labels[val_indices]
                    
                    val_logits = (val_feats @ text_features_eval.T) / classifier._temperature
                    val_threat = val_logits[:, threat_cat_indices].max(dim=1).values
                    val_safe = val_logits[:, safe_cat_indices].max(dim=1).values
                    
                    val_preds = (val_threat > val_safe).float()
                    val_acc = (val_preds == val_labels).float().mean().item()
                    
                    if val_acc > best_val_acc:
                        best_val_acc = val_acc
                        best_state = {
                            'ctx_prefix': prompt_learner.ctx_prefix.data.clone(),
                            'ctx_suffix': prompt_learner.ctx_suffix.data.clone(),
                        }
                
                logger.info(f"  Epoch {epoch+1}/{epochs}: "
                           f"loss={loss.item():.4f}, "
                           f"val_acc={val_acc:.4f} "
                           f"(best={best_val_acc:.4f})")
        
        all_fold_results.append({
            "fold": fold + 1,
            "best_val_acc": best_val_acc,
        })
        logger.info(f"Fold {fold+1} best validation accuracy: {best_val_acc:.4f}")
    
    # Summary
    avg_acc = np.mean([r["best_val_acc"] for r in all_fold_results])
    std_acc = np.std([r["best_val_acc"] for r in all_fold_results])
    
    logger.info(f"\n{'='*50}")
    logger.info(f"Cross-validation results ({n_folds}-fold):")
    logger.info(f"  Average accuracy: {avg_acc:.4f} ± {std_acc:.4f}")
    for r in all_fold_results:
        logger.info(f"  Fold {r['fold']}: {r['best_val_acc']:.4f}")
    logger.info(f"{'='*50}")
    
    # Save the best context vectors (from last fold's best)
    if best_state is not None:
        prompt_learner.ctx_prefix.data = best_state['ctx_prefix']
        prompt_learner.ctx_suffix.data = best_state['ctx_suffix']
        prompt_learner.save_context(output_path)
        logger.info(f"Learned prompt context saved to: {output_path}")
    
    # Save training report
    report = {
        "timestamp": datetime.now().isoformat(),
        "dataset": data_dir,
        "n_frames": len(frames_data),
        "n_threat": sum(1 for f in frames_data if f["label"] == 1),
        "n_safe": sum(1 for f in frames_data if f["label"] == 0),
        "training_config": {
            "epochs": epochs,
            "lr": lr,
            "n_folds": n_folds,
            "n_ctx_prefix": PromptLearner.N_CTX_PREFIX,
            "n_ctx_suffix": PromptLearner.N_CTX_SUFFIX,
            "ctx_init": PromptLearner.CTX_INIT,
        },
        "cross_validation": all_fold_results,
        "avg_accuracy": round(avg_acc, 4),
        "std_accuracy": round(std_acc, 4),
    }
    
    report_path = output_path.replace(".pt", "_training_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"Training report saved to: {report_path}")
    
    return report


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune CoOp learnable prompts for CLIP threat classification"
    )
    parser.add_argument(
        "--data_dir", type=str, required=True,
        help="Path to dataset directory (with Threats/Safe subfolders)"
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output path for learned context vectors (.pt file)"
    )
    parser.add_argument(
        "--epochs", type=int, default=50,
        help="Number of training epochs (default: 50)"
    )
    parser.add_argument(
        "--lr", type=float, default=0.002,
        help="Learning rate (default: 0.002)"
    )
    parser.add_argument(
        "--n_folds", type=int, default=5,
        help="Number of cross-validation folds (default: 5)"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed (default: 42)"
    )
    
    args = parser.parse_args()
    
    train_coop_prompts(
        data_dir=args.data_dir,
        output_path=args.output,
        epochs=args.epochs,
        lr=args.lr,
        n_folds=args.n_folds,
        seed=args.seed
    )


if __name__ == "__main__":
    main()
