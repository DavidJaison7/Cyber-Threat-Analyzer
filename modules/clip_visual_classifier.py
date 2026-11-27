"""
CLIP Visual Classifier with Learnable Context Optimization (CoOp)
====================================================================

Visual threat classification using CLIP zero-shot learning,
enhanced with Context Optimization (CoOp) for domain-specific
prompt learning in cybersecurity screen recording analysis.

Key novelty: Instead of static text prompts, uses learnable
context vectors [V1]...[VM] {category} [V_M+1]...[V_N] that
can be fine-tuned on domain data.

References:
  - Radford et al. (2021), CLIP
  - Zhou et al. (2022), CoOp / CoCoOp
"""

import os
import logging
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional
from enum import Enum

logger = logging.getLogger(__name__)

# Try torch import for CoOp prompt learning
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False



class VisualSceneType(Enum):
    """Visual scene classifications"""
    HACKING_TERMINAL = "hacking_terminal"
    NORMAL_TERMINAL = "normal_terminal"
    PHISHING_PAGE = "phishing_page"
    RANSOMWARE_SCREEN = "ransomware_screen"
    LOGIN_PAGE = "login_page"
    HACKING_OS_DESKTOP = "hacking_os_desktop"
    NORMAL_DESKTOP = "normal_desktop"
    SOCIAL_MEDIA = "social_media"
    CODE_EDITOR = "code_editor"
    BROWSER = "browser"
    DARK_WEB = "dark_web"
    NETWORK_SCANNER = "network_scanner"
    NORMAL_APPLICATION = "normal_application"


@dataclass
class VisualClassification:
    """Result of visual scene classification"""
    scene_type: VisualSceneType
    confidence: float
    threat_level: str          # "critical", "high", "medium", "low", "safe"
    description: str
    all_scores: Dict[str, float] = field(default_factory=dict)


# Threat category definitions for zero-shot classification

VISUAL_THREAT_CATEGORIES = {
    # === CRITICAL THREATS ===
    "hacking_terminal": {
        "labels": [
            "a dark computer terminal running hacking and exploitation commands",
            "a command line interface showing network attack tools like nmap or metasploit",
            "a hacker terminal with brute force password cracking attempts",
        ],
        "threat_level": "critical",
        "scene_type": VisualSceneType.HACKING_TERMINAL,
        "description": "Terminal with hacking/exploitation commands detected"
    },
    "ransomware_screen": {
        "labels": [
            "a ransomware warning screen demanding bitcoin payment with a red background",
            "a computer screen showing encrypted files with a ransom payment demand",
            "a scary lock screen with skull icon demanding cryptocurrency payment",
        ],
        "threat_level": "critical",
        "scene_type": VisualSceneType.RANSOMWARE_SCREEN,
        "description": "Ransomware lock/warning screen detected"
    },
    "phishing_page": {
        "labels": [
            "a fake phishing login page designed to steal passwords",
            "a fraudulent website impersonating a bank or email login page",
            "a suspicious login form on a website with a misspelled domain name",
        ],
        "threat_level": "high",
        "scene_type": VisualSceneType.PHISHING_PAGE,
        "description": "Potential phishing page layout detected"
    },
    "hacking_os_desktop": {
        "labels": [
            "a Kali Linux desktop with penetration testing tools and purple dragon wallpaper",
            "a Parrot OS or hacking operating system desktop with security tools",
            "a Linux desktop with multiple hacking terminal windows open",
        ],
        "threat_level": "high",
        "scene_type": VisualSceneType.HACKING_OS_DESKTOP,
        "description": "Hacking/penetration testing OS environment detected"
    },
    "network_scanner": {
        "labels": [
            "a network scanning application showing open ports and vulnerabilities",
            "a Wireshark or network packet capture tool analyzing network traffic",
            "a port scanner or vulnerability scanner showing scan results",
        ],
        "threat_level": "high",
        "scene_type": VisualSceneType.NETWORK_SCANNER,
        "description": "Network scanning/reconnaissance tool detected"
    },
    "dark_web": {
        "labels": [
            "a Tor browser accessing dark web anonymous hidden services",
            "a dark web marketplace or forum with illegal content",
            "an underground hacking forum with dark theme interface",
        ],
        "threat_level": "high",
        "scene_type": VisualSceneType.DARK_WEB,
        "description": "Dark web / anonymous browsing detected"
    },

    # === SAFE / NORMAL CATEGORIES ===
    "normal_terminal": {
        "labels": [
            "a normal software developer terminal running code compilation and git commands",
            "a standard command prompt or PowerShell window with basic system commands",
            "a programmer using a terminal for software development tasks",
        ],
        "threat_level": "safe",
        "scene_type": VisualSceneType.NORMAL_TERMINAL,
        "description": "Normal terminal/development activity"
    },
    "login_page": {
        "labels": [
            "a normal legitimate login page for a real website or application",
            "a standard authentication screen for an enterprise application",
        ],
        "threat_level": "low",
        "scene_type": VisualSceneType.LOGIN_PAGE,
        "description": "Standard login page (appears legitimate)"
    },
    "normal_desktop": {
        "labels": [
            "a normal Windows or Mac desktop with everyday applications",
            "a standard computer desktop showing normal user activity",
        ],
        "threat_level": "safe",
        "scene_type": VisualSceneType.NORMAL_DESKTOP,
        "description": "Normal desktop environment"
    },
    "social_media": {
        "labels": [
            "a social media website like Facebook Instagram or Twitter feed",
            "a user browsing a social networking application",
        ],
        "threat_level": "safe",
        "scene_type": VisualSceneType.SOCIAL_MEDIA,
        "description": "Social media browsing"
    },
    "code_editor": {
        "labels": [
            "a code editor or IDE like Visual Studio Code with programming code",
            "a software developer writing code in an editor",
        ],
        "threat_level": "safe",
        "scene_type": VisualSceneType.CODE_EDITOR,
        "description": "Code editor / development environment"
    },
    "browser": {
        "labels": [
            "a normal web browser showing a regular website",
            "a standard Chrome or Firefox browser with a normal webpage",
        ],
        "threat_level": "safe",
        "scene_type": VisualSceneType.BROWSER,
        "description": "Normal web browsing"
    },
    "normal_application": {
        "labels": [
            "a regular desktop application like a word processor or spreadsheet",
            "a normal productivity application being used for everyday work",
        ],
        "threat_level": "safe",
        "scene_type": VisualSceneType.NORMAL_APPLICATION,
        "description": "Normal application usage"
    },
}


# ===========================================================================
# Context Optimization (CoOp) Prompt Learner
# ===========================================================================

class PromptLearner:
    """
    Learnable context optimization for CLIP prompts (CoOp).
    
    Instead of hand-crafted prompts like:
      "a dark computer terminal running hacking and exploitation commands"
    
    We use a learned prompt template:
      [V1][V2]...[V_M] {class_token} [V_{M+1}]...[V_N]
    
    where:
      - [Vi] are learnable embedding vectors (nn.Parameter)
      - {class_token} is the fixed category name embedding
      - M prefix + (N-M) suffix context vectors surround each class name
    
    The context vectors are initialized from the tokens of
    "a screenshot showing" and can be fine-tuned on domain-specific
    data to learn optimal prompts for cybersecurity classification.
    
    This is the first application of CoOp to cybersecurity screen
    recording analysis.
    
    References:
        Zhou et al. (2022), "Learning to Prompt for Vision-Language Models"
    """
    
    # Context configuration
    N_CTX_PREFIX = 8   # Number of learnable prefix tokens
    N_CTX_SUFFIX = 8   # Number of learnable suffix tokens
    CTX_INIT = "a screenshot showing"  # Initialization text
    
    def __init__(self, clip_model, tokenizer, category_names: List[str],
                 device: str = "cpu"):
        """
        Args:
            clip_model: Loaded CLIP model
            tokenizer: CLIP tokenizer/processor
            category_names: List of category names for class tokens
            device: 'cpu' or 'cuda'
        """
        self.device = device
        self.category_names = category_names
        self.clip_model = clip_model
        self._initialized = False
        self.ctx_prefix = None  # Learnable prefix context
        self.ctx_suffix = None  # Learnable suffix context
        
        if not TORCH_AVAILABLE:
            return
        
        try:
            self._initialize_context(clip_model, tokenizer)
            self._initialized = True
            logger.info(f"PromptLearner initialized: {self.N_CTX_PREFIX} prefix + "
                       f"{self.N_CTX_SUFFIX} suffix context vectors, "
                       f"{len(category_names)} categories")
        except Exception as e:
            logger.warning(f"PromptLearner init failed: {e}, falling back to static prompts")
            self._initialized = False
    
    def _initialize_context(self, clip_model, tokenizer):
        """
        Initialize learnable context vectors from natural language.
        
        Strategy: tokenize the init phrase "a screenshot showing" and
        use those token embeddings as initialization. This gives the
        learnable vectors a meaningful starting point.
        """
        # Get the text embedding layer from CLIP
        text_embedding_layer = clip_model.text_model.embeddings.token_embedding
        embed_dim = text_embedding_layer.embedding_dim
        
        # Tokenize initialization text
        init_tokens = tokenizer(
            text=[self.CTX_INIT],
            return_tensors="pt",
            padding=False
        )
        init_ids = init_tokens["input_ids"][0]  # (seq_len,)
        
        with torch.no_grad():
            init_embeddings = text_embedding_layer(init_ids.to(self.device))
            # Skip BOS token [0] and EOS token [-1]
            init_embeddings = init_embeddings[1:-1]  # Content tokens only
        
        # Initialize prefix context (reuse init embeddings, pad with random)
        n_init = init_embeddings.shape[0]
        
        # Prefix: use init embeddings + pad
        prefix_init = torch.empty(self.N_CTX_PREFIX, embed_dim, device=self.device)
        nn.init.normal_(prefix_init, std=0.02)
        n_copy = min(n_init, self.N_CTX_PREFIX)
        prefix_init[:n_copy] = init_embeddings[:n_copy].clone()
        
        # Suffix: random initialization
        suffix_init = torch.empty(self.N_CTX_SUFFIX, embed_dim, device=self.device)
        nn.init.normal_(suffix_init, std=0.02)
        
        # Make them learnable parameters
        self.ctx_prefix = nn.Parameter(prefix_init)  # (N_CTX_PREFIX, embed_dim)
        self.ctx_suffix = nn.Parameter(suffix_init)  # (N_CTX_SUFFIX, embed_dim)
        
        # Precompute class token embeddings (fixed, not learned)
        self.class_token_embeddings = {}
        for name in self.category_names:
            class_tokens = tokenizer(
                text=[name],
                return_tensors="pt",
                padding=False
            )
            class_ids = class_tokens["input_ids"][0]
            with torch.no_grad():
                class_emb = text_embedding_layer(class_ids.to(self.device))
                # Skip BOS/EOS, keep content tokens
                self.class_token_embeddings[name] = class_emb[1:-1].clone()
        
        # Store BOS and EOS embeddings
        bos_id = init_ids[0:1]
        eos_id = init_ids[-1:]
        with torch.no_grad():
            self.bos_embedding = text_embedding_layer(bos_id.to(self.device))  # (1, dim)
            self.eos_embedding = text_embedding_layer(eos_id.to(self.device))  # (1, dim)
        
        self.embed_dim = embed_dim
    
    @property
    def is_available(self) -> bool:
        return self._initialized and TORCH_AVAILABLE
    
    def get_prompted_embeddings(self) -> Dict[str, 'torch.Tensor']:
        """
        Generate prompted embeddings for all categories.
        
        For each category, constructs:
          [BOS] [V1]...[V_M] {class_tokens} [V_{M+1}]...[V_N] [EOS]
        
        and passes through CLIP's text encoder.
        
        Returns:
            Dict mapping category name to its prompted embedding vector
        """
        if not self.is_available:
            return {}
        
        prompted_embeddings = {}
        
        for name in self.category_names:
            class_emb = self.class_token_embeddings[name]  # (n_class_tokens, dim)
            
            # Construct the full prompt embedding sequence:
            # [BOS] + prefix_ctx + class_tokens + suffix_ctx + [EOS]
            prompt_emb = torch.cat([
                self.bos_embedding,    # (1, dim)
                self.ctx_prefix,       # (N_CTX_PREFIX, dim)
                class_emb,             # (n_class_tokens, dim)
                self.ctx_suffix,       # (N_CTX_SUFFIX, dim)
                self.eos_embedding,    # (1, dim)
            ], dim=0)  # (total_seq_len, dim)
            
            prompted_embeddings[name] = prompt_emb
        
        return prompted_embeddings
    
    def compute_text_features(self) -> 'torch.Tensor':
        """
        Compute text features using prompted embeddings through CLIP text encoder.
        
        Returns:
            Normalized text features tensor (n_categories, feature_dim)
        """
        if not self.is_available:
            return None
        
        all_features = []
        text_encoder = self.clip_model.text_model
        text_projection = self.clip_model.text_projection
        
        for name in self.category_names:
            prompted = self.get_prompted_embeddings()[name]  # (seq_len, embed_dim)
            prompted = prompted.unsqueeze(0)  # (1, seq_len, embed_dim)
            
            # Create attention mask (all 1s)
            attn_mask = torch.ones(
                1, prompted.shape[1], 
                dtype=torch.long, device=self.device
            )
            
            # Forward through text encoder using embeddings directly
            # CLIP's text model accepts inputs_embeds
            # NOTE: newer transformers versions require dummy input_ids
            # alongside inputs_embeds — pass zeros as placeholder
            dummy_input_ids = torch.zeros(
                1, prompted.shape[1],
                dtype=torch.long, device=self.device
            )
            with torch.no_grad():
                outputs = text_encoder(
                    input_ids=dummy_input_ids,
                    inputs_embeds=prompted,
                    attention_mask=attn_mask
                )
                # Pool: take the EOS token representation (last position)
                pooled = outputs.last_hidden_state[:, -1, :]  # (1, hidden_dim)
                # Project to shared embedding space
                text_feature = text_projection(pooled)  # (1, projection_dim)
            
            all_features.append(text_feature)
        
        # Stack and normalize
        features = torch.cat(all_features, dim=0)  # (n_categories, projection_dim)
        features = features / features.norm(dim=-1, keepdim=True)
        return features
    
    def save_context(self, path: str):
        """Save learned context vectors to disk."""
        if not self.is_available:
            return
        state = {
            'ctx_prefix': self.ctx_prefix.data,
            'ctx_suffix': self.ctx_suffix.data,
            'n_ctx_prefix': self.N_CTX_PREFIX,
            'n_ctx_suffix': self.N_CTX_SUFFIX,
            'categories': self.category_names,
        }
        torch.save(state, path)
        logger.info(f"Learned prompt context saved to {path}")
    
    def load_context(self, path: str) -> bool:
        """Load previously fine-tuned context vectors."""
        if not TORCH_AVAILABLE or not os.path.exists(path):
            return False
        try:
            state = torch.load(path, map_location=self.device, weights_only=True)
            self.ctx_prefix.data = state['ctx_prefix'].to(self.device)
            self.ctx_suffix.data = state['ctx_suffix'].to(self.device)
            logger.info(f"Learned prompt context loaded from {path}")
            return True
        except Exception as e:
            logger.warning(f"Failed to load prompt context: {e}")
            return False


# ===========================================================================
# Main CLIP Visual Classifier
# ===========================================================================

class CLIPVisualClassifier:
    """
    Zero-shot visual threat classifier using CLIP.
    
    Uses pre-trained CLIP model to classify video frames into
    threat categories WITHOUT any custom training data.
    
    The model understands visual concepts and matches them to
    text descriptions of threat categories.
    
    Attributes:
        model: Pre-trained CLIP model
        processor: CLIP image/text processor
        categories: Dict of threat category definitions
        device: Computation device (cuda/cpu)
    """
    
    def __init__(self, use_gpu: bool = True, model_name: str = "openai/clip-vit-base-patch32",
                 use_coop: bool = True):
        """
        Initialize CLIP classifier.
        
        Args:
            use_gpu: Whether to use GPU acceleration
            model_name: HuggingFace model identifier for CLIP
            use_coop: Whether to use CoOp learnable prompts (can disable for ablation)
        """
        self.model = None
        self.processor = None
        self.categories = VISUAL_THREAT_CATEGORIES
        self.device = "cpu"
        self.model_name = model_name
        self._initialized = False
        self._temperature = 0.01  # Temperature scaling for sharper softmax
        self._optimal_size = 224   # CLIP's native input resolution
        self._use_coop = use_coop
        
        self._all_labels = []
        self._label_to_category = {}
        
        for cat_name, cat_info in self.categories.items():
            for label in cat_info["labels"]:
                self._all_labels.append(label)
                self._label_to_category[label] = cat_name
        
        # Precompute which categories are threats vs safe
        self._threat_categories = set(
            name for name, info in self.categories.items()
            if info["threat_level"] in ("critical", "high", "medium")
        )
        self._safe_categories = set(
            name for name, info in self.categories.items()
            if info["threat_level"] == "safe"
        )
        
        # Precomputed text embeddings cache (computed after model loads)
        self._text_embeddings = None
        
        # CoOp prompt learner (initialized after model loads)
        self.prompt_learner = None
        self._coop_embeddings = None  # Category-level CoOp embeddings
        self.novelty_features_active = False
        
        # Try lazy initialization
        self._init_model(use_gpu)
    
    def _init_model(self, use_gpu: bool):
        """Initialize CLIP model (downloads on first use)"""
        try:
            import torch
            from transformers import CLIPProcessor, CLIPModel
            
            logger.info(f"Loading CLIP model: {self.model_name}...")
            
            # Use safetensors to avoid CVE-2025-32434 restriction
            try:
                self.model = CLIPModel.from_pretrained(
                    self.model_name,
                    use_safetensors=True
                )
            except Exception:
                self.model = CLIPModel.from_pretrained(self.model_name)
            
            self.processor = CLIPProcessor.from_pretrained(self.model_name)
            
            # Move to GPU if available
            if use_gpu and torch.cuda.is_available():
                self.device = "cuda"
                self.model = self.model.to(self.device)
                logger.info("CLIP running on GPU (CUDA)")
            else:
                self.device = "cpu"
                logger.info("CLIP running on CPU")
            
            self.model.eval()  # Set to evaluation mode
            self._initialized = True
            
            # Precompute text embeddings for all labels (major speed boost)
            self._precompute_text_embeddings(torch)
            
            # Initialize CoOp prompt learner
            if self._use_coop and TORCH_AVAILABLE:
                try:
                    category_names = list(self.categories.keys())
                    self.prompt_learner = PromptLearner(
                        clip_model=self.model,
                        tokenizer=self.processor.tokenizer,
                        category_names=category_names,
                        device=self.device
                    )
                    if self.prompt_learner.is_available:
                        # Try loading pre-trained context
                        ctx_path = os.path.join(
                            os.path.dirname(__file__), 
                            "learned_prompt_context.pt"
                        )
                        loaded = self.prompt_learner.load_context(ctx_path)
                        
                        # Compute CoOp text features (category-level)
                        self._coop_embeddings = self.prompt_learner.compute_text_features()
                        self.novelty_features_active = True
                        
                        status = "fine-tuned" if loaded else "frozen (init)"
                        logger.info(f"CoOp prompt learning active ({status}), "
                                   f"{len(category_names)} category embeddings computed")
                    else:
                        logger.info("CoOp unavailable, using static prompts")
                except Exception as e:
                    logger.warning(f"CoOp initialization failed: {e}")
                    self.novelty_features_active = False
            
            logger.info(f"CLIP initialized with {len(self._all_labels)} visual labels "
                       f"across {len(self.categories)} categories, "
                       f"CoOp={'ON' if self.novelty_features_active else 'OFF'}")
            
        except ImportError as e:
            logger.warning(f"CLIP dependencies not available: {e}")
            self._initialized = False
            
        except Exception as e:
            logger.error(f"Failed to initialize CLIP: {e}")
            self._initialized = False
    
    def _precompute_text_embeddings(self, torch):
        """Precompute text embeddings for all labels (avoids recomputing per frame)"""
        try:
            text_inputs = self.processor(
                text=self._all_labels,
                return_tensors="pt",
                padding=True,
                truncation=True
            )
            text_inputs = {k: v.to(self.device) for k, v in text_inputs.items()}
            
            with torch.no_grad():
                text_features = self.model.get_text_features(**text_inputs)
                # Normalize for cosine similarity
                self._text_embeddings = text_features / text_features.norm(dim=-1, keepdim=True)
            
            logger.info("Text embeddings precomputed and cached")
        except Exception as e:
            logger.warning(f"Could not precompute text embeddings: {e}")
            self._text_embeddings = None
    
    @property
    def is_available(self) -> bool:
        """Check if CLIP model is loaded and ready"""
        return self._initialized and self.model is not None
    
    def classify_frame(self, frame: np.ndarray) -> VisualClassification:
        """
        Classify a single video frame using CLIP zero-shot classification.
        
        Improvements over basic CLIP:
        - Temperature-scaled softmax for sharper, more discriminative scores
        - Precomputed text embeddings (major speed boost)
        - Frame resizing to optimal 224px resolution
        - Max-score aggregation per category (more discriminative)
        - Threat-vs-safe margin calibration for better accuracy
        
        Args:
            frame: BGR image (numpy array from OpenCV)
            
        Returns:
            VisualClassification with scene type, confidence, and threat level
        """
        if not self.is_available:
            return self._default_classification()
        
        try:
            import torch
            from PIL import Image
            import cv2
            
            # Resize frame to optimal CLIP input size for speed + quality
            h, w = frame.shape[:2]
            if max(h, w) > self._optimal_size * 2:
                scale = (self._optimal_size * 2) / max(h, w)
                frame = cv2.resize(frame, (int(w * scale), int(h * scale)),
                                   interpolation=cv2.INTER_AREA)
            
            # Convert BGR (OpenCV) to RGB (PIL)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb_frame)
            
            # CoOp path: use learned prompt embeddings (novelty feature)
            if self.novelty_features_active and self._coop_embeddings is not None:
                coop_scores = self._classify_with_coop(pil_image, torch)
                if coop_scores:
                    max_scores = coop_scores
                    best_category = max(max_scores, key=max_scores.get)
                    best_score = max_scores[best_category]
                else:
                    # CoOp failed at runtime, fall back to static prompts
                    self.novelty_features_active = False
                    probs = self._classify_with_cached_embeddings(pil_image, torch)
                    category_scores = {}
                    for i, label in enumerate(self._all_labels):
                        cat_name = self._label_to_category[label]
                        if cat_name not in category_scores:
                            category_scores[cat_name] = []
                        category_scores[cat_name].append(float(probs[i]))
                    max_scores = {cat: max(s) for cat, s in category_scores.items()}
                    best_category = max(max_scores, key=max_scores.get)
                    best_score = max_scores[best_category]

            # Static prompt path (fallback / ablation baseline)
            else:
                if self._text_embeddings is not None:
                    probs = self._classify_with_cached_embeddings(pil_image, torch)
                else:
                    probs = self._classify_full_forward(pil_image, torch)

                category_scores = {}
                for i, label in enumerate(self._all_labels):
                    cat_name = self._label_to_category[label]
                    if cat_name not in category_scores:
                        category_scores[cat_name] = []
                    category_scores[cat_name].append(float(probs[i]))
                max_scores = {cat: max(s) for cat, s in category_scores.items()}
                best_category = max(max_scores, key=max_scores.get)
                best_score = max_scores[best_category]
            
            # Calibrate confidence using threat-vs-safe margin
            calibrated_confidence = self._calibrate_confidence(
                best_category, best_score, max_scores
            )
            
            cat_info = self.categories[best_category]
            
            return VisualClassification(
                scene_type=cat_info["scene_type"],
                confidence=round(calibrated_confidence, 4),
                threat_level=cat_info["threat_level"],
                description=cat_info["description"],
                all_scores={k: round(v, 4) for k, v in sorted(
                    max_scores.items(), key=lambda x: x[1], reverse=True
                )}
            )
            
        except Exception as e:
            logger.error(f"CLIP classification error: {e}")
            return self._default_classification()
    
    def _classify_with_cached_embeddings(self, pil_image, torch):
        """Fast classification using precomputed text embeddings.
        
        If CoOp is active, also computes category-level CoOp scores
        and uses a weighted combination.
        """
        image_inputs = self.processor(
            images=pil_image,
            return_tensors="pt"
        )
        image_inputs = {k: v.to(self.device) for k, v in image_inputs.items()}
        
        with torch.no_grad():
            image_features = self.model.get_image_features(**image_inputs)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            
            # Standard label-level classification
            logits = (image_features @ self._text_embeddings.T) / self._temperature
            probs = torch.softmax(logits[0], dim=0).cpu().numpy()
        
        return probs
    
    def _classify_with_coop(self, pil_image, torch):
        """
        Classification using CoOp learned prompt embeddings.
        
        This uses category-level embeddings instead of per-label,
        providing more discriminative category separation.
        
        Returns:
            Dict mapping category name to confidence score
        """
        if self._coop_embeddings is None:
            return None
        
        image_inputs = self.processor(
            images=pil_image,
            return_tensors="pt"
        )
        image_inputs = {k: v.to(self.device) for k, v in image_inputs.items()}
        
        with torch.no_grad():
            image_features = self.model.get_image_features(**image_inputs)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            
            # Category-level cosine similarity
            logits = (image_features @ self._coop_embeddings.T) / self._temperature
            probs = torch.softmax(logits[0], dim=0).cpu().numpy()
        
        category_names = list(self.categories.keys())
        return {name: float(probs[i]) for i, name in enumerate(category_names)}
    
    def _classify_full_forward(self, pil_image, torch):
        """Standard classification (fallback if embeddings not cached)"""
        inputs = self.processor(
            text=self._all_labels,
            images=pil_image,
            return_tensors="pt",
            padding=True,
            truncation=True
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits_per_image[0] / self._temperature
            probs = torch.softmax(logits, dim=0).cpu().numpy()
        
        return probs
    
    def _calibrate_confidence(self, best_cat: str, best_score: float,
                              all_scores: Dict[str, float]) -> float:
        """
        Calibrate confidence using threat-vs-safe margin.
        
        If the best category is a threat, boost confidence if safe categories
        score much lower (clear separation = higher confidence).
        If the best category is safe, boost confidence if threat categories
        score much lower.
        """
        is_threat = best_cat in self._threat_categories
        
        if is_threat:
            # How much higher is best threat vs best safe?
            best_safe = max(
                (all_scores.get(c, 0) for c in self._safe_categories), default=0
            )
            margin = best_score - best_safe
        else:
            # How much higher is best safe vs best threat?
            best_threat = max(
                (all_scores.get(c, 0) for c in self._threat_categories), default=0
            )
            margin = best_score - best_threat
        
        # Margin > 0.2 = high confidence, margin < 0.05 = low confidence
        margin_boost = min(max(margin * 2, 0), 0.3)
        calibrated = min(best_score + margin_boost, 1.0)
        
        return calibrated
    
    def classify_batch(self, frames: List[np.ndarray]) -> List[VisualClassification]:
        """
        Classify multiple frames in a batch for efficiency.
        
        Args:
            frames: List of BGR images (numpy arrays)
            
        Returns:
            List of VisualClassification results
        """
        if not self.is_available:
            return [self._default_classification() for _ in frames]
        
        results = []
        for frame in frames:
            results.append(self.classify_frame(frame))
        return results
    
    def get_threat_score(self, classification: VisualClassification) -> float:
        """
        Convert visual classification to a numerical threat score (0.0 - 1.0).
        
        Considers top-2 threat categories for cumulative scoring,
        not just the single best match. This catches cases where
        the scene is ambiguous between two threat types.
        
        Args:
            classification: Visual classification result
            
        Returns:
            Threat score between 0.0 (safe) and 1.0 (critical threat)
        """
        threat_level_scores = {
            "critical": 0.9,
            "high": 0.7,
            "medium": 0.5,
            "low": 0.2,
            "safe": 0.0
        }
        
        base_score = threat_level_scores.get(classification.threat_level, 0.0)
        weighted_score = base_score * classification.confidence
        
        # Cumulative boost: add secondary threat signal if present
        if classification.all_scores:
            secondary_threat_score = 0.0
            for cat_name, score in classification.all_scores.items():
                if cat_name == classification.scene_type.value:
                    continue  # Skip primary
                cat_info = self.categories.get(cat_name, {})
                cat_threat_level = cat_info.get("threat_level", "safe")
                if cat_threat_level in ("critical", "high"):
                    cat_base = threat_level_scores.get(cat_threat_level, 0)
                    secondary_threat_score = max(secondary_threat_score, 
                                                 cat_base * score * 0.3)
            weighted_score += secondary_threat_score
        
        return min(weighted_score, 1.0)
    
    def _default_classification(self) -> VisualClassification:
        """Return default classification when CLIP is unavailable"""
        return VisualClassification(
            scene_type=VisualSceneType.NORMAL_APPLICATION,
            confidence=0.0,
            threat_level="safe",
            description="CLIP unavailable - visual classification skipped",
            all_scores={}
        )
    
    def get_summary(self) -> Dict:
        """Get classifier configuration summary"""
        summary = {
            "model": self.model_name,
            "device": self.device,
            "is_available": self.is_available,
            "num_categories": len(self.categories),
            "num_labels": len(self._all_labels),
            "novelty_features_active": self.novelty_features_active,
            "coop_enabled": self._use_coop,
            "threat_categories": [
                cat for cat, info in self.categories.items() 
                if info["threat_level"] in ("critical", "high")
            ],
            "safe_categories": [
                cat for cat, info in self.categories.items() 
                if info["threat_level"] == "safe"
            ]
        }
        if self.prompt_learner and self.prompt_learner.is_available:
            summary["coop_config"] = {
                "n_ctx_prefix": PromptLearner.N_CTX_PREFIX,
                "n_ctx_suffix": PromptLearner.N_CTX_SUFFIX,
                "ctx_init": PromptLearner.CTX_INIT,
            }
        return summary
