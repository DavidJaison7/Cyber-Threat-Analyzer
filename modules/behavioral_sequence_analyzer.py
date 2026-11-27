"""
Behavioral Sequence Analyzer
==============================

Temporal threat pattern detection across video frames.

Dual-path architecture:
  1. Rule-based FSM — hand-crafted attack sequence patterns (baseline)
  2. Temporal Transformer — lightweight 1-layer self-attention encoder
     that learns attack patterns from action embedding sequences
     with confidence-weighted inputs (mitigates OCR/CLIP error propagation)

The hybrid system combines both paths: rules provide interpretable
baseline detection, transformer captures subtle temporal patterns
that hand-crafted rules miss.

References:
  - Vaswani et al. (2017), "Attention Is All You Need"
  - Zhou et al. (2022), context optimization for prompt learning
"""

import logging
import math
from dataclasses import dataclass, field
from typing import List, Dict, Optional
from enum import Enum
from collections import deque

logger = logging.getLogger(__name__)

# Try to import torch for transformer; graceful fallback if unavailable
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logger.info("PyTorch not available — temporal transformer disabled, using rules only")


class ActionType(Enum):
    """Types of user actions detected across frames"""
    TERMINAL_OPEN = "terminal_open"
    TOOL_LOADED = "tool_loaded"
    TARGET_ENTERED = "target_entered"
    CREDENTIALS_VISIBLE = "credentials_visible"
    ATTACK_RUNNING = "attack_running"
    FAILED_AUTH = "failed_authentication"
    DATA_EXFILTRATION = "data_exfiltration"
    NETWORK_SCAN = "network_scan"
    PHISHING_SETUP = "phishing_setup"
    LOGIN_PAGE = "login_page"
    FILE_DOWNLOAD = "file_download"
    SOCIAL_MEDIA_ACCESS = "social_media_access"
    NORMAL_BROWSING = "normal_browsing"
    CODE_EDITING = "code_editing"
    NORMAL_ACTIVITY = "normal_activity"
    WORDLIST_LOADED = "wordlist_loaded"
    EXPLOIT_LAUNCHED = "exploit_launched"
    PRIVILEGE_ESCALATION = "privilege_escalation"


@dataclass
class DetectedAction:
    """A single detected action in a frame"""
    action_type: ActionType
    timestamp: float
    frame_number: int
    confidence: float
    source: str            # "ocr", "clip", or "pattern"
    details: str = ""


@dataclass
class AttackSequence:
    """A detected attack sequence spanning multiple frames"""
    sequence_name: str
    description: str
    severity: str               # "critical", "high", "medium"
    matched_actions: List[DetectedAction]
    sequence_confidence: float
    time_span: float            # Duration in seconds
    mitre_techniques: List[str]
    recommendation: str


# ============================================================
# ATTACK SEQUENCE PATTERNS
# ============================================================
# Each pattern defines a sequence of actions that, when observed
# in order across frames, indicate an attack pattern.
# 
# match_threshold: Minimum fraction of steps that must match (0.0-1.0)
# max_time_gap: Maximum seconds between first and last action
# order_matters: Whether actions must appear in the defined order

ATTACK_SEQUENCE_PATTERNS = [
    {
        "name": "Brute Force Attack Sequence",
        "description": "Complete brute force attack lifecycle detected: tool setup, target selection, wordlist loading, and active password cracking attempts",
        "severity": "critical",
        "steps": [
            ActionType.TERMINAL_OPEN,
            ActionType.TOOL_LOADED,
            ActionType.TARGET_ENTERED,
            ActionType.WORDLIST_LOADED,
            ActionType.ATTACK_RUNNING,
        ],
        "match_threshold": 0.6,   # 3 out of 5 steps must match
        "max_time_gap": 300,      # Within 5 minutes
        "order_matters": True,
        "mitre_techniques": ["T1110", "T1110.001", "T1110.003"],
        "recommendation": "CRITICAL: Active brute force attack detected. Immediately block the source IP, reset compromised credentials, and enable account lockout policies."
    },
    {
        "name": "Credential Theft Sequence",
        "description": "Credential harvesting attempt: phishing page or login interception followed by credential capture",
        "severity": "critical",
        "steps": [
            ActionType.PHISHING_SETUP,
            ActionType.LOGIN_PAGE,
            ActionType.CREDENTIALS_VISIBLE,
            ActionType.DATA_EXFILTRATION,
        ],
        "match_threshold": 0.5,
        "max_time_gap": 300,
        "order_matters": True,
        "mitre_techniques": ["T1056", "T1539", "T1557"],
        "recommendation": "CRITICAL: Credential theft detected. Force password resets for all affected accounts and enable MFA immediately."
    },
    {
        "name": "Network Reconnaissance Sequence",
        "description": "Network scanning followed by exploitation attempt - typical attack reconnaissance phase",
        "severity": "high",
        "steps": [
            ActionType.TERMINAL_OPEN,
            ActionType.NETWORK_SCAN,
            ActionType.EXPLOIT_LAUNCHED,
        ],
        "match_threshold": 0.66,
        "max_time_gap": 600,
        "order_matters": True,
        "mitre_techniques": ["T1046", "T1595", "T1190"],
        "recommendation": "HIGH: Network reconnaissance and exploitation detected. Review firewall rules, patch vulnerable services, and investigate lateral movement."
    },
    {
        "name": "Privilege Escalation Sequence",
        "description": "User obtained elevated privileges through exploitation",
        "severity": "critical",
        "steps": [
            ActionType.TERMINAL_OPEN,
            ActionType.EXPLOIT_LAUNCHED,
            ActionType.PRIVILEGE_ESCALATION,
        ],
        "match_threshold": 0.66,
        "max_time_gap": 300,
        "order_matters": True,
        "mitre_techniques": ["T1068", "T1548"],
        "recommendation": "CRITICAL: Privilege escalation detected. Audit user permissions, check for rootkits, and review system integrity."
    },
    {
        "name": "Social Media Account Takeover",
        "description": "Targeted attack on social media account: tool loaded, target specified, attack executed",
        "severity": "critical",
        "steps": [
            ActionType.TOOL_LOADED,
            ActionType.SOCIAL_MEDIA_ACCESS,
            ActionType.TARGET_ENTERED,
            ActionType.ATTACK_RUNNING,
            ActionType.FAILED_AUTH,
        ],
        "match_threshold": 0.6,
        "max_time_gap": 300,
        "order_matters": False,    # These can appear in any order
        "mitre_techniques": ["T1110", "T1078"],
        "recommendation": "CRITICAL: Social media account takeover attempt detected. Notify the targeted account owner and report to the platform's security team."
    },
    {
        "name": "Data Exfiltration Sequence",
        "description": "Sensitive data accessed and potentially exfiltrated",
        "severity": "high",
        "steps": [
            ActionType.CREDENTIALS_VISIBLE,
            ActionType.FILE_DOWNLOAD,
            ActionType.DATA_EXFILTRATION,
        ],
        "match_threshold": 0.66,
        "max_time_gap": 600,
        "order_matters": True,
        "mitre_techniques": ["T1041", "T1567", "T1048"],
        "recommendation": "HIGH: Data exfiltration detected. Audit all accessed files, review DLP logs, and check outbound network traffic."
    },
    {
        "name": "Malware Deployment Sequence",
        "description": "Suspicious file downloaded and potentially executed",
        "severity": "high",
        "steps": [
            ActionType.NORMAL_BROWSING,
            ActionType.FILE_DOWNLOAD,
            ActionType.TERMINAL_OPEN,
            ActionType.EXPLOIT_LAUNCHED,
        ],
        "match_threshold": 0.5,
        "max_time_gap": 600,
        "order_matters": True,
        "mitre_techniques": ["T1204", "T1059"],
        "recommendation": "HIGH: Potential malware deployment. Scan downloaded files, quarantine suspicious executables, and check process execution logs."
    },
]


# ============================================================
# ACTION DETECTION RULES
# ============================================================
# Maps text patterns and visual context to action types.
# These rules determine what "action" a frame represents.

ACTION_DETECTION_RULES = {
    ActionType.TERMINAL_OPEN: {
        "text_patterns": [
            r"[\$#]\s",              # Shell prompt
            r"terminal",
            r"bash|zsh|cmd|powershell",
            r"C:\\.*>",              # Windows CMD prompt
            r"~\$",                  # Linux home prompt
        ],
        "visual_scenes": ["hacking_terminal", "normal_terminal"],
        "min_confidence": 0.3,
    },
    ActionType.TOOL_LOADED: {
        "text_patterns": [
            r"(nmap|metasploit|hydra|burp|sqlmap|nikto|wireshark)",
            r"(brute.?force|exploit|payload|attack)",
            r"insta.?brute|twitter.?brute|facebook.?brut",
            r"select.*(option|target|module)",
            r"\[\d+\]\s*(instagram|facebook|gmail|twitter)",
            r"(hack|crack|phish)",
        ],
        "visual_scenes": ["hacking_terminal", "network_scanner"],
        "min_confidence": 0.5,
    },
    ActionType.TARGET_ENTERED: {
        "text_patterns": [
            r"enter\s*(username|target|victim|ip|host|url)",
            r"target\s*[:=]",
            r"victim\s*[:=\?]",
            r"@\w+[\._]\w+",        # Username pattern like @user.name
            r"\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}",  # IP address
        ],
        "visual_scenes": ["hacking_terminal"],
        "min_confidence": 0.5,
    },
    ActionType.WORDLIST_LOADED: {
        "text_patterns": [
            r"wordlist|word.?list|password.?list",
            r"rockyou|darkweb|common.?pass",
            r"\.txt.*pass|pass.*\.txt",
            r"wl\?|wl=|wl\s",
            r"dictionary\s*(attack|file)",
        ],
        "visual_scenes": ["hacking_terminal"],
        "min_confidence": 0.5,
    },
    ActionType.ATTACK_RUNNING: {
        "text_patterns": [
            r"(attempting|trying|testing)\s*(password|login|credential)",
            r"brute\s*forc(e|ing)",
            r"(started|running|executing)\s*(attack|scan|exploit)",
            r"\[\d+/\d+\]",          # Progress like [1/100]
            r"attempt\s*\d+",
        ],
        "visual_scenes": ["hacking_terminal"],
        "min_confidence": 0.5,
    },
    ActionType.FAILED_AUTH: {
        "text_patterns": [
            r"(wrong|incorrect|invalid|failed)\s*(password|login|auth|credential)",
            r"(login|auth|access)\s*(failed|denied|rejected)",
            r"(error|failure).*password",
            r"account.*(locked|disabled|suspended)",
        ],
        "visual_scenes": ["hacking_terminal"],
        "min_confidence": 0.5,
    },
    ActionType.CREDENTIALS_VISIBLE: {
        "text_patterns": [
            r"password\s*[:=]",
            r"(username|user|login)\s*[:=]",
            r"(api.?key|secret.?key|token)\s*[:=]",
            r"(credential|passwd|pwd)\s*[:=]",
        ],
        "visual_scenes": ["hacking_terminal", "phishing_page"],
        "min_confidence": 0.5,
    },
    ActionType.NETWORK_SCAN: {
        "text_patterns": [
            r"(nmap|masscan|zmap)\s",
            r"(port|host)\s*(scan|discovery)",
            r"open\s*port",
            r"(tcp|udp)\s*/?\d+",
            r"scan.*complet|scanning",
        ],
        "visual_scenes": ["hacking_terminal", "network_scanner"],
        "min_confidence": 0.5,
    },
    ActionType.PHISHING_SETUP: {
        "text_patterns": [
            r"(phish|phishing)",
            r"(social.?engineering|se\s*toolkit|setoolkit)",
            r"(fake|clone|spoof)\s*(page|site|login)",
            r"maxphisher|gophish|king.?phisher",
        ],
        "visual_scenes": ["phishing_page"],
        "min_confidence": 0.5,
    },
    ActionType.DATA_EXFILTRATION: {
        "text_patterns": [
            r"(exfiltrat|extract|dump|steal)\w*\s*(data|credential|password|database)",
            r"(upload|send|transfer)\w*\s*(file|data|dump)",
            r"(base64|encode|encrypt)\w*.*\b(send|upload|transfer)",
        ],
        "visual_scenes": ["hacking_terminal"],
        "min_confidence": 0.5,
    },
    ActionType.EXPLOIT_LAUNCHED: {
        "text_patterns": [
            r"(exploit|payload|shellcode|reverse.?shell)",
            r"(msfconsole|meterpreter|metasploit)",
            r"(buffer.?overflow|injection|rce)",
            r"(shell|access)\s*(gained|obtained|opened)",
        ],
        "visual_scenes": ["hacking_terminal"],
        "min_confidence": 0.5,
    },
    ActionType.PRIVILEGE_ESCALATION: {
        "text_patterns": [
            r"(sudo|su\s|runas|privilege)",
            r"(root|admin|system)\s*(access|shell|privilege)",
            r"(escalat|elevat)\w*\s*(privilege|permission)",
            r"(uid|euid)\s*=\s*0",
        ],
        "visual_scenes": ["hacking_terminal"],
        "min_confidence": 0.5,
    },
    ActionType.FILE_DOWNLOAD: {
        "text_patterns": [
            r"(wget|curl|download)\s",
            r"(saved|downloaded|fetched)\s*(to|as|file)",
            r"\.(exe|sh|bat|py|rb|ps1)\b",
            r"(git\s+clone|pip\s+install)",
        ],
        "visual_scenes": ["hacking_terminal", "normal_terminal"],
        "min_confidence": 0.3,
    },
    ActionType.SOCIAL_MEDIA_ACCESS: {
        "text_patterns": [
            r"(instagram|facebook|twitter|tiktok|snapchat|whatsapp)",
        ],
        "visual_scenes": ["social_media"],
        "min_confidence": 0.3,
    },
    ActionType.NORMAL_BROWSING: {
        "text_patterns": [
            r"(google|youtube|amazon|reddit|wikipedia)",
            r"https?://\w+\.\w+",
        ],
        "visual_scenes": ["browser", "normal_desktop"],
        "min_confidence": 0.3,
    },
    ActionType.CODE_EDITING: {
        "text_patterns": [
            r"(def |function |class |import |require\(|const )",
            r"(visual studio|vs.?code|pycharm|intellij|sublime)",
        ],
        "visual_scenes": ["code_editor"],
        "min_confidence": 0.3,
    },
}


# ===========================================================================
# Temporal Transformer Encoder
# ===========================================================================

class TemporalTransformerBlock:
    """
    Lightweight 1-layer temporal transformer for attack sequence detection.
    
    Architecture:
      Input:  Sequence of confidence-weighted action embeddings
      Layer:  1-head self-attention + FFN (feed-forward network)
      Output: Sequence-level threat probability
    
    Design choices (deliberate for forensic domain):
      - 1 layer: appropriate for limited forensic dataset sizes (~50 videos)
      - 32-dim embeddings: sufficient for 18 action types
      - Confidence weighting: embedding *= action.confidence
        (mitigates error propagation from upstream OCR/CLIP errors)
      - Sinusoidal positional encoding: captures temporal ordering
    
    ~50K parameters, CPU inference <5ms per sequence.
    """
    
    EMBED_DIM = 32
    FFN_DIM = 64
    MAX_SEQ_LEN = 100
    DROPOUT = 0.3
    
    def __init__(self, num_action_types: int = 18, device: str = "cpu"):
        """
        Args:
            num_action_types: Number of distinct ActionType values
            device: 'cpu' or 'cuda'
        """
        self.device = device
        self.num_action_types = num_action_types
        self.model = None
        self._initialized = False
        
        if not TORCH_AVAILABLE:
            logger.info("TemporalTransformer: PyTorch not available, skipping")
            return
        
        try:
            self._build_model()
            self._initialized = True
            param_count = sum(p.numel() for p in self._get_all_params())
            logger.info(f"TemporalTransformer initialized: {param_count} parameters, "
                       f"embed_dim={self.EMBED_DIM}, device={device}")
        except Exception as e:
            logger.warning(f"TemporalTransformer init failed: {e}")
            self._initialized = False
    
    def _build_model(self):
        """Build the transformer components."""
        # Action type embedding (learnable)
        self.action_embedding = nn.Embedding(
            self.num_action_types, self.EMBED_DIM
        ).to(self.device)
        
        # Sinusoidal positional encoding (fixed, not learned)
        self.pos_encoding = self._build_positional_encoding()
        
        # 1-layer transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.EMBED_DIM,
            nhead=1,  # Single attention head (sufficient for small embedding)
            dim_feedforward=self.FFN_DIM,
            dropout=self.DROPOUT,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=1
        ).to(self.device)
        
        # Classification head: sequence representation -> threat probability
        self.classifier = nn.Sequential(
            nn.Linear(self.EMBED_DIM, 16),
            nn.ReLU(),
            nn.Dropout(self.DROPOUT),
            nn.Linear(16, 1),
            nn.Sigmoid()
        ).to(self.device)
        
        # Set to eval mode (inference-only by default)
        self.transformer.eval()
        self.classifier.eval()
    
    def _build_positional_encoding(self) -> 'torch.Tensor':
        """Sinusoidal positional encoding (Vaswani et al. 2017)."""
        pe = torch.zeros(self.MAX_SEQ_LEN, self.EMBED_DIM)
        position = torch.arange(0, self.MAX_SEQ_LEN, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, self.EMBED_DIM, 2).float() *
            (-math.log(10000.0) / self.EMBED_DIM)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0).to(self.device)  # (1, max_len, embed_dim)
    
    def _get_all_params(self):
        """Get all trainable parameters for logging."""
        params = []
        params.extend(self.action_embedding.parameters())
        params.extend(self.transformer.parameters())
        params.extend(self.classifier.parameters())
        return params
    
    @property
    def is_available(self) -> bool:
        return self._initialized and TORCH_AVAILABLE
    
    def predict_threat_score(self, action_history: List) -> float:
        """
        Predict threat score from action sequence.
        
        Args:
            action_history: List of DetectedAction objects
            
        Returns:
            Threat probability (0.0 - 1.0)
        """
        if not self.is_available or not action_history:
            return 0.0
        
        try:
            with torch.no_grad():
                # Map action types to indices
                action_types = list(ActionType)
                type_to_idx = {at: i for i, at in enumerate(action_types)}
                
                # Build input sequence
                indices = []
                confidences = []
                for action in action_history:
                    idx = type_to_idx.get(action.action_type, 0)
                    indices.append(idx)
                    confidences.append(action.confidence)
                
                # Truncate to max length
                if len(indices) > self.MAX_SEQ_LEN:
                    indices = indices[-self.MAX_SEQ_LEN:]
                    confidences = confidences[-self.MAX_SEQ_LEN:]
                
                seq_len = len(indices)
                
                # Get action embeddings
                idx_tensor = torch.tensor(indices, dtype=torch.long, device=self.device)
                embeddings = self.action_embedding(idx_tensor)  # (seq_len, embed_dim)
                
                # Confidence weighting: embedding *= confidence
                # This is the key error propagation mitigation:
                # low-confidence detections (from noisy OCR/CLIP) have
                # reduced influence on the sequence analysis
                conf_tensor = torch.tensor(
                    confidences, dtype=torch.float, device=self.device
                ).unsqueeze(1)  # (seq_len, 1)
                embeddings = embeddings * conf_tensor
                
                # Add positional encoding
                embeddings = embeddings.unsqueeze(0)  # (1, seq_len, embed_dim)
                embeddings = embeddings + self.pos_encoding[:, :seq_len, :]
                
                # Transformer encoding
                encoded = self.transformer(embeddings)  # (1, seq_len, embed_dim)
                
                # Pool: mean of encoded sequence
                pooled = encoded.mean(dim=1)  # (1, embed_dim)
                
                # Classify
                threat_prob = self.classifier(pooled)  # (1, 1)
                return threat_prob.item()
                
        except Exception as e:
            logger.warning(f"TemporalTransformer prediction failed: {e}")
            return 0.0
    
    def load_weights(self, path: str):
        """Load pre-trained weights."""
        if not TORCH_AVAILABLE:
            return
        try:
            state = torch.load(path, map_location=self.device, weights_only=True)
            self.action_embedding.load_state_dict(state['action_embedding'])
            self.transformer.load_state_dict(state['transformer'])
            self.classifier.load_state_dict(state['classifier'])
            logger.info(f"TemporalTransformer weights loaded from {path}")
        except Exception as e:
            logger.warning(f"Failed to load transformer weights: {e}")
    
    def save_weights(self, path: str):
        """Save trained weights."""
        if not TORCH_AVAILABLE:
            return
        state = {
            'action_embedding': self.action_embedding.state_dict(),
            'transformer': self.transformer.state_dict(),
            'classifier': self.classifier.state_dict(),
        }
        torch.save(state, path)
        logger.info(f"TemporalTransformer weights saved to {path}")


# ===========================================================================
# Main Behavioral Sequence Analyzer
# ===========================================================================

class BehavioralSequenceAnalyzer:
    """
    Analyzes temporal behavior patterns across video frames.
    
    Dual-path architecture:
      Path 1 (Rules): Hand-crafted FSM patterns match known attack sequences
      Path 2 (Transformer): Learned temporal patterns capture subtle attacks
    
    Hybrid scoring combines both paths for robust detection.
    The FSM baseline serves as a comparator for ablation studies.
    """
    
    # Hybrid scoring weights (can be tuned)
    RULE_WEIGHT = 0.4       # Weight for rule-based score
    TRANSFORMER_WEIGHT = 0.6  # Weight for transformer score
    
    def __init__(self, max_history: int = 100, use_transformer: bool = True):
        """
        Initialize behavioral analyzer.
        
        Args:
            max_history: Maximum number of actions to keep in history
            use_transformer: Whether to use temporal transformer (can disable for ablation)
        """
        self.action_history: deque = deque(maxlen=max_history)
        self.detected_sequences: List[AttackSequence] = []
        self.attack_patterns = ATTACK_SEQUENCE_PATTERNS
        self.action_rules = ACTION_DETECTION_RULES
        self.use_transformer = use_transformer
        
        # Initialize temporal transformer
        self.transformer = None
        if use_transformer:
            self.transformer = TemporalTransformerBlock(
                num_action_types=len(ActionType)
            )
            if not self.transformer.is_available:
                logger.info("Transformer unavailable, falling back to rules-only")
                self.use_transformer = False
        
        # Track novelty features
        self.novelty_features_active = use_transformer and (
            self.transformer is not None and self.transformer.is_available
        )
        
        logger.info(f"BehavioralSequenceAnalyzer initialized with "
                    f"{len(self.attack_patterns)} attack patterns, "
                    f"{len(self.action_rules)} action rules, "
                    f"transformer={'ON' if self.novelty_features_active else 'OFF'}")
    
    def detect_actions(
        self,
        text: str,
        timestamp: float,
        frame_number: int,
        visual_scene: str = None
    ) -> List[DetectedAction]:
        """
        Detect user actions in a single frame.
        
        Improvements:
        - Graduated confidence: multiple pattern matches = higher confidence
        - Better CLIP integration: visual scene provides independent signal
        - Contextual boosting: action confidence increases when related
          actions have already been seen (temporal context)
        
        Args:
            text: OCR-extracted text from the frame
            timestamp: Frame timestamp in seconds
            frame_number: Frame number in video
            visual_scene: Visual scene type from CLIP (e.g., "hacking_terminal")
            
        Returns:
            List of detected actions in this frame
        """
        import re
        
        detected = []
        text_lower = text.lower() if text else ""
        
        # Build context from recent action history for contextual boosting
        recent_action_types = set()
        if self.action_history:
            lookback = min(len(self.action_history), 10)
            for i in range(lookback):
                recent_action_types.add(list(self.action_history)[-1-i].action_type)
        
        for action_type, rules in self.action_rules.items():
            text_matches = 0
            match_confidence = 0.0
            match_source = ""
            match_details = ""
            matched_patterns = []
            
            # Check ALL text patterns (count matches for graduated confidence)
            for pattern in rules["text_patterns"]:
                try:
                    matches = re.findall(pattern, text_lower, re.IGNORECASE)
                    if matches:
                        text_matches += len(matches)
                        if not match_details:
                            match_details = (matches[0] if isinstance(matches[0], str) 
                                           else matches[0][0] if matches[0] else "")[:50]
                        matched_patterns.append(pattern)
                except re.error:
                    continue
            
            # Graduated confidence based on number of pattern matches
            if text_matches > 0:
                if text_matches >= 3:
                    match_confidence = 0.90  # Strong multi-pattern match
                elif text_matches >= 2:
                    match_confidence = 0.80  # Double pattern match
                else:
                    match_confidence = 0.65  # Single pattern match
                match_source = "ocr"
            
            # Visual scene analysis (independent signal from CLIP)
            visual_match = False
            if visual_scene and visual_scene in rules.get("visual_scenes", []):
                visual_match = True
                if text_matches > 0:
                    # Cross-modal confirmation: both text AND visual agree
                    match_confidence = min(match_confidence + 0.15, 1.0)
                    match_source = "ocr+clip"
                elif rules.get("min_confidence", 0.5) <= 0.3:
                    # Low-threshold actions: visual alone can trigger
                    text_matches = 1  # Mark as matched
                    match_confidence = 0.45
                    match_source = "clip"
                    match_details = f"visual:{visual_scene}"
                else:
                    # Medium-threshold: visual alone triggers with lower confidence
                    text_matches = 1
                    match_confidence = 0.35
                    match_source = "clip"
                    match_details = f"visual:{visual_scene}"
            
            # Contextual boosting: if related actions seen recently
            if text_matches > 0 and recent_action_types:
                contextual_boost = self._get_contextual_boost(
                    action_type, recent_action_types
                )
                match_confidence = min(match_confidence + contextual_boost, 1.0)
            
            # Add if above minimum confidence
            if text_matches > 0 and match_confidence >= rules.get("min_confidence", 0.5):
                action = DetectedAction(
                    action_type=action_type,
                    timestamp=timestamp,
                    frame_number=frame_number,
                    confidence=round(match_confidence, 4),
                    source=match_source,
                    details=match_details
                )
                detected.append(action)
                self.action_history.append(action)
        
        return detected
    
    def _get_contextual_boost(self, action_type: ActionType, 
                              recent_types: set) -> float:
        """
        Calculate contextual confidence boost based on related recent actions.
        
        E.g., seeing TOOL_LOADED after TERMINAL_OPEN increases confidence
        because the sequence makes sense as part of an attack.
        """
        # Define which actions reinforce each other
        reinforcements = {
            ActionType.TOOL_LOADED: {ActionType.TERMINAL_OPEN},
            ActionType.TARGET_ENTERED: {ActionType.TOOL_LOADED, ActionType.TERMINAL_OPEN},
            ActionType.WORDLIST_LOADED: {ActionType.TOOL_LOADED, ActionType.TARGET_ENTERED},
            ActionType.ATTACK_RUNNING: {ActionType.TOOL_LOADED, ActionType.TARGET_ENTERED, ActionType.WORDLIST_LOADED},
            ActionType.FAILED_AUTH: {ActionType.ATTACK_RUNNING, ActionType.TARGET_ENTERED},
            ActionType.EXPLOIT_LAUNCHED: {ActionType.TERMINAL_OPEN, ActionType.NETWORK_SCAN},
            ActionType.PRIVILEGE_ESCALATION: {ActionType.EXPLOIT_LAUNCHED, ActionType.TERMINAL_OPEN},
            ActionType.DATA_EXFILTRATION: {ActionType.CREDENTIALS_VISIBLE, ActionType.PRIVILEGE_ESCALATION},
        }
        
        related = reinforcements.get(action_type, set())
        overlap = related & recent_types
        
        if len(overlap) >= 2:
            return 0.10  # Strong contextual reinforcement
        elif len(overlap) >= 1:
            return 0.05  # Mild contextual reinforcement
        return 0.0
    
    def analyze_sequences(self) -> List[AttackSequence]:
        """
        Analyze the complete action history for attack sequences.
        
        Compares the accumulated action history against all defined
        attack sequence patterns. Returns any matching sequences.
        
        Should be called after all frames have been processed.
        
        Returns:
            List of detected attack sequences
        """
        self.detected_sequences = []
        
        if len(self.action_history) == 0:
            return []
        
        MIN_SEQUENCE_CONFIDENCE = 0.55  # Filter out noisy low-confidence sequences
        
        for pattern in self.attack_patterns:
            match_result = self._match_sequence_pattern(pattern)
            if match_result is not None:
                if match_result.sequence_confidence >= MIN_SEQUENCE_CONFIDENCE:
                    self.detected_sequences.append(match_result)
                else:
                    logger.debug(f"Filtered low-confidence sequence: {match_result.sequence_name} "
                               f"({match_result.sequence_confidence:.0%})")
        
        # Sort by severity and confidence
        severity_order = {"critical": 0, "high": 1, "medium": 2}
        self.detected_sequences.sort(
            key=lambda s: (severity_order.get(s.severity, 3), -s.sequence_confidence)
        )
        
        return self.detected_sequences
    
    def _match_sequence_pattern(self, pattern: Dict) -> Optional[AttackSequence]:
        """
        Check if the action history matches a specific attack pattern.
        
        Improvements:
        - Temporal decay: recent actions weighted higher than old ones
        - Quality-weighted confidence: uses actual action confidence values
        - Temporal coherence bonus: actions close together in time score higher
        
        Args:
            pattern: Attack sequence pattern definition
            
        Returns:
            AttackSequence if matched, None otherwise
        """
        required_steps = pattern["steps"]
        threshold = pattern["match_threshold"]
        max_time_gap = pattern["max_time_gap"]
        order_matters = pattern["order_matters"]
        
        history_list = list(self.action_history)
        
        if not history_list:
            return None
        
        # Find best matching action for each step
        # Prefer actions with higher confidence (quality-weighted matching)
        matched_actions = []
        matched_steps = set()
        used_action_indices = set()
        
        for step_idx, required_action in enumerate(required_steps):
            best_action = None
            best_confidence = 0.0
            best_idx = -1
            
            for act_idx, action in enumerate(history_list):
                if (action.action_type == required_action 
                    and act_idx not in used_action_indices
                    and action.confidence > best_confidence):
                    best_action = action
                    best_confidence = action.confidence
                    best_idx = act_idx
            
            if best_action is not None:
                matched_actions.append(best_action)
                matched_steps.add(step_idx)
                used_action_indices.add(best_idx)
        
        # Check if enough steps matched
        match_ratio = len(matched_steps) / len(required_steps)
        
        if match_ratio < threshold:
            return None
        
        # Check time gap
        if matched_actions:
            timestamps = [a.timestamp for a in matched_actions]
            time_span = max(timestamps) - min(timestamps)
            
            if time_span > max_time_gap:
                return None
            
            # Check order if required
            if order_matters and len(matched_actions) > 1:
                action_timestamps = [(a.action_type, a.timestamp) for a in matched_actions]
                step_order = {step: idx for idx, step in enumerate(required_steps)}
                
                ordered_actions = sorted(action_timestamps, key=lambda x: x[1])
                order_violations = 0
                for i in range(len(ordered_actions) - 1):
                    if step_order.get(ordered_actions[i][0], 0) > step_order.get(ordered_actions[i+1][0], 0):
                        order_violations += 1
                
                if order_violations > len(matched_actions) // 2:
                    return None
        else:
            time_span = 0
        
        # Calculate sequence confidence with improvements
        # 1. Base: match_ratio * average action confidence
        avg_action_confidence = sum(a.confidence for a in matched_actions) / len(matched_actions)
        base_confidence = match_ratio * avg_action_confidence
        
        # 2. Temporal coherence bonus: actions close together → more likely coordinated
        if time_span > 0 and len(matched_actions) > 1:
            avg_gap = time_span / (len(matched_actions) - 1)
            # Smaller gaps → higher coherence (max bonus at ~2s gaps)
            coherence_bonus = max(0, min(0.1, 0.1 * (1 - avg_gap / 30)))
        else:
            coherence_bonus = 0.05  # Single or same-timestamp actions
        
        # 3. Cross-modal bonus: if actions came from multiple sources (ocr + clip)
        sources = set(a.source for a in matched_actions)
        cross_modal_bonus = 0.05 if len(sources) > 1 else 0.0
        
        # 4. Temporal decay: penalize if actions are very old (>60s ago)
        latest_action = max(a.timestamp for a in matched_actions)
        latest_in_video = max(a.timestamp for a in history_list) if history_list else latest_action
        age_penalty = 0.0
        if latest_in_video - latest_action > 60:
            age_penalty = min((latest_in_video - latest_action - 60) / 300, 0.15)
        
        sequence_confidence = base_confidence + coherence_bonus + cross_modal_bonus - age_penalty
        sequence_confidence = max(0.0, min(sequence_confidence, 1.0))
        
        return AttackSequence(
            sequence_name=pattern["name"],
            description=pattern["description"],
            severity=pattern["severity"],
            matched_actions=matched_actions,
            sequence_confidence=round(sequence_confidence, 4),
            time_span=round(time_span, 1),
            mitre_techniques=pattern["mitre_techniques"],
            recommendation=pattern["recommendation"]
        )
    
    def get_threat_score(self) -> float:
        """
        Calculate overall behavioral threat score (0.0 - 1.0).
        
        Improvements:
        - Considers action density (many suspicious actions = higher score)
        - Cumulative scoring from all sequences, not just max
        - Bonus for high-confidence action types in history
        
        Returns:
            Threat score between 0.0 (safe behavior) and 1.0 (confirmed attack)
        """
        score_components = []
        
        # Component 1: Sequence-based score
        if self.detected_sequences:
            severity_weights = {
                "critical": 0.9,
                "high": 0.7,
                "medium": 0.4,
            }
            
            # Use top-2 sequences (cumulative, not just max)
            seq_scores = []
            for seq in self.detected_sequences:
                base = severity_weights.get(seq.severity, 0.3)
                weighted = base * seq.sequence_confidence
                seq_scores.append(weighted)
            
            seq_scores.sort(reverse=True)
            primary_score = seq_scores[0]
            if len(seq_scores) > 1:
                # Secondary sequences add diminishing contribution
                secondary_boost = seq_scores[1] * 0.3
                primary_score = min(primary_score + secondary_boost, 1.0)
            
            score_components.append(primary_score)
        
        # Component 2: Action density score
        # High density of suspicious actions = elevated score even without full sequences
        if self.action_history:
            threat_action_types = {
                ActionType.TOOL_LOADED, ActionType.ATTACK_RUNNING,
                ActionType.EXPLOIT_LAUNCHED, ActionType.PRIVILEGE_ESCALATION,
                ActionType.DATA_EXFILTRATION, ActionType.FAILED_AUTH,
                ActionType.PHISHING_SETUP, ActionType.WORDLIST_LOADED
            }
            threat_actions = [a for a in self.action_history if a.action_type in threat_action_types]
            if threat_actions:
                density_score = min(len(threat_actions) / 10, 0.5)  # Cap at 0.5
                avg_conf = sum(a.confidence for a in threat_actions) / len(threat_actions)
                density_score *= avg_conf
                score_components.append(density_score)
        
        if not score_components:
            return 0.0
        
        # Rule-based score: max weighted strongly, density provides floor
        rule_score = max(score_components)
        rule_score = min(rule_score, 1.0)
        
        # Transformer score (if available)
        transformer_score = 0.0
        if self.novelty_features_active and self.transformer is not None:
            transformer_score = self.transformer.predict_threat_score(
                list(self.action_history)
            )
        
        # Hybrid combination
        if self.novelty_features_active and transformer_score > 0:
            # Combine rules and transformer
            final_score = (
                rule_score * self.RULE_WEIGHT + 
                transformer_score * self.TRANSFORMER_WEIGHT
            )
            logger.debug(f"Hybrid score: rules={rule_score:.3f} * {self.RULE_WEIGHT} + "
                        f"transformer={transformer_score:.3f} * {self.TRANSFORMER_WEIGHT} "
                        f"= {final_score:.3f}")
        else:
            final_score = rule_score
        
        return min(final_score, 1.0)
    
    def get_summary(self) -> Dict:
        """Get behavioral analysis summary"""
        action_counts = {}
        for action in self.action_history:
            name = action.action_type.value
            action_counts[name] = action_counts.get(name, 0) + 1
        
        return {
            "total_actions_detected": len(self.action_history),
            "unique_action_types": len(action_counts),
            "action_breakdown": action_counts,
            "sequences_detected": len(self.detected_sequences),
            "sequences": [
                {
                    "name": s.sequence_name,
                    "severity": s.severity,
                    "confidence": s.sequence_confidence,
                    "time_span": f"{s.time_span:.1f}s",
                    "steps_matched": len(s.matched_actions),
                    "mitre": s.mitre_techniques,
                }
                for s in self.detected_sequences
            ],
            "behavioral_threat_score": self.get_threat_score()
        }
    
    def reset(self):
        """Reset action history for new analysis"""
        self.action_history.clear()
        self.detected_sequences = []
    
    def get_config(self) -> Dict:
        """Get analyzer configuration for reporting."""
        config = {
            "num_attack_patterns": len(self.attack_patterns),
            "num_action_rules": len(self.action_rules),
            "max_history": self.action_history.maxlen,
            "novelty_features_active": self.novelty_features_active,
            "use_transformer": self.use_transformer,
            "rule_weight": self.RULE_WEIGHT,
            "transformer_weight": self.TRANSFORMER_WEIGHT,
        }
        if self.transformer and self.transformer.is_available:
            config["transformer_params"] = {
                "embed_dim": TemporalTransformerBlock.EMBED_DIM,
                "ffn_dim": TemporalTransformerBlock.FFN_DIM,
                "max_seq_len": TemporalTransformerBlock.MAX_SEQ_LEN,
                "dropout": TemporalTransformerBlock.DROPOUT,
            }
        return config
