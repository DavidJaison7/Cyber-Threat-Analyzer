"""
Multi-Modal Threat Fusion Engine
==================================

Combines signals from OCR, CLIP visual classification,
and behavioral sequence analysis using:

1. Cross-Modal Attention — learned dynamic weights per frame
2. Dempster-Shafer Evidence Theory — proper belief mass combination
   with conflict handling (Murphy's modification when K > 0.8)
3. Uncertainty Quantification — Pl(threat) - Bel(threat) gap
4. Weighted fusion with cross-modal confirmation (legacy fallback)

References:
  - Dempster (1967), "Upper and lower probabilities induced by
    a multivalued mapping"
  - Shafer (1976), "A Mathematical Theory of Evidence"
  - Murphy (2000), "Combining belief functions when evidence conflicts"
"""

import logging
import math
from dataclasses import dataclass, field
from typing import List, Dict, Tuple
from enum import Enum

logger = logging.getLogger(__name__)


class FusionStrategy(Enum):
    """Fusion strategies for combining multi-modal signals"""
    WEIGHTED_AVERAGE = "weighted_average"
    MAX_CONFIDENCE = "max_confidence"
    BAYESIAN = "bayesian"  # Legacy naive Bayesian (kept for backward compat)
    DEMPSTER_SHAFER = "dempster_shafer"  # Proper DS evidence combination
    ATTENTION_FUSION = "attention_fusion"  # Cross-modal attention + DS



@dataclass 
class FusedThreatAssessment:
    """Final fused threat assessment for a frame"""
    # Overall scores
    fused_threat_score: float          # 0.0 - 1.0
    fused_confidence: float            # 0.0 - 1.0
    risk_level: str                    # "critical", "high", "medium", "low", "safe"
    
    # Per-modality scores
    ocr_score: float
    visual_score: float
    behavioral_score: float
    
    # Cross-modal analysis
    modality_agreement: float          # How much do the channels agree (0.0 - 1.0)
    confirmation_bonus: float          # Bonus from cross-modal confirmation
    
    # Explanation
    explanation: str
    contributing_factors: List[str] = field(default_factory=list)
    
    # Dempster-Shafer uncertainty quantification
    uncertainty: float = 0.0          # Pl(threat) - Bel(threat)
    belief_threat: float = 0.0        # Bel(threat) — lower bound
    plausibility_threat: float = 0.0  # Pl(threat) — upper bound
    ds_conflict: float = 0.0          # K (conflict mass between sources)
    needs_human_review: bool = False  # True when uncertainty > threshold


@dataclass
class VideoThreatAssessment:
    """Overall fused assessment for the entire video"""
    overall_risk_level: str
    overall_risk_score: float
    fused_confidence: float
    
    # Modality contributions
    ocr_contribution: float
    visual_contribution: float
    behavioral_contribution: float
    
    # Analysis metadata
    total_frames: int
    threat_frames: int
    safe_frames: int
    
    # Cross-modal insights
    modality_agreement: float
    attack_sequences_detected: int
    visual_threats_detected: int
    text_threats_detected: int
    
    # Detailed explanation
    summary: str
    modality_details: Dict = field(default_factory=dict)
    
    # Dempster-Shafer video-level uncertainty
    avg_uncertainty: float = 0.0
    max_uncertainty: float = 0.0
    human_review_frames: int = 0


# ===========================================================================
# Dempster-Shafer Evidence Theory Implementation
# ===========================================================================

class DempsterShaferEngine:
    """
    Proper Dempster-Shafer evidence combination.
    
    Each modality produces a Basic Probability Assignment (BPA / mass function)
    over the frame of discernment: {threat, safe, Θ} where Θ represents
    uncertainty (the entire frame of discernment).
    
    Combination uses Dempster's rule with Murphy's averaging modification
    when conflict K exceeds 0.8 (to avoid instability).
    
    References:
        Dempster (1967), Shafer (1976), Murphy (2000)
    """
    
    CONFLICT_THRESHOLD = 0.8  # Switch to Murphy's rule above this
    
    @staticmethod
    def build_mass_function(
        threat_score: float,
        modality_confidence: float
    ) -> Dict[str, float]:
        """
        Build a proper BPA (mass function) from a modality's threat score.
        
        The key insight: uncertainty mass comes from the modality's own
        confidence level. A modality that is unsure assigns more mass
        to the uncertain set Θ.
        
        Args:
            threat_score: Raw threat score from modality (0-1)
            modality_confidence: How confident the modality is (0-1)
            
        Returns:
            Mass function: {"threat": m, "safe": m, "uncertain": m}
        """
        # Uncertainty = 1 - modality_confidence
        # This is what makes DS meaningful vs naive Bayes
        uncertainty = max(0.0, 1.0 - modality_confidence)
        certainty = 1.0 - uncertainty
        
        m_threat = threat_score * certainty
        m_safe = (1.0 - threat_score) * certainty
        m_uncertain = uncertainty
        
        # Normalize to ensure sum = 1.0
        total = m_threat + m_safe + m_uncertain
        if total > 0:
            m_threat /= total
            m_safe /= total
            m_uncertain /= total
        
        return {
            "threat": m_threat,
            "safe": m_safe,
            "uncertain": m_uncertain
        }
    
    @staticmethod
    def combine_two(m1: Dict[str, float], m2: Dict[str, float]) -> Tuple[Dict[str, float], float]:
        """
        Combine two mass functions using Dempster's rule of combination.
        
        For focal elements A, B:
            m12(C) = (1/(1-K)) * sum(m1(A)*m2(B)) for all A∩B=C
        where K = sum(m1(A)*m2(B)) for all A∩B=∅ (conflict mass)
        
        Returns:
            Combined mass function and conflict K
        """
        # Frame of discernment: {threat}, {safe}, Θ={threat,safe}
        # Intersection rules:
        #   threat ∩ threat = threat
        #   safe ∩ safe = safe 
        #   threat ∩ safe = ∅ (conflict!)
        #   X ∩ Θ = X (uncertain supports anything)
        #   Θ ∩ Θ = Θ
        
        m_combined = {"threat": 0.0, "safe": 0.0, "uncertain": 0.0}
        conflict = 0.0
        
        intersections = {
            ("threat", "threat"): "threat",
            ("threat", "safe"): None,  # conflict
            ("threat", "uncertain"): "threat",
            ("safe", "threat"): None,  # conflict
            ("safe", "safe"): "safe",
            ("safe", "uncertain"): "safe",
            ("uncertain", "threat"): "threat",
            ("uncertain", "safe"): "safe",
            ("uncertain", "uncertain"): "uncertain",
        }
        
        for (a, b), result in intersections.items():
            product = m1[a] * m2[b]
            if result is None:
                conflict += product
            else:
                m_combined[result] += product
        
        # Normalize by (1-K) — Dempster's rule
        if conflict < 1.0:
            normalizer = 1.0 / (1.0 - conflict)
            for key in m_combined:
                m_combined[key] *= normalizer
        else:
            # Total conflict: fall back to equal distribution
            m_combined = {"threat": 0.33, "safe": 0.34, "uncertain": 0.33}
        
        return m_combined, conflict
    
    @classmethod
    def combine_all(
        cls,
        mass_functions: List[Dict[str, float]]
    ) -> Tuple[Dict[str, float], float]:
        """
        Combine multiple mass functions.
        
        Uses standard Dempster's rule when conflict < 0.8.
        Switches to Murphy's averaging when conflict >= 0.8
        (avoids counter-intuitive results from high conflict).
        
        Args:
            mass_functions: List of BPAs from each modality
            
        Returns:
            Combined mass function and max conflict encountered
        """
        if not mass_functions:
            return {"threat": 0.0, "safe": 0.0, "uncertain": 1.0}, 0.0
        
        if len(mass_functions) == 1:
            return mass_functions[0], 0.0
        
        # First pass: check conflict level
        _, initial_conflict = cls.combine_two(mass_functions[0], mass_functions[1])
        
        if initial_conflict >= cls.CONFLICT_THRESHOLD:
            # Murphy's modification: average all mass functions first,
            # then combine the average with itself n-1 times
            logger.info(f"DS conflict K={initial_conflict:.3f} >= {cls.CONFLICT_THRESHOLD}, "
                       f"using Murphy's averaging modification")
            
            avg_mass = {"threat": 0.0, "safe": 0.0, "uncertain": 0.0}
            n = len(mass_functions)
            for mf in mass_functions:
                for key in avg_mass:
                    avg_mass[key] += mf[key] / n
            
            # Combine average with itself n-1 times
            result = avg_mass
            max_k = initial_conflict
            for _ in range(n - 1):
                result, k = cls.combine_two(result, avg_mass)
                max_k = max(max_k, k)
            
            return result, max_k
        
        # Standard sequential Dempster's combination
        result = mass_functions[0]
        max_conflict = 0.0
        for i in range(1, len(mass_functions)):
            result, k = cls.combine_two(result, mass_functions[i])
            max_conflict = max(max_conflict, k)
        
        return result, max_conflict
    
    @staticmethod
    def compute_belief_plausibility(
        combined_mass: Dict[str, float]
    ) -> Tuple[float, float, float]:
        """
        Compute Belief and Plausibility for the "threat" hypothesis.
        
        Bel(threat) = m(threat)  (mass of subsets ⊆ {threat})
        Pl(threat) = m(threat) + m(uncertain)  (mass of subsets ∩ {threat} ≠ ∅)
        Uncertainty = Pl - Bel  (the gap = how much is unknown)
        
        Returns:
            (belief, plausibility, uncertainty)
        """
        bel = combined_mass.get("threat", 0.0)
        pl = bel + combined_mass.get("uncertain", 0.0)
        uncertainty = pl - bel
        return bel, pl, uncertainty


# ===========================================================================
# Cross-Modal Attention
# ===========================================================================

class CrossModalAttention:
    """
    Learned cross-modal attention weights.
    
    Instead of fixed weights (0.50/0.25/0.25), computes attention
    scores dynamically based on:
    1. Signal strength (how strong each modality's detection is)
    2. Signal entropy (how certain each modality is)
    3. Cross-modality alignment (do modalities agree?)
    
    Uses softmax over computed attention logits — no PyTorch needed,
    pure numpy/math.
    """
    
    def __init__(self, temperature: float = 0.5):
        """
        Args:
            temperature: Softmax temperature. Lower = sharper attention.
                        0.5 gives moderate sharpness.
        """
        self.temperature = temperature
        # Learnable bias per modality (can be tuned)
        # These represent prior belief in each modality's informativeness
        self.modality_bias = {
            "ocr": 0.3,       # Text patterns are strong evidence
            "visual": 0.1,    # CLIP is a weaker single signal
            "behavioral": 0.2  # Temporal patterns are medium evidence
        }
    
    def compute_attention_weights(
        self,
        scores: Dict[str, float],
        confidences: Dict[str, float]
    ) -> Dict[str, float]:
        """
        Compute attention weights for each modality.
        
        Args:
            scores: {"ocr": 0-1, "visual": 0-1, "behavioral": 0-1}
            confidences: {"ocr": 0-1, "visual": 0-1, "behavioral": 0-1}
            
        Returns:
            Attention weights summing to 1.0
        """
        logits = {}
        
        for modality in ["ocr", "visual", "behavioral"]:
            score = scores.get(modality, 0.0)
            conf = confidences.get(modality, 0.0)
            
            # Attention logit = signal_strength * confidence + bias
            # Stronger, more confident signals get higher attention
            signal_strength = score * conf
            
            # Entropy penalty: if score ≈ 0.5 (ambiguous), reduce attention
            # Scores near 0 or 1 are more informative
            certainty = abs(score - 0.5) * 2.0  # 0 at 0.5, 1 at 0 or 1
            
            logit = (
                signal_strength * 2.0 +      # Strong signals dominate
                certainty * 0.5 +              # Certain signals preferred
                self.modality_bias[modality]    # Prior bias
            )
            
            # Zero-score modalities get near-zero attention
            if score == 0.0 and conf == 0.0:
                logit = -10.0  # Effectively zero after softmax
            
            logits[modality] = logit
        
        # Softmax with temperature
        return self._softmax(logits)
    
    def _softmax(self, logits: Dict[str, float]) -> Dict[str, float]:
        """Temperature-scaled softmax over logits dict."""
        scaled = {k: v / self.temperature for k, v in logits.items()}
        max_val = max(scaled.values())
        exp_vals = {k: math.exp(v - max_val) for k, v in scaled.items()}
        total = sum(exp_vals.values())
        return {k: v / total for k, v in exp_vals.items()}


# ===========================================================================
# Main Fusion Engine
# ===========================================================================

class ThreatFusionEngine:
    """
    Multi-modal threat fusion engine with Dempster-Shafer evidence theory.
    
    Combines OCR (text), CLIP (visual), and Behavioral (temporal)
    analysis signals using:
    
    1. Cross-Modal Attention — dynamic per-frame weight computation
    2. Dempster-Shafer Theory — proper evidence combination with
       uncertainty quantification and conflict handling
    3. Weighted Average — legacy fallback for comparison
    
    The ATTENTION_FUSION strategy (default) combines attention-weighted
    scores with DS uncertainty to produce the final assessment.
    """
    
    DEFAULT_WEIGHTS = {
        "ocr": 0.50,
        "visual": 0.25,
        "behavioral": 0.25,
    }
    
    CONFIRMATION_BONUS = 0.15
    UNCERTAINTY_REVIEW_THRESHOLD = 0.35  # Flag for human review above this
    
    def __init__(
        self, 
        weights: Dict[str, float] = None,
        strategy: FusionStrategy = FusionStrategy.ATTENTION_FUSION,
        confirmation_bonus: float = 0.15
    ):
        """
        Initialize fusion engine.
        
        Args:
            weights: Custom weights for each modality (must sum to 1.0)
            strategy: Fusion strategy to use (default: ATTENTION_FUSION)
            confirmation_bonus: Bonus for cross-modal agreement
        """
        self.weights = weights or self.DEFAULT_WEIGHTS.copy()
        self.strategy = strategy
        self.confirmation_bonus = confirmation_bonus
        
        # Normalize weights to sum to 1.0
        total_weight = sum(self.weights.values())
        if abs(total_weight - 1.0) > 0.01:
            for key in self.weights:
                self.weights[key] /= total_weight
        
        # History for video-level assessment
        self.frame_assessments: List[FusedThreatAssessment] = []
        
        # Dempster-Shafer engine for evidence combination
        self.ds_engine = DempsterShaferEngine()
        
        # Cross-modal attention for dynamic weight computation
        self.attention = CrossModalAttention(temperature=0.5)
        
        # Track novelty feature usage
        self.novelty_features_active = strategy in (
            FusionStrategy.DEMPSTER_SHAFER,
            FusionStrategy.ATTENTION_FUSION
        )
        
        logger.info(f"ThreatFusionEngine initialized with strategy={strategy.value}, "
                    f"weights={self.weights}, "
                    f"novelty_features={'ON' if self.novelty_features_active else 'OFF'}")
    
    def fuse_frame(
        self,
        ocr_threats: List[Dict],
        visual_classification: Dict,
        behavioral_actions: List[Dict],
        timestamp: float = 0.0
    ) -> FusedThreatAssessment:
        """
        Fuse multi-modal signals for a single frame.
        
        Improvements:
        - Dynamic weight adjustment based on signal strength
        - Pairwise agreement for better cross-modal measurement
        - Tiered confirmation with contextual amplification
        - Evidence-based confidence that factors in modality count
        - Threat escalation tracking across sequential frames
        
        Args:
            ocr_threats: List of threats from OCR pattern matching
            visual_classification: CLIP visual classification result
            behavioral_actions: Detected behavioral actions for this frame
            timestamp: Frame timestamp
            
        Returns:
            FusedThreatAssessment with combined analysis
        """
        # Step 1: Calculate per-modality threat scores
        ocr_score = self._calculate_ocr_score(ocr_threats)
        visual_score = self._calculate_visual_score(visual_classification)
        behavioral_score = self._calculate_behavioral_score(behavioral_actions)
        
        # Step 2: Get per-modality confidence values
        modality_confidences = self._extract_modality_confidences(
            ocr_threats, visual_classification, behavioral_actions
        )
        
        # Step 3: Calculate pairwise modality agreement
        scores = [ocr_score, visual_score, behavioral_score]
        active_scores = [(s, name) for s, name in 
                         zip(scores, ["ocr", "visual", "behavioral"]) if s > 0]
        
        agreement = self._calculate_pairwise_agreement(active_scores)
        
        # Step 4: Tiered cross-modal confirmation bonus
        confirmation = self._calculate_confirmation_bonus(
            ocr_score, visual_score, behavioral_score, agreement
        )
        
        # Step 5: Dempster-Shafer evidence combination
        # Build proper mass functions with uncertainty for each modality
        ds_result, ds_conflict, ds_bel, ds_pl, ds_uncertainty = \
            self._compute_ds_fusion(
                ocr_score, visual_score, behavioral_score,
                modality_confidences
            )
        
        # Step 6: Apply fusion strategy
        if self.strategy == FusionStrategy.ATTENTION_FUSION:
            # Cross-modal attention weights
            score_dict = {"ocr": ocr_score, "visual": visual_score, 
                         "behavioral": behavioral_score}
            attn_weights = self.attention.compute_attention_weights(
                score_dict, modality_confidences
            )
            
            # Attention-weighted score
            attn_score = (
                ocr_score * attn_weights["ocr"] +
                visual_score * attn_weights["visual"] +
                behavioral_score * attn_weights["behavioral"]
            )
            
            # Combine attention score with DS belief
            # DS provides the evidence-theoretic grounding;
            # attention provides the adaptive weighting
            fused_score = attn_score * 0.6 + ds_bel * 0.4 + confirmation

            # FIX: OCR priority override — when OCR detects a high-confidence
            # specific threat (e.g. keylogger import, exploit command), but
            # visual/behavioral are silent (not contradicting), DS combination
            # unfairly suppresses the OCR signal because 2 modalities vote safe.
            # If OCR score is high AND the other modalities gave 0.0 (silent, not
            # contradicting), use OCR score directly rather than the DS-diluted result.
            silent_modalities = [s for s in [visual_score, behavioral_score] if s == 0.0]
            if ocr_score >= 0.65 and len(silent_modalities) >= 1 and fused_score < ocr_score * 0.7:
                # Blend: give OCR score more weight when it's the only active signal
                ocr_boosted = ocr_score * 0.75 + fused_score * 0.25
                logger.debug(f"OCR priority override: {fused_score:.3f} -> {ocr_boosted:.3f} "
                             f"(OCR={ocr_score:.3f}, silent modalities={len(silent_modalities)})")
                fused_score = ocr_boosted

        elif self.strategy == FusionStrategy.DEMPSTER_SHAFER:
            # Pure DS: use belief as the threat score
            fused_score = ds_bel + confirmation
            
        elif self.strategy == FusionStrategy.WEIGHTED_AVERAGE:
            # Legacy: dynamic weight adjustment
            dynamic_weights = self._calculate_dynamic_weights(
                ocr_score, visual_score, behavioral_score
            )
            fused_score = (
                ocr_score * dynamic_weights["ocr"] +
                visual_score * dynamic_weights["visual"] +
                behavioral_score * dynamic_weights["behavioral"]
            ) + confirmation
            
        elif self.strategy == FusionStrategy.MAX_CONFIDENCE:
            fused_score = max(scores) + confirmation
            
        else:  # BAYESIAN (legacy)
            dynamic_weights = self._calculate_dynamic_weights(
                ocr_score, visual_score, behavioral_score
            )
            fused_score = 1.0 - (
                (1.0 - ocr_score * dynamic_weights["ocr"]) * 
                (1.0 - visual_score * dynamic_weights["visual"]) * 
                (1.0 - behavioral_score * dynamic_weights["behavioral"])
            ) + confirmation
        
        fused_score = min(max(fused_score, 0.0), 1.0)
        
        # Step 7: Evidence-based confidence calculation
        fused_confidence = self._calculate_fused_confidence(
            ocr_threats, visual_classification, behavioral_actions,
            agreement, active_scores
        )
        
        # Step 8: Threat escalation check (consecutive threatening frames)
        escalation_boost = self._check_escalation(fused_score)
        fused_score = min(fused_score + escalation_boost, 1.0)
        
        # Step 9: Determine risk level
        risk_level = self._score_to_risk_level(fused_score)
        
        # Step 10: Flag for human review if DS uncertainty high
        needs_review = ds_uncertainty > self.UNCERTAINTY_REVIEW_THRESHOLD
        
        # Step 11: Generate explanation
        explanation, factors = self._generate_explanation(
            ocr_score, visual_score, behavioral_score,
            ocr_threats, visual_classification, behavioral_actions,
            agreement, confirmation
        )
        
        # Add DS info to explanation
        if self.novelty_features_active:
            factors.append(
                f"DS evidence: Bel={ds_bel:.2f}, Pl={ds_pl:.2f}, "
                f"uncertainty={ds_uncertainty:.2f}, conflict={ds_conflict:.2f}"
            )
            if needs_review:
                factors.append("⚠️ Conflicting Signals — Human Review Recommended")
        
        assessment = FusedThreatAssessment(
            fused_threat_score=round(fused_score, 4),
            fused_confidence=round(fused_confidence, 4),
            risk_level=risk_level,
            ocr_score=round(ocr_score, 4),
            visual_score=round(visual_score, 4),
            behavioral_score=round(behavioral_score, 4),
            modality_agreement=round(agreement, 4),
            confirmation_bonus=round(confirmation, 4),
            explanation=explanation,
            contributing_factors=factors,
            # DS fields
            uncertainty=round(ds_uncertainty, 4),
            belief_threat=round(ds_bel, 4),
            plausibility_threat=round(ds_pl, 4),
            ds_conflict=round(ds_conflict, 4),
            needs_human_review=needs_review,
        )
        
        self.frame_assessments.append(assessment)
        return assessment
    
    def _calculate_dynamic_weights(
        self, ocr: float, visual: float, behavioral: float
    ) -> Dict[str, float]:
        """
        Dynamically adjust weights based on signal strength.
        
        When a modality produces a strong signal, it gets more influence.
        When silent (score=0), its weight redistributes to active modalities.
        """
        base = self.weights.copy()
        
        # Identify active vs inactive modalities
        activity = {"ocr": ocr > 0, "visual": visual > 0, "behavioral": behavioral > 0}
        active_count = sum(activity.values())
        
        if active_count == 0:
            return base
        
        # Redistribute inactive weight to active modalities
        inactive_weight = sum(base[k] for k, active in activity.items() if not active)
        if inactive_weight > 0:
            per_active_bonus = inactive_weight / active_count
            for k, active in activity.items():
                if active:
                    base[k] += per_active_bonus
                else:
                    base[k] = 0.0
        
        # Signal strength bonus: high-confidence modalities get boosted
        strength = {"ocr": ocr, "visual": visual, "behavioral": behavioral}
        max_strength = max(strength.values())
        if max_strength > 0.5:  # Only boost when there's a clear signal
            for k in base:
                if strength[k] > 0.6:
                    base[k] *= 1.15  # 15% boost for strong signals
        
        # Re-normalize to sum to 1.0
        total = sum(base.values())
        if total > 0:
            for k in base:
                base[k] /= total
        
        return base
    
    def _calculate_pairwise_agreement(
        self, active_scores: List[tuple]
    ) -> float:
        """
        Calculate pairwise agreement between modalities.
        
        Uses directional agreement (do they both say threat or both safe?)
        rather than just variance, which is more meaningful.
        """
        if len(active_scores) < 2:
            return 0.5  # Neutral with single source
        
        threat_threshold = 0.3
        agreements = 0
        total_pairs = 0
        
        for i in range(len(active_scores)):
            for j in range(i + 1, len(active_scores)):
                total_pairs += 1
                si, sj = active_scores[i][0], active_scores[j][0]
                
                # Same side of threshold = agreement
                if (si > threat_threshold) == (sj > threat_threshold):
                    # Proportional agreement: closer scores = stronger agreement
                    closeness = 1.0 - abs(si - sj)
                    agreements += closeness
                else:
                    # Disagreement: further apart = stronger disagreement
                    agreements += max(0, 0.3 - abs(si - sj))
        
        return agreements / total_pairs if total_pairs > 0 else 0.5
    
    def _calculate_confirmation_bonus(
        self, ocr: float, visual: float, behavioral: float, 
        agreement: float
    ) -> float:
        """
        Tiered confirmation bonus with agreement amplification.
        
        Stronger agreement between modalities multiplies the bonus.
        """
        threat_threshold = 0.3
        scores = [ocr, visual, behavioral]
        agreeing = sum(1 for s in scores if s > threat_threshold)
        
        if agreeing >= 3:
            base_bonus = self.confirmation_bonus * 1.5
        elif agreeing >= 2:
            base_bonus = self.confirmation_bonus
        else:
            return 0.0
        
        # Amplify by agreement quality (high agreement = stronger bonus)
        amplified = base_bonus * (0.5 + agreement * 0.5)
        return amplified
    
    def _calculate_fused_confidence(
        self, ocr_threats, visual_classification, behavioral_actions,
        agreement: float, active_scores: List[tuple]
    ) -> float:
        """
        Evidence-based confidence calculation.
        
        Considers: individual modality confidences, number of active
        modalities, and cross-modal agreement.
        """
        confidences = []
        
        # OCR confidences
        if ocr_threats:
            ocr_confs = [t.get("confidence", 0.5) for t in ocr_threats]
            confidences.append(max(ocr_confs))  # Use max, not average
        
        # Visual confidence
        if visual_classification and visual_classification.get("confidence", 0) > 0:
            confidences.append(visual_classification.get("confidence", 0))
        
        # Behavioral confidence (max of action confidences)
        if behavioral_actions:
            beh_confs = [a.get("confidence", 0.5) for a in behavioral_actions]
            confidences.append(max(beh_confs))
        
        if not confidences:
            return 0.0
        
        # Base: weighted average of confidences
        base_conf = sum(confidences) / len(confidences)
        
        # Multi-source bonus: more modalities contributing = higher confidence
        source_bonus = min(len(active_scores) * 0.05, 0.15)
        
        # Agreement bonus
        agreement_bonus = agreement * 0.1
        
        return min(base_conf + source_bonus + agreement_bonus, 1.0)
    
    def _check_escalation(self, current_score: float) -> float:
        """
        Check for threat escalation across consecutive frames.
        
        If score has been consistently rising, apply an escalation boost.
        """
        if len(self.frame_assessments) < 2:
            return 0.0
        
        # Check last 3 frames for rising trend
        recent = self.frame_assessments[-3:] if len(self.frame_assessments) >= 3 else self.frame_assessments[-2:]
        recent_scores = [a.fused_threat_score for a in recent]
        
        # Is trend consistently rising?
        rising = all(
            recent_scores[i] < recent_scores[i+1] 
            for i in range(len(recent_scores) - 1)
        )
        
        if rising and current_score > recent_scores[-1]:
            # Escalating threat: small boost
            return 0.05
        
        return 0.0
    
    def _extract_modality_confidences(
        self,
        ocr_threats: List[Dict],
        visual_classification: Dict,
        behavioral_actions: List[Dict]
    ) -> Dict[str, float]:
        """
        Extract per-modality confidence values for DS mass construction.
        
        Each modality's confidence determines how much mass goes to
        'uncertain' vs committed belief.
        """
        confidences = {"ocr": 0.0, "visual": 0.0, "behavioral": 0.0}
        
        if ocr_threats:
            confs = [t.get("confidence", 0.5) for t in ocr_threats]
            confidences["ocr"] = max(confs)
        
        if visual_classification and visual_classification.get("confidence", 0) > 0:
            confidences["visual"] = visual_classification.get("confidence", 0.0)
        
        if behavioral_actions:
            confs = [a.get("confidence", 0.5) for a in behavioral_actions]
            confidences["behavioral"] = max(confs)
        
        return confidences
    
    def _compute_ds_fusion(
        self,
        ocr_score: float,
        visual_score: float,
        behavioral_score: float,
        confidences: Dict[str, float]
    ) -> Tuple[Dict[str, float], float, float, float, float]:
        """
        Compute Dempster-Shafer evidence combination.
        
        Returns:
            (combined_mass, conflict_K, belief, plausibility, uncertainty)
        """
        # Build mass functions only for active modalities
        mass_functions = []
        modalities = [
            ("ocr", ocr_score, confidences["ocr"]),
            ("visual", visual_score, confidences["visual"]),
            ("behavioral", behavioral_score, confidences["behavioral"]),
        ]
        
        for name, score, conf in modalities:
            if conf > 0 or score > 0:
                mf = self.ds_engine.build_mass_function(score, conf)
                mass_functions.append(mf)
                logger.debug(f"DS mass [{name}]: threat={mf['threat']:.3f}, "
                           f"safe={mf['safe']:.3f}, uncertain={mf['uncertain']:.3f}")
        
        if not mass_functions:
            return ({"threat": 0, "safe": 0, "uncertain": 1.0}, 
                    0.0, 0.0, 1.0, 1.0)
        
        # Combine all mass functions
        combined, conflict = self.ds_engine.combine_all(mass_functions)
        
        # Compute belief and plausibility for threat hypothesis
        bel, pl, uncertainty = self.ds_engine.compute_belief_plausibility(combined)
        
        logger.debug(f"DS combined: Bel(threat)={bel:.3f}, Pl(threat)={pl:.3f}, "
                    f"uncertainty={uncertainty:.3f}, conflict K={conflict:.3f}")
        
        return combined, conflict, bel, pl, uncertainty
    
    def generate_video_assessment(
        self,
        behavioral_summary: Dict = None,
        total_frames: int = 0
    ) -> VideoThreatAssessment:
        """
        Generate overall video-level threat assessment.
        
        Combines all frame-level assessments into a single video assessment.
        
        Args:
            behavioral_summary: Summary from BehavioralSequenceAnalyzer
            total_frames: Total number of frames analyzed
            
        Returns:
            VideoThreatAssessment for the entire video
        """
        if not self.frame_assessments:
            return VideoThreatAssessment(
                overall_risk_level="safe",
                overall_risk_score=0.0,
                fused_confidence=0.0,
                ocr_contribution=0.0,
                visual_contribution=0.0,
                behavioral_contribution=0.0,
                total_frames=total_frames,
                threat_frames=0,
                safe_frames=total_frames,
                modality_agreement=0.0,
                attack_sequences_detected=0,
                visual_threats_detected=0,
                text_threats_detected=0,
                summary="No frames analyzed or no threats detected."
            )
        
        # Aggregate frame assessments
        threat_threshold = 0.2  # lowered from 0.3 for better recall
        threat_frames = sum(1 for a in self.frame_assessments if a.fused_threat_score > threat_threshold)
        safe_frames = len(self.frame_assessments) - threat_frames
        
        # Overall scores (use max of per-frame scores for risk)
        max_fused = max(a.fused_threat_score for a in self.frame_assessments)
        avg_fused = sum(a.fused_threat_score for a in self.frame_assessments) / len(self.frame_assessments)
        
        # Weight max more heavily than average
        overall_score = max_fused * 0.7 + avg_fused * 0.3
        
        # Boost if behavioral sequences detected
        behavioral_boost = 0.0
        sequences_detected = 0
        if behavioral_summary:
            sequences_detected = behavioral_summary.get("sequences_detected", 0)
            if sequences_detected > 0:
                behavioral_boost = min(sequences_detected * 0.15, 0.3)  # increased from 0.1/0.2
                overall_score = min(overall_score + behavioral_boost, 1.0)
        
        overall_score = min(overall_score, 1.0)
        
        # Per-modality contributions
        avg_ocr = sum(a.ocr_score for a in self.frame_assessments) / len(self.frame_assessments)
        avg_visual = sum(a.visual_score for a in self.frame_assessments) / len(self.frame_assessments)
        avg_behavioral = sum(a.behavioral_score for a in self.frame_assessments) / len(self.frame_assessments)
        avg_agreement = sum(a.modality_agreement for a in self.frame_assessments) / len(self.frame_assessments)
        avg_confidence = sum(a.fused_confidence for a in self.frame_assessments) / len(self.frame_assessments)
        
        risk_level = self._score_to_risk_level(overall_score)
        
        # Count visual and text threats
        visual_threats = sum(1 for a in self.frame_assessments if a.visual_score > 0.3)
        text_threats = sum(1 for a in self.frame_assessments if a.ocr_score > 0.3)
        
        # Generate summary
        summary = self._generate_video_summary(
            risk_level, overall_score, threat_frames, safe_frames,
            avg_ocr, avg_visual, avg_behavioral, sequences_detected
        )
        
        # DS uncertainty aggregation
        uncertainties = [a.uncertainty for a in self.frame_assessments]
        avg_unc = sum(uncertainties) / len(uncertainties) if uncertainties else 0.0
        max_unc = max(uncertainties) if uncertainties else 0.0
        review_frames = sum(1 for a in self.frame_assessments if a.needs_human_review)
        
        return VideoThreatAssessment(
            overall_risk_level=risk_level,
            overall_risk_score=round(overall_score, 4),
            fused_confidence=round(avg_confidence, 4),
            ocr_contribution=round(avg_ocr, 4),
            visual_contribution=round(avg_visual, 4),
            behavioral_contribution=round(avg_behavioral, 4),
            total_frames=total_frames or len(self.frame_assessments),
            threat_frames=threat_frames,
            safe_frames=safe_frames,
            modality_agreement=round(avg_agreement, 4),
            attack_sequences_detected=sequences_detected,
            visual_threats_detected=visual_threats,
            text_threats_detected=text_threats,
            summary=summary,
            modality_details={
                "ocr_weight": self.weights["ocr"],
                "visual_weight": self.weights["visual"],
                "behavioral_weight": self.weights["behavioral"],
                "fusion_strategy": self.strategy.value,
                "behavioral_boost": round(behavioral_boost, 4),
                "novelty_features": self.novelty_features_active,
            },
            avg_uncertainty=round(avg_unc, 4),
            max_uncertainty=round(max_unc, 4),
            human_review_frames=review_frames,
        )
    
    def _calculate_ocr_score(self, threats: List[Dict]) -> float:
        """Calculate threat score from OCR pattern matches.
        
        Uses cumulative scoring: multiple threats compound the score
        instead of just taking the max."""
        if not threats:
            return 0.0
        
        severity_scores = {
            "critical": 0.95,
            "high": 0.75,
            "medium": 0.50,
            "low": 0.25,
            "info": 0.05,
        }
        
        # Calculate individual threat scores
        threat_scores = []
        for threat in threats:
            sev = threat.get("severity", "low").lower()
            conf = threat.get("confidence", 0.5)
            score = severity_scores.get(sev, 0.25) * conf
            threat_scores.append(score)
        
        # Primary: max threat score
        threat_scores.sort(reverse=True)
        primary = threat_scores[0]
        
        # Cumulative: additional threats compound the score (diminishing)
        cumulative_boost = 0.0
        for i, score in enumerate(threat_scores[1:], 1):
            cumulative_boost += score * (0.15 / i)  # Diminishing returns
        
        return min(primary + cumulative_boost, 1.0)
    
    def _calculate_visual_score(self, classification: Dict) -> float:
        """Calculate threat score from CLIP visual classification"""
        if not classification or classification.get("confidence", 0) == 0:
            return 0.0
        
        threat_level_scores = {
            "critical": 0.9,
            "high": 0.7,
            "medium": 0.5,
            "low": 0.2,
            "safe": 0.0,
        }
        
        threat_level = classification.get("threat_level", "safe")
        confidence = classification.get("confidence", 0.0)
        
        base_score = threat_level_scores.get(threat_level, 0.0)
        return base_score * confidence
    
    def _calculate_behavioral_score(self, actions: List[Dict]) -> float:
        """Calculate threat score from behavioral actions"""
        if not actions:
            return 0.0
        
        threat_actions = {
            "tool_loaded": 0.6,
            "target_entered": 0.7,
            "attack_running": 0.9,
            "failed_authentication": 0.8,
            "credentials_visible": 0.7,
            "exploit_launched": 0.9,
            "privilege_escalation": 0.9,
            "data_exfiltration": 0.8,
            "phishing_setup": 0.8,
            "network_scan": 0.5,
            "wordlist_loaded": 0.7,
            # FIX: missing action types — these were scoring 0.0 silently
            "code_editing": 0.45,        # writing malware/keylogger code is a threat signal
            "terminal_open": 0.2,        # weak — terminals can be legitimate
            "social_media_access": 0.1,  # very weak — usually benign
            "file_download": 0.3,        # moderate — depends on context
        }
        
        max_score = 0.0
        for action in actions:
            action_type = action.get("action_type", "")
            if isinstance(action_type, Enum):
                action_type = action_type.value
            conf = action.get("confidence", 0.5)
            base = threat_actions.get(action_type, 0.0)
            score = base * conf
            max_score = max(max_score, score)
        
        return min(max_score, 1.0)
    
    def _score_to_risk_level(self, score: float) -> str:
        """Convert numerical score to risk level string"""
        if score >= 0.8:
            return "critical"
        elif score >= 0.6:
            return "high"
        elif score >= 0.4:
            return "medium"
        elif score >= 0.2:
            return "low"
        else:
            return "safe"
    
    def _generate_explanation(
        self,
        ocr_score: float,
        visual_score: float,
        behavioral_score: float,
        ocr_threats: List[Dict],
        visual_classification: Dict,
        behavioral_actions: List[Dict],
        agreement: float,
        confirmation: float
    ) -> tuple[str, list[str]]:
        """Generate human-readable explanation of fusion result"""
        factors = []
        
        if ocr_score > 0.3:
            threat_names = [t.get("type", "unknown") for t in (ocr_threats or [])]
            factors.append(f"Text analysis detected: {', '.join(threat_names[:3])}")
        
        if visual_score > 0.3:
            scene = visual_classification.get("scene_type", "unknown")
            if hasattr(scene, 'value'):
                scene = scene.value
            factors.append(f"Visual analysis: {scene}")
        
        if behavioral_score > 0.3:
            action_names = [
                a.get("action_type", "unknown") 
                if isinstance(a.get("action_type"), str) 
                else a.get("action_type", {}).value if hasattr(a.get("action_type", ""), 'value') else "unknown"
                for a in (behavioral_actions or [])
            ]
            factors.append(f"Behavioral patterns: {', '.join(action_names[:3])}")
        
        if confirmation > 0:
            factors.append(f"Cross-modal confirmation boost: +{confirmation:.0%}")
        
        if agreement > 0.7:
            explanation = "Multiple analysis channels agree on threat assessment."
        elif agreement > 0.4:
            explanation = "Partial agreement across analysis channels."
        else:
            explanation = "Analysis channels show mixed signals."
        
        return explanation, factors
    
    def _generate_video_summary(
        self,
        risk_level: str,
        score: float,
        threat_frames: int,
        safe_frames: int,
        avg_ocr: float,
        avg_visual: float,
        avg_behavioral: float,
        sequences_detected: int
    ) -> str:
        """Generate natural language video summary"""
        total = threat_frames + safe_frames
        
        if risk_level == "safe":
            return (
                f"Multi-modal analysis of {total} frames found no significant threats. "
                f"All analysis channels (text, visual, behavioral) indicate normal activity."
            )
        
        parts = []
        parts.append(
            f"Multi-modal fusion analysis detected {risk_level.upper()} risk level "
            f"(score: {score:.0%}) across {total} frames."
        )
        
        if threat_frames > 0:
            parts.append(f"{threat_frames} frames flagged as suspicious.")
        
        # Describe modality contributions
        modalities = []
        if avg_ocr > 0.1:
            modalities.append(f"text patterns ({avg_ocr:.0%})")
        if avg_visual > 0.1:
            modalities.append(f"visual analysis ({avg_visual:.0%})")
        if avg_behavioral > 0.1:
            modalities.append(f"behavioral patterns ({avg_behavioral:.0%})")
        
        if modalities:
            parts.append(f"Contributing signals: {', '.join(modalities)}.")
        
        if sequences_detected > 0:
            parts.append(
                f"Temporal analysis detected {sequences_detected} attack sequence(s), "
                f"indicating coordinated malicious activity."
            )
        
        return " ".join(parts)
    
    def reset(self):
        """Reset for new analysis"""
        self.frame_assessments = []
    
    def get_config(self) -> Dict:
        """Get engine configuration"""
        return {
            "strategy": self.strategy.value,
            "weights": self.weights,
            "confirmation_bonus": self.confirmation_bonus,
            "novelty_features_active": self.novelty_features_active,
            "ds_conflict_threshold": DempsterShaferEngine.CONFLICT_THRESHOLD,
            "attention_temperature": self.attention.temperature,
            "uncertainty_review_threshold": self.UNCERTAINTY_REVIEW_THRESHOLD,
        }

