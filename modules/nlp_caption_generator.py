"""
NLP Caption Generator V4
=========================

Forensic-quality caption generation using:
- FLAN-T5 for intelligent descriptions
- Template system for consistent output
- Evidence formatting for legal proceedings
- Structured JSON output

Output Types:
- Forensic captions (human-readable)
- JSON evidence reports
- Timeline logs
- Script classification
"""

import json
from dataclasses import dataclass, asdict
from typing import List, Dict
from datetime import datetime
from enum import Enum
import logging

logger = logging.getLogger(__name__)

# Optional: Try to import transformers for LLM-based captioning
try:
    from transformers import T5Tokenizer, T5ForConditionalGeneration
    import torch
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False
    logger.warning("Transformers not available. Using template-based captioning only.")


class CaptionStyle(Enum):
    """Caption output styles"""
    FORENSIC = "forensic"          # Detailed, evidence-focused
    TECHNICAL = "technical"        # Technical analysis
    EXECUTIVE = "executive"        # High-level summary
    LEGAL = "legal"                # Court-ready format


@dataclass
class ForensicCaption:
    """A forensic caption with metadata"""
    timestamp: float
    timestamp_formatted: str
    content_type: str
    caption_text: str
    threat_summary: str
    evidence_markers: List[str]
    confidence: float
    is_threat: bool
    metadata: Dict = None


@dataclass
class EvidenceReport:
    """Structured evidence report for JSON output"""
    timestamp: float
    frame_number: int
    content_detected: str
    threats: List[Dict]
    evidence_items: List[Dict]
    classification: str
    confidence: float
    forensic_notes: List[str]


class NLPCaptionGenerator:
    """
    Advanced caption generator with NLP and forensic formatting.
    
    Features:
    1. FLAN-T5 for intelligent captioning
    2. Forensic templates for evidence
    3. Structured JSON output
    4. MITRE ATT&CK mapping
    """
    
    # Forensic caption templates - Using SUSPICION language, not confirmation
    FORENSIC_TEMPLATES = {
        # SAFE ACTIVITY TEMPLATES (for normal, benign activity)
        "safe": (
            "✅ Activity appears normal at {timestamp}. "
            "User is viewing {content_type} content. "
            "No indicators of concern detected in this frame."
        ),
        "safe_email": (
            "✅ Normal email activity at {timestamp}. "
            "User appears to be checking their inbox. "
            "No suspicious patterns observed."
        ),
        "safe_browser": (
            "✅ Normal browsing activity at {timestamp}. "
            "User is viewing web content. "
            "No malicious indicators detected."
        ),
        "safe_login": (
            "ℹ️ Login activity at {timestamp}. "
            "User appears to be signing into their account. "
            "This is normal authentication behavior."
        ),
        
        # SUSPICIOUS ACTIVITY TEMPLATES (possible threats, need investigation)
        "threat_critical": (
            "🚨 CRITICAL INDICATOR at {timestamp}. "
            "Activity strongly suggests {threat_type} behavior. "
            "Observed pattern: '{matched_text}'. "
            "MITRE reference: {mitre}. "
            "Confidence: {confidence}%. "
            "Strongly recommend immediate review."
        ),
        "threat_high": (
            "⚠️ SUSPICIOUS ACTIVITY at {timestamp}. "
            "Observed indicators may suggest {threat_name} activity in {content_type}. "
            "Pattern observed: '{matched_text}'. "
            "Technique reference: {mitre}. "
            "Confidence: {confidence}%. "
            "Further investigation recommended."
        ),
        "threat_medium": (
            "⚡ POSSIBLE CONCERN at {timestamp}. "
            "Activity may warrant review: {threat_name}. "
            "Observed indicator: '{matched_text}'. "
            "Confidence: {confidence}%. "
            "Consider reviewing in context."
        ),
        "threat_low": (
            "ℹ️ Minor indicator at {timestamp}. "
            "{threat_name} pattern observed. "
            "This may be normal activity. Review if concerns persist."
        ),
        "threat_info": (
            "📝 Note at {timestamp}. "
            "{threat_name} - this is typically normal behavior. "
            "Logged for context only."
        ),
        
        # CONTEXT-AWARE TEMPLATES
        "sensitive_context": (
            "🔒 Sensitive context at {timestamp}. "
            "User viewing {application}. "
            "{threat_status}"
        ),
        "brute_force_suspected": (
            "🚨 POTENTIAL BRUTE FORCE at {timestamp}. "
            "Multiple failed authentication attempts detected. "
            "Pattern: '{matched_text}'. "
            "This behavior may indicate an account compromise attempt. "
            "Recommend verifying account owner activity."
        ),
        "account_takeover_indicators": (
            "⚠️ POTENTIAL ACCOUNT TAKEOVER ATTEMPT at {timestamp}. "
            "Suspicious authentication patterns observed. "
            "Indicators: {matched_text}. "
            "2FA/verification triggered - may indicate unauthorized access attempt. "
            "Recommend reviewing login history."
        )
    }
    
    # Legal-style templates - Careful forensic language
    LEGAL_TEMPLATES = {
        "threat": (
            "EXHIBIT {exhibit_num}: At timestamp {timestamp}, the analysis system "
            "observed indicators that MAY be consistent with {threat_type} activity. "
            "The following pattern was detected: \"{matched_text}\". "
            "This observation matches known indicators for {threat_name} activity "
            "with {confidence}% confidence. Reference: {mitre}. "
            "NOTE: This is an automated detection and requires human verification."
        ),
        "safe": (
            "EXHIBIT {exhibit_num}: At timestamp {timestamp}, the frame was analyzed "
            "and no indicators of malicious activity were observed. "
            "Content type: {content_type}. Activity appears normal."
        )
    }
    
    # Natural language descriptions for video summary
    VIDEO_SUMMARY_TEMPLATES = {
        "safe_overall": (
            "This video appears to show normal activity. "
            "The user is performing routine tasks without any suspicious indicators. "
            "No concerning patterns were detected during the analysis."
        ),
        "mostly_safe": (
            "This video appears mostly normal with some minor indicators noted. "
            "The flagged items are likely routine activity but have been logged for completeness. "
            "No immediate action appears necessary."
        ),
        "suspicious": (
            "This video contains some indicators that may warrant review. "
            "Several patterns were observed that could suggest unauthorized activity. "
            "We recommend reviewing the flagged timestamps in context."
        ),
        "concerning": (
            "This video contains multiple concerning indicators. "
            "The observed patterns suggest possible malicious or unauthorized activity. "
            "A thorough review by security personnel is recommended."
        ),
        "critical": (
            "This video contains critical security indicators. "
            "The observed activity is strongly consistent with attack patterns. "
            "Immediate investigation and response is recommended."
        )
    }
    
    def __init__(self, use_llm: bool = True, style: CaptionStyle = CaptionStyle.FORENSIC):
        self.style = style
        # FLAN-T5 is NOT used — all captions use templates (faster + no GPU needed)
        # Keeping the flag for future use but skipping the expensive model load
        self.use_llm = False  # Disabled: saves ~3-5s startup + GPU memory
        self.model = None
        self.tokenizer = None
        self.exhibit_counter = 0
    
    def _load_model(self):
        """Load FLAN-T5 model for intelligent captioning"""
        try:
            model_name = "google/flan-t5-small"
            logger.info(f"Loading {model_name}...")
            
            self.tokenizer = T5Tokenizer.from_pretrained(model_name)
            self.model = T5ForConditionalGeneration.from_pretrained(model_name)
            
            # Use GPU if available
            if torch.cuda.is_available():
                self.model = self.model.cuda()
                logger.info("Using GPU for caption generation")
            
            logger.info("FLAN-T5 loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            self.use_llm = False
    
    def generate_caption(
        self,
        timestamp: float,
        content_type: str,
        detected_text: str,
        threats: List[Dict],
        application: str = "",
        frame_number: int = 0
    ) -> ForensicCaption:
        """
        Generate forensic caption for a frame.
        
        Args:
            timestamp: Frame timestamp in seconds
            content_type: Type of content (terminal, email, browser, etc.)
            detected_text: OCR-extracted text
            threats: List of detected threats
            application: Detected application name
            frame_number: Frame number for reference
        
        Returns:
            ForensicCaption object
        """
        timestamp_formatted = self._format_timestamp(timestamp)
        is_threat = len(threats) > 0
        
        # Generate caption based on style
        if self.style == CaptionStyle.FORENSIC:
            caption_text = self._generate_forensic_caption(
                timestamp_formatted, content_type, threats, application
            )
        elif self.style == CaptionStyle.LEGAL:
            caption_text = self._generate_legal_caption(
                timestamp_formatted, content_type, threats
            )
        elif self.style == CaptionStyle.TECHNICAL:
            caption_text = self._generate_technical_caption(
                timestamp_formatted, content_type, detected_text, threats
            )
        else:
            caption_text = self._generate_executive_caption(
                timestamp_formatted, threats
            )
        
        # Generate threat summary
        threat_summary = self._generate_threat_summary(threats)
        
        # Extract evidence markers
        evidence_markers = self._extract_evidence_markers(threats)
        
        # Calculate overall confidence
        confidence = self._calculate_confidence(threats)
        
        return ForensicCaption(
            timestamp=timestamp,
            timestamp_formatted=timestamp_formatted,
            content_type=content_type,
            caption_text=caption_text,
            threat_summary=threat_summary,
            evidence_markers=evidence_markers,
            confidence=confidence,
            is_threat=is_threat,
            metadata={
                "frame_number": frame_number,
                "application": application,
                "threat_count": len(threats),
                "style": self.style.value
            }
        )
    
    def _generate_forensic_caption(
        self,
        timestamp: str,
        content_type: str,
        threats: List[Dict],
        application: str
    ) -> str:
        """Generate forensic-style caption with suspicion language"""
        
        # Filter out INFO-level items - they're not threats
        actual_threats = [t for t in threats if t.get("severity", "info") != "info"]
        info_items = [t for t in threats if t.get("severity", "info") == "info"]
        
        # If no actual threats, it's normal activity
        if not actual_threats:
            # Choose appropriate safe template based on content type
            if content_type == "email":
                return self.FORENSIC_TEMPLATES["safe_email"].format(timestamp=timestamp)
            elif content_type == "browser":
                # Check if it's a login page (info items might indicate this)
                if info_items and any("login" in str(i.get("type", "")).lower() for i in info_items):
                    return self.FORENSIC_TEMPLATES["safe_login"].format(timestamp=timestamp)
                return self.FORENSIC_TEMPLATES["safe_browser"].format(timestamp=timestamp)
            elif application:
                return self.FORENSIC_TEMPLATES["sensitive_context"].format(
                    timestamp=timestamp,
                    application=application,
                    threat_status="Activity appears normal."
                )
            return self.FORENSIC_TEMPLATES["safe"].format(
                timestamp=timestamp,
                content_type=content_type
            )
        
        # Check for specific concerning patterns
        threat_types = [t.get("type", "").lower() for t in actual_threats]
        
        # Check for brute force indicators (multiple failed logins)
        if any("failed" in t or "wrong password" in t or "multiple" in t for t in threat_types):
            return self.FORENSIC_TEMPLATES["brute_force_suspected"].format(
                timestamp=timestamp,
                matched_text=actual_threats[0].get("matched_text", "authentication failures")[:50]
            )
        
        # Check for account takeover indicators (2FA + suspicious access)
        if any("2fa" in t or "verification" in t or "takeover" in t for t in threat_types):
            return self.FORENSIC_TEMPLATES["account_takeover_indicators"].format(
                timestamp=timestamp,
                matched_text=", ".join(t.get("matched_text", "")[:30] for t in actual_threats[:2])
            )
        
        # Get highest severity threat for generic template
        severity_order = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}
        threats_sorted = sorted(
            actual_threats, 
            key=lambda t: severity_order.get(t.get("severity", "low"), 4)
        )
        top_threat = threats_sorted[0]
        
        severity = top_threat.get("severity", "medium")
        template_key = f"threat_{severity}"
        
        if template_key not in self.FORENSIC_TEMPLATES:
            template_key = "threat_medium"
        
        return self.FORENSIC_TEMPLATES[template_key].format(
            timestamp=timestamp,
            threat_type=top_threat.get("type", "unknown").replace("_", " "),
            threat_name=top_threat.get("type", "Unknown").replace("_", " ").title(),
            matched_text=top_threat.get("matched_text", "N/A")[:50],
            mitre=top_threat.get("mitre_technique", "N/A") or "N/A",
            confidence=int(top_threat.get("confidence", 0.7) * 100),
            content_type=content_type
        )
    
    def _generate_legal_caption(
        self,
        timestamp: str,
        content_type: str,
        threats: List[Dict]
    ) -> str:
        """Generate legal/court-ready caption"""
        self.exhibit_counter += 1
        
        if not threats:
            return self.LEGAL_TEMPLATES["safe"].format(
                exhibit_num=self.exhibit_counter,
                timestamp=timestamp,
                content_type=content_type
            )
        
        # Combine all threats into one legal statement
        threat_descriptions = []
        for threat in threats:
            threat_descriptions.append(
                f"{threat.get('type', 'unknown').replace('_', ' ')}"
            )
        
        top_threat = threats[0]
        return self.LEGAL_TEMPLATES["threat"].format(
            exhibit_num=self.exhibit_counter,
            timestamp=timestamp,
            threat_type=", ".join(set(threat_descriptions)),
            threat_name=top_threat.get("type", "unknown").replace("_", " ").title(),
            matched_text=top_threat.get("matched_text", "N/A")[:100],
            confidence=int(top_threat.get("confidence", 0.7) * 100),
            mitre=top_threat.get("mitre_technique", "N/A")
        )
    
    def _generate_technical_caption(
        self,
        timestamp: str,
        content_type: str,
        detected_text: str,
        threats: List[Dict]
    ) -> str:
        """Generate technical analysis caption"""
        lines = [f"[{timestamp}] Content: {content_type}"]
        
        if threats:
            lines.append(f"Threats ({len(threats)}):")
            for threat in threats:
                lines.append(
                    f"  - {threat.get('type')}: {threat.get('matched_text', '')[:30]} "
                    f"(conf: {threat.get('confidence', 0):.0%})"
                )
        else:
            lines.append("Status: CLEAN")
        
        # Add text sample
        if detected_text:
            sample = detected_text[:100].replace('\n', ' ')
            lines.append(f"OCR Sample: {sample}...")
        
        return "\n".join(lines)
    
    def _generate_executive_caption(
        self,
        timestamp: str,
        threats: List[Dict]
    ) -> str:
        """Generate executive summary caption"""
        if not threats:
            return f"[{timestamp}] Normal activity - No threats detected."
        
        # Categorize threats
        categories = set(t.get("type", "unknown") for t in threats)
        severities = [t.get("severity", "low") for t in threats]
        
        if "critical" in severities:
            status = "CRITICAL ALERT"
        elif "high" in severities:
            status = "HIGH PRIORITY"
        else:
            status = "ATTENTION NEEDED"
        
        return (
            f"[{timestamp}] {status}: {len(threats)} threat(s) detected. "
            f"Categories: {', '.join(categories)}."
        )
    
    def _generate_threat_summary(self, threats: List[Dict]) -> str:
        """Generate brief threat summary"""
        if not threats:
            return "SAFE"
        
        types = [t.get("type", "unknown") for t in threats]
        return f"THREATS: {', '.join(set(types)).upper()}"
    
    def _extract_evidence_markers(self, threats: List[Dict]) -> List[str]:
        """Extract key evidence markers from threats"""
        markers = []
        for threat in threats:
            if threat.get("matched_text"):
                markers.append(f"Pattern: {threat['matched_text'][:50]}")
            if threat.get("mitre_technique"):
                markers.append(f"MITRE: {threat['mitre_technique']}")
        return markers
    
    def _calculate_confidence(self, threats: List[Dict]) -> float:
        """Calculate overall confidence score"""
        if not threats:
            return 1.0
        
        confidences = [t.get("confidence", 0.5) for t in threats]
        return max(confidences)
    
    def _format_timestamp(self, seconds: float) -> str:
        """Format timestamp as HH:MM:SS"""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        
        if hours > 0:
            return f"{hours:02d}:{minutes:02d}:{secs:02d}"
        return f"{minutes:02d}:{secs:02d}"
    
    def generate_evidence_report(
        self,
        timestamp: float,
        frame_number: int,
        detected_text: str,
        threats: List[Dict]
    ) -> EvidenceReport:
        """
        Generate structured evidence report for JSON output.
        
        This is the primary output format for forensic analysis.
        """
        # Classify content
        classification = "CLEAN" if not threats else self._classify_threats(threats)
        
        # Build evidence items
        evidence_items = []
        for i, threat in enumerate(threats):
            evidence_items.append({
                "evidence_id": f"E{frame_number:04d}_{i+1:02d}",
                "type": threat.get("type"),
                "indicator": threat.get("matched_text", "")[:200],
                "severity": threat.get("severity"),
                "confidence": threat.get("confidence"),
                "mitre_technique": threat.get("mitre_technique"),
                "timestamp": timestamp
            })
        
        # Generate forensic notes
        forensic_notes = self._generate_forensic_notes(threats, detected_text)
        
        return EvidenceReport(
            timestamp=timestamp,
            frame_number=frame_number,
            content_detected=detected_text[:500] if detected_text else "",
            threats=[asdict(t) if hasattr(t, '__dict__') else t for t in threats],
            evidence_items=evidence_items,
            classification=classification,
            confidence=self._calculate_confidence(threats),
            forensic_notes=forensic_notes
        )
    
    def _classify_threats(self, threats: List[Dict]) -> str:
        """Classify overall threat level"""
        severities = [t.get("severity", "low") for t in threats]
        
        if "critical" in severities:
            return "CRITICAL_THREAT"
        elif "high" in severities:
            return "HIGH_THREAT"
        elif "medium" in severities:
            return "MODERATE_THREAT"
        else:
            return "LOW_THREAT"
    
    def _generate_forensic_notes(
        self, 
        threats: List[Dict], 
        detected_text: str
    ) -> List[str]:
        """Generate forensic analysis notes"""
        notes = []
        
        if threats:
            notes.append(f"Total threats detected: {len(threats)}")
            
            # Group by category
            categories = {}
            for t in threats:
                cat = t.get("type", "unknown")
                categories[cat] = categories.get(cat, 0) + 1
            
            for cat, count in categories.items():
                notes.append(f"Category '{cat}': {count} instance(s)")
        
        # Check for sensitive keywords in text
        sensitive_keywords = ["password", "credit card", "ssn", "token", "api key"]
        for keyword in sensitive_keywords:
            if keyword in detected_text.lower():
                notes.append(f"SENSITIVE DATA: '{keyword}' detected in content")
        
        return notes
    
    def generate_video_summary(
        self,
        total_frames: int,
        safe_frames: int,
        unique_threats: int,
        severities: Dict[str, int],
        threat_types: List[str]
    ) -> str:
        """
        Generate a natural language summary of the entire video analysis.
        
        This provides a human-readable overview that forensic analysts can understand.
        """
        threat_frames = total_frames - safe_frames
        
        # Determine overall assessment
        if unique_threats == 0:
            summary = self.VIDEO_SUMMARY_TEMPLATES["safe_overall"]
        elif severities.get("critical", 0) > 0:
            summary = self.VIDEO_SUMMARY_TEMPLATES["critical"]
        elif severities.get("high", 0) > 0 and threat_frames > total_frames * 0.3:
            summary = self.VIDEO_SUMMARY_TEMPLATES["concerning"]
        elif severities.get("high", 0) > 0 or severities.get("medium", 0) > 2:
            summary = self.VIDEO_SUMMARY_TEMPLATES["suspicious"]
        else:
            summary = self.VIDEO_SUMMARY_TEMPLATES["mostly_safe"]
        
        # Add specific details
        details = []
        
        if unique_threats == 0:
            details.append(f"All {total_frames} analyzed frames showed normal user activity.")
        else:
            details.append(f"Analyzed {total_frames} frames, found potential indicators in {threat_frames}.")
            
            if "failed_login" in threat_types or "brute_force" in threat_types:
                details.append("Failed login attempts were observed - may indicate password guessing.")
            
            if "2fa" in str(threat_types).lower() or "verification" in str(threat_types).lower():
                details.append("Two-factor authentication was triggered - the system detected unusual access.")
            
            if any("incognito" in t.lower() or "private" in t.lower() for t in threat_types):
                details.append("Private browsing mode was used - this may or may not be significant.")
            
            if any("ransomware" in t.lower() or "malware" in t.lower() for t in threat_types):
                details.append("Potential malware indicators detected - immediate review recommended.")
            
            if any("reverse_shell" in t.lower() or "backdoor" in t.lower() for t in threat_types):
                details.append("Possible unauthorized remote access patterns observed.")
        
        return summary + "\n\n" + " ".join(details)
    
    def export_captions_txt(
        self, 
        captions: List[ForensicCaption], 
        output_path: str
    ):
        """Export captions to text file"""
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("=" * 70 + "\n")
            f.write("CYBER THREAT ANALYZER - FORENSIC CAPTION REPORT\n")
            f.write(f"Generated: {datetime.now().isoformat()}\n")
            f.write("=" * 70 + "\n\n")
            
            for caption in captions:
                f.write(f"[{caption.timestamp_formatted}]\n")
                f.write(f"{caption.caption_text}\n")
                if caption.evidence_markers:
                    f.write(f"Evidence: {', '.join(caption.evidence_markers)}\n")
                f.write("\n")
    
    def export_evidence_json(
        self, 
        reports: List[EvidenceReport], 
        output_path: str,
        case_info: Dict = None
    ):
        """Export evidence reports to JSON"""
        output = {
            "report_metadata": {
                "generated_at": datetime.now().isoformat(),
                "generator": "Cyber Threat Analyzer V3",
                "total_frames": len(reports),
                "total_threats": sum(len(r.threats) for r in reports),
                "case_info": case_info or {}
            },
            "evidence_timeline": [asdict(r) for r in reports],
            "summary": self._generate_report_summary(reports)
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(output, f, indent=2, default=str)
    
    def _generate_report_summary(self, reports: List[EvidenceReport]) -> Dict:
        """Generate summary for JSON report"""
        threat_count = 0
        categories = {}
        critical_findings = []
        
        for report in reports:
            threat_count += len(report.threats)
            
            for threat in report.threats:
                cat = threat.get("type", "unknown")
                categories[cat] = categories.get(cat, 0) + 1
                
                if threat.get("severity") == "critical":
                    critical_findings.append({
                        "timestamp": report.timestamp,
                        "threat": threat.get("type"),
                        "indicator": threat.get("matched_text", "")[:100]
                    })
        
        return {
            "total_threats_detected": threat_count,
            "threat_categories": categories,
            "critical_findings": critical_findings,
            "risk_level": "CRITICAL" if critical_findings else (
                "HIGH" if threat_count > 5 else "MODERATE" if threat_count > 0 else "LOW"
            )
        }
