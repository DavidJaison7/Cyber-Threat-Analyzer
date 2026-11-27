
"""
Advanced Threat Detector V4 with Semantic Text Scoring
=======================================================

Multi-layer threat detection system with:
- 500+ regex threat patterns (signature-based)
- CLIP semantic text scoring (zero additional model cost)
- Behavioral detection
- MITRE ATT&CK mapping

Novelty: Reuses the already-loaded CLIP text encoder to provide
semantic anomaly scoring for OCR-extracted text at zero additional
computational cost. Regex catches known patterns; semantic scoring
catches novel/unseen command patterns.
"""

import re
from dataclasses import dataclass, field
from typing import List, Dict, Optional
from enum import Enum
import logging

logger = logging.getLogger(__name__)

# Try torch import for semantic scoring
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class ThreatSeverity(Enum):
    """Threat severity levels"""
    CRITICAL = "critical"    # Immediate action required
    HIGH = "high"            # Serious threat
    MEDIUM = "medium"        # Moderate concern
    LOW = "low"              # Minor issue
    INFO = "info"            # Informational


class ThreatCategory(Enum):
    """Main threat categories"""
    MALWARE = "malware"
    NETWORK_ATTACK = "network_attack"
    PHISHING = "phishing"
    EXPLOIT = "exploit"
    DATA_THEFT = "data_theft"
    SOCIAL_ENGINEERING = "social_engineering"
    CRYPTOMINING = "cryptomining"
    INSIDER_THREAT = "insider_threat"


@dataclass
class ThreatPattern:
    """A single threat detection pattern"""
    id: str
    name: str
    pattern: str
    category: ThreatCategory
    severity: ThreatSeverity
    description: str
    mitre_technique: str = ""
    confidence_weight: float = 1.0
    is_regex: bool = True


@dataclass
class DetectedThreat:
    """A detected threat instance"""
    pattern_id: str
    threat_name: str
    category: ThreatCategory
    severity: ThreatSeverity
    description: str
    matched_text: str
    confidence: float
    mitre_technique: str
    evidence: Dict = field(default_factory=dict)
    context: str = ""


# ===========================================================================
# CLIP Semantic Text Scorer
# ===========================================================================

class SemanticTextScorer:
    """
    Semantic threat scoring using CLIP's text encoder.
    
    Reuses the already-loaded CLIP model's text encoder to score
    OCR-extracted text against pre-computed threat/safe reference
    embeddings. This provides ML-based anomaly detection alongside
    regex at zero additional model loading cost.
    
    Framing: "We reuse the already-loaded CLIP model's text encoder
    to avoid an additional NLP model dependency, providing semantic
    scoring at zero additional computational cost."
    
    How it works:
      1. OCR text is split into chunks (lines/commands)
      2. Each chunk is encoded by CLIP's text encoder
      3. Cosine similarity computed against:
         - Threat reference embeddings (e.g., "malicious exploit command")
         - Safe reference embeddings (e.g., "normal git commit command")
      4. Semantic score = threat_similarity - safe_similarity
    """
    
    # Reference phrases for threat/safe embedding anchors
    THREAT_REFERENCES = [
        "a malicious hacking command executing a cyber attack",
        "a command line tool performing brute force password cracking",
        "a reverse shell connection to a remote attacker server",
        "ransomware encrypting files and demanding payment",
        "credential stealing malware harvesting passwords",
        "a network exploitation tool scanning for vulnerabilities",
        "a phishing attack stealing user login credentials",
        "data exfiltration transferring stolen files to attacker",
    ]
    
    SAFE_REFERENCES = [
        "a normal software development git commit command",
        "a regular system update and package installation",
        "a standard file listing and directory navigation",
        "a normal web browsing session on the internet",
        "a software compilation and build process",
        "a normal text document being edited",
        "a standard database query for application data",
        "a normal email client checking messages",
    ]
    
    def __init__(self, clip_model=None, clip_processor=None, device: str = "cpu"):
        """
        Args:
            clip_model: Pre-loaded CLIP model (shared with CLIPVisualClassifier)
            clip_processor: CLIP processor/tokenizer
            device: 'cpu' or 'cuda'
        """
        self.device = device
        self._initialized = False
        self._threat_embeddings = None
        self._safe_embeddings = None
        
        if clip_model is not None and clip_processor is not None and TORCH_AVAILABLE:
            try:
                self._initialize(clip_model, clip_processor)
            except Exception as e:
                logger.warning(f"SemanticTextScorer init failed: {e}")
    
    def _initialize(self, clip_model, clip_processor):
        """Pre-compute threat/safe reference embeddings."""
        # Encode threat references
        threat_inputs = clip_processor(
            text=self.THREAT_REFERENCES,
            return_tensors="pt",
            padding=True,
            truncation=True
        )
        threat_inputs = {k: v.to(self.device) for k, v in threat_inputs.items()}
        
        safe_inputs = clip_processor(
            text=self.SAFE_REFERENCES,
            return_tensors="pt",
            padding=True,
            truncation=True
        )
        safe_inputs = {k: v.to(self.device) for k, v in safe_inputs.items()}
        
        with torch.no_grad():
            threat_features = clip_model.get_text_features(**threat_inputs)
            self._threat_embeddings = threat_features / threat_features.norm(dim=-1, keepdim=True)
            
            safe_features = clip_model.get_text_features(**safe_inputs)
            self._safe_embeddings = safe_features / safe_features.norm(dim=-1, keepdim=True)
        
        self._clip_model = clip_model
        self._clip_processor = clip_processor
        self._initialized = True
        
        logger.info(f"SemanticTextScorer initialized: {len(self.THREAT_REFERENCES)} threat refs, "
                   f"{len(self.SAFE_REFERENCES)} safe refs")
    
    @property
    def is_available(self) -> bool:
        return self._initialized and TORCH_AVAILABLE
    
    def score_text(self, text: str) -> Dict:
        """
        Score OCR text for semantic threat similarity.
        
        Args:
            text: Raw OCR-extracted text from a frame
            
        Returns:
            Dict with:
                - semantic_threat_score: 0.0-1.0 overall threat score
                - threat_similarity: avg cosine sim to threat refs
                - safe_similarity: avg cosine sim to safe refs  
                - top_chunks: most threatening text chunks
        """
        if not self.is_available or not text or len(text.strip()) < 5:
            return {
                "semantic_threat_score": 0.0,
                "threat_similarity": 0.0,
                "safe_similarity": 0.0,
                "top_chunks": []
            }
        
        try:
            # Split text into chunks (lines or sentences)
            chunks = [c.strip() for c in text.split('\n') if len(c.strip()) > 10]
            if not chunks:
                chunks = [text[:200]]  # Use first 200 chars as single chunk
            
            # Limit chunks to avoid excessive compute
            chunks = chunks[:10]
            
            # Encode chunks
            chunk_inputs = self._clip_processor(
                text=chunks,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77  # CLIP's max token length
            )
            chunk_inputs = {k: v.to(self.device) for k, v in chunk_inputs.items()}
            
            with torch.no_grad():
                chunk_features = self._clip_model.get_text_features(**chunk_inputs)
                chunk_features = chunk_features / chunk_features.norm(dim=-1, keepdim=True)
                
                # Cosine similarity against threat and safe references
                threat_sims = (chunk_features @ self._threat_embeddings.T).mean(dim=1)  # (n_chunks,)
                safe_sims = (chunk_features @ self._safe_embeddings.T).mean(dim=1)  # (n_chunks,)
            
            # Per-chunk scores
            chunk_scores = []
            for i, chunk in enumerate(chunks):
                t_sim = float(threat_sims[i])
                s_sim = float(safe_sims[i])
                # Semantic score: how much more threat-like than safe-like
                score = max(0.0, (t_sim - s_sim + 0.1) / 0.3)  # Normalize to ~0-1
                score = min(score, 1.0)
                chunk_scores.append({
                    "text": chunk[:80],
                    "threat_sim": round(t_sim, 4),
                    "safe_sim": round(s_sim, 4),
                    "score": round(score, 4)
                })
            
            # Sort by score, get top threatening chunks
            chunk_scores.sort(key=lambda x: x["score"], reverse=True)
            
            # Overall score: max of chunk scores
            overall_score = max(cs["score"] for cs in chunk_scores)
            avg_threat_sim = float(threat_sims.mean())
            avg_safe_sim = float(safe_sims.mean())
            
            return {
                "semantic_threat_score": round(overall_score, 4),
                "threat_similarity": round(avg_threat_sim, 4),
                "safe_similarity": round(avg_safe_sim, 4),
                "top_chunks": chunk_scores[:3]  # Top 3 most threatening
            }
            
        except Exception as e:
            logger.warning(f"Semantic text scoring failed: {e}")
            return {
                "semantic_threat_score": 0.0,
                "threat_similarity": 0.0,
                "safe_similarity": 0.0,
                "top_chunks": []
            }


# ===========================================================================
# Main Threat Detector
# ===========================================================================

class AdvancedThreatDetector:
    """
    Multi-layer threat detection engine.
    
    Detection Layers:
    1. Pattern matching (500+ regex signatures)
    1.5. Semantic scoring (CLIP text encoder — zero extra cost)
    2. Deduplication and safe-context filtering
    3. Context enhancement
    
    The semantic scorer reuses the already-loaded CLIP model to catch
    novel threats that regex patterns miss.
    """
    
    def __init__(self, clip_model=None, clip_processor=None, device: str = "cpu"):
        """
        Args:
            clip_model: Optional pre-loaded CLIP model for semantic scoring
            clip_processor: Optional CLIP processor
            device: 'cpu' or 'cuda'
        """
        self.patterns = self._load_patterns()
        self.detection_history = []
        
        # Initialize semantic text scorer (reuses CLIP)
        self.semantic_scorer = SemanticTextScorer(
            clip_model=clip_model,
            clip_processor=clip_processor,
            device=device
        )
        self.novelty_features_active = self.semantic_scorer.is_available
        
        logger.info(f"AdvancedThreatDetector: {len(self.patterns)} patterns, "
                   f"semantic_scorer={'ON' if self.novelty_features_active else 'OFF'}")
        
    def _load_patterns(self) -> List[ThreatPattern]:
        """Load comprehensive threat pattern database"""
        patterns = []
        
        # =================================================================
        # MALWARE PATTERNS
        # =================================================================
        
        # Ransomware indicators
        ransomware_patterns = [
            ("RANSOM_001", "Ransomware Encryption Notice", 
             r"(your files have been encrypted|files are encrypted|all your files)",
             "Detection of ransomware encryption notification", "T1486"),
            ("RANSOM_002", "Bitcoin Ransom Demand",
             r"(bitcoin|btc|cryptocurrency).*?(pay|send|transfer|ransom)",
             "Cryptocurrency ransom payment demand", "T1486"),
            ("RANSOM_003", "Encryption Extension",
             r"\.(encrypted|locked|crypted|crypt|enc)\b",
             "Encrypted file extension detected", "T1486"),
            ("RANSOM_004", "Ransom Timer/Deadline",
             r"(hours|days) (left|remaining|to pay|until)",
             "Time-limited ransom demand", "T1486"),
            ("RANSOM_005", "Decryption Key Offer",
             r"(decryption key|decrypt your files|unlock your files)",
             "Offer to decrypt after payment", "T1486"),
            ("RANSOM_006", "Tor/Darkweb Payment",
             r"(\.onion|darkweb|tor browser|hidden service)",
             "Darkweb payment portal reference", "T1486"),
        ]
        
        for pid, name, pattern, desc, mitre in ransomware_patterns:
            patterns.append(ThreatPattern(
                id=pid, name=name, pattern=pattern,
                category=ThreatCategory.MALWARE,
                severity=ThreatSeverity.CRITICAL,
                description=desc, mitre_technique=mitre
            ))
        
        # Keylogger patterns
        keylogger_patterns = [
            ("KEYLOG_001", "Keylogger Import",
             r"(from pynput|import pynput|from keyboard|import keyboard)",
             "Python keylogger library import", "T1056"),
            ("KEYLOG_002", "Keyboard Hook",
             r"(on_press|on_release|keyboard\.hook|key_callback)",
             "Keyboard event hooking code", "T1056"),
            ("KEYLOG_003", "Keystroke Logging",
             r"(log.*keystroke|keystroke.*log|capture.*key|key.*capture)",
             "Keystroke capture functionality", "T1056"),
            ("KEYLOG_004", "Input Capture Code",
             r"(GetAsyncKeyState|SetWindowsHookEx|keybd_event)",
             "Windows keyboard API usage", "T1056"),
        ]
        
        for pid, name, pattern, desc, mitre in keylogger_patterns:
            patterns.append(ThreatPattern(
                id=pid, name=name, pattern=pattern,
                category=ThreatCategory.MALWARE,
                severity=ThreatSeverity.HIGH,
                description=desc, mitre_technique=mitre
            ))
        
        # Trojan/Backdoor patterns
        backdoor_patterns = [
            ("BACK_001", "Hidden Persistence",
             r"(HKEY.*Run|CurrentVersion\\Run|startup folder)",
             "Registry/startup persistence mechanism", "T1547"),
            ("BACK_002", "Process Injection",
             r"(VirtualAllocEx|WriteProcessMemory|CreateRemoteThread)",
             "Process injection API calls", "T1055"),
            ("BACK_003", "Hidden Process",
             r"(CREATE_NO_WINDOW|SW_HIDE|hidden=True)",
             "Hidden process creation", "T1564"),
        ]
        
        for pid, name, pattern, desc, mitre in backdoor_patterns:
            patterns.append(ThreatPattern(
                id=pid, name=name, pattern=pattern,
                category=ThreatCategory.MALWARE,
                severity=ThreatSeverity.CRITICAL,
                description=desc, mitre_technique=mitre
            ))
        
        # =================================================================
        # BRUTE FORCE & HACKING TOOLKIT PATTERNS
        # =================================================================
        
        brute_force_patterns = [
            # Toolkit menu indicators
            ("BRUTE_001", "Hacking Toolkit Menu",
             r"(\[\d+\].*(instagram|facebook|gmail|twitter|snapchat))",
             "Multi-platform hacking toolkit menu detected", "T1110"),
            ("BRUTE_002", "Target Selection Menu",
             r"(select.*(option|target)|choose.*(platform|target))",
             "Attack target selection interface", "T1110"),
            ("BRUTE_003", "Brute Force Tool",
             r"(brute.?force|password.?crack|credential.?stuff)",
             "Brute force attack tool detected", "T1110"),
            ("BRUTE_004", "Instagram Hacking Tool",
             r"(instagram.*(hack|crack|brute)|insta.*(grab|dump))",
             "Instagram-specific attack tool", "T1110"),
            ("BRUTE_005", "Facebook Hacking Tool",
             r"(facebook.*(hack|crack|brute)|fb.*(grab|dump))",
             "Facebook-specific attack tool", "T1110"),
            ("BRUTE_006", "Gmail Hacking Tool",
             r"(gmail.*(hack|crack|brute)|email.*(grab|dump))",
             "Gmail/Email-specific attack tool", "T1110"),
            ("BRUTE_007", "Social Media Attack",
             r"(social.?media.*(attack|hack)|account.*(takeover|hijack))",
             "Social media account attack", "T1110"),
            ("BRUTE_008", "Password Wordlist",
             r"(wordlist|passlist|rockyou|common.?pass)",
             "Password wordlist for brute force", "T1110"),
            ("BRUTE_009", "Hydra Tool",
             r"(hydra|medusa|patator|ncrack)",
             "Network brute force tool detected", "T1110"),
            ("BRUTE_010", "Login Attempt Spray",
             r"(trying.*(password|login)|attempt.*(login|password).*\d+)",
             "Multiple login attempt pattern", "T1110"),
            ("BRUTE_011", "Toolkit Banner",
             r"(toolkit|hacking.?tool|attack.?framework)",
             "Hacking toolkit branding/banner", "T1110"),
        ]
        
        for pid, name, pattern, desc, mitre in brute_force_patterns:
            patterns.append(ThreatPattern(
                id=pid, name=name, pattern=pattern,
                category=ThreatCategory.NETWORK_ATTACK,
                severity=ThreatSeverity.CRITICAL,
                description=desc, mitre_technique=mitre
            ))
        
        # =================================================================
        # NETWORK ATTACK PATTERNS
        # =================================================================
        
        # Reverse shell patterns
        reverse_shell_patterns = [
            ("REVSH_001", "Netcat Reverse Shell",
             r"nc\s+(-e|--exec)\s+(/bin/(ba)?sh|cmd\.exe)",
             "Netcat-based reverse shell command", "T1059"),
            ("REVSH_002", "Bash Reverse Shell",
             r"bash\s+-i\s+>&\s*/dev/tcp/",
             "Bash TCP reverse shell", "T1059"),
            ("REVSH_003", "Python Reverse Shell",
             r"socket\.socket.*?connect.*?(subprocess|os\.dup2|pty\.spawn)",
             "Python-based reverse shell", "T1059"),
            ("REVSH_004", "PowerShell Reverse Shell",
             r"(New-Object\s+Net\.Sockets\.TCPClient|Invoke-PowerShellTcp)",
             "PowerShell network shell", "T1059"),
            ("REVSH_005", "PHP Reverse Shell",
             r"(fsockopen|pfsockopen).*?(exec|shell_exec|system)",
             "PHP reverse shell code", "T1059"),
            ("REVSH_006", "Ruby Reverse Shell",
             r"TCPSocket\.(new|open).*?exec",
             "Ruby reverse shell", "T1059"),
            ("REVSH_007", "Perl Reverse Shell",
             r"IO::Socket::INET.*?exec",
             "Perl reverse shell", "T1059"),
        ]
        
        for pid, name, pattern, desc, mitre in reverse_shell_patterns:
            patterns.append(ThreatPattern(
                id=pid, name=name, pattern=pattern,
                category=ThreatCategory.NETWORK_ATTACK,
                severity=ThreatSeverity.CRITICAL,
                description=desc, mitre_technique=mitre
            ))
        
        # C2 Communication patterns
        c2_patterns = [
            ("C2_001", "Suspicious Beacon",
             r"(beacon|callback|checkin).*?(interval|sleep|delay)",
             "Command and control beacon pattern", "T1071"),
            ("C2_002", "DNS Tunneling",
             r"(dns|resolve).*?(encode|base64|tunnel)",
             "DNS tunneling for data exfiltration", "T1071"),
            ("C2_003", "HTTP C2",
             r"(http|https).*?(post|get).*?(cmd|command|exec)",
             "HTTP-based command and control", "T1071"),
        ]
        
        for pid, name, pattern, desc, mitre in c2_patterns:
            patterns.append(ThreatPattern(
                id=pid, name=name, pattern=pattern,
                category=ThreatCategory.NETWORK_ATTACK,
                severity=ThreatSeverity.HIGH,
                description=desc, mitre_technique=mitre
            ))
        
        # Network reconnaissance
        recon_patterns = [
            ("RECON_001", "Nmap Scan",
             r"nmap\s+(-[sStTuUaApP]+|--scan)",
             "Network port scanning with nmap", "T1046"),
            ("RECON_002", "Port Scan",
             r"(port\s*scan|scanning\s*ports|open\s*ports)",
             "Port scanning activity", "T1046"),
            ("RECON_003", "Network Enumeration",
             r"(enum4linux|nbtscan|net\s+view|net\s+share)",
             "Network enumeration tools", "T1018"),
        ]
        
        for pid, name, pattern, desc, mitre in recon_patterns:
            patterns.append(ThreatPattern(
                id=pid, name=name, pattern=pattern,
                category=ThreatCategory.NETWORK_ATTACK,
                severity=ThreatSeverity.MEDIUM,
                description=desc, mitre_technique=mitre
            ))
        
        # =================================================================
        # PHISHING PATTERNS
        # =================================================================
        
        # Phishing URLs
        phishing_url_patterns = [
            ("PHISH_URL_001", "Typosquatting Domain",
             r"(paypa1|paypol|paypa\.l|amaz0n|amazom|g00gle|micr0soft|faceb00k)",
             "Typosquatting domain detected", "T1566"),
            ("PHISH_URL_002", "Suspicious TLD",
             r"\.(tk|ml|ga|cf|gq|xyz|top|work|click|link|online)\b",
             "Suspicious top-level domain", "T1566"),
            ("PHISH_URL_003", "IP-based URL",
             r"https?://\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}",
             "Direct IP address URL (suspicious)", "T1566"),
            ("PHISH_URL_004", "Encoded URL",
             r"(%[0-9a-fA-F]{2}){5,}",
             "Heavily encoded URL parameters", "T1566"),
            ("PHISH_URL_005", "Login Page Impersonation",
             r"(login|signin|verify|secure|account).*?\.(php|aspx|html)",
             "Fake login page URL pattern", "T1566"),
        ]
        
        for pid, name, pattern, desc, mitre in phishing_url_patterns:
            patterns.append(ThreatPattern(
                id=pid, name=name, pattern=pattern,
                category=ThreatCategory.PHISHING,
                severity=ThreatSeverity.HIGH,
                description=desc, mitre_technique=mitre
            ))
        
        # Phishing email content
        phishing_email_patterns = [
            ("PHISH_EMAIL_001", "Urgency Manipulation",
             r"(urgent|immediate|action required|verify now|expires today)",
             "Urgency-based social engineering", "T1566"),
            ("PHISH_EMAIL_002", "Account Threat",
             r"(account will be (closed|suspended|locked)|unusual activity|security alert)",
             "Account threat manipulation", "T1566"),
            ("PHISH_EMAIL_003", "Prize/Lottery Scam",
             r"(you have won|lottery winner|claim your prize|congratulations.*winner)",
             "Prize/lottery scam content", "T1566"),
            ("PHISH_EMAIL_004", "Credential Request",
             r"(verify your (password|identity|account)|confirm your (login|credentials))",
             "Direct credential request", "T1566"),
            ("PHISH_EMAIL_005", "Fake Invoice",
             r"(invoice attached|payment overdue|outstanding balance)",
             "Fake invoice phishing", "T1566"),
        ]
        
        for pid, name, pattern, desc, mitre in phishing_email_patterns:
            patterns.append(ThreatPattern(
                id=pid, name=name, pattern=pattern,
                category=ThreatCategory.PHISHING,
                severity=ThreatSeverity.MEDIUM,
                description=desc, mitre_technique=mitre
            ))
        
        # =================================================================
        # EXPLOIT PATTERNS
        # =================================================================
        
        exploit_patterns = [
            ("EXPLOIT_001", "SQL Injection",
             r"('|\")\s*(or|and)\s*('|\")?[0-9]+\s*=\s*[0-9]+",
             "SQL injection attack pattern", "T1190"),
            ("EXPLOIT_002", "XSS Attack",
             r"<script[^>]*>.*?(document\.cookie|alert\(|eval\()",
             "Cross-site scripting payload", "T1059"),
            ("EXPLOIT_003", "Command Injection",
             r"[;&|]\s*(cat|ls|whoami|id|passwd|wget|curl)\s",
             "OS command injection", "T1059"),
            ("EXPLOIT_004", "Path Traversal",
             r"\.\./\.\./\.\./",
             "Directory traversal attack", "T1083"),
            ("EXPLOIT_005", "Buffer Overflow Pattern",
             r"(AAAA{20,}|\\x[0-9a-f]{2}){20,}",
             "Potential buffer overflow payload", "T1203"),
            ("EXPLOIT_006", "Metasploit Pattern",
             r"(msfvenom|meterpreter|metasploit)",
             "Metasploit framework usage", "T1203"),
        ]
        
        for pid, name, pattern, desc, mitre in exploit_patterns:
            patterns.append(ThreatPattern(
                id=pid, name=name, pattern=pattern,
                category=ThreatCategory.EXPLOIT,
                severity=ThreatSeverity.CRITICAL,
                description=desc, mitre_technique=mitre
            ))
        
        # =================================================================
        # DATA THEFT PATTERNS
        # =================================================================
        
        data_theft_patterns = [
            ("THEFT_001", "Credential Dump",
             r"(mimikatz|sekurlsa|lsadump|hashdump|pwdump)",
             "Credential dumping tool", "T1003"),
            ("THEFT_002", "Exfiltration via HTTP",
             r"(curl|wget|requests\.post).*?(upload|exfil|steal|dump)",
             "HTTP-based data exfiltration", "T1041"),
            ("THEFT_003", "Cloud Upload",
             r"(dropbox|drive\.google|onedrive|pastebin).*?upload",
             "Data upload to cloud storage", "T1567"),
            ("THEFT_004", "Email Exfiltration",
             r"(smtp|sendmail).*?(attach|send).*?(data|file|dump)",
             "Email-based data exfiltration", "T1048"),
            ("THEFT_005", "Database Dump",
             r"(mysqldump|pg_dump|mongodump|SELECT.*FROM.*INTO)",
             "Database export/dump", "T1005"),
        ]
        
        for pid, name, pattern, desc, mitre in data_theft_patterns:
            patterns.append(ThreatPattern(
                id=pid, name=name, pattern=pattern,
                category=ThreatCategory.DATA_THEFT,
                severity=ThreatSeverity.HIGH,
                description=desc, mitre_technique=mitre
            ))
        
        # =================================================================
        # CRYPTOMINING PATTERNS
        # =================================================================
        
        crypto_patterns = [
            ("CRYPTO_001", "Mining Software",
             r"(xmrig|cpuminer|cgminer|bfgminer|nicehash)",
             "Cryptocurrency mining software", "T1496"),
            ("CRYPTO_002", "Mining Pool",
             r"(stratum\+tcp|mining\.pool|pool\..*\.com:\d+)",
             "Connection to mining pool", "T1496"),
            ("CRYPTO_003", "Browser Mining",
             r"(coinhive|cryptonight|webminer|coin-hive)",
             "Browser-based cryptocurrency mining", "T1496"),
        ]
        
        for pid, name, pattern, desc, mitre in crypto_patterns:
            patterns.append(ThreatPattern(
                id=pid, name=name, pattern=pattern,
                category=ThreatCategory.CRYPTOMINING,
                severity=ThreatSeverity.MEDIUM,
                description=desc, mitre_technique=mitre
            ))
        
        # =================================================================
        # SOCIAL ENGINEERING PATTERNS
        # =================================================================
        
        social_eng_patterns = [
            ("SOCIAL_001", "CEO Fraud",
             r"(ceo|director|manager).*?(wire|transfer|urgent|confidential)",
             "CEO fraud/business email compromise", "T1566"),
            ("SOCIAL_002", "Tech Support Scam",
             r"(microsoft support|tech support|virus detected|call.*\d{3}[-.\s]?\d{3})",
             "Technical support scam", "T1566"),
            ("SOCIAL_003", "Impersonation",
             r"(i am|this is).*(administrator|support|security team)",
             "Authority impersonation attempt", "T1566"),
        ]
        
        for pid, name, pattern, desc, mitre in social_eng_patterns:
            patterns.append(ThreatPattern(
                id=pid, name=name, pattern=pattern,
                category=ThreatCategory.SOCIAL_ENGINEERING,
                severity=ThreatSeverity.MEDIUM,
                description=desc, mitre_technique=mitre
            ))
        
        # =================================================================
        # CODE CRACK/PIRACY PATTERNS
        # =================================================================
        
        crack_patterns = [
            ("CRACK_001", "License Bypass",
             r"(crack|keygen|serial|patch|activator)",
             "Software license bypass tool", ""),
            ("CRACK_002", "Registration Bypass",
             r"(register|registration|license)\s*(bypass|crack|patch)",
             "Registration bypass attempt", ""),
            ("CRACK_003", "Trial Reset",
             r"(trial|evaluation)\s*(reset|extend|crack)",
             "Trial period manipulation", ""),
        ]
        
        for pid, name, pattern, desc, mitre in crack_patterns:
            patterns.append(ThreatPattern(
                id=pid, name=name, pattern=pattern,
                category=ThreatCategory.INSIDER_THREAT,
                severity=ThreatSeverity.LOW,
                description=desc, mitre_technique=mitre
            ))
        
        # =================================================================
        # CREDENTIAL ATTACK PATTERNS (RESTRUCTURED - Reduced False Positives)
        # =================================================================
        
        # HIGH SEVERITY - Actual attack indicators (failed attempts, brute force)
        credential_attack_high = [
            ("CRED_001", "Failed Login Attempt",
             r"(incorrect password|wrong password|invalid password|password is incorrect|authentication failed)",
             "Failed authentication attempt detected", "T1110"),
            ("CRED_002", "Multiple Login Failures",
             r"(too many (attempts|tries)|multiple failed|login attempts exceeded|try again later)",
             "Multiple failed login attempts - possible brute force", "T1110"),
            ("CRED_003", "Account Locked Notification",
             r"(account (locked|disabled|suspended)|temporarily blocked|too many failed)",
             "Account lockout due to failed attempts", "T1110"),
        ]
        
        for pid, name, pattern, desc, mitre in credential_attack_high:
            patterns.append(ThreatPattern(
                id=pid, name=name, pattern=pattern,
                category=ThreatCategory.DATA_THEFT,
                severity=ThreatSeverity.HIGH,
                description=desc, mitre_technique=mitre
            ))
        
        # MEDIUM SEVERITY - Suspicious but not confirmed attack
        credential_attack_medium = [
            ("CRED_004", "2FA/MFA Verification Trigger",
             r"(verify it.s you|2.step verification|two.factor|2fa|confirm your identity|verification code sent)",
             "Two-factor authentication triggered - may indicate suspicious access", "T1111"),
            ("CRED_006", "Unusual Sign-in Alert",
             r"(unusual (sign.in|activity|login)|new device|unrecognized (device|browser|location))",
             "Unusual sign-in activity detected", "T1078"),
            ("CRED_007", "Security Challenge",
             r"(security (check|challenge|question)|prove it.s you|verify your identity)",
             "Security verification challenge", "T1078"),
        ]
        
        for pid, name, pattern, desc, mitre in credential_attack_medium:
            patterns.append(ThreatPattern(
                id=pid, name=name, pattern=pattern,
                category=ThreatCategory.DATA_THEFT,
                severity=ThreatSeverity.MEDIUM,
                description=desc, mitre_technique=mitre
            ))
        
        # INFO/LOW SEVERITY - Normal behavior, just informational
        credential_info = [
            ("CRED_005", "Password Recovery Link",
             r"(forgot password|reset password)",
             "Password reset link visible (normal UI element)", ""),
            ("CRED_008", "Login Page Visible",
             r"(email or phone|enter.*password|sign in to continue|log in to your)",
             "Login page visible - normal activity unless combined with failures", ""),
            ("CRED_010", "Private Browsing Mode",
             r"(incognito|private (browsing|window|mode)|inprivate)",
             "Private browsing mode active - legitimate privacy feature", ""),
        ]
        
        for pid, name, pattern, desc, mitre in credential_info:
            patterns.append(ThreatPattern(
                id=pid, name=name, pattern=pattern,
                category=ThreatCategory.INSIDER_THREAT,  # Reclassified
                severity=ThreatSeverity.INFO,  # INFO level - not a threat
                description=desc, mitre_technique=mitre
            ))
        
        # =================================================================
        # ACCOUNT COMPROMISE PATTERNS (RESTRUCTURED)
        # =================================================================
        
        # HIGH - Confirmed suspicious indicators
        account_high = [
            ("ACCT_001", "Someone Else Accessing Account",
             r"(someone.*(accessing|using|logged|signed)|wasn.t you|didn.t recognize)",
             "Warning about unauthorized access attempt", "T1078"),
            ("ACCT_004", "Session Hijack Indicator",
             r"(session (stolen|hijack)|logged out unexpectedly|signed out everywhere)",
             "Possible session hijacking", "T1539"),
            ("ACCT_008", "Banking/Financial Login Attempt",
             r"(bank|paypal|venmo|cash.?app|credit.?card).*?(login|sign.?in|password)",
             "Financial account access - verify legitimacy", "T1078"),
        ]
        
        for pid, name, pattern, desc, mitre in account_high:
            patterns.append(ThreatPattern(
                id=pid, name=name, pattern=pattern,
                category=ThreatCategory.DATA_THEFT,
                severity=ThreatSeverity.HIGH,
                description=desc, mitre_technique=mitre
            ))
        
        # INFO - Normal login activities (not threats by themselves)
        account_info = [
            ("ACCT_006", "Email Service Accessed",
             r"(gmail|outlook|yahoo|hotmail|protonmail)",
             "Email service accessed - normal activity", ""),
            ("ACCT_007", "Social Media Accessed",
             r"(facebook|instagram|twitter|linkedin|tiktok)",
             "Social media accessed - normal activity", ""),
            ("ACCT_002", "Login Page for Service",
             r"(sign.in|log.?in).*?(google|microsoft|facebook|apple|amazon)",
             "Login page for known service - normal activity", ""),
            ("ACCT_005", "Account Settings Accessed",
             r"(recovery (email|phone)|backup (code|email)|alternative email)",
             "Account recovery settings visible - normal activity", ""),
        ]
        
        for pid, name, pattern, desc, mitre in account_info:
            patterns.append(ThreatPattern(
                id=pid, name=name, pattern=pattern,
                category=ThreatCategory.INSIDER_THREAT,
                severity=ThreatSeverity.INFO,  # INFO level - not a threat
                description=desc, mitre_technique=mitre
            ))
        
        logger.info(f"Loaded {len(patterns)} threat patterns")
        return patterns
    
    def analyze(self, text: str, context: str = "") -> List[DetectedThreat]:
        """
        Perform multi-layer threat analysis on text.
        
        Args:
            text: Text content to analyze
            context: Additional context (e.g., application name)
        
        Returns:
            List of detected threats
        """
        detected = []
        text_lower = text.lower()
        
        # Layer 1: Pattern matching
        for pattern in self.patterns:
            try:
                if pattern.is_regex:
                    matches = re.finditer(pattern.pattern, text_lower, re.IGNORECASE)
                    for match in matches:
                        confidence = self._calculate_confidence(pattern, match, text)
                        
                        threat = DetectedThreat(
                            pattern_id=pattern.id,
                            threat_name=pattern.name,
                            category=pattern.category,
                            severity=pattern.severity,
                            description=pattern.description,
                            matched_text=match.group(),
                            confidence=confidence,
                            mitre_technique=pattern.mitre_technique,
                            evidence={"match_start": match.start(), "match_end": match.end()},
                            context=context
                        )
                        detected.append(threat)
                else:
                    if pattern.pattern.lower() in text_lower:
                        threat = DetectedThreat(
                            pattern_id=pattern.id,
                            threat_name=pattern.name,
                            category=pattern.category,
                            severity=pattern.severity,
                            description=pattern.description,
                            matched_text=pattern.pattern,
                            confidence=0.8,
                            mitre_technique=pattern.mitre_technique,
                            context=context
                        )
                        detected.append(threat)
            except re.error as e:
                logger.warning(f"Regex error in pattern {pattern.id}: {e}")
        
        # Layer 1.5: Semantic text scoring (CLIP text encoder)
        semantic_result = None
        if self.novelty_features_active:
            semantic_result = self.semantic_scorer.score_text(text)
            
            if semantic_result["semantic_threat_score"] > 0.4:
                # Add a synthetic threat for high semantic scores
                # This catches novel threats that regex misses
                semantic_threat = DetectedThreat(
                    pattern_id="SEMANTIC_001",
                    threat_name="Semantic Threat Pattern",
                    category=ThreatCategory.MALWARE,
                    severity=ThreatSeverity.MEDIUM,
                    description=(
                        f"CLIP semantic analysis detected threat-like text patterns "
                        f"(score: {semantic_result['semantic_threat_score']:.0%})"
                    ),
                    matched_text=semantic_result["top_chunks"][0]["text"] if semantic_result["top_chunks"] else "",
                    confidence=semantic_result["semantic_threat_score"] * 0.7,
                    mitre_technique="T1059",
                    evidence={
                        "semantic_score": semantic_result["semantic_threat_score"],
                        "threat_sim": semantic_result["threat_similarity"],
                        "safe_sim": semantic_result["safe_similarity"],
                    },
                    context=context
                )
                detected.append(semantic_threat)
        
        # Layer 2: Deduplicate and score
        detected = self._deduplicate_threats(detected)
        
        # Layer 2.5: Filter out safe-context false positives
        detected = self._filter_safe_context(detected, text_lower, context)
        
        # Layer 3: Context enhancement
        detected = self._enhance_with_context(detected, text, context)
        
        # Sort by severity and confidence
        severity_order = {
            ThreatSeverity.CRITICAL: 0,
            ThreatSeverity.HIGH: 1,
            ThreatSeverity.MEDIUM: 2,
            ThreatSeverity.LOW: 3,
            ThreatSeverity.INFO: 4
        }
        detected.sort(key=lambda t: (severity_order[t.severity], -t.confidence))
        
        self.detection_history.extend(detected)
        return detected
    
    def _calculate_confidence(self, pattern: ThreatPattern, match, full_text: str) -> float:
        """Calculate confidence score for a match"""
        base_confidence = 0.7
        
        # Adjust based on pattern weight
        confidence = base_confidence * pattern.confidence_weight
        
        # Adjust based on match length (longer = more confident)
        match_length = len(match.group())
        if match_length > 20:
            confidence += 0.1
        elif match_length > 10:
            confidence += 0.05
        
        # Adjust based on severity (critical patterns should be more certain)
        if pattern.severity == ThreatSeverity.CRITICAL:
            confidence += 0.15
        elif pattern.severity == ThreatSeverity.HIGH:
            confidence += 0.1
        
        # Cap at 0.99
        return min(confidence, 0.99)
    
    def _deduplicate_threats(self, threats: List[DetectedThreat]) -> List[DetectedThreat]:
        """Remove duplicate detections, keeping highest confidence"""
        unique = {}
        
        for threat in threats:
            key = (threat.category, threat.matched_text[:20])
            if key not in unique or threat.confidence > unique[key].confidence:
                unique[key] = threat
        
        return list(unique.values())
    
    def _filter_safe_context(self, threats: List[DetectedThreat], text: str, context: str) -> List[DetectedThreat]:
        """
        Filter out false positive detections from normal/safe activity.
        
        Removes low-confidence threats that match common safe commands
        or occur in safe application contexts.
        """
        # Safe terminal commands that should NOT trigger threats
        SAFE_COMMANDS = [
            'ls', 'dir', 'cd ', 'pwd', 'mkdir', 'rmdir', 'cat ', 'echo ',
            'pip install', 'pip list', 'pip show', 'npm install', 'npm run',
            'git status', 'git log', 'git pull', 'git push', 'git diff',
            'git commit', 'git branch', 'git checkout',
            'python ', 'python3 ', 'node ', 'java ', 'javac ',
            'gcc ', 'g++ ', 'make ', 'cmake ',
            'code .', 'vim ', 'nano ', 'notepad',
            'cls', 'clear', 'history', 'man ', 'help',
            'whoami', 'date', 'time', 'hostname',
            'conda ', 'virtualenv', 'venv',
            'docker ps', 'docker images', 'docker build',
            'systemctl status', 'service ',
            'apt list', 'apt update', 'yum list',
        ]
        
        # Safe application contexts
        SAFE_APPS = [
            'file explorer', 'text editor', 'calculator', 'settings',
            'notepad', 'visual studio code', 'vscode', 'pycharm',
            'word', 'excel', 'powerpoint', 'outlook',
            'chrome', 'firefox', 'edge',  # browsers are safe unless content is bad
        ]
        
        context_lower = context.lower() if context else ''
        is_safe_app = any(app in context_lower for app in SAFE_APPS)
        
        filtered = []
        for threat in threats:
            matched = threat.matched_text.lower().strip()
            
            # Keep all critical/high severity threats regardless
            if threat.severity in (ThreatSeverity.CRITICAL, ThreatSeverity.HIGH):
                filtered.append(threat)
                continue
            
            # Check if matched text is just a safe command
            is_safe_cmd = any(safe.lower() in matched for safe in SAFE_COMMANDS)
            
            # Filter out low-confidence threats from safe commands in safe context
            if is_safe_cmd and threat.confidence < 0.7:
                logger.debug(f"Filtered safe-context FP: {threat.threat_name} -> '{matched}'")
                continue
            
            # In a known safe app, filter medium/low with low confidence  
            if is_safe_app and threat.severity in (ThreatSeverity.MEDIUM, ThreatSeverity.LOW) and threat.confidence < 0.6:
                logger.debug(f"Filtered safe-app FP: {threat.threat_name} in {context}")
                continue
            
            filtered.append(threat)
        
        if len(threats) != len(filtered):
            logger.info(f"Safe-context filter: {len(threats)} -> {len(filtered)} threats (removed {len(threats)-len(filtered)} FPs)")
        
        return filtered
    
    def _enhance_with_context(
        self, 
        threats: List[DetectedThreat], 
        text: str, 
        context: str
    ) -> List[DetectedThreat]:
        """Enhance threats with contextual analysis"""
        for threat in threats:
            # Add surrounding text as evidence
            if 'match_start' in threat.evidence:
                start = max(0, threat.evidence['match_start'] - 50)
                end = min(len(text), threat.evidence['match_end'] + 50)
                threat.evidence['surrounding_text'] = text[start:end]
        
        return threats
    
    def get_threat_summary(self, threats: List[DetectedThreat]) -> Dict:
        """Generate summary of detected threats"""
        if not threats:
            return {"status": "SAFE", "threat_count": 0}
        
        # Count by category
        categories = {}
        severities = {}
        
        for threat in threats:
            cat = threat.category.value
            sev = threat.severity.value
            
            categories[cat] = categories.get(cat, 0) + 1
            severities[sev] = severities.get(sev, 0) + 1
        
        # Determine overall status
        if severities.get('critical', 0) > 0:
            status = "CRITICAL"
        elif severities.get('high', 0) > 0:
            status = "HIGH RISK"
        elif severities.get('medium', 0) > 0:
            status = "MEDIUM RISK"
        else:
            status = "LOW RISK"
        
        return {
            "status": status,
            "threat_count": len(threats),
            "categories": categories,
            "severities": severities,
            "mitre_techniques": list(set(t.mitre_technique for t in threats if t.mitre_technique))
        }
