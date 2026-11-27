"""
Application & Website Detector
==============================

Detects famous applications and websites from OCR text to provide
context for threat analysis and help identify safe/normal activity.

Categories:
- Social Media (Facebook, Instagram, Twitter, etc.)
- Email Services (Gmail, Outlook, Yahoo Mail)
- Enterprise Apps (Cisco, Microsoft Teams, Slack)
- Banking & Finance
- Entertainment (YouTube, Netflix, Spotify)
- E-commerce (Amazon, eBay)
- Development Tools (GitHub, VS Code)
- Security Tools (Antivirus, VPN)
"""

import re
from typing import List, Dict, Optional
from dataclasses import dataclass
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class AppCategory(Enum):
    """Categories of applications/websites"""
    SOCIAL_MEDIA = "social_media"
    EMAIL = "email"
    ENTERPRISE = "enterprise"
    BANKING = "banking"
    ENTERTAINMENT = "entertainment"
    ECOMMERCE = "ecommerce"
    DEVELOPMENT = "development"
    SECURITY = "security"
    GAMING = "gaming"
    NEWS = "news"
    EDUCATION = "education"
    GOVERNMENT = "government"
    UNKNOWN = "unknown"


class RiskLevel(Enum):
    """Risk level for application context"""
    SAFE = "safe"              # Normal app, low risk of threats
    NORMAL = "normal"          # Regular usage, monitor for anomalies
    SENSITIVE = "sensitive"    # Contains personal/financial data
    HIGH_VALUE = "high_value"  # High-value target for attackers


@dataclass
class DetectedApplication:
    """Detected application/website"""
    name: str                   # Display name (e.g., "Facebook")
    patterns_matched: List[str] # What patterns matched
    category: AppCategory
    risk_level: RiskLevel
    confidence: float          # 0.0 to 1.0
    url_hint: str = ""         # Detected URL if any
    is_legitimate: bool = True # True = real app, False = possible phishing


class ApplicationDetector:
    """
    Detects applications and websites from screen text.
    
    Usage:
        detector = ApplicationDetector()
        apps = detector.detect("Welcome to Facebook - Log In")
        # Returns: [DetectedApplication(name="Facebook", ...)]
    """
    
    # Application patterns database
    APPLICATIONS = {
        # ═══════════════════════════════════════════════════════════
        # SOCIAL MEDIA
        # ═══════════════════════════════════════════════════════════
        "Facebook": {
            "patterns": [
                r"facebook\.com", r"facebook", r"fb\.com", 
                r"log in.{0,20}facebook", r"facebook.*messenger",
                r"meta platforms"
            ],
            "category": AppCategory.SOCIAL_MEDIA,
            "risk_level": RiskLevel.NORMAL,
            "legitimate_domains": ["facebook.com", "fb.com", "messenger.com"]
        },
        "Instagram": {
            "patterns": [
                r"instagram\.com", r"instagram", r"insta",
                r"@\w+.*instagram"
            ],
            "category": AppCategory.SOCIAL_MEDIA,
            "risk_level": RiskLevel.NORMAL,
            "legitimate_domains": ["instagram.com"]
        },
        "Twitter/X": {
            "patterns": [
                r"twitter\.com", r"twitter", r"x\.com\/\w+",
                r"tweet", r"@\w+.*retweet"
            ],
            "category": AppCategory.SOCIAL_MEDIA,
            "risk_level": RiskLevel.NORMAL,
            "legitimate_domains": ["twitter.com", "x.com"]
        },
        "LinkedIn": {
            "patterns": [
                r"linkedin\.com", r"linkedin",
                r"professional network"
            ],
            "category": AppCategory.SOCIAL_MEDIA,
            "risk_level": RiskLevel.SENSITIVE,  # Professional data
            "legitimate_domains": ["linkedin.com"]
        },
        "TikTok": {
            "patterns": [r"tiktok\.com", r"tiktok", r"for you page"],
            "category": AppCategory.SOCIAL_MEDIA,
            "risk_level": RiskLevel.NORMAL,
            "legitimate_domains": ["tiktok.com"]
        },
        "WhatsApp": {
            "patterns": [
                r"whatsapp\.com", r"whatsapp", r"web\.whatsapp",
                r"whatsapp web"
            ],
            "category": AppCategory.SOCIAL_MEDIA,
            "risk_level": RiskLevel.SENSITIVE,
            "legitimate_domains": ["whatsapp.com", "web.whatsapp.com"]
        },
        "Snapchat": {
            "patterns": [r"snapchat\.com", r"snapchat", r"snap inc"],
            "category": AppCategory.SOCIAL_MEDIA,
            "risk_level": RiskLevel.NORMAL,
            "legitimate_domains": ["snapchat.com"]
        },
        "Reddit": {
            "patterns": [r"reddit\.com", r"reddit", r"r\/\w+", r"subreddit"],
            "category": AppCategory.SOCIAL_MEDIA,
            "risk_level": RiskLevel.NORMAL,
            "legitimate_domains": ["reddit.com"]
        },
        
        # ═══════════════════════════════════════════════════════════
        # EMAIL SERVICES
        # ═══════════════════════════════════════════════════════════
        "Gmail": {
            "patterns": [
                r"gmail\.com", r"gmail", r"mail\.google\.com",
                r"google mail", r"inbox.*gmail", r"compose.*gmail"
            ],
            "category": AppCategory.EMAIL,
            "risk_level": RiskLevel.SENSITIVE,
            "legitimate_domains": ["gmail.com", "mail.google.com"]
        },
        "Outlook": {
            "patterns": [
                r"outlook\.com", r"outlook\.office", r"outlook",
                r"hotmail\.com", r"live\.com", r"microsoft outlook"
            ],
            "category": AppCategory.EMAIL,
            "risk_level": RiskLevel.SENSITIVE,
            "legitimate_domains": ["outlook.com", "outlook.office.com", "hotmail.com"]
        },
        "Yahoo Mail": {
            "patterns": [
                r"mail\.yahoo\.com", r"yahoo mail", r"yahoo\.com.*mail"
            ],
            "category": AppCategory.EMAIL,
            "risk_level": RiskLevel.SENSITIVE,
            "legitimate_domains": ["mail.yahoo.com", "yahoo.com"]
        },
        "ProtonMail": {
            "patterns": [r"protonmail\.com", r"proton mail", r"proton\.me"],
            "category": AppCategory.EMAIL,
            "risk_level": RiskLevel.SENSITIVE,
            "legitimate_domains": ["protonmail.com", "proton.me"]
        },
        
        # ═══════════════════════════════════════════════════════════
        # ENTERPRISE APPLICATIONS
        # ═══════════════════════════════════════════════════════════
        "Microsoft Teams": {
            "patterns": [
                r"teams\.microsoft\.com", r"microsoft teams", r"ms teams",
                r"teams meeting", r"join teams"
            ],
            "category": AppCategory.ENTERPRISE,
            "risk_level": RiskLevel.SENSITIVE,
            "legitimate_domains": ["teams.microsoft.com"]
        },
        "Slack": {
            "patterns": [
                r"slack\.com", r"slack", r"app\.slack\.com",
                r"slack workspace", r"#\w+.*slack"
            ],
            "category": AppCategory.ENTERPRISE,
            "risk_level": RiskLevel.SENSITIVE,
            "legitimate_domains": ["slack.com", "app.slack.com"]
        },
        "Zoom": {
            "patterns": [
                r"zoom\.us", r"zoom meeting", r"join zoom",
                r"zoom\.us\/j\/", r"zoom video"
            ],
            "category": AppCategory.ENTERPRISE,
            "risk_level": RiskLevel.NORMAL,
            "legitimate_domains": ["zoom.us"]
        },
        "Cisco Webex": {
            "patterns": [
                r"webex\.com", r"cisco webex", r"webex meeting",
                r"webex\.cisco\.com", r"join webex"
            ],
            "category": AppCategory.ENTERPRISE,
            "risk_level": RiskLevel.SENSITIVE,
            "legitimate_domains": ["webex.com", "webex.cisco.com"]
        },
        "Cisco": {
            "patterns": [
                r"cisco\.com", r"cisco systems", r"cisco anyconnect",
                r"cisco vpn", r"cisco umbrella"
            ],
            "category": AppCategory.ENTERPRISE,
            "risk_level": RiskLevel.SENSITIVE,
            "legitimate_domains": ["cisco.com"]
        },
        "Salesforce": {
            "patterns": [
                r"salesforce\.com", r"salesforce", r"force\.com",
                r"salesforce.*crm"
            ],
            "category": AppCategory.ENTERPRISE,
            "risk_level": RiskLevel.HIGH_VALUE,
            "legitimate_domains": ["salesforce.com", "force.com"]
        },
        "Office 365": {
            "patterns": [
                r"office\.com", r"office 365", r"microsoft 365",
                r"portal\.office\.com", r"office online"
            ],
            "category": AppCategory.ENTERPRISE,
            "risk_level": RiskLevel.SENSITIVE,
            "legitimate_domains": ["office.com", "office365.com"]
        },
        "Google Workspace": {
            "patterns": [
                r"workspace\.google\.com", r"google workspace",
                r"g suite", r"google docs", r"google sheets", r"google drive"
            ],
            "category": AppCategory.ENTERPRISE,
            "risk_level": RiskLevel.SENSITIVE,
            "legitimate_domains": ["google.com", "docs.google.com"]
        },
        
        # ═══════════════════════════════════════════════════════════
        # BANKING & FINANCE
        # ═══════════════════════════════════════════════════════════
        "PayPal": {
            "patterns": [
                r"paypal\.com", r"paypal", r"pay with paypal",
                r"paypal.*checkout"
            ],
            "category": AppCategory.BANKING,
            "risk_level": RiskLevel.HIGH_VALUE,
            "legitimate_domains": ["paypal.com"]
        },
        "Bank of America": {
            "patterns": [r"bankofamerica\.com", r"bank of america", r"bofa"],
            "category": AppCategory.BANKING,
            "risk_level": RiskLevel.HIGH_VALUE,
            "legitimate_domains": ["bankofamerica.com"]
        },
        "Chase Bank": {
            "patterns": [r"chase\.com", r"chase bank", r"jpmorgan chase"],
            "category": AppCategory.BANKING,
            "risk_level": RiskLevel.HIGH_VALUE,
            "legitimate_domains": ["chase.com"]
        },
        "Wells Fargo": {
            "patterns": [r"wellsfargo\.com", r"wells fargo"],
            "category": AppCategory.BANKING,
            "risk_level": RiskLevel.HIGH_VALUE,
            "legitimate_domains": ["wellsfargo.com"]
        },
        "Venmo": {
            "patterns": [r"venmo\.com", r"venmo", r"pay with venmo"],
            "category": AppCategory.BANKING,
            "risk_level": RiskLevel.HIGH_VALUE,
            "legitimate_domains": ["venmo.com"]
        },
        "Coinbase": {
            "patterns": [r"coinbase\.com", r"coinbase", r"coinbase pro"],
            "category": AppCategory.BANKING,
            "risk_level": RiskLevel.HIGH_VALUE,
            "legitimate_domains": ["coinbase.com"]
        },
        
        # ═══════════════════════════════════════════════════════════
        # ENTERTAINMENT
        # ═══════════════════════════════════════════════════════════
        "YouTube": {
            "patterns": [
                r"youtube\.com", r"youtube", r"youtu\.be",
                r"youtube.*video", r"subscribe.*channel"
            ],
            "category": AppCategory.ENTERTAINMENT,
            "risk_level": RiskLevel.SAFE,
            "legitimate_domains": ["youtube.com", "youtu.be"]
        },
        "Netflix": {
            "patterns": [r"netflix\.com", r"netflix", r"netflix original"],
            "category": AppCategory.ENTERTAINMENT,
            "risk_level": RiskLevel.SAFE,
            "legitimate_domains": ["netflix.com"]
        },
        "Spotify": {
            "patterns": [r"spotify\.com", r"spotify", r"open\.spotify"],
            "category": AppCategory.ENTERTAINMENT,
            "risk_level": RiskLevel.SAFE,
            "legitimate_domains": ["spotify.com", "open.spotify.com"]
        },
        "Twitch": {
            "patterns": [r"twitch\.tv", r"twitch", r"twitch stream"],
            "category": AppCategory.ENTERTAINMENT,
            "risk_level": RiskLevel.SAFE,
            "legitimate_domains": ["twitch.tv"]
        },
        "Disney+": {
            "patterns": [r"disneyplus\.com", r"disney\+", r"disney plus"],
            "category": AppCategory.ENTERTAINMENT,
            "risk_level": RiskLevel.SAFE,
            "legitimate_domains": ["disneyplus.com"]
        },
        "Amazon Prime": {
            "patterns": [r"primevideo\.com", r"amazon prime", r"prime video"],
            "category": AppCategory.ENTERTAINMENT,
            "risk_level": RiskLevel.SAFE,
            "legitimate_domains": ["primevideo.com", "amazon.com"]
        },
        
        # ═══════════════════════════════════════════════════════════
        # E-COMMERCE
        # ═══════════════════════════════════════════════════════════
        "Amazon": {
            "patterns": [
                r"amazon\.com", r"amazon", r"amazon\.co\.\w+",
                r"add to cart.*amazon", r"amazon prime"
            ],
            "category": AppCategory.ECOMMERCE,
            "risk_level": RiskLevel.SENSITIVE,
            "legitimate_domains": ["amazon.com", "amazon.co.uk", "amazon.in"]
        },
        "eBay": {
            "patterns": [r"ebay\.com", r"ebay", r"ebay auction"],
            "category": AppCategory.ECOMMERCE,
            "risk_level": RiskLevel.SENSITIVE,
            "legitimate_domains": ["ebay.com"]
        },
        "Walmart": {
            "patterns": [r"walmart\.com", r"walmart"],
            "category": AppCategory.ECOMMERCE,
            "risk_level": RiskLevel.NORMAL,
            "legitimate_domains": ["walmart.com"]
        },
        "Shopify": {
            "patterns": [r"shopify\.com", r"shopify", r"powered by shopify"],
            "category": AppCategory.ECOMMERCE,
            "risk_level": RiskLevel.NORMAL,
            "legitimate_domains": ["shopify.com"]
        },
        "Alibaba": {
            "patterns": [r"alibaba\.com", r"alibaba", r"aliexpress"],
            "category": AppCategory.ECOMMERCE,
            "risk_level": RiskLevel.SENSITIVE,
            "legitimate_domains": ["alibaba.com", "aliexpress.com"]
        },
        
        # ═══════════════════════════════════════════════════════════
        # DEVELOPMENT TOOLS
        # ═══════════════════════════════════════════════════════════
        "GitHub": {
            "patterns": [
                r"github\.com", r"github", r"git hub",
                r"github.*repository", r"pull request"
            ],
            "category": AppCategory.DEVELOPMENT,
            "risk_level": RiskLevel.SENSITIVE,
            "legitimate_domains": ["github.com"]
        },
        "GitLab": {
            "patterns": [r"gitlab\.com", r"gitlab", r"merge request"],
            "category": AppCategory.DEVELOPMENT,
            "risk_level": RiskLevel.SENSITIVE,
            "legitimate_domains": ["gitlab.com"]
        },
        "Visual Studio Code": {
            "patterns": [
                r"visual studio code", r"vs code", r"vscode",
                r"code\.visualstudio"
            ],
            "category": AppCategory.DEVELOPMENT,
            "risk_level": RiskLevel.SAFE,
            "legitimate_domains": ["code.visualstudio.com"]
        },
        "Stack Overflow": {
            "patterns": [
                r"stackoverflow\.com", r"stack overflow",
                r"asked.*stackoverflow"
            ],
            "category": AppCategory.DEVELOPMENT,
            "risk_level": RiskLevel.SAFE,
            "legitimate_domains": ["stackoverflow.com"]
        },
        "AWS Console": {
            "patterns": [
                r"aws\.amazon\.com", r"aws console", r"amazon web services",
                r"ec2.*instance", r"s3.*bucket"
            ],
            "category": AppCategory.DEVELOPMENT,
            "risk_level": RiskLevel.HIGH_VALUE,
            "legitimate_domains": ["aws.amazon.com", "console.aws.amazon.com"]
        },
        "Azure Portal": {
            "patterns": [
                r"portal\.azure\.com", r"azure portal", r"microsoft azure",
                r"azure.*resource"
            ],
            "category": AppCategory.DEVELOPMENT,
            "risk_level": RiskLevel.HIGH_VALUE,
            "legitimate_domains": ["portal.azure.com", "azure.microsoft.com"]
        },
        
        # ═══════════════════════════════════════════════════════════
        # SECURITY TOOLS
        # ═══════════════════════════════════════════════════════════
        "NordVPN": {
            "patterns": [r"nordvpn\.com", r"nordvpn", r"nord vpn"],
            "category": AppCategory.SECURITY,
            "risk_level": RiskLevel.SAFE,
            "legitimate_domains": ["nordvpn.com"]
        },
        "ExpressVPN": {
            "patterns": [r"expressvpn\.com", r"expressvpn", r"express vpn"],
            "category": AppCategory.SECURITY,
            "risk_level": RiskLevel.SAFE,
            "legitimate_domains": ["expressvpn.com"]
        },
        "LastPass": {
            "patterns": [r"lastpass\.com", r"lastpass", r"last pass"],
            "category": AppCategory.SECURITY,
            "risk_level": RiskLevel.HIGH_VALUE,
            "legitimate_domains": ["lastpass.com"]
        },
        "1Password": {
            "patterns": [r"1password\.com", r"1password", r"one password"],
            "category": AppCategory.SECURITY,
            "risk_level": RiskLevel.HIGH_VALUE,
            "legitimate_domains": ["1password.com"]
        },
        
        # ═══════════════════════════════════════════════════════════
        # GAMING
        # ═══════════════════════════════════════════════════════════
        "Steam": {
            "patterns": [
                r"steampowered\.com", r"steam", r"steam community",
                r"steam.*library"
            ],
            "category": AppCategory.GAMING,
            "risk_level": RiskLevel.SAFE,
            "legitimate_domains": ["steampowered.com", "store.steampowered.com"]
        },
        "Epic Games": {
            "patterns": [
                r"epicgames\.com", r"epic games", r"epic games store",
                r"fortnite"
            ],
            "category": AppCategory.GAMING,
            "risk_level": RiskLevel.SAFE,
            "legitimate_domains": ["epicgames.com"]
        },
        "Discord": {
            "patterns": [r"discord\.com", r"discord", r"discord server"],
            "category": AppCategory.GAMING,
            "risk_level": RiskLevel.NORMAL,
            "legitimate_domains": ["discord.com", "discord.gg"]
        },
        
        # ═══════════════════════════════════════════════════════════
        # NEWS & INFORMATION
        # ═══════════════════════════════════════════════════════════
        "Google Search": {
            "patterns": [
                r"google\.com\/search", r"google search",
                r"www\.google\.com"
            ],
            "category": AppCategory.NEWS,
            "risk_level": RiskLevel.SAFE,
            "legitimate_domains": ["google.com"]
        },
        "Wikipedia": {
            "patterns": [r"wikipedia\.org", r"wikipedia", r"wiki"],
            "category": AppCategory.EDUCATION,
            "risk_level": RiskLevel.SAFE,
            "legitimate_domains": ["wikipedia.org"]
        },
        "CNN": {
            "patterns": [r"cnn\.com", r"cnn news"],
            "category": AppCategory.NEWS,
            "risk_level": RiskLevel.SAFE,
            "legitimate_domains": ["cnn.com"]
        },
        "BBC": {
            "patterns": [r"bbc\.com", r"bbc\.co\.uk", r"bbc news"],
            "category": AppCategory.NEWS,
            "risk_level": RiskLevel.SAFE,
            "legitimate_domains": ["bbc.com", "bbc.co.uk"]
        },
        
        # ═══════════════════════════════════════════════════════════
        # SPORTS
        # ═══════════════════════════════════════════════════════════
        "ESPN": {
            "patterns": [r"espn\.com", r"espn", r"espn sports"],
            "category": AppCategory.ENTERTAINMENT,
            "risk_level": RiskLevel.SAFE,
            "legitimate_domains": ["espn.com"]
        },
        "FIFA": {
            "patterns": [r"fifa\.com", r"fifa", r"fifa world cup"],
            "category": AppCategory.ENTERTAINMENT,
            "risk_level": RiskLevel.SAFE,
            "legitimate_domains": ["fifa.com"]
        },
        "Premier League": {
            "patterns": [
                r"premierleague\.com", r"premier league",
                r"epl", r"english premier league"
            ],
            "category": AppCategory.ENTERTAINMENT,
            "risk_level": RiskLevel.SAFE,
            "legitimate_domains": ["premierleague.com"]
        },
        "NBA": {
            "patterns": [r"nba\.com", r"nba", r"basketball"],
            "category": AppCategory.ENTERTAINMENT,
            "risk_level": RiskLevel.SAFE,
            "legitimate_domains": ["nba.com"]
        },
    }
    
    def __init__(self):
        """Initialize the application detector"""
        self._compile_patterns()
        logger.info(f"ApplicationDetector initialized with {len(self.APPLICATIONS)} apps")
    
    def _compile_patterns(self):
        """Pre-compile all regex patterns for performance"""
        self._compiled = {}
        for app_name, config in self.APPLICATIONS.items():
            self._compiled[app_name] = [
                re.compile(p, re.IGNORECASE) 
                for p in config["patterns"]
            ]
    
    def detect(self, text: str, min_confidence: float = 0.55) -> List[DetectedApplication]:
        """
        Detect applications/websites from text.
        
        Only reports apps when there's strong evidence (domain URLs,
        multiple pattern hits). Incidental mentions like social
        media icons in website footers are filtered out.
        
        Args:
            text: OCR-extracted text from frame
            min_confidence: Minimum confidence to include (default 0.55)
            
        Returns:
            List of detected applications above the confidence threshold
        """
        detected = []
        text_lower = text.lower()
        
        for app_name, config in self.APPLICATIONS.items():
            strong_matches = []   # Domain/URL patterns (high value)
            weak_matches = []     # Bare word patterns (low value, often noise)
            
            for pattern in self._compiled[app_name]:
                match = pattern.search(text_lower)
                if match:
                    matched_text = match.group()
                    # A match containing a dot (domain) is strong evidence
                    if '.' in matched_text or '/' in matched_text:
                        strong_matches.append(matched_text)
                    else:
                        weak_matches.append(matched_text)
            
            all_matches = strong_matches + weak_matches
            if not all_matches:
                continue
            
            # Confidence scoring: strong matches (domains) worth much more
            if strong_matches:
                # Domain/URL found — high confidence starting point
                confidence = min(0.65 + (len(strong_matches) * 0.10) + (len(weak_matches) * 0.05), 0.99)
            else:
                # Only bare-word matches — low confidence (could be noise)
                confidence = min(0.25 + (len(weak_matches) * 0.10), 0.60)
            
            # Skip if below threshold
            if confidence < min_confidence:
                continue
            
            # Check for URL to determine legitimacy
            url_hint = self._extract_url(text_lower, app_name)
            is_legitimate = self._check_legitimacy(
                url_hint, 
                config.get("legitimate_domains", [])
            )
            
            app = DetectedApplication(
                name=app_name,
                patterns_matched=all_matches,
                category=config["category"],
                risk_level=config["risk_level"],
                confidence=confidence,
                url_hint=url_hint,
                is_legitimate=is_legitimate
            )
            detected.append(app)
        
        # Sort by confidence
        detected.sort(key=lambda x: -x.confidence)
        
        return detected
    
    def _extract_url(self, text: str, app_name: str) -> str:
        """Extract URL related to the app from text"""
        # Look for URLs in text
        url_pattern = r'https?://[\w\.-]+(?:/[\w\.-]*)*'
        urls = re.findall(url_pattern, text)
        
        for url in urls:
            if app_name.lower().replace(" ", "") in url.lower():
                return url
        
        # Look for domain patterns
        domain_pattern = r'[\w\.-]+\.(com|org|net|io|co|gov|edu)'
        domains = re.findall(domain_pattern, text)
        
        for domain in domains:
            if isinstance(domain, tuple):
                domain = '.'.join(domain) if len(domain) > 1 else domain[0]
            return domain
        
        return ""
    
    def _check_legitimacy(self, url: str, legitimate_domains: List[str]) -> bool:
        """Check if detected URL matches legitimate domains"""
        if not url or not legitimate_domains:
            return True  # Assume legitimate if no URL detected
        
        url_lower = url.lower()
        
        for domain in legitimate_domains:
            if domain.lower() in url_lower:
                return True
        
        # If URL detected but doesn't match legitimate domains, suspicious
        return len(url) == 0
    
    def get_primary_app(self, text: str) -> Optional[DetectedApplication]:
        """Get the most likely application from text"""
        apps = self.detect(text)
        return apps[0] if apps else None
    
    def get_context_summary(self, text: str) -> Dict:
        """
        Get a summary of detected application context.
        
        Returns dict with:
        - primary_app: Most likely app name
        - category: App category
        - risk_level: How sensitive this app is
        - is_safe_context: Whether this looks like normal activity
        """
        apps = self.detect(text)
        
        if not apps:
            return {
                "primary_app": None,
                "category": None,
                "risk_level": "unknown",
                "is_safe_context": True,  # No recognized app = likely safe
                "all_apps": []
            }
        
        primary = apps[0]
        
        # Determine if this is a safe context
        is_safe = (
            primary.risk_level in [RiskLevel.SAFE, RiskLevel.NORMAL] and
            primary.is_legitimate
        )
        
        return {
            "primary_app": primary.name,
            "category": primary.category.value,
            "risk_level": primary.risk_level.value,
            "is_safe_context": is_safe,
            "is_legitimate": primary.is_legitimate,
            "all_apps": [app.name for app in apps]
        }
