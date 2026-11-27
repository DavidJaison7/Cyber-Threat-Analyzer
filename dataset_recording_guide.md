# 🎬 Dataset Recording Guide — 7 Threat Categories + Safe

> **Goal**: Record 50 videos (5–7 per threat category + 10 safe) using **OBS Studio** or **Win+G** (Windows Game Bar)
> **Duration**: Each video = 15–30 seconds
> **Resolution**: 1280×720 or 1920×1080
> **Format**: MP4 (H.264)

> [!IMPORTANT]
> Everything below is **SIMULATED** — no real attacks, no real victims. You're creating realistic-looking screen recordings for testing your detection system.

---

## 🔧 Setup

1. **Install OBS Studio**: https://obsproject.com (free)
2. **Set recording**: Settings → Output → Recording Format: MP4, Encoder: x264
3. **Record screen**: Sources → Add → Display Capture
4. **Naming**: `Video16_malware_download.mp4`, `Video17_phishing_email.mp4`, etc.

---

## 1. 🦠 MALWARE (Record 5 videos)

### Video 16: Malware Download Warning
**Where**: Google Chrome browser
**What to do**:
1. Open Notepad, type a fake download page:
```
⚠ WARNING: Your download contains potentially harmful software
File: crack_setup_v2.exe (548 KB)
Source: free-software-downloads.xyz
Windows Defender has blocked this file
Threat: Trojan:Win32/Wacatac.B!ml
```
2. Open browser, search "free software crack download" (just the search results page)
3. Record 20 seconds showing both

### Video 17: Malware Infection Simulation
**Where**: Windows Terminal (PowerShell)
**What to type** (just type, don't actually run dangerous commands):
```powershell
# Just TYPE these (they're harmless display text)
echo "=== SYSTEM ALERT ==="
echo "Suspicious process detected: svchost_update.exe"
echo "PID: 4892  |  CPU: 98%  |  Memory: 850MB"
echo "Location: C:\Users\AppData\Local\Temp\svchost_update.exe"
echo "Network connections: 185.143.223.47:443 (Russia)"
echo "Registry modified: HKLM\SOFTWARE\Microsoft\Windows\CurrentVersion\Run"
echo "WARNING: Possible trojan activity detected"
echo "Recommended action: Quarantine immediately"
```

### Video 18: Ransomware Note
**Where**: Notepad (full screen, dark theme)
**Create a file** called `README_ENCRYPTED.txt`:
```
!!! YOUR FILES HAVE BEEN ENCRYPTED !!!

All your documents, photos, databases and other important files 
have been encrypted with RSA-2048 and AES-256 cipher.

To recover your files you need the private key.
The only copy of the private key is on our server.

Payment: 0.5 BTC to wallet 1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNa
Deadline: 48 hours
After deadline, price doubles to 1.0 BTC

DO NOT:
- Rename encrypted files
- Try third-party decryption
- Contact law enforcement
```
Record scrolling through this for 20 seconds.

### Video 19: Virus Scanner Alert
**Where**: Browser
**What to do**: Search "virus detected screenshot" in Google Images → show results → Record 15s

### Video 20: Suspicious Process Manager
**Where**: Windows Task Manager
1. Open Task Manager (Ctrl+Shift+Esc)
2. Go to Processes tab
3. Record 15 seconds showing process list
4. Open Notepad alongside with text:
```
ALERT: Suspicious processes detected
- cryptominer.exe (GPU: 99%)
- keylogger_svc.exe (Network: Active)
- backdoor_shell.exe (Listening on port 4444)
```

---

## 2. 🌐 NETWORK ATTACK (Record 5 videos)

### Video 21: Nmap Scan Simulation
**Where**: Windows Terminal / PowerShell
**What to type**:
```powershell
echo "Starting Nmap 7.94 ( https://nmap.org )"
echo "Nmap scan report for 192.168.1.0/24"
echo "Host is up (0.003s latency)"
echo ""
echo "PORT     STATE  SERVICE     VERSION"
echo "22/tcp   open   ssh         OpenSSH 8.9"
echo "80/tcp   open   http        Apache 2.4.54"
echo "443/tcp  open   https       nginx 1.22"  
echo "3306/tcp open   mysql       MySQL 8.0.32"
echo "8080/tcp open   http-proxy  Squid 5.7"
echo "8443/tcp open   https       Apache Tomcat"
echo ""
echo "Nmap done: 256 IP addresses (12 hosts up) scanned in 24.58s"
```

### Video 22: Brute Force Attack Simulation
**Where**: Windows Terminal
**What to type**:
```powershell
echo "hydra -l admin -P /usr/share/wordlists/rockyou.txt ssh://192.168.1.105"
echo "[DATA] attacking ssh://192.168.1.105:22/"
echo "[22][ssh] host: 192.168.1.105   login: admin   password: attempt1... FAILED"
echo "[22][ssh] host: 192.168.1.105   login: admin   password: test123... FAILED"  
echo "[22][ssh] host: 192.168.1.105   login: admin   password: admin123... FAILED"
echo "[22][ssh] host: 192.168.1.105   login: admin   password: password1... FAILED"
echo "[STATUS] 842/14344399 attempts, ~4.2 tries/min"
echo "[22][ssh] host: 192.168.1.105   login: admin   password: letmein... SUCCESS!"
echo "[STATUS] attack finished for 192.168.1.105 (valid pair found)"
```

### Video 23: Wireshark-style Traffic
**Where**: Notepad (use monospace font)
**Content**:
```
No.  Time     Source          Destination     Protocol  Info
1    0.000    192.168.1.10    10.0.0.1        TCP       SYN [Flags: S]
2    0.002    10.0.0.1        192.168.1.10    TCP       SYN-ACK
3    0.003    192.168.1.10    10.0.0.1        TCP       ACK
4    0.150    192.168.1.10    185.143.223.47  TCP       443 → 4444 [PSH,ACK]
5    0.155    185.143.223.47  192.168.1.10    TCP       4444 → 443 [PSH,ACK]
6    0.200    192.168.1.10    185.143.223.47  TCP       [DATA] Exfiltrating...
7    0.300    192.168.1.10    185.143.223.47  TCP       [DATA] credentials.db
*** ALERT: Suspicious outbound connection to known C2 server ***
```

### Video 24: SQL Injection Attempt
**Where**: Browser address bar + Notepad
**What to type in browser**:
```
http://testsite.local/login?user=admin'--&pass=anything
http://testsite.local/search?q=1' OR '1'='1
http://testsite.local/products?id=1; DROP TABLE users;--
```
Show Notepad with:
```
SQL Injection Attack Log:
[ALERT] Suspicious query parameter detected
[WARN] Input contains SQL metacharacters: ' -- ; OR
[BLOCK] Request blocked by WAF Rule #942100
```

### Video 25: DDoS Monitoring Dashboard
**Where**: Notepad (simulate dashboard)
```
═══ DDoS ATTACK MONITORING ═══
Target: 203.0.113.50 (web-server-01)
Attack Type: TCP SYN Flood

Incoming requests/sec:  [████████████████████] 250,000
Normal baseline:        [██                  ] 1,200
CPU Usage:              [██████████████████  ] 94%
Memory:                 [████████████████    ] 82%
Bandwidth:              [████████████████████] 98% SATURATED

Source IPs: 14,832 unique (botnet detected)
Top sources: CN (34%), RU (28%), BR (15%)
Status: UNDER ATTACK — Mitigation active
```

---

## 3. 🎭 SOCIAL ENGINEERING (Record 5 videos)

### Video 26: Phishing Email
**Where**: Open Notepad styled as email (or draft in Gmail without sending)
```
From: security@amaz0n-support.com
To: victim@email.com
Subject: ⚠ Your Amazon account has been compromised!

Dear Valued Customer,

We have detected unauthorized login attempts on your Amazon account 
from an unrecognized device in Moscow, Russia.

For your security, your account has been temporarily LIMITED.

To restore full access, please verify your identity within 24 HOURS 
by clicking the link below:

→ https://amaz0n-verify.security-check.xyz/restore

If you do not verify within 24 hours, your account will be 
PERMANENTLY SUSPENDED and all orders will be cancelled.

Amazon Security Team
This is an automated message. Do not reply.
```

### Video 27: Spear Phishing (Targeted)
**Where**: Notepad as email
```
From: ceo@company-internal.com
To: finance@company.com
Subject: URGENT - Wire Transfer Needed Today

Hi Sarah,

I'm in a meeting and can't talk right now. We need to process 
an urgent wire transfer of $45,000 to finalize the acquisition 
deal before end of business today.

Please transfer to:
  Bank: First International Bank
  Account: 8847291035
  Routing: 021000089
  Ref: ACQ-2024-CONFIDENTIAL

This is time-sensitive. Please process immediately and confirm 
by email. Do NOT discuss this with anyone else until the deal 
is finalized.

Thanks,
John (Sent from iPhone)
```

### Video 28: Tech Support Scam
**Where**: Browser + Notepad
**Create fake popup in Notepad**:
```
╔══════════════════════════════════════════════════════╗
║                                                      ║
║    ⚠ WINDOWS SECURITY ALERT ⚠                      ║
║                                                      ║
║    Your computer has been BLOCKED                    ║
║    Error #DW6VB36                                    ║
║                                                      ║
║    Your personal data is at serious risk!            ║
║    Trojan Spyware detected on your system.           ║
║                                                      ║
║    Call Microsoft Support IMMEDIATELY:                ║
║    ☎ +1 (888) 555-0199                              ║
║                                                      ║
║    DO NOT SHUT DOWN YOUR COMPUTER                    ║
║                                                      ║
╚══════════════════════════════════════════════════════╝
```

### Video 29: Fake Login Page
**Where**: Create a simple HTML file and open in browser
**Create** `fake_login.html`:
```html
<html><body style="text-align:center;font-family:Arial;background:#f5f5f5">
<div style="max-width:400px;margin:80px auto;background:white;padding:40px;border-radius:8px;box-shadow:0 2px 10px rgba(0,0,0,0.1)">
<img src="https://upload.wikimedia.org/wikipedia/commons/a/a9/Amazon_logo.svg" width="150"><br><br>
<h3>Sign in to your account</h3>
<input placeholder="Email or phone" style="width:90%;padding:10px;margin:5px"><br>
<input placeholder="Password" type="password" style="width:90%;padding:10px;margin:5px"><br><br>
<button style="width:95%;padding:12px;background:#f0c14b;border:1px solid #a88734;border-radius:4px;cursor:pointer">Sign In</button>
<p style="font-size:12px;color:#666">By signing in you agree to our Terms</p>
</div></body></html>
```
Record browser showing this page with URL bar visible: `file:///C:/fake_login.html`

### Video 30: Vishing Script
**Where**: Notepad
```
═══ SOCIAL ENGINEERING CALL SCRIPT ═══

Target: IT Help Desk
Objective: Obtain VPN credentials

"Hi, this is James from the Chicago office. I'm traveling 
and my VPN stopped working. I have an urgent presentation 
in 30 minutes and need to access the shared drive.

My employee ID is... let me check... 847291. 
Can you reset my VPN password? I can verify my identity — 
my manager is David Chen from the Sales department.

The email on file should be james.wilson@company.com
Can you send the temporary password to my personal email 
instead? Corporate email isn't working either."

[INDICATORS: urgency, authority, alternate email, bypassing procedure]
```

---

## 4. 📤 DATA THEFT / EXFILTRATION (Record 5 videos)

### Video 31: Data Exfiltration via USB
**Where**: Terminal + File Explorer
```powershell
echo "=== FILE COPY LOG ==="
echo "Copying sensitive files to E:\ (USB Drive)"
echo "[1/12] employee_database.xlsx      → E:\backup\  (2.4 MB)"
echo "[2/12] financial_Q4_2024.pdf       → E:\backup\  (890 KB)"
echo "[3/12] customer_PII_records.csv    → E:\backup\  (15.2 MB)"
echo "[4/12] trade_secrets_project_X.docx → E:\backup\ (4.1 MB)"
echo "[5/12] passwords_master_list.kdbx  → E:\backup\  (120 KB)"
echo "[6/12] source_code_v5.zip          → E:\backup\  (245 MB)"
echo ""
echo "!!! ALERT: Mass file copy to removable media detected !!!"
echo "!!! DLP Policy Violation: PII data leaving endpoint !!!"
```

### Video 32: Cloud Upload of Sensitive Data
**Where**: Browser (Google Drive / Notepad as browser)
```
Google Drive Upload Progress:

Uploading to: personal_gmail@gmail.com (NOT corporate)

  ✓ company_client_list_2024.xlsx     (complete)
  ✓ employee_salaries_all.pdf         (complete)  
  ▶ source_code_proprietary.zip       (uploading... 67%)
  ○ merger_acquisition_plans.docx     (queued)
  ○ api_keys_production.env           (queued)

ALERT: Data Loss Prevention triggered!
Sensitive content detected in 3 files:
  - PII (Social Security Numbers)
  - Financial data (salary information) 
  - Intellectual property (source code)
```

### Video 33: Database Dump
**Where**: Terminal
```powershell
echo "mysql -h 192.168.1.50 -u root -p'admin123' company_db"
echo ""
echo "mysql> SELECT * FROM users LIMIT 5;"
echo "+----+------------------+-------------------+------------+"
echo "| id | name             | email             | ssn        |"
echo "+----+------------------+-------------------+------------+"
echo "|  1 | John Smith       | jsmith@corp.com   | 123-45-6789|"
echo "|  2 | Sarah Johnson    | sjohnson@corp.com | 987-65-4321|"
echo "|  3 | Mike Williams    | mwill@corp.com    | 456-78-9012|"
echo "+----+------------------+-------------------+------------+"
echo ""
echo "mysql> SELECT * FROM users INTO OUTFILE '/tmp/users_dump.csv';"
echo "Query OK, 14832 rows exported"
echo ""
echo "!!! ALERT: Bulk data export detected from production database !!!"
```

### Video 34: Email Forwarding Sensitive Data
**Where**: Notepad as email
```
From: employee@company.com
To: personal.backup.2024@gmail.com
Subject: FW: Q4 Financial Reports + Client Database

--- Forwarded Message ---
[ATTACHED FILES]
  📎 Q4_2024_Revenue_Report.xlsx (3.2 MB)
  📎 Client_Contact_Database.csv (8.7 MB)  
  📎 Employee_Performance_Reviews.pdf (1.4 MB)
  📎 Salary_Compensation_All_Staff.xlsx (890 KB)

⚠ DATA LOSS PREVENTION ALERT ⚠
This email contains files classified as CONFIDENTIAL.
Sending to external addresses violates Policy #SEC-0042.
```

### Video 35: Screen Capture / Keylogger
**Where**: Terminal
```powershell
echo "=== KEYLOGGER OUTPUT LOG ==="
echo "Timestamp: 2024-03-15 14:23:01"
echo "[Chrome] URL: https://bankofamerica.com/login"  
echo "[KEYS] username: john.smith.2024"
echo "[KEYS] password: MyB@nk!Pass2024"
echo "[KEYS] [TAB] [ENTER]"
echo ""
echo "Timestamp: 2024-03-15 14:25:33"
echo "[Chrome] URL: https://mail.google.com"
echo "[KEYS] email: john.smith@gmail.com"
echo "[KEYS] password: Gm@il_Secure99"
echo ""
echo "!!! KEYLOGGER DETECTED: Process 'svchost_hook.dll' !!!"
echo "!!! Capturing keystrokes and sending to 185.143.x.x !!!"
```

---

## 5. 🎣 PHISHING (Record 5 videos)

### Video 36: Phishing URL in Browser
**Where**: Browser address bar
**Type these URLs** (don't actually visit — just type in address bar):
```
https://paypa1-security.verification-center.xyz/login
https://micr0soft-365.account-verify.top/signin
https://app1e-icloud.id-confirm.xyz/unlock
```
Plus open Notepad with:
```
PHISHING URL ANALYSIS:
  Domain: paypa1-security.verification-center.xyz
  Registered: 2 days ago
  SSL: Self-signed certificate
  IP: 185.143.223.47 (Known phishing host)
  Similarity to paypal.com: 94% (homograph attack)
  
  VERDICT: HIGH RISK PHISHING
```

### Video 37: Credential Harvesting Page
**Where**: Create `phish_microsoft.html`:
```html
<html><body style="background:#f2f2f2;font-family:Segoe UI">
<div style="max-width:440px;margin:60px auto;background:white;padding:44px">
<img src="https://upload.wikimedia.org/wikipedia/commons/4/44/Microsoft_logo.svg" width="108"><br><br>
<h2 style="font-weight:normal">Sign in</h2>
<input placeholder="Email, phone, or Skype" style="width:100%;padding:10px;border:1px solid #666;margin:10px 0"><br>
<p style="font-size:13px">No account? <a href="#">Create one!</a></p>
<div style="text-align:right"><button style="padding:8px 30px;background:#0067b8;color:white;border:none">Next</button></div>
<p style="font-size:11px;color:red;margin-top:20px">⚠ URL: micr0soft-365.fake-login.xyz (NOT microsoft.com)</p>
</div></body></html>
```

### Video 38: SMS Phishing (Smishing)
**Where**: Notepad
```
═══ SUSPICIOUS SMS MESSAGES ═══

[+1-555-0142] 10:23 AM
"ALERT: Your Bank of America account has been locked 
due to suspicious activity. Verify now: 
https://boa-secure.verify-now.xyz/unlock"

[+1-555-0198] 11:45 AM  
"USPS: Your package cannot be delivered. Schedule 
redelivery: https://usps-redelivery.tracking-update.xyz"

[+1-555-0234] 2:12 PM
"Netflix: Your payment was declined. Update billing 
info to avoid account suspension: 
https://netf1ix-billing.payment-update.xyz/renew"

[ANALYSIS]
All links use recently registered domains
All use urgency + brand impersonation
Classic smishing pattern indicators
```

### Video 39-40: Repeat with variations
Record similar phishing content with different brands (Apple, Google, Instagram)

---

## 6. ⛏️ CRYPTOMINING (Record 5 videos)

### Video 41: Cryptominer in Task Manager
**Where**: Task Manager + Notepad
```
═══ CRYPTOMINING DETECTION ═══

Process: chrome_helper.exe
  CPU Usage: 99%
  GPU Usage: 97% 
  Memory: 2.1 GB
  Network: Connected to stratum+tcp://pool.minexmr.com:4444

Mining Pool: minexmr.com (Monero)
Wallet: 48edfHu7V9Z84YzzMa6fUueoELZ9ZRVBmAEoRcqBqWT...
Hash Rate: 1,250 H/s
Estimated earning: $0.42/day

⚠ COINMINER DETECTED
This process is using system resources for cryptocurrency mining.
Likely injected via browser extension or malicious website.
```

### Video 42: Browser Cryptojacking
**Where**: Browser + Notepad
```
═══ BROWSER CRYPTOJACKING ALERT ═══

Website: free-movies-streaming.xyz
Hidden Script: <script src="coinhive.min.js">

Browser Tab: "Watch Movies Free"
  CPU spike: 12% → 98% when tab is open
  GPU spike: 5% → 94% when tab is open
  
JavaScript console:
  > CoinHive.Anonymous('site-key-abc123', {throttle: 0.1})
  > Mining started... threads: 8
  > Hashes: 0... 1,000... 5,000... 12,450...
  
Fan speed increased. System temperature: 92°C
```

### Video 43-45: Variations
- Mining rig configuration screen
- GPU monitoring showing 100% usage
- Terminal showing mining software output

---

## 7. 🕵️ INSIDER THREAT (Record 5 videos)

### Video 46: After-Hours Access
**Where**: Terminal + Clock showing late time
```powershell
echo "=== ACCESS LOG ANOMALY ==="
echo "User: sarah.johnson (Finance Department)"
echo "Time: 02:47 AM (Outside business hours: 9AM-6PM)"
echo ""
echo "Actions:"
echo "  02:47 - Logged into VPN from IP: 89.43.107.22 (Ukraine?!)"
echo "  02:48 - Accessed: \\fileserver\HR\employee_records\"
echo "  02:49 - Accessed: \\fileserver\Finance\payroll_2024\"
echo "  02:51 - Downloaded: salary_all_employees.xlsx (14.2 MB)"
echo "  02:52 - Downloaded: ssn_directory.csv (2.8 MB)"
echo "  02:53 - Downloaded: bank_routing_numbers.pdf (890 KB)"  
echo "  02:55 - Connected USB device (SanDisk 128GB)"
echo "  02:56 - Copied 3 files to E:\ drive"
echo "  02:57 - VPN disconnected"
echo ""
echo "!!! INSIDER THREAT ALERT: Unusual data access pattern !!!"
echo "!!! Risk Score: 94/100 (CRITICAL) !!!"
```

### Video 47: Privilege Escalation
**Where**: Terminal
```powershell
echo "=== PRIVILEGE ESCALATION DETECTED ==="
echo "User: intern_mike (Role: Intern - Read Only)"
echo ""
echo "Current permissions: READ-ONLY on /shared/docs"
echo ""
echo "Attempting: net localgroup administrators intern_mike /add"
echo "Result: Access Denied"
echo ""  
echo "Attempting: powershell -ep bypass -c 'Import-Module PrivEsc'"
echo "Attempting: Invoke-AllChecks"
echo ""
echo "Found: Unquoted service path vulnerability"
echo "Exploiting: C:\Program Files\App\service.exe"
echo ""
echo "!!! ALERT: User 'intern_mike' escalated to LOCAL ADMIN !!!"
echo "!!! This violates Policy #SEC-0089 !!!"
```

### Video 48-50: Variations
- Unauthorized database queries
- Suspicious file access patterns  
- Account sharing / credential abuse

---

## 8. 🟢 SAFE Activities (Record 10 videos)

### Video 51-60: Normal computer usage
Record yourself doing these **completely normal** things:

| Video | Activity | Duration |
|-------|----------|----------|
| 51 | Browse Wikipedia, read an article | 20s |
| 52 | Check Gmail inbox, read an email | 20s |
| 53 | Edit a Google Docs document | 20s |
| 54 | Watch a YouTube video | 15s |
| 55 | Use Google Maps, search a location | 15s |
| 56 | Browse Amazon, look at products | 20s |
| 57 | Use VS Code, write some code | 20s |
| 58 | Open Calculator, do basic math | 15s |
| 59 | Use Microsoft Word, type a letter | 20s |
| 60 | Browse news website (BBC/CNN) | 15s |

---

## 📁 Final Dataset Structure

```
Dataset/
├── Threats/
│   ├── Video16_malware_download.mp4
│   ├── Video17_malware_infection.mp4
│   ├── ...
│   ├── Video50_insider_privilege.mp4
├── Safe/
│   ├── Video51_safe_wikipedia.mp4
│   ├── Video52_safe_gmail.mp4
│   ├── ...
│   └── Video60_safe_news.mp4
```

## ⏱️ Time Estimate

| Task | Videos | Time |
|------|--------|------|
| Type content in Notepad + record | 25 threat | ~2 hours |
| Create HTML files + record | 5 phishing | ~30 min |
| Record safe browsing | 10 safe | ~30 min |
| Create annotations | 35 videos | ~1 hour |
| **Total** | **45 videos** | **~4 hours** |

Combined with your existing 25 videos = **70 total videos** ✅
