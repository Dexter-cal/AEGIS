#!/usr/bin/env python3
"""
AEGIS knowledge corpus builder.

Pulls REAL text from the internet (Wikipedia API, official doc sources) on
computer science / IT / cybersecurity topics, plus a hand-curated fact base
of verified CS/security knowledge. Output: JSONL chunks ready for
qai.data tokenizers + RetrievalMemory indexing.
"""

import json
import os
import re
import time
import urllib.parse
import urllib.request

AEGIS_DIR = "/home/z/my-project/aegis"
CORPUS_DIR = os.path.join(AEGIS_DIR, "corpus")
os.makedirs(CORPUS_DIR, exist_ok=True)

UA = {"User-Agent": "AEGIS-knowledge-builder/1.0 (contact: dexter-cal)"}

# Real engineering documentation, fetched from GitHub raw (reliable, deep,
# and exactly the IT/software-engineering domain AEGIS specializes in).
DOC_SOURCES = [
    # OWASP Cheat Sheet Series (authoritative web/security engineering)
    ("owasp-sql-injection", "https://raw.githubusercontent.com/OWASP/CheatSheetSeries/master/cheatsheets/SQL_Injection_Prevention_Cheat_Sheet.md"),
    ("owasp-xss-prevention", "https://raw.githubusercontent.com/OWASP/CheatSheetSeries/master/cheatsheets/Cross_Site_Scripting_Prevention_Cheat_Sheet.md"),
    ("owasp-authentication", "https://raw.githubusercontent.com/OWASP/CheatSheetSeries/master/cheatsheets/Authentication_Cheat_Sheet.md"),
    ("owasp-password-storage", "https://raw.githubusercontent.com/OWASP/CheatSheetSeries/master/cheatsheets/Password_Storage_Cheat_Sheet.md"),
    ("owasp-session-mgmt", "https://raw.githubusercontent.com/OWASP/CheatSheetSeries/master/cheatsheets/Session_Management_Cheat_Sheet.md"),
    ("owasp-input-validation", "https://raw.githubusercontent.com/OWASP/CheatSheetSeries/master/cheatsheets/Input_Validation_Cheat_Sheet.md"),
    ("owasp-logging", "https://raw.githubusercontent.com/OWASP/CheatSheetSeries/master/cheatsheets/Logging_Cheat_Sheet.md"),
    ("owasp-tls", "https://raw.githubusercontent.com/OWASP/CheatSheetSeries/master/cheatsheets/Transport_Layer_Security_Cheat_Sheet.md"),
    ("owasp-csrf", "https://raw.githubusercontent.com/OWASP/CheatSheetSeries/master/cheatsheets/Cross-Site_Request_Forgery_Prevention_Cheat_Sheet.md"),
    ("owasp-secrets", "https://raw.githubusercontent.com/OWASP/CheatSheetSeries/master/cheatsheets/Secrets_Management_Cheat_Sheet.md"),
    # CPython official documentation (real Python engineering knowledge)
    ("py-sockets", "https://raw.githubusercontent.com/python/cpython/main/Doc/howto/sockets.rst"),
    ("py-logging-howto", "https://raw.githubusercontent.com/python/cpython/main/Doc/howto/logging.rst"),
    ("py-logging-cookbook", "https://raw.githubusercontent.com/python/cpython/main/Doc/howto/logging-cookbook.rst"),
    ("py-regex-howto", "https://raw.githubusercontent.com/python/cpython/main/Doc/howto/regex.rst"),
    ("py-argparse", "https://raw.githubusercontent.com/python/cpython/main/Doc/howto/argparse.rst"),
    ("py-hashlib", "https://raw.githubusercontent.com/python/cpython/main/Doc/library/hashlib.rst"),
    ("py-secrets", "https://raw.githubusercontent.com/python/cpython/main/Doc/library/secrets.rst"),
    ("py-json", "https://raw.githubusercontent.com/python/cpython/main/Doc/library/json.rst"),
    ("py-subprocess", "https://raw.githubusercontent.com/python/cpython/main/Doc/library/subprocess.rst"),
    ("py-re", "https://raw.githubusercontent.com/python/cpython/main/Doc/library/re.rst"),
    ("py-ssl", "https://raw.githubusercontent.com/python/cpython/main/Doc/library/ssl.rst"),
    ("py-pathlib", "https://raw.githubusercontent.com/python/cpython/main/Doc/library/pathlib.rst"),
    ("py-datetime", "https://raw.githubusercontent.com/python/cpython/main/Doc/library/datetime.rst"),
    ("py-unittest", "https://raw.githubusercontent.com/python/cpython/main/Doc/library/unittest.rst"),
    # Linux kernel documentation (systems + security engineering)
    ("linux-credentials", "https://raw.githubusercontent.com/torvalds/linux/master/Documentation/security/credentials.rst"),
    ("linux-sysfs", "https://raw.githubusercontent.com/torvalds/linux/master/Documentation/filesystems/sysfs.rst"),
    ("linux-coding-style", "https://raw.githubusercontent.com/torvalds/linux/master/Documentation/process/coding-style.rst"),
    # Git project's own documentation (the canonical Git tutorial)
    ("git-tutorial", "https://raw.githubusercontent.com/git/git/master/Documentation/gittutorial.adoc"),
    ("git-everyday", "https://raw.githubusercontent.com/git/git/master/Documentation/giteveryday.adoc"),
]

# ---------------------------------------------------------------------------
# Hand-curated verified knowledge (real CS/IT/security facts, written as
# compact knowledge statements the LM and the retrieval index can learn).
# ---------------------------------------------------------------------------
CURATED = [
    # --- Python coding ---
    ("python", "Python functions are defined with the def keyword. Example: def add(a, b): return a + b. Call it as add(2, 3) which returns 5."),
    ("python", "Python dictionaries map keys to values: user = {'name': 'alice', 'role': 'admin'}. Access with user['name'] or user.get('name') to avoid KeyError."),
    ("python", "Python lists are ordered and mutable. Use append to add an item, len(lst) for size, and slicing lst[1:3] for a sub-list."),
    ("python", "Python file handling: with open('data.txt') as f: content = f.read(). The with-statement closes the file automatically, even on errors."),
    ("python", "Python exceptions: wrap risky code in try/except ValueError as e: handle. Raise with raise ValueError('bad input'). Never swallow exceptions silently."),
    ("python", "Python virtual environments isolate dependencies. Create with python -m venv .venv, activate with source .venv/bin/activate, install with pip install."),
    ("python", "In Python, hashlib computes hashes: hashlib.sha256(data).hexdigest() gives the SHA-256 digest as a hex string. SHA-256 outputs 256 bits (64 hex chars)."),
    ("python", "Python json module: json.loads(s) parses a JSON string into Python objects, json.dumps(obj) serializes an object to a JSON string."),
    ("python", "Python string methods: s.strip() trims whitespace, s.split(',') splits on commas, ','.join(lst) joins a list into a string, s.startswith('x') tests prefixes."),
    ("python", "Python f-strings format text: f'port {port} open' interpolates variables. They are the modern preferred way to build strings."),
    ("python", "Regular expressions in Python use the re module: re.findall(r'\\d+', text) finds all integers in text. Anchor with ^ and $, group with parentheses."),
    ("python", "Python classes: class Scanner: with def __init__(self, host): self.host = host. Methods take self as first parameter."),
    ("python", "The subprocess module runs external commands: subprocess.run(['ls', '-l'], capture_output=True, text=True). Prefer list arguments over shell=True to avoid shell injection."),
    ("python", "Python generators use yield and produce items lazily, saving memory for large sequences. next() advances, for-loops iterate."),
    ("python", "Python type hints document signatures: def scan(host: str, port: int) -> bool. They help tools catch bugs but are not enforced at runtime by default."),

    # --- Secure coding ---
    ("secure-coding", "Parameterized queries prevent SQL injection. Never build SQL by string concatenation; use placeholders: cursor.execute('SELECT * FROM users WHERE id = %s', (user_id,))."),
    ("secure-coding", "Input validation rule: validate data type, length, range, and format on the server side. Client-side checks are convenience only, never security."),
    ("secure-coding", "Output encoding prevents XSS: HTML-encode user data before inserting into web pages. Escape < > & quotes so browsers treat data as text, not markup."),
    ("secure-coding", "Never store passwords in plain text. Store a salted password hash: generate a unique random salt per user, hash with bcrypt, scrypt or argon2, and store salt plus hash."),
    ("secure-coding", "Secrets (API keys, tokens, database passwords) must not be hardcoded or committed to Git. Load them from environment variables or a secrets manager, and add .env files to .gitignore."),
    ("secure-coding", "The principle of least privilege: every user, service and process should run with the minimum permissions needed. Do not run services as root."),
    ("secure-coding", "Defense in depth layers security controls so a single failure does not expose the system: network filtering, authentication, authorization, validation, encryption, monitoring."),
    ("secure-coding", "Path traversal attacks use ../ sequences to escape a directory. Defense: normalize paths, resolve the real path, and verify it stays inside the intended base directory."),
    ("secure-coding", "Command injection happens when untrusted data reaches a shell. Defense: avoid shell=True, pass argument lists, validate input against strict allowlists."),
    ("secure-coding", "Use cryptographically secure randomness for security purposes: secrets.token_hex(32) in Python, not random.random(), which is predictable."),
    ("secure-coding", "Security headers for web apps: Content-Security-Policy, X-Content-Type-Options: nosniff, X-Frame-Options: DENY, Strict-Transport-Security (HSTS), and Referrer-Policy."),
    ("secure-coding", "Dependency risk: audit third-party packages, pin versions, and scan for known CVEs. Most modern breaches start in a vulnerable dependency, not custom code."),

    # --- Networking ---
    ("networking", "A firewall filters network traffic between networks according to rules: it allows or blocks connections by port, protocol and source address. Default-deny inbound is the baseline firewall policy: block everything, then allow only what is needed."),
    ("networking", "The TCP/IP model layers: Link (Ethernet/Wi-Fi), Internet (IP addressing and routing), Transport (TCP reliable streams, UDP datagrams), Application (HTTP, DNS, SSH, TLS)."),
    ("networking", "TCP is connection-oriented with handshakes, ordering and retransmission. UDP is connectionless with no delivery guarantee but lower latency. DNS and video streaming often use UDP."),
    ("networking", "A TCP three-way handshake: client sends SYN, server replies SYN-ACK, client sends ACK. This sequence initializes sequence numbers for a reliable connection."),
    ("networking", "Well-known ports: HTTP 80, HTTPS 443, SSH 22, DNS 53, SMTP 25, FTP 21, MySQL 3306, PostgreSQL 5432, RDP 3389. Ports 0-1023 are privileged."),
    ("networking", "DNS resolves domain names to IP addresses. DNS over HTTPS (DoH) encrypts queries for privacy. DNS poisoning poisons resolver caches to redirect victims."),
    ("networking", "An IPv4 address is 32 bits, written as four octets like 192.168.1.10. CIDR notation 192.168.1.0/24 means the first 24 bits are the network, giving 254 usable hosts."),
    ("networking", "Private IPv4 ranges: 10.0.0.0/8, 172.16.0.0/12, 192.168.0.0/16. These are not routable on the public internet and are used behind NAT."),
    ("networking", "HTTP status codes: 200 OK, 301/302 redirect, 400 bad request, 401 unauthenticated, 403 forbidden, 404 not found, 429 too many requests, 500 server error, 503 service unavailable."),
    ("networking", "An HTTP request has a method (GET, POST, PUT, DELETE), a path, headers and optionally a body. GET is safe/idempotent; POST changes server state."),
    ("networking", "TLS 1.3 handshake: ClientHello with supported ciphers, ServerHello choosing the cipher and sending its certificate, key derivation, then encrypted application data. TLS 1.2 and earlier allow legacy ciphers that TLS 1.3 removed."),

    # --- Security concepts ---
    ("security", "The CIA triad: Confidentiality (only authorized parties can read data), Integrity (data is not altered undetected), Availability (systems are usable when needed). Most security controls protect one of these."),
    ("security", "Authentication proves identity (who you are, via password, token, biometric). Authorization decides what an authenticated identity may do. Logging records what actually happened."),
    ("security", "MFA (multi-factor authentication) combines something you know (password), something you have (phone/token) and something you are (biometric). It defeats stolen-password attacks."),
    ("security", "Symmetric encryption (AES) uses one shared secret key for both encryption and decryption, fast for bulk data. Asymmetric encryption (RSA, ECC) uses a keypair, slower but solves key distribution and signatures."),
    ("security", "A cryptographic hash is one-way: SHA-256 maps any input to a fixed 256-bit digest, infeasible to invert or find collisions practically. Used for integrity, signatures and password storage (with salting and a slow KDF)."),
    ("security", "SQL injection is the classic OWASP injection flaw: untrusted input concatenated into SQL changes the query. Example attack input: ' OR '1'='1 bypasses password checks. Defend with parameterized queries and least-privilege DB accounts."),
    ("security", "XSS (cross-site scripting) injects JavaScript into pages viewed by others: stored, reflected and DOM-based types. Defend with output encoding, CSP and frameworks that auto-escape."),
    ("security", "CSRF tricks an authenticated browser into sending unintended requests. Defend with per-session anti-CSRF tokens, SameSite cookies, and requiring POST for state changes."),
    ("security", "OWASP Top 10 categories include: broken access control, cryptographic failures, injection, insecure design, security misconfiguration, vulnerable components, authentication failures, integrity failures, logging failures and SSRF."),
    ("security", "A buffer overflow writes past the end of a fixed memory buffer, corrupting adjacent memory. Memory-safe languages (Rust, Go, Python) prevent whole classes of these bugs; C requires bounds checking."),
    ("security", "Port scanning probes hosts for open ports (nmap -sV example). Defenders detect scanning via connection-rate anomalies; it is the standard first step of network reconnaissance."),
    ("security", "JWT (JSON Web Token) has three base64url parts: header, payload, signature. The signature (HMAC or RSA) proves integrity. Never trust the payload without verifying the signature; always validate algorithm and expiry."),
    ("security", "Incident response lifecycle: Prepare, Detect and Analyze, Contain, Eradicate, Recover, and post-incident Lessons Learned. Speed of containment usually determines breach cost."),
    ("security", "A honeypot is a decoy system with no production purpose; any interaction with it is suspicious by definition, making it a high-signal intrusion detector."),
    ("security", "Least privilege for databases: the web app account should only have SELECT/INSERT/UPDATE on its own schema, never DROP or admin rights. This limits SQL injection blast radius."),
    ("security", "Log analysis for SSH brute force: count failed authentication lines per source IP in auth.log; block or rate-limit sources exceeding a threshold, e.g. more than 5 failures in 10 minutes."),
    ("security", "Security misconfiguration is a top breach cause: default credentials, open cloud storage buckets, verbose errors, unnecessary services, missing patches. Hardening checklists and scanning catch them."),
    ("security", "Social engineering attacks humans instead of code: pretexting, baiting, tailgating, phishing. Training plus verification procedures (call-back confirmation) are the main defenses."),
    ("security", "Vulnerability management cycle: discover assets, scan for CVEs, prioritize by severity (CVSS score) and exploitability, patch or mitigate, verify the fix, and document."),
    ("security", "Malware classes: virus (attaches to files), worm (self-propagates over network), trojan (disguised as useful), ransomware (encrypts and extorts), spyware (exfiltrates), rootkit (hides in the OS)."),

    # --- Linux / ops ---
    ("linux", "Essential Linux commands: ls list, cd change dir, pwd print path, cp/mv copy/move, rm delete, cat read file, grep search text, chmod change permissions, chown change owner, systemctl manage services."),
    ("linux", "Linux file permissions are read(4), write(2), execute(1) for user, group, other. chmod 640 file.txt gives owner read-write, group read-only, others nothing."),
    ("linux", "ssh user@host connects securely; key-based auth (ssh-keygen, ssh-copy-id) is preferred over passwords. Disable direct root SSH login and password auth on production servers."),
    ("linux", "journalctl -u nginx reads service logs; tail -f /var/log/syslog streams system logs. Centralize logs and ship them off-host so attackers cannot erase traces."),
    ("linux", "systemctl start/stop/enable/disable <service> controls daemons. enable sets autostart at boot. Check status with systemctl status."),
    ("linux", "ufw and iptables manage Linux firewalls. Default-deny inbound with ufw default deny incoming, then allow only needed ports: ufw allow 22/tcp, ufw allow 443/tcp."),
    ("linux", "Package updates patch CVEs: apt update && apt upgrade on Debian/Ubuntu, yum update or dnf upgrade on RHEL-family. Schedule unattended security upgrades for critical boxes."),

    # --- Git / dev workflow ---
    ("git", "Git basics: git init creates a repo, git add stages changes, git commit -m 'msg' saves a snapshot, git push uploads commits, git pull fetches and merges remote changes."),
    ("git", "git branch feature-x creates a branch, git checkout -b feature-x creates and switches, git merge feature-x integrates it. Branches isolate work until reviewed."),
    ("git", "A pull request proposes merging a branch, triggers code review and CI checks, and records discussion. Small focused PRs review faster and break less."),
    ("git", "git log --oneline shows history compactly, git diff shows uncommitted changes, git revert <sha> safely undoes a commit with a new commit (preferred over rewriting shared history)."),
    ("git", "Never commit secrets: if a key lands in history, rotating the key is the only real fix, because old commits remain reachable. Use .gitignore and pre-commit secret scanners."),

    # --- Databases ---
    ("database", "Normalization reduces redundancy: 1NF atomic values, 2NF no partial dependency on composite keys, 3NF no transitive dependency. Denormalization trades redundancy for read speed."),
    ("database", "SQL indexes speed lookups on columns used in WHERE and JOIN, but slow writes and consume storage. Index selectively and measure with EXPLAIN."),
    ("database", "ACID transactions: Atomicity (all or nothing), Consistency (valid states only), Isolation (concurrent transactions do not corrupt each other), Durability (committed data survives crashes)."),
    ("database", "NoSQL trade-offs: document stores (MongoDB) flex schemas; key-value stores (Redis) give microsecond reads; wide-column (Cassandra) scales writes. Choose per access pattern, not fashion."),

    # --- OS / systems ---
    ("systems", "Process vs thread: a process has its own memory space; threads share memory within a process. Shared memory makes threads fast to communicate but prone to race conditions; use locks."),
    ("systems", "Virtual memory gives each process an isolated address space, backed by RAM and swap. Page faults move data between disk and RAM; excessive paging (thrashing) destroys performance."),
    ("systems", "Containers share the host kernel and isolate with namespaces and cgroups; VMs virtualize hardware with a full guest OS. Containers start in milliseconds, VMs give stronger isolation."),
    ("systems", "Load balancing spreads traffic across servers (round-robin, least-connections, weighted). Health checks pull dead backends out of rotation; persistence keeps sessions sticky when required."),
    ("systems", "The CIA of capacity: CPU bound problems need profiling and algorithmic fixes first; memory bound problems need streaming and caching; I/O bound problems need batching and async handling."),

    # --- Web security ops ---
    ("web-sec", "CORS is a browser enforcement mechanism: the server declares which origins may read responses via Access-Control-Allow-Origin. It protects users' browsers, not the server itself."),
    ("web-sec", "Cookies used for sessions need: Secure (HTTPS only), HttpOnly (no JavaScript access), SameSite=Lax or Strict (CSRF mitigation), and short lifetimes with rotation on login."),
    ("web-sec", "Rate limiting protects endpoints from brute force and abuse: limit per IP and per account, return 429, use exponential backoff, and add CAPTCHA only as a last resort."),
    ("web-sec", "SSRF makes a server fetch an attacker-chosen URL, reaching internal services. Defend: allowlist outbound destinations, block link-local metadata IPs (169.254.169.254), and disable redirect following."),

    # --- Agent knowledge about itself ---
    ("aegis", "AEGIS is an agentic AI built with the QAI framework by Dexter-cal. It specializes in IT, software engineering and cybersecurity. It runs tools, tests its own code in a sandbox, and reports what it did."),
    ("aegis", "AEGIS honesty behavior: when confidence is low or knowledge is missing, AEGIS must say 'I don't know' or state its uncertainty instead of guessing. An agent that admits ignorance is more trustworthy than one that hallucinates."),
    ("aegis", "AEGIS learning behavior: when AEGIS meets something new, it fetches knowledge, generates test questions, and only absorbs the knowledge if its verification tests pass. Unverified knowledge is discarded."),
]


def fetch_raw(url: str, max_bytes: int = 30000) -> dict | None:
    """Fetch a documentation file from GitHub raw."""
    req = urllib.request.Request(url, headers=UA)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            text = r.read().decode("utf-8", errors="replace")[:max_bytes]
        if len(text) > 400:
            return {"source": "github-docs", "url": url, "text": text}
    except Exception as e:
        print(f"  [warn] {url.rsplit('/', 1)[-1]}: {e}")
    return None


def strip_markup(t: str) -> str:
    """Aggressive cleanup: rst/md directives -> flowing text (keeps code blocks)."""
    t = re.sub(r"^\s*::\s*$", "", t, flags=re.M)
    t = re.sub(r"^\s*\|\s*", "", t, flags=re.M)
    t = re.sub(r"\[(\d+)\]_?", r"", t)
    t = re.sub(r"^\s*=+\s*$", "", t, flags=re.M)
    t = re.sub(r"^\s*-+\s*$", "", t, flags=re.M)
    t = re.sub(r"^#{1,6}\s*", "", t, flags=re.M)
    t = re.sub(r"\*\*?", "", t)
    t = re.sub(r"`{1,3}", "", t)
    # rst directive lines and inline roles
    t = re.sub(r"^\s*\.\.\s+\S+::.*$", "", t, flags=re.M)
    t = re.sub(r"\w+::\s*$", "", t, flags=re.M)
    t = re.sub(r":(?:class|func|meth|attr|mod|term|code|samp|file|option|program|kbd|exc|data|ref|doc|issue|pr):`[^`]*`?", "CODE", t)
    t = re.sub(r"Added in version.*", "", t)
    t = re.sub(r"^(Availability|Deprecated since version|Changed in version|New in version).*", "", t, flags=re.M)
    t = re.sub(r"^(\s*)(argv|arg|input|output|source|dest|default|action|help|choices|nargs|required|const|type|metavar|dest)\s*=\s*.*$", "", t, flags=re.M)
    # md link targets and anchors
    t = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", t)
    t = re.sub(r"^\s*\d+\.\s*$", "", t, flags=re.M)
    t = re.sub(r"^\s*[-=*]\s*$", "", t, flags=re.M)
    # collapse very short junk lines (leftover tokens, single symbols)
    t = re.sub(r"^\s*[\W_]{1,3}\s*$", "", t, flags=re.M)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def clean_text(t: str) -> str:
    t = re.sub(r"==+\s*[^=]+?\s*==+", " ", t)      # drop == Section == headers
    t = re.sub(r"\s+", " ", t)
    return t.strip()


def main() -> None:
    records = []

    print(f"[corpus] fetching {len(DOC_SOURCES)} engineering docs from GitHub ...")
    ok = 0
    for i, (topic, url) in enumerate(DOC_SOURCES, 1):
        rec = fetch_raw(url)
        if rec:
            rec = {"topic": topic, "source": rec["source"], "url": rec["url"],
                   "text": strip_markup(rec["text"])}
            records.append(rec)
            ok += 1
            print(f"  [{i:2d}/{len(DOC_SOURCES)}] {topic}: {len(rec['text']):,} chars")
        else:
            print(f"  [{i:2d}/{len(DOC_SOURCES)}] {topic}: FETCH FAILED")
        time.sleep(0.1)

    print(f"[corpus] {ok}/{len(DOC_SOURCES)} internet documents fetched")

    print(f"[corpus] adding {len(CURATED)} curated knowledge statements ...")
    for topic, text in CURATED:
        records.append({"topic": topic, "source": "curated",
                        "url": "aegis://curated", "text": text})
    # Write JSONL. Curriculum: internet docs 1x, curated facts 4x — key
    # security/coding facts get more gradient steps in a small LM.
    out = os.path.join(CORPUS_DIR, "corpus.jsonl")
    total_chars = 0
    n_written = 0
    with open(out, "w", encoding="utf-8") as f:
        for rec in records:
            reps = 4 if rec["source"] == "curated" else 1
            for _ in range(reps):
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                total_chars += len(rec["text"])
                n_written += 1
    print(f"[corpus] wrote {n_written} records, {total_chars:,} chars -> {out}")

    # Chunked view for the retrieval index: ~600-char chunks with topic tags
    chunks_out = os.path.join(CORPUS_DIR, "chunks.jsonl")
    n_chunks = 0
    with open(chunks_out, "w", encoding="utf-8") as f:
        for rec in records:
            text, topic, src = rec["text"], rec["topic"], rec["source"]
            words, chunk, size = text.split(), [], 0
            for w in words:
                chunk.append(w)
                size += len(w) + 1
                if size >= 600:
                    f.write(json.dumps({
                        "topic": topic, "source": src,
                        "text": " ".join(chunk), "url": rec["url"],
                    }, ensure_ascii=False) + "\n")
                    n_chunks += 1
                    chunk, size = [], 0
            if chunk:
                f.write(json.dumps({
                    "topic": topic, "source": src,
                    "text": " ".join(chunk), "url": rec["url"],
                }, ensure_ascii=False) + "\n")
                n_chunks += 1
    print(f"[corpus] wrote {n_chunks} retrieval chunks -> {chunks_out}")


if __name__ == "__main__":
    main()
