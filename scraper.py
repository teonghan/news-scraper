#!/usr/bin/env python3
"""
scraper.py v2 — Malaysian news scraper for the UTM Risk Brief

What changed from v1
  * More sources: English + Malay outlets, plus Google News searches that catch
    any outlet mentioning UTM, KPT/MOHE or QS.
  * Lead-sentence summaries (news is written lead-first) instead of NLTK
    frequency scoring. No NLTK dependency.
  * Every item is tagged in code: relevance score, matched signals, source tier,
    preliminary confidence. The AI no longer has to do this arithmetic.
  * Near-duplicate stories are clustered; extra outlets become "corroboration".
  * A rolling 14-day store (store.json) keeps first_seen per item, so
    nothing is lost between runs and "new since last brief" is possible.
  * A health block reports each feed's status so a dead feed shows in the brief.
  * Outputs:
      data/latest_news.json  — v1-compatible shape (old Custom GPT keeps working)
      data/brief_feed.json   — brief-ready: 24h window, clustered, ranked, tagged
      data/brief_feed.md     — the same feed as Markdown, for chat browsing tools
      store.json             — rolling store (internal; CI keeps it on the `state` branch)

v2.1 (2026-12-21): The Star removed (feed gone, terms forbid scraping); Sinar Harian,
Google News Johor and peer-university searches added; BH/HM timezone fix; honest
User-Agent; Markdown output; --store-path. Built to run hourly.

Release v2.1 (2026-12-31): Media Prima feeds (NST, Berita Harian, Harian Metro) removed;
Utusan Malaysia and a Google News search for Bernama added. Output format unchanged (schema 2.2).
Release v2.2 (2026-12-31): garbled apostrophes and dashes in Bernama's own feed are repaired.
Release v2.3 (2026-12-31): the rolling store keeps 14 days instead of 72 hours. Each story also lists
up to 3 possible earlier headlines and its news dates (schema 2.3). Feeds, story choice and order unchanged.

Usage
  python scraper.py                       # scrape all feeds, write outputs
  python scraper.py --window-hours 12     # change the brief window
  python scraper.py --list-sources
  python scraper.py --offline-csv data/latest_news.csv   # rebuild from a v1 CSV (testing)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import logging
import math
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from time import sleep
from urllib.parse import parse_qsl, quote_plus, urlencode, urlsplit, urlunsplit

import requests
from bs4 import BeautifulSoup

MYT = timezone(timedelta(hours=8))
SCHEMA_VERSION = "2.3"

# ─────────────────────────────────────────────
#  Feed registry
#  tier: 1 = national wire / major daily / government, 2 = other established media,
#        3 = aggregator result (outlet unknown until parsed)
#  kind: "rss" (normal feed) or "gnews" (Google News search; outlet read per item)
#  verified: True = confirmed working when this file was written. Unverified feeds
#            are tried every run; failures appear in health, never stop the run.
# ─────────────────────────────────────────────
def gnews(q: str, lang: str = "en", days: int = 2) -> str:
    if lang == "ms":
        return f"https://news.google.com/rss/search?q={quote_plus(q)}+when:{days}d&hl=ms&gl=MY&ceid=MY:ms"
    return f"https://news.google.com/rss/search?q={quote_plus(q)}+when:{days}d&hl=en-MY&gl=MY&ceid=MY:en"


FEED_REGISTRY: dict[str, dict] = {
    # ── General national feeds ────────────────────────────────
    "malay_mail":   {"name": "Malay Mail", "url": "https://www.malaymail.com/feed/rss/malaysia",
                     "tier": 2, "lang": "en", "kind": "rss", "verified": True, "exclude_paths": []},
    "bernama":      {"name": "Bernama", "url": "https://www.bernama.com/en/rssfeed.php",
                     "tier": 1, "lang": "en", "kind": "rss", "verified": True, "exclude_paths": [],
                     "note": "Feed has no pubDate; first_seen is used as the time."},
    "fmt":          {"name": "Free Malaysia Today", "url": "https://cms.freemalaysiatoday.com/category/nation/feed",
                     "tier": 2, "lang": "en", "kind": "rss", "verified": True, "exclude_paths": []},
    # NST, Berita Harian and Harian Metro removed 2026-12-31: Media Prima has refused the scraper (HTTP 403)
    # since 23 Dec, and its robots.txt says ai-input=no. Don't add them back without permission.
    "utusan":       {"name": "Utusan Malaysia", "url": "https://www.utusan.com.my/category/nasional/feed/",
                     "tier": 1, "lang": "ms", "kind": "rss", "verified": True, "pages": 4,
                     "exclude_paths": ["/sukan", "/hiburan", "/gaya"],
                     "note": "Only 10 stories per page, so several pages are read each run."},
    # Astro Awani removed 2026-12-21: /rss/terkini returns 404. Google News still carries Awani stories.
    "sinar_harian": {"name": "Sinar Harian", "url": "https://www.sinarharian.com.my/rssFeed/211",
                     "tier": 1, "lang": "ms", "kind": "rss", "verified": True,
                     "exclude_paths": ["/sukan", "/hiburan"]},

    # Bernama's own feed lists only 10 stories. This search finds about 70 to 85 a day (titles only).
    "gn_bernama":   {"name": "Google News: Bernama", "kind": "gnews", "tier": 1, "lang": "en", "verified": False,
                     "url": gnews("site:bernama.com", days=1), "exclude_paths": [], "max_fetch": 100},

    # ── Targeted searches (catch UTM / HE stories from any outlet) ──
    "gn_utm_en":    {"name": "Google News: UTM (EN)", "kind": "gnews", "tier": 3, "lang": "en", "verified": False,
                     "url": gnews('"Universiti Teknologi Malaysia" OR "UTM Skudai" OR "UTM Johor" OR "UTM Pagoh"'),
                     "exclude_paths": []},
    "gn_utm_ms":    {"name": "Google News: UTM (BM)", "kind": "gnews", "tier": 3, "lang": "ms", "verified": False,
                     "url": gnews('"Universiti Teknologi Malaysia" OR "pelajar UTM" OR "UTM Skudai"', "ms"),
                     "exclude_paths": []},
    "gn_he_en":     {"name": "Google News: Malaysian HE (EN)", "kind": "gnews", "tier": 3, "lang": "en", "verified": False,
                     "url": gnews('"Higher Education Ministry" OR MOHE OR "public universities" Malaysia'),
                     "exclude_paths": []},
    "gn_he_ms":     {"name": "Google News: KPT / UA (BM)", "kind": "gnews", "tier": 3, "lang": "ms", "verified": False,
                     "url": gnews('"Kementerian Pendidikan Tinggi" OR "Menteri Pendidikan Tinggi" OR "universiti awam" OR IPTA', "ms"),
                     "exclude_paths": []},
    "gn_rank":      {"name": "Google News: rankings", "kind": "gnews", "tier": 3, "lang": "en", "verified": False,
                     "url": gnews('"QS World University Rankings" OR "Times Higher Education" Malaysia'),
                     "exclude_paths": []},
    "gn_johor":     {"name": "Google News: Johor campus area (BM)", "kind": "gnews", "tier": 3, "lang": "ms", "verified": False,
                     "url": gnews('(Skudai OR "Johor Bahru" OR Pagoh OR Kulai) (universiti OR pelajar OR kampus OR banjir OR jerebu)', "ms"),
                     "exclude_paths": []},
    "gn_peers":     {"name": "Google News: peer universities", "kind": "gnews", "tier": 3, "lang": "en", "verified": False,
                     "url": gnews('UTeM OR UKM OR USM OR UPM OR UiTM OR "Universiti Malaya" university Malaysia'),
                     "exclude_paths": []},
}

# Outlet tiers for Google News items (matched against the <source> name)
OUTLET_TIERS = {
    1: ["bernama", "new straits times", "nst", "the star", "berita harian", "astro awani", "utusan",
        "sinar harian", "the edge", "gov.my", "kementerian", "ministry", "reuters", "channel newsasia",
        "cna", "straits times", "south china morning post", "times higher education", "qs"],
    2: ["malay mail", "free malaysia today", "fmt", "malaysiakini", "harian metro", "kosmo", "the vibes",
        "says", "mstar", "oriental daily", "sin chew", "china press", "nanyang", "the sun", "theedge"],
}
TIER_BASE_CONFIDENCE = {1: 0.90, 2: 0.80, 3: 0.70}

# Honest, identifiable User-Agent (a university project should say who it is).
# "Mozilla/5.0 (compatible; ...)" is the usual bot form and is accepted by most sites.
USER_AGENT = "Mozilla/5.0 (compatible; UTM-RiskBrief/2.2; +https://github.com/teonghan/news-scraper)"
NAMESPACES = {"content": "http://purl.org/rss/1.0/modules/content/"}
_TRACKING_KEYS = {"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
                  "gclid", "fbclid", "mc_cid", "mc_eid", "igshid", "mibextid"}

# ─────────────────────────────────────────────
#  Relevance signals (English + Malay). Weights add up; score capped at 100.
#  Tune here — the skill reads the matched signal names, not the weights.
#
#  The job here is to SIGNAL, not to assess: cast a wide net, never drop a story,
#  and let the AI and the officer judge. Two kinds of signal:
#    ANCHORS — is this about UTM or our sector? Stories with an anchor sort first.
#    TOPICS  — what kind of risk is it? They flag a story with or without an anchor.
#  Malay words take prefixes/suffixes (di-, mem-, pem-, peng-, ter-, -an), so Malay
#  patterns allow them where it matters (dibuli, digodam, diserang).
#  v2.2 (2026-12-21): audited on 17,517 real stories; see SIGNALS_AUDIT.md.
# ─────────────────────────────────────────────
SIGNALS: dict[str, tuple[int, str]] = {
    # ── Anchors ──
    "utm_named":    (60, r"\bUTM\b|Universiti Teknologi Malaysia|\bUTMKL\b|\bUTM ?SPACE\b|\bMJIIT\b|"
                         r"Malaysia-Japan International Institute of Technology|Azman Hashim International Business School|PALAPES UTM"),
    "he_sector":    (20, r"\buniversit(y|ies|i)\b|\bIPTA\b|\bIPTS\b|\bIPT\b|\bMOHE\b|\bKPT\b|higher education|pendidikan tinggi|"
                         r"\bMQA\b|\bPTPTN\b|\bvarsit(y|ies)\b|undergraduate|postgraduate|lecturer|pensyarah|mahasiswa|"
                         r"\bcampus(es)?\b|\bkampus\b|\bUA\b|\bUUCA\b|\bAUKU\b|\bkolej universiti\b|"
                         r"(ahli|kakitangan|staf) akademik|\bacademics\b|"
                         r"(?-i:\b(UTeM|UKM|USM|UPM|UiTM|UIAM|IIUM|UUM|UMS|UNIMAS|UTHM|UMPSA|UniMAP|UMT|UPSI|UniSZA|USIM|UMK)\b)"),
    "students":     (10, r"\bstudents?\b|\bpelajar\b|\bsiswa(zah)?\b|\bhostel\b|\basrama\b|\bPALAPES\b|\bPLKN\b|\bcadets?\b|\bkadet\b"),
    "rankings":     (25, r"\bQS\b|Times Higher Education|(?-i:\bTHE\b) ?(World|Asia|Impact)|university rankings?|"
                         r"rankings? of universities|\bkedudukan universiti\b|\bpenarafan universiti\b"),
    # ── Topics ──
    "campus_geo":   (10, r"\bSkudai\b|\bJohor\b|\bJohor Bahru\b|\bJB\b|\bIskandar\b|\bPagoh\b|\bMuar\b|\bKulai\b|\bTebrau\b|"
                         r"Jalan Semarak|\bRTS\b|\bJS-?SEZ\b|\bcauseway\b|Tambak Johor"),
    "cyber":        (15, r"phishing|ransomware|malware|data (breach|leak)|kebocoran data|\bhack(ed|ers?|ing)?\b|"
                         r"\b(di|peng|pe)?godam(an)?\b|\bPDPA\b|cyber ?(attack|security|threat)s?|serangan siber|"
                         r"keselamatan siber|NACSA|CyberSecurity Malaysia"),
    "scam":         (5,  r"\bscam(s|mers?)?\b|\bpenipuan\b|\bMCMC\b|impersonat|menyamar"),
    "env_health":   (12, r"\bhaze\b|jerebu|\bAPI (reading|level|index)|unhealthy (air|API)|air quality|air pollutant|\bIPU\b|Indeks Pencemaran Udara|\bdengue\b|denggi|"
                         r"heat ?wave|gelombang haba|heatstroke|strok haba|\bflood(s|ing)?\b|\bbanjir\b|outbreak|\bwabak\b|"
                         r"influenza|\bHFMD\b|\bTB\b|tuberculosis|food poisoning|keracunan makanan|landslide|tanah runtuh"),
    "ops":          (12, r"power (outage|cut|failure)|blackout|bekalan (air|elektrik)|gangguan bekalan|water (disruption|cut|supply)|"
                         r"\bSAJ\b|Ranhill|\bclosure\b|(building|roof|ceiling|bridge|structure|wall|hostel|block)s? (partially )?collaps|\bruntuh\b|fire (broke out|gutted|destroyed)|\bgutted\b|\bblaze\b|"
                         r"(building|lab|laboratory|hostel|campus|dorm|asrama|kampus|faculty)[^.]{0,30}\bfire\b|kebakaran|\bterbakar\b|"
                         r"explosion|\bletupan\b|lab(oratory)? accident|gas leak|kebocoran gas|structural"),
    "sensitivity":  (12, r"\b3R\b|racial|\bracis[mt]\b|\bethnic|\bkaum\b|perkauman|\brace (relations|issue|card|-based)|"
                         r"religio(n|us)|\bagama\b|\bIslam\b|\bdiscriminat|diskriminasi|sensitiviti|\bhalal\b|Akta Hasutan|"
                         r"Sedition|\bLGBT|\bmurtad\b|apostasy|\bblasphem|menghina"),
    "safety_death": (15, r"\bdied\b|\bdeath\b|\bkilled\b|\bmaut\b|meninggal|ditemui mati|\b(di|mem|pem|ter)?buli(an)?\b|"
                         r"\bbull(y|ied|ying)\b|\bragging\b|assault|\b(di)?serang(an)?\b|sexual harassment|gangguan seksual|"
                         r"\brape[ds]?\b|\b(di)?rogol\b|\bamang\b|\b(men|di)?cabul\b|\bliwat\b|suicide|bunuh diri|\bmissing\b|\b(di)?laporkan hilang\b|"
                         r"drown(ed|ing)?|\blemas\b|\binjur(ed|ies|y)\b|\bcedera\b"),
    "welfare":      (12, r"mental health|kesihatan mental|depression|kemurungan|\bprotest(s|ers)?\b|street demonstration|\bhimpunan\b|"
                         r"\bbantahan\b|drug abuse|penyalahgunaan dadah|tuition fees?|\byuran\b|\bfood insecurity\b|kebajikan pelajar"),
    "intl":         (8,  r"\bIndonesia\b|\bChina\b|\bChinese students\b|\bvisa\b|immigration|imigresen|international students?|"
                         r"pelajar antarabangsa|Middle East|\bGaza\b|\bIran\b|\bJapan\b|\bJICA\b|Erasmus"),
    "policy":       (12, r"directive|\barahan\b|circular|pekeliling|\bguideline|garis panduan|(?-i:\b[A-Z][a-z]+ Act\b)|(?-i:\bAct \d{4}\b)|(?-i:\bthe Act\b)|\bakta\b|amendment|"
                         r"pindaan|\bpolicy\b|\bdasar (kerajaan|pendidikan|negara|baharu|awam|kementerian)\b|Cabinet|Kabinet|Parliament|Dewan Rakyat"),
    "funding":      (8,  r"Budget 20\d\d|Belanjawan|\ballocation\b|peruntukan|\bgrant(s)?\b|\bgeran\b|\bMOSTI\b|\bPetronas\b|"
                         r"Khazanah|\bfunding\b|\bdana\b|funding cut|pemotongan"),
    "integrity":    (12, r"plagiari|\bplagiat|misconduct|salah laku|fabricat|retraction|\bretracted\b|\bMACC\b|\bSPRM\b|"
                         r"corruption|rasuah|bribe|integrity|integriti"),
    "reputation":   (10, r"\bviral\b|\btular\b|backlash|netizens?|kecaman|\bdikecam\b|controvers|kontroversi|\bboikot\b|"
                         r"\bboycott|outrage|\bslammed\b|\bcriticised\b|\bdikritik\b"),
    "partnership":  (6,  r"\bMoU\b|\bMoA\b|memorandum|memorandum persefahaman|kerjasama strategik|strategic partnership"),
}
ANCHORS = {"utm_named", "he_sector", "students", "rankings"}
_SIGNAL_RX = {k: re.compile(rx, re.I) for k, (_, rx) in SIGNALS.items()}
# "UTM" in English is also a map projection & a tracking-param prefix; require word boundary
# and ignore "utm_" which canonical_url already strips.

# A UTM academic quoted as an expert on property, rates or elections is not a UTM event.
# Keep it flagged (a sensitive comment can still matter) but don't let it outrank incidents.
UTM_COMMENTATOR = re.compile(
    r"(Universiti Teknologi Malaysia|\bUTM\b)('s)?( \(UTM\))?,?( [\w&'’-]+){0,10}? (associate professor|assoc prof|professor|"
    r"prof\.?|senior lecturer|lecturer|economist|analyst|academic|researcher|Dr)\b|"
    r"\b(analyst|economist|academician|academic|professor|senior lecturer|lecturer|penganalisis|pakar)\b[^.]{0,90}"
    r"(Universiti Teknologi Malaysia|\bUTM\b)", re.I)
UTM_EVENT_HINTS = re.compile(r"\bUTM (student|cadet|campus|hostel|staff)s?\b|pelajar UTM|kampus UTM|\bat UTM\b|"
                             r"Palapes|\bVC\b|vice-chancellor|naib canselor", re.I)

_SPEECH = re.compile(r"\b(said|says|according to|told|noted|believes|kata|menurut|berkata|jelasnya)\b", re.I)

# Any academic quoted as an analyst ("penganalisis dari Universiti X berkata…") is commentary,
# not a university story. Strip those spans before looking for HE-sector words.
HE_COMMENTATOR = re.compile(
    r"\b(penganalisis|pensyarah|profesor|prof\.?|analyst|economist|lecturer|professor|academic|academician|pakar|ahli akademik)\b"
    r"[^.]{0,80}?\b(universiti|university)\b[\w ,'’()-]{0,60}|"
    r"\b(universiti|university)\b[\w ,'’()-]{0,60}?\b(penganalisis|pensyarah|profesor|analyst|economist|lecturer|professor|academic)\b",
    re.I)

# School pupils are not HEI students (classification rule: Schools ≠ HEIs).
SCHOOL_CONTEXT = re.compile(r"\bForm (One|Two|Three|Four|Five|Six|[1-6])\b|\bTingkatan\b|\bSPM\b|\bSTPM\b|\bUPSR\b|\bPT3\b|"
                            r"\bschools?\b|\bsekolah\b|\bmurid\b|\bpupils?\b|tahfiz|kindergarten|\btadika\b|\bmaahad\b|\bMRSM\b|\bguru\b|\bteachers?\b|\bcikgu\b", re.I)

LOW_SIGNAL_HINTS = re.compile(
    r"\bfootball\b|\bbola sepak\b|\bHarimau Malaya\b|\bJDT\b|\bbox office\b|\bcelebrit|\bartis\b|"
    r"\bpetrol price|\bharga minyak\b|\bringgit (opens|closes)|\bBursa\b|\bKLCI\b|\bstock(s)?\b", re.I)


# ─────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────
def log_setup(quiet: bool, verbose: bool) -> logging.Logger:
    lg = logging.getLogger("scraper")
    h = logging.StreamHandler(sys.stderr)
    h.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S"))
    lg.addHandler(h)
    lg.setLevel(logging.WARNING if quiet else logging.DEBUG if verbose else logging.INFO)
    return lg


def now_myt() -> datetime:
    return datetime.now(MYT).replace(microsecond=0)


def iso(dt: datetime | None) -> str | None:
    return dt.astimezone(MYT).strftime("%Y-%m-%dT%H:%M:%S+08:00") if dt else None


def parse_dt(s: str | None, tz_override: str | None = None) -> datetime | None:
    """Parse a feed date. tz_override (e.g. "+08:00") replaces the stated offset, for feeds
    that print local Malaysian time but label it +0000 (Berita Harian, Harian Metro)."""
    if not s or s == "No date":
        return None
    try:
        dt = parsedate_to_datetime(s)
    except Exception:
        try:
            dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        except Exception:
            return None
    if tz_override:
        sign = -1 if tz_override.startswith("-") else 1
        hh, mm = tz_override.lstrip("+-").split(":")
        dt = dt.replace(tzinfo=timezone(sign * timedelta(hours=int(hh), minutes=int(mm))))
    elif dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(MYT)


_GARBLED = re.compile(r"[\u0080-\u00ff]{2,}")


def fix_garbled(s: str) -> str:
    """Repair text whose UTF-8 bytes were wrongly read as Latin-1, once or more. Bernama's feed does
    this to apostrophes and dashes. Text that isn't garbled fails the strict decode and is left alone."""
    def repair(m: re.Match) -> str:
        t = m.group()
        for _ in range(3):
            try:
                t = t.encode("latin-1").decode("utf-8")
            except UnicodeError:
                break
        return t
    return _GARBLED.sub(repair, s)


def clean(s: str | None) -> str:
    if not s:
        return ""
    s = fix_garbled(html.unescape(str(s))).replace("\xa0", " ").replace("​", " ")
    return re.sub(r"\s+", " ", s).strip()


def html_to_text(s: str | None) -> str:
    if not s:
        return ""
    return clean(BeautifulSoup(s, "html.parser").get_text(separator=" ", strip=True))


def canonical_url(url: str | None) -> str | None:
    if not url:
        return None
    try:
        p = urlsplit(url.strip())
        q = [(k, v) for k, v in parse_qsl(p.query) if k not in _TRACKING_KEYS]
        return urlunsplit((p.scheme, p.netloc, p.path, urlencode(q, doseq=True), ""))
    except Exception:
        return url


def make_id(title: str, url: str | None) -> str:
    return hashlib.sha1(f"{title}|{url or ''}".encode()).hexdigest()[:16]


_BOILERPLATE = re.compile(
    r"Your browser does not support the (audio|video) element\.?|Click to (listen|read more)\.?|"
    r"\[?WATCH\]?:?|Follow us on [A-Za-z ,]+\.?|Read more:.*$|Baca juga:.*$|ADVERTISEMENT|IKLAN", re.I)
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'“‘(])")
_DATELINE = re.compile(r"^[A-Z][A-Z .,'-]{2,40}(, [A-Z][a-z]{2} \d{1,2})?\s*[—–:-]\s*")


def lead_summary(text: str, max_chars: int = 420, max_sentences: int = 3) -> str:
    """First sentences of the article (inverted pyramid). Dateline kept out."""
    text = clean(text)
    if not text or text.startswith("Content not available"):
        return ""
    text = clean(_BOILERPLATE.sub(" ", text))
    text = _DATELINE.sub("", text, count=1)
    out = ""
    for sent in _SENT_SPLIT.split(text)[:max_sentences]:
        if len(out) + len(sent) + 1 > max_chars and out:
            break
        out = f"{out} {sent}".strip()
    if len(out) > max_chars:
        out = out[:max_chars].rsplit(" ", 1)[0] + "…"
    return out


def outlet_tier(name: str) -> int:
    n = name.lower()
    for tier in (1, 2):
        if any(k in n for k in OUTLET_TIERS[tier]):
            return tier
    return 3


def tag(title: str, summary: str, tier: int) -> dict:
    """Flag a story with every signal it matches. Never drops anything.
    `anchored` = it touches UTM or the HE sector, so it sorts ahead of general national news."""
    text = f"{title} {summary}"
    # UTM's own name contains "Universiti"; don't let it also count as a sector story
    sector_text = re.sub(r"Universiti Teknologi Malaysia", "UTM", text, flags=re.I)
    # ...unless the academic is the story (charged, dismissed, harassed, died, misconduct)
    incident = any(_SIGNAL_RX[k].search(text) for k in ("safety_death", "integrity", "welfare", "cyber"))
    expert_quote = (bool(HE_COMMENTATOR.search(sector_text)) and bool(_SPEECH.search(text)) and not incident
                    and not re.search(r"\b(dipecat|dismiss|sacked|charged|didakwa|suspended|digantung)", text, re.I))
    if expert_quote:
        sector_text = HE_COMMENTATOR.sub(" ", sector_text)
    hits = [k for k, rx in _SIGNAL_RX.items() if rx.search(sector_text if k == "he_sector" else text)]
    # school pupils, not university students
    if "students" in hits and SCHOOL_CONTEXT.search(text) and not ({"he_sector", "utm_named"} & set(hits)):
        hits.remove("students")
        hits.append("school")
    if expert_quote and "he_sector" not in hits:
        hits.append("he_commentator")  # an academic quoted on something else; flagged, not anchored
    score = sum(SIGNALS[k][0] for k in hits if k in SIGNALS)
    if "utm_named" in hits:
        if (UTM_COMMENTATOR.search(text) and _SPEECH.search(text) and not UTM_EVENT_HINTS.search(text)):
            hits[hits.index("utm_named")] = "utm_commentator"
            score -= SIGNALS["utm_named"][0] - 20
        elif not re.search(r"Universiti Teknologi Malaysia|UTM (Skudai|Johor|KL|Kuala Lumpur|Pagoh|student|lecturer|researcher|team|staff)|"
                           r"pelajar UTM|\bat UTM\b|\bUTM'?s\b|of UTM\b", text, re.I):
            hits.append("utm_bare")  # bare "UTM" without context — keep, but flag weaker
    if LOW_SIGNAL_HINTS.search(text) and not ({"utm_named", "utm_commentator"} & set(hits)):
        score = max(0, score - 15)
        hits.append("low_signal_hint")
    anchored = (bool(ANCHORS & set(hits)) or "utm_commentator" in hits
                # campus-area floods, haze, water cuts and outages have a direct pathway to UTM
                or ("campus_geo" in hits and bool({"env_health", "ops"} & set(hits))))
    return {"relevance": min(100, score), "signals": hits, "anchored": anchored}


# ─────────────────────────────────────────────
#  Fetching
# ─────────────────────────────────────────────
def http_get(url: str, timeout: int = 20, retries: int = 1) -> requests.Response:
    """GET with one polite retry on rate limiting (429) or a temporary outage (503).
    Google News returns 429 when searches come too fast."""
    headers = {"User-Agent": USER_AGENT, "Accept": "application/rss+xml, application/xml, text/xml, */*"}
    for attempt in range(retries + 1):
        r = requests.get(url, headers=headers, timeout=timeout)
        if r.status_code in (429, 503) and attempt < retries:
            wait = r.headers.get("Retry-After", "")
            sleep(min(int(wait), 60) if wait.isdigit() else 15)
            continue
        r.raise_for_status()
        return r
    return r


def fetch_body(url: str, lg: logging.Logger) -> str:
    try:
        soup = BeautifulSoup(http_get(url, 15).content, "html.parser")
        node = (soup.find("article") or soup.find("div", class_="entry-content")
                or soup.find("div", class_="td-post-content") or soup.find("div", class_="g-item-content"))
        if node:
            for s in node(["script", "style", "figure", "aside"]):
                s.extract()
            return node.get_text(separator=" ", strip=True)
    except Exception as e:
        lg.debug("body fetch failed %s: %s", url, e)
    return ""


def scrape_feed(key: str, meta: dict, args, lg: logging.Logger) -> tuple[list[dict], dict]:
    health = {"key": key, "name": meta["name"], "ok": False, "items": 0, "kept": 0,
              "error": None, "newest": None, "verified": meta.get("verified", False)}
    try:
        items = ET.fromstring(http_get(meta["url"]).content).findall(".//item")
    except Exception as e:
        health["error"] = f"{type(e).__name__}: {str(e)[:120]}"
        lg.warning("Feed failed: %s — %s", meta["name"], health["error"])
        return [], health

    # WordPress feeds with few stories per page: read older pages too. A failed extra page is not a failed feed.
    for page in range(2, meta.get("pages", 1) + 1):
        sleep(1)
        try:
            items += ET.fromstring(http_get(f"{meta['url']}?paged={page}").content).findall(".//item")
        except Exception as e:
            lg.warning("%s: page %d not read — %s", meta["name"], page, e)
            break

    health["ok"] = True
    health["items"] = len(items)
    excludes = [p.lower() for p in meta.get("exclude_paths", []) + (args.exclude_paths or [])]
    rows: list[dict] = []
    newest = None

    for it in items[: meta.get("max_fetch", args.max_fetch) or None]:
        title = clean(it.findtext("title"))
        link = clean(it.findtext("link"))
        if not title or any(x in link.lower() for x in excludes):
            continue
        pub = parse_dt(it.findtext("pubDate"), meta.get("tz_override"))
        source_name = meta["name"]
        tier = meta.get("tier", 2)

        if meta["kind"] == "gnews":
            src_el = it.find("source")
            outlet = clean(src_el.text) if src_el is not None else ""
            if outlet:
                source_name = outlet
                tier = outlet_tier(outlet)
                title = re.sub(rf"\s+-\s+{re.escape(outlet)}$", "", title)
            body = ""  # Google News descriptions are just link lists
        else:
            ce = it.find("content:encoded", NAMESPACES)
            body = html_to_text(ce.text if ce is not None else "") or html_to_text(it.findtext("description"))
            if len(body) < 120 and args.fetch_bodies:
                body = fetch_body(link, lg) or body
                sleep(args.delay)

        if key == "gn_bernama":
            title = title.lstrip("- ")
            # Google also indexes Bernama's section and search pages, which are not stories
            if len(title.split()) < 3 or re.match(r"There are \d+ news based on", title):
                continue

        if key == "bernama":
            title = re.sub(r"^(World|General|Politics|Business|Sports|Features)\s*:\s*", "", title)

        rows.append({"title": title, "url": link, "source": source_name, "feed": key,
                     "tier": tier, "lang": meta.get("lang", "en"), "published": pub, "body": body})
        if pub and (newest is None or pub > newest):
            newest = pub

    health["kept"] = len(rows)
    health["newest"] = iso(newest)
    lg.info("%-28s %3d items, %3d kept", meta["name"], len(items), len(rows))
    return rows, health


# ─────────────────────────────────────────────
#  Store, clustering, outputs
# ─────────────────────────────────────────────
_STOP = set("the a an of to in on for and or at by with from is are was were be as its it this that "
            "dan yang di ke dari untuk pada dengan ini itu oleh akan bagi says said kata".split())


def title_tokens(t: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", t.lower()) if w not in _STOP and len(w) > 2}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def load_store(path: Path) -> dict:
    try:
        items = json.loads(path.read_text(encoding="utf-8")).get("items", {})
    except Exception:
        return {}
    # Repair stories saved with garbled text by earlier versions, so they match the repaired feed.
    store: dict = {}
    for uid, rec in items.items():
        title = fix_garbled(rec["title"])
        rec["summary"] = fix_garbled(rec.get("summary") or "")
        if title != rec["title"]:
            rec["title"] = title
            uid = rec["id"] = make_id(title, rec["url"])
        store.setdefault(uid, rec)
    return store


def update_store(store: dict, rows: list[dict], now: datetime, keep_hours: int) -> dict:
    for r in rows:
        url = canonical_url(r["url"])
        uid = make_id(r["title"], url)
        summary = lead_summary(r["body"])
        rec = store.get(uid)
        if rec:
            rec["last_seen"] = iso(now)
            if summary and not rec.get("summary"):
                rec["summary"] = summary
            continue
        store[uid] = {
            "id": uid, "title": r["title"], "url": url, "source": r["source"], "feed": r["feed"],
            "tier": r["tier"], "lang": r["lang"],
            "publishedAt": iso(r["published"]),
            "timeAssumed": r["published"] is None,
            "first_seen": iso(now), "last_seen": iso(now),
            "summary": summary,
        }
    cutoff = now - timedelta(hours=keep_hours)
    return {k: v for k, v in store.items()
            if (parse_dt(v["publishedAt"]) or parse_dt(v["first_seen"]) or now) >= cutoff}


def effective_time(rec: dict) -> datetime:
    return parse_dt(rec["publishedAt"]) or parse_dt(rec["first_seen"])


class EarlierReports:
    """Finds older stored headlines that share rare words with a story (14-day memory).

    These are candidates only: the skill reads them and decides whether it is the same story.
    Rare words (names, acronyms) count more than common ones, so reworded follow-ups are found."""

    def __init__(self, store: dict, before: datetime, threshold: float, limit: int):
        self.threshold, self.limit = threshold, limit
        toks = {k: title_tokens(v["title"]) for k, v in store.items()}
        self.n = max(1, len(toks))
        self.df = Counter(w for t in toks.values() for w in t)
        self.old = [(store[k], t, self._norm(t)) for k, t in toks.items()
                    if t and effective_time(store[k]) < before]

    def _w(self, word: str) -> float:
        return math.log(1 + self.n / max(1, self.df[word]))

    def _norm(self, toks: set) -> float:
        return math.sqrt(sum(self._w(w) ** 2 for w in toks))

    def find(self, toks: set) -> list[dict]:
        norm = self._norm(toks)
        hits = []
        for rec, t, n in self.old:
            shared = toks & t
            if len(shared) < 2 or not norm:
                continue
            s = sum(self._w(w) ** 2 for w in shared) / (norm * n)
            if s >= self.threshold:
                hits.append((s, rec))
        hits.sort(key=lambda h: (-h[0], effective_time(h[1])))
        out, seen = [], set()
        for _, rec in hits:
            if rec["title"] in seen:
                continue
            seen.add(rec["title"])
            out.append(rec)
            if len(out) == self.limit:
                break
        out.sort(key=effective_time)
        return [{"date": iso(effective_time(x))[:10], "source": x["source"], "title": x["title"]} for x in out]


def build_brief_feed(store: dict, health: list[dict], now: datetime, args) -> dict:
    start = now - timedelta(hours=args.window_hours)
    window = [dict(v) for v in store.values() if start <= effective_time(v) <= now + timedelta(minutes=10)]
    for rec in window:
        rec.update(tag(rec["title"], rec.get("summary", ""), rec["tier"]))
        rec["_tok"] = title_tokens(rec["title"])
        rec["_lead"] = title_tokens(rec["title"] + " " + rec.get("summary", "")[:250])

    # cluster near-duplicates: best tier first, then earliest
    window.sort(key=lambda r: (r["tier"], effective_time(r)))
    clusters: list[dict] = []
    for rec in window:
        for c in clusters:
            if (jaccard(rec["_tok"], c["_tok"]) >= args.cluster_threshold
                    or jaccard(rec["_lead"], c["_lead"]) >= args.lead_threshold):
                c["_merged"] += 1
                # only a different outlet counts as corroboration
                if rec["source"] != c["source"] and rec["source"] not in {x["source"] for x in c["corroboration"]}:
                    c["corroboration"].append({"source": rec["source"], "url": rec["url"], "title": rec["title"],
                                               "publishedAt": rec["publishedAt"]})
                c["relevance"] = max(c["relevance"], rec["relevance"])
                c["anchored"] = c["anchored"] or rec["anchored"]
                c["signals"] = sorted(set(c["signals"]) | set(rec["signals"]))
                if not c.get("summary") and rec.get("summary"):
                    c["summary"] = rec["summary"]
                break
        else:
            rec["corroboration"] = []
            rec["_merged"] = 0
            clusters.append(rec)

    total_merged = sum(c["_merged"] for c in clusters)

    # developing stories: similar coverage 24–72h ago (from the rolling store)
    # Kept at 72h so this flag means the same as before, although the store now keeps 14 days.
    recent = now - timedelta(hours=72)
    earlier = [title_tokens(v["title"]) for v in store.values() if recent <= effective_time(v) < start]
    for c in clusters:
        n_prev = sum(1 for t in earlier if jaccard(c["_tok"], t) >= args.developing_threshold)
        c["earlier_coverage"] = n_prev
        c["developing"] = n_prev > 0

    for c in clusters:
        conf = TIER_BASE_CONFIDENCE[c["tier"]]
        if c["corroboration"]:
            conf += 0.05
        if not c.get("summary"):
            conf -= 0.08
        c["confidence_prelim"] = round(max(0.0, min(1.0, conf)), 2)
        c["new_since_last_run"] = c["first_seen"] == iso(now)
        for k in ("_tok", "_lead", "_merged"):
            c.pop(k, None)
        c.pop("feed", None)
        c.pop("last_seen", None)

    # Anchored stories (UTM / HE sector / HEI students / university rankings) first, then by score.
    clusters.sort(key=lambda c: (not c["anchored"], -c["relevance"], -effective_time(c).timestamp()))
    relevant = [c for c in clusters if c["relevance"] > 0]
    background = [c for c in clusters if c["relevance"] == 0]
    keep = relevant[: args.max_items]
    room = max(0, args.max_items - len(keep))
    keep += background[: min(room, args.max_background)]
    # anchored items always make the cut, even past max_items (they're rare: ~4% of stories)
    keep += [c for c in relevant[args.max_items:] if c["anchored"]]
    for c in keep:
        if c["relevance"] < 20 and c.get("summary"):
            c["summary"] = lead_summary(c["summary"], max_chars=200, max_sentences=1)

    finder = EarlierReports(store, start, args.earlier_threshold, args.max_earlier)
    for c in keep:
        c["earlier_reports"] = finder.find(title_tokens(c["title"])) if c["relevance"] > 0 else []
        dates = [d for d in [effective_time(c)] + [parse_dt(x.get("publishedAt")) for x in c["corroboration"]] if d]
        c["news_dates"] = {"oldest": iso(min(dates))[:10], "latest": iso(max(dates))[:10]}
    memory_from = min((effective_time(v) for v in store.values()), default=now)

    failed = [h["name"] for h in health if not h["ok"]]
    return {
        "schema": SCHEMA_VERSION,
        "asOf": iso(now),
        "window": {"hours": args.window_hours, "start": iso(start), "end": iso(now)},
        "stats": {
            "stories_in_window": len(clusters),
            "duplicates_merged": total_merged,
            "relevant": len(relevant),
            "returned": len(keep),
            "omitted_no_signal": len(background) - min(room, args.max_background) if background else 0,
            "utm_named": sum(1 for c in clusters if "utm_named" in c["signals"]),
            "anchored": sum(1 for c in clusters if c["anchored"]),
            "time_assumed": sum(1 for c in keep if c["timeAssumed"]),
            "developing": sum(1 for c in keep if c["developing"]),
        },
        "memory": {"days": args.keep_hours // 24, "from": iso(memory_from)},
        "health": {"feeds_ok": sum(h["ok"] for h in health), "feeds_total": len(health),
                   "failed": failed, "feeds": health},
        "items": keep,
    }


def build_v1(store: dict, now: datetime, max_items: int) -> dict:
    """Same shape as v1 latest_news.json so the existing Custom GPT keeps working."""
    recs = sorted(store.values(), key=lambda r: effective_time(r), reverse=True)[:max_items]
    return {"asOf": iso(now), "totalItems": len(recs),
            "items": [{"id": r["id"], "title": r["title"], "url": r["url"], "source": r["source"],
                       "publishedAt": r["publishedAt"] or r["first_seen"], "summary": r["summary"]}
                      for r in recs]}


def build_markdown(brief: dict) -> str:
    """Same content as brief_feed.json, as Markdown. Chat browsing tools read this more
    reliably than long JSON. The AI should still prefer the JSON when it can fetch it."""
    st, h, w = brief["stats"], brief["health"], brief["window"]
    lines = [
        "# UTM risk brief feed",
        "",
        f"- As of: {brief['asOf']} (MYT). Window: last {w['hours']} hours, from {w['start']}.",
        f"- Stories in window: {st['stories_in_window']}. Relevant: {st['relevant']}. Listed below: {st['returned']}. "
        f"Duplicates merged: {st['duplicates_merged']}. UTM named: {st['utm_named']}. UTM/HE-linked: {st['anchored']}.",
        f"- Feeds OK: {h['feeds_ok']} of {h['feeds_total']}."
        + (f" Failed: {', '.join(h['failed'])}." if h["failed"] else ""),
        f"- Schema {brief['schema']}. Same-language duplicates are merged here; the same story in BM and English "
        "may still appear twice and should be merged when writing the brief.",
        f"- Memory goes back to {brief['memory']['from'][:10]} (keeps {brief['memory']['days']} days). "
        "'Possible earlier reports' share rare words with the headline; check that they are the same story.",
        "",
        "## Stories (UTM/HE-linked first, then by relevance)",
        "",
    ]
    for i, c in enumerate(brief["items"], 1):
        flags = []
        if c.get("anchored"):
            flags.append("UTM/HE link")
        if c.get("developing"):
            flags.append("developing")
        if c.get("new_since_last_run"):
            flags.append("new this run")
        if c.get("timeAssumed"):
            flags.append("time assumed")
        when = c.get("publishedAt") or c.get("first_seen")
        lines.append(f"### {i}. {c['title']}")
        lines.append("")
        lines.append(f"- {c['source']} (tier {c['tier']}, {c['lang']}), {when}. Relevance {c['relevance']}, "
                     f"confidence {c['confidence_prelim']}." + (f" {', '.join(flags).capitalize()}." if flags else ""))
        if c.get("signals"):
            lines.append(f"- Signals: {', '.join(c['signals'])}")
        lines.append(f"- Link: {c['url']}")
        if c.get("corroboration"):
            lines.append("- Also reported by: " + "; ".join(f"{x['source']} ({x['url']})" for x in c["corroboration"]))
        if c.get("earlier_reports"):
            lines.append("- Possible earlier reports: " + "; ".join(
                f"{x['date']} {x['source']}: {x['title']}" for x in c["earlier_reports"]))
        if c.get("summary"):
            lines.append(f"- Lead: {c['summary']}")
        lines.append("")
    return "\n".join(lines)


def rows_from_v1_csv(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            rows.append({"title": clean(r["Title"]), "url": r["Link"], "source": r["Source"],
                         "feed": "csv", "tier": outlet_tier(r["Source"]), "lang": "en",
                         "published": parse_dt(r["Date"]), "body": r["Article"]})
    return rows


# ─────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────
def main() -> int:
    ap = argparse.ArgumentParser(description="UTM Risk Brief news scraper v2")
    ap.add_argument("--sources", nargs="+", choices=list(FEED_REGISTRY), default=list(FEED_REGISTRY))
    ap.add_argument("--list-sources", action="store_true")
    ap.add_argument("--exclude-paths", nargs="+", default=[])
    ap.add_argument("--output-dir", default="data")
    ap.add_argument("--store-path", help="Rolling store file (default: <output-dir>/store.json). "
                    "CI keeps it outside the published folder, on its own branch.")
    ap.add_argument("--window-hours", type=int, default=24, help="Brief window (daily brief = 24)")
    ap.add_argument("--keep-hours", type=int, default=336, help="Rolling store retention")
    ap.add_argument("--max-fetch", type=int, default=50, help="Max items read per feed")
    ap.add_argument("--max-items", type=int, default=70, help="Max stories in brief_feed.json")
    ap.add_argument("--max-background", type=int, default=15, help="No-signal stories kept for context")
    ap.add_argument("--v1-max-items", type=int, default=60)
    ap.add_argument("--cluster-threshold", type=float, default=0.55)
    ap.add_argument("--lead-threshold", type=float, default=0.4)
    ap.add_argument("--developing-threshold", type=float, default=0.4)
    ap.add_argument("--earlier-threshold", type=float, default=0.20)
    ap.add_argument("--max-earlier", type=int, default=3, help="Earlier headlines listed per story")
    ap.add_argument("--fetch-bodies", action="store_true", help="Fetch article page when feed text is thin")
    ap.add_argument("--delay", type=float, default=1.0)
    ap.add_argument("--offline-csv", help="Build outputs from a v1 latest_news.csv (testing)")
    ap.add_argument("--now", help="Override current time (ISO, testing)")
    ap.add_argument("--quiet", "-q", action="store_true")
    ap.add_argument("--verbose", "-v", action="store_true")
    args = ap.parse_args()
    lg = log_setup(args.quiet, args.verbose)

    if args.list_sources:
        for k, m in FEED_REGISTRY.items():
            print(f"{k:<15} tier {m['tier']}  {'✓' if m.get('verified') else '?'}  {m['name']}")
        return 0

    now = datetime.fromisoformat(args.now).astimezone(MYT) if args.now else now_myt()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    store_path = Path(args.store_path) if args.store_path else out / "store.json"
    store_path.parent.mkdir(parents=True, exist_ok=True)

    rows, health = [], []
    if args.offline_csv:
        rows = rows_from_v1_csv(Path(args.offline_csv))
        health = [{"key": "csv", "name": "offline CSV", "ok": True, "items": len(rows), "kept": len(rows),
                   "error": None, "newest": None, "verified": True}]
    else:
        for k in args.sources:
            r, h = scrape_feed(k, FEED_REGISTRY[k], args, lg)
            rows += r
            health.append(h)
            # Space out Google News searches; it rate-limits quick bursts (HTTP 429).
            sleep(4 if FEED_REGISTRY[k]["kind"] == "gnews" else 0.5)

    store = update_store(load_store(store_path), rows, now, args.keep_hours)
    brief = build_brief_feed(store, health, now, args)
    v1 = build_v1(store, now, args.v1_max_items)

    def dump(name: str, obj: dict) -> int:
        b = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        (out / name).write_bytes(b)
        return len(b)

    store_path.write_bytes(json.dumps({"schema": SCHEMA_VERSION, "updated": iso(now), "items": store},
                                      ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    size = dump("brief_feed.json", brief)
    dump("latest_news.json", v1)
    (out / "brief_feed.md").write_text(build_markdown(brief), encoding="utf-8")
    lg.info("brief_feed.json: %d stories, %.1f KB | feeds ok %d/%d",
            brief["stats"]["returned"], size / 1024, brief["health"]["feeds_ok"], brief["health"]["feeds_total"])
    if brief["health"]["feeds_ok"] == 0:
        lg.error("All feeds failed.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
