# modules/module2_preprocessing_ner.py
"""
Module 2: Preprocessing & Entity Extraction
- Clean text
- Split into clauses
- Basic rule-based entity extraction: authority, obligation verbs, durations, dates
"""

import re
import pandas as pd
import spacy

# Lazy load spaCy model with error handling
_nlp = None

def get_nlp():
    """Lazy load spaCy model to avoid loading errors at import time."""
    global _nlp
    if _nlp is None:
        try:
            _nlp = spacy.load("en_core_web_sm")
        except OSError:
            raise OSError(
                "spaCy model 'en_core_web_sm' not found. "
                "Please install it by running: python -m spacy download en_core_web_sm"
            )
    return _nlp

# simple obligation keywords
OBLIGATION_KEYWORDS = ["retain", "delete", "store", "keep", "preserve", "disclose", "share", "encrypt", "notify", "report"]

DURATION_REGEX = r"(\b[0-9]{1,2}\s*(?:year|years|month|months|day|days)\b)|(\bfor a period of\s+[0-9]{1,2}\s*(?:year|years|month|months)\b)"

def clean_text(text):
    if not text:
        return ""
    text = text.replace("\r", "\n")
    text = re.sub(r"\n{2,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()

def split_into_clauses(text):
    """
    Splits by newline and punctuation heuristics to get clause-like units
    """
    text = clean_text(text)
    # first split by lines that look like enumerations or headings
    candidates = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        # if long line, attempt sentence split
        if len(line) > 200:
            sentences = re.split(r'(?<=[.;:])\s+', line)
            candidates.extend([s.strip() for s in sentences if len(s.strip()) > 30])
        else:
            candidates.append(line)
    # final filter & dedupe
    clauses = []
    seen = set()
    for c in candidates:
        c2 = re.sub(r'\s+', ' ', c)
        if len(c2) < 20:
            continue
        if c2 in seen:
            continue
        seen.add(c2)
        clauses.append(c2)
    return clauses

def extract_entities_from_clause(clause):
    """
    Very lightweight rule-based entity extraction plus spaCy DATE detection
    returns dict: Authority, Obligation, Duration, Dates, Entities (spaCy)
    """
    nlp = get_nlp()
    doc = nlp(clause)
    # authority detection (heuristic): look for RBI, SEBI, GDPR, Company names, "banks", "intermediaries"
    authority = None
    for token in doc:
        tok = token.text.lower()
        if tok in ["rbi", "sebi", "gdpr", "bank", "banks", "company", "companies", "intermediary", "intermediaries"]:
            authority = token.text
            break
    # obligations (keywords)
    obligations = []
    for kw in OBLIGATION_KEYWORDS:
        if re.search(r"\b" + re.escape(kw) + r"\b", clause, flags=re.I):
            obligations.append(kw)
    # duration
    dur = re.search(DURATION_REGEX, clause, flags=re.I)
    duration = dur.group(0) if dur else None
    # spaCy date ents
    dates = [ent.text for ent in doc.ents if ent.label_ == "DATE"]
    return {"clause": clause, "authority": authority, "obligations": obligations, "duration": duration, "dates": dates}

def process_documents(df):
    """
    df: DataFrame from module1 with columns filename, text, source, path
    returns: processed DataFrame with one row per clause: filename, source, clause, authority, obligations, duration, dates
    """
    rows = []
    for _, row in df.iterrows():
        filename = row["filename"]
        source = row.get("source", "unknown")
        text = row.get("text", "")
        clauses = split_into_clauses(text)
        for c in clauses:
            ent = extract_entities_from_clause(c)
            ent.update({"filename": filename, "source": source})
            rows.append(ent)
    processed = pd.DataFrame(rows)
    return processed
