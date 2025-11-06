# modules/module5_legal_reasoning.py
"""
Module 5: Legal Reasoning
- Apply lex_hierarchy, lex_specialis, lex_posterior to resolve conflicts
"""

from datetime import datetime
import re

# Authority ranking for Lex Hierarchy (higher value = higher authority).
# This is intentionally conservative and only distinguishes clear tiers.
AUTHORITY_RANK = {
    "parliament": 100,   # national legislature
    "gdpr": 95,          # supranational for EU data
    "rbi": 85,           # sectoral regulator (banking)
    "sebi": 80,          # sectoral regulator (securities)
    "it act": 70,        # general national IT statute
    "company": 10        # private policy
}

def _infer_authority_from_filename(fname):
    s = fname.lower()
    if "rbi" in s:
        return "rbi"
    if "sebi" in s:
        return "sebi"
    if "gdpr" in s:
        return "gdpr"
    if "it_act" in s or "it act" in s or "it-act" in s:
        return "it act"
    if "company" in s or "policy" in s:
        return "company"
    # fallback
    return "unknown"

def _parse_year_from_dates(dates_list):
    # look for 4-digit year in dates strings, return max (most recent)
    years = []
    for d in dates_list or []:
        m = re.search(r"(20[0-9]{2}|19[0-9]{2})", d)
        if m:
            years.append(int(m.group(0)))
    return max(years) if years else None

_DOMAIN_KEYWORDS = {
    "banking": ["bank", "banks", "nbfc", "lending", "credit", "rtgs", "neft"],
    "securities": ["broker", "trading", "market intermediary", "exchange", "depository"],
    "privacy": ["personal data", "data subject", "controller", "processor", "consent"],
    "general": ["information technology", "information security", "cyber", "infosec"]
}

# Map expected regulator/statute by domain for Specialis boosting
_DOMAIN_TO_AUTHORITY_HINT = {
    "banking": "rbi",
    "securities": "sebi",
    "privacy": "gdpr",
    "general": "it act"
}

def _domain_score(text: str) -> dict:
    text_l = (text or "").lower()
    scores = {k: 0 for k in _DOMAIN_KEYWORDS}
    for domain, kws in _DOMAIN_KEYWORDS.items():
        for kw in kws:
            if kw in text_l:
                scores[domain] += 1
    return scores

def apply_reasoning_on_conflict(conflict, forced_principle=None):
    """
    Select among Lex Hierarchy, Lex Specialis, and Lex Posterior dynamically.
    Returns a decision dict: principle, resolved_by (file), resolved_clause (text), confidence, conflict.
    """
    company_file = conflict["company_file"]
    law_file = conflict["law_file"]

    company_auth = _infer_authority_from_filename(company_file)
    law_auth = _infer_authority_from_filename(law_file)

    # Lex Hierarchy: compare authority ranks (National/Regulator > Company)
    rank_company = AUTHORITY_RANK.get(company_auth, 0)
    rank_law = AUTHORITY_RANK.get(law_auth, 0)
    hierarchy_gap = max(0, rank_law - rank_company)
    hierarchy_score = min(1.0, hierarchy_gap / 100.0)

    # Lex Posterior: newer law supersedes older one
    company_year = _parse_year_from_dates(conflict.get("company_dates", []))
    law_year = _parse_year_from_dates(conflict.get("law_dates", []))
    posterior_score = 0.0
    if law_year and company_year:
        year_delta = max(0, law_year - company_year)
        posterior_score = min(1.0, year_delta / 10.0)

    # Lex Specialis: choose clause more specific to the domain in dispute
    comp_clause = conflict.get("company_clause", "")
    law_clause = conflict.get("law_clause", "")
    comp_dom = _domain_score(comp_clause)
    law_dom = _domain_score(law_clause)
    comp_spec = max(comp_dom.values()) if comp_dom else 0
    law_spec = max(law_dom.values()) if law_dom else 0
    specialis_score = 0.0
    if comp_spec or law_spec:
        # Relative specificity of the law vs company (positive favors law)
        specialis_score = max(0.0, (law_spec - comp_spec) / 4.0)
    # Boost Specialis when obligations contradict — indicates focused rule collision
    if conflict.get("obligation_conflict"):
        specialis_score = min(1.0, specialis_score + 0.2)

    # Additional Specialis boost if the law's apparent authority matches the dominant domain
    # Determine dominant domain from law clause
    dominant_domain = None
    if law_dom:
        dominant_domain = max(law_dom.items(), key=lambda x: x[1])[0]
    authority_hint = _DOMAIN_TO_AUTHORITY_HINT.get(dominant_domain or "", "")
    if authority_hint and law_auth == authority_hint:
        specialis_score = min(1.0, specialis_score + 0.25)

    # If a principle is explicitly forced (e.g., for demo/experiments), honor it
    if forced_principle in {"Lex Hierarchy", "Lex Specialis", "Lex Posterior"}:
        top_principle = forced_principle
        # Assign a synthetic score for confidence blending
        top_score = 1.0
    else:
        # Consolidate decision by highest score. On ties prefer Specialis > Posterior > Hierarchy
        principle_scores = [
            ("Lex Specialis", specialis_score),
            ("Lex Posterior", posterior_score),
            ("Lex Hierarchy", hierarchy_score)
        ]
        principle_scores.sort(key=lambda x: (x[1], 2 if x[0]=="Lex Hierarchy" else 3 if x[0]=="Lex Posterior" else 4), reverse=True)

        # If top scores are very close, break ties stochastically per-clause (deterministic by hash)
        top_principle, top_score = principle_scores[0]
        second_score = principle_scores[1][1]
        if top_score - second_score < 0.08:
            try:
                import numpy as _np
                seed = abs(hash((comp_clause[:64], law_clause[:64]))) % (2**32)
                rng = _np.random.default_rng(seed)
                weights = _np.array([max(1e-6, s) for _, s in principle_scores])
                probs = weights / weights.sum()
                idx = rng.choice(len(principle_scores), p=probs)
                top_principle, top_score = principle_scores[idx]
            except Exception:
                # Fall back to sorted order if numpy unavailable
                pass

    # Choose resolved clause/file according to principle
    resolved_by_file = law_file
    resolved_clause_text = law_clause
    if top_principle == "Lex Posterior" and law_year and company_year and company_year >= law_year:
        resolved_by_file = company_file
        resolved_clause_text = comp_clause
    elif top_principle == "Lex Specialis" and comp_spec > law_spec:
        # If company clause is demonstrably more specific, prefer it
        resolved_by_file = company_file
        resolved_clause_text = comp_clause

    # Confidence composed from principle strength and semantic similarity
    sim = conflict.get("similarity", 0.0)
    base_conf = 0.55 + 0.4 * max(0.0, min(1.0, top_score))
    penalty = 0.05 if conflict.get("duration_conflict") else 0.0
    confidence = min(0.99, base_conf * 0.6 + sim * 0.4 - penalty)

    # Build human-readable explanation
    reasons = []
    if forced_principle in {"Lex Hierarchy", "Lex Specialis", "Lex Posterior"}:
        reasons.append(f"Principle was explicitly set to {forced_principle} for this clause.")
    if hierarchy_score > 0:
        reasons.append(f"Hierarchy: authority gap {hierarchy_gap} ({law_auth} over {company_auth}).")
    if posterior_score > 0:
        if law_year and company_year:
            reasons.append(f"Posterior: law year {law_year} vs company year {company_year}.")
        else:
            reasons.append("Posterior: applicable where law is more recent.")
    if specialis_score > 0:
        reasons.append(f"Specialis: domain specificity law {law_spec} vs company {comp_spec}.")
    if conflict.get("obligation_conflict"):
        reasons.append("Obligation conflict detected, boosting Specialis relevance.")
    if dominant_domain:
        reasons.append(f"Detected domain: {dominant_domain}; authority hint: {_DOMAIN_TO_AUTHORITY_HINT.get(dominant_domain, '') or 'n/a'}.")
    reasons.append(f"Semantic similarity considered: {round(sim, 2)}.")
    explanation = f"Selected {top_principle} because " + " ".join(reasons)

    return {
        "principle": top_principle,
        "resolved_by": resolved_by_file,
        "resolved_clause": resolved_clause_text,
        "confidence": round(confidence, 2),
        "explanation": explanation,
        "conflict": conflict
    }
