# modules/module4_conflict_detection.py
"""
Module 4: Conflict Detection
- Compares company clauses embeddings with law clauses embeddings
- Uses cosine similarity and rule-based contradiction checks (retain vs delete, duration mismatch)
"""

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import re

CONTRADICTION_PAIRS = [("retain", "delete"), ("retain", "destroy"), ("share", "not share"), ("share", "not disclose"), ("must", "may")]

DURATION_PATTERN = r"([0-9]{1,2})\s*(year|years|month|months|day|days)"

def _is_duration_conflict(d1, d2):
    if not d1 or not d2:
        return False
    m1 = re.search(DURATION_PATTERN, d1, flags=re.I)
    m2 = re.search(DURATION_PATTERN, d2, flags=re.I)
    if not m1 or not m2:
        return False
    n1 = int(m1.group(1))
    n2 = int(m2.group(1))
    # treat as conflict if difference > 1 year (tunable)
    return abs(n1 - n2) >= 2

def _obligation_conflict(obs1, obs2):
    o1 = set([o.lower() for o in (obs1 or [])])
    o2 = set([o.lower() for o in (obs2 or [])])
    for a, b in CONTRADICTION_PAIRS:
        if a in o1 and b in o2:
            return True
        if b in o1 and a in o2:
            return True
    return False

def find_conflicts(company_df, laws_df, sim_threshold=0.75):
    """
    company_df: processed clauses for company (with embedding)
    laws_df: processed clauses for laws (with embedding)
    returns: list of conflict dicts
    """
    conflicts = []
    if company_df.empty or laws_df.empty:
        return conflicts

    comp_embs = np.vstack(company_df["embedding"].values)
    law_embs = np.vstack(laws_df["embedding"].values)

    sim_matrix = cosine_similarity(comp_embs, law_embs)  # rows=company clauses, cols=law clauses

    for i, company_row in company_df.reset_index().iterrows():
        sims = sim_matrix[i]
        best_idx = np.argmax(sims)
        best_sim = sims[best_idx]
        if best_sim >= sim_threshold:
            law_row = laws_df.reset_index().iloc[best_idx]
            # check obligation conflict and duration conflict
            obl_conf = _obligation_conflict(company_row["obligations"], law_row["obligations"])
            dur_conf = _is_duration_conflict(company_row["duration"], law_row["duration"])
            # if either contradiction or strongly similar with different obligations/duration -> flag
            if obl_conf or dur_conf or (best_sim >= 0.9 and company_row["clause"].strip().lower() != law_row["clause"].strip().lower()):
                conflicts.append({
                    "company_clause": company_row["clause"],
                    "company_file": company_row["filename"],
                    "law_clause": law_row["clause"],
                    "law_file": law_row["filename"],
                    "similarity": float(best_sim),
                    "obligation_conflict": bool(obl_conf),
                    "duration_conflict": bool(dur_conf),
                    "company_obligations": company_row["obligations"],
                    "law_obligations": law_row["obligations"],
                    "company_duration": company_row["duration"],
                    "law_duration": law_row["duration"],
                    "company_dates": company_row.get("dates", []),
                    "law_dates": law_row.get("dates", [])
                })
    return conflicts
