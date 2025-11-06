# modules/module1_input_acquisition.py
"""
Module 1: Input & Document Acquisition
- Read company policy (uploaded) and load all laws from data/laws/
- Uses pdfminer.six for PDF text extraction (works for text-based PDFs).
"""

import os
import pandas as pd
from pdfminer.high_level import extract_text as extract_pdf_text

def extract_text_from_pdf(path):
    try:
        return extract_pdf_text(path)
    except Exception as e:
        print(f"[module1] PDF read error {path}: {e}")
        return ""

def load_company_policy(path):
    """
    path: path to uploaded company PDF
    returns: dict with keys: filename, text, source='company'
    """
    text = extract_text_from_pdf(path)
    return {"filename": os.path.basename(path), "text": text, "source": "company", "path": path}

def load_law_documents(laws_folder="data/laws"):
    """
    loads every pdf in the laws folder and returns list of dicts
    """
    laws = []
    if not os.path.exists(laws_folder):
        print(f"[module1] laws folder not found: {laws_folder}")
        return laws

    for fname in os.listdir(laws_folder):
        if fname.lower().endswith(".pdf"):
            full = os.path.join(laws_folder, fname)
            text = extract_text_from_pdf(full)
            laws.append({"filename": fname, "text": text, "source": "law", "path": full})
    return laws

def load_all(company_pdf_path, laws_folder="data/laws"):
    """
    convenience: returns a pandas DataFrame with company + law docs
    columns: filename, text, source, path
    """
    items = []
    items.append(load_company_policy(company_pdf_path))
    items.extend(load_law_documents(laws_folder))
    return pd.DataFrame(items)
