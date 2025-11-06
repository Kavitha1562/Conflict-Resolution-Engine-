# modules/module3_nlp_core_legalbert.py
"""
Module 3: NLP Core - LegalBERT embeddings
- Produces embeddings for clauses using a transformer model.
- Uses mean pooling over last_hidden_state.
"""

import numpy as np
from transformers import AutoTokenizer, AutoModel
import torch

# Model choice: change model string if you prefer another LegalBERT variant
MODEL_NAME = "nlpaueb/legal-bert-base-uncased"  # common LegalBERT; ensure you have it downloaded

# lazy load
_tokenizer = None
_model = None
_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def _ensure_model():
    global _tokenizer, _model
    if _tokenizer is None or _model is None:
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
        _model = AutoModel.from_pretrained(MODEL_NAME)
        _model.to(_device)
        _model.eval()

def embed_texts(texts, batch_size=8):
    """
    texts: list of strings
    returns: numpy array of shape (len(texts), hidden_dim)
    """
    _ensure_model()
    embeddings = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            enc = _tokenizer(batch, padding=True, truncation=True, return_tensors="pt", max_length=512)
            for k in enc:
                enc[k] = enc[k].to(_device)
            out = _model(**enc)
            last = out.last_hidden_state  # (batch, seq_len, dim)
            # mean pooling, taking attention mask into account
            mask = enc["attention_mask"].unsqueeze(-1)  # (batch, seq_len, 1)
            summed = (last * mask).sum(1)
            counts = mask.sum(1).clamp(min=1)
            mean_pooled = summed / counts
            embeddings.extend(mean_pooled.cpu().numpy())
    return np.vstack(embeddings)

def embed_clauses_df(processed_df, clause_col="clause"):
    """
    Adds an 'embedding' column to the DataFrame (numpy array per row)
    """
    texts = processed_df[clause_col].tolist()
    embs = embed_texts(texts)
    processed_df = processed_df.copy()
    processed_df["embedding"] = list(embs)
    return processed_df
