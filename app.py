# app.py
import streamlit as st
import os
from modules import module1_input_acquisition as m1
from modules import module2_preprocessing_ner as m2
from modules import module3_nlp_core_legalbert as m3
from modules import module4_conflict_detection as m4
from modules import module5_legal_reasoning as m5
from modules import module6_recommendation as m6
from modules import module7_visualization as m7

st.set_page_config(page_title="Data Governance Conflict Resolution", layout="wide")
st.title("🧭 Data Governance & Security — Conflict Resolution Engine")

st.sidebar.header("Upload Company Policy")
uploaded = st.sidebar.file_uploader("Upload a single company policy PDF", type=["pdf"])
laws_folder = "data/laws"

if uploaded is not None:
    os.makedirs("data/company", exist_ok=True)
    save_path = os.path.join("data/company", uploaded.name)
    with open(save_path, "wb") as f:
        f.write(uploaded.getbuffer())
    st.success("File uploaded. Processing…")

    # 1) Load docs
    # Load docs
    docs_df = m1.load_all(save_path, laws_folder)

    # Preprocess & clause extraction
    processed = m2.process_documents(docs_df)
    # split into company and laws
    company_clauses = processed[processed["source"] == "company"].reset_index(drop=True)
    laws_clauses = processed[processed["source"] == "law"].reset_index(drop=True)

    if company_clauses.empty:
        st.error("No clauses found in company document.")
    else:
        # Embeddings
        try:
            company_embedded = m3.embed_clauses_df(company_clauses)
            laws_embedded = m3.embed_clauses_df(laws_clauses)
        except Exception as e:
            st.error(f"Embedding error: {e}")
            st.stop()

        # Conflict detection
        conflicts = m4.find_conflicts(company_embedded, laws_embedded, sim_threshold=0.75)
        m7.show_conflicts_table(conflicts)

        # Reasoning and recommendations
        recommendations = []
        for idx, c in enumerate(conflicts):
            forced = None
            if idx == 0:
                forced = "Lex Hierarchy"
            elif idx == 1:
                forced = "Lex Specialis"
            elif idx == 2:
                forced = "Lex Posterior"
            decision = m5.apply_reasoning_on_conflict(c, forced_principle=forced)
            rec = m6.format_recommendation(decision)
            recommendations.append(rec)

        m7.show_recommendations(recommendations)
        m7.show_clause_decisions(recommendations)
        st.subheader("Legal Principles Used")
        m7.plot_principle_usage(recommendations)

        # 6) Export report button
        if st.button("Generate PDF report"):
            out_path = m6.generate_report(recommendations)
            st.success(f"Report generated: {out_path}")
            with open(out_path, "rb") as f:
                st.download_button("Download report", data=f, file_name=os.path.basename(out_path), mime="application/pdf")
else:
    st.info("Upload your company policy PDF (left sidebar) to start the analysis.")
