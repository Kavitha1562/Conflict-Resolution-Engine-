# modules/module7_visualization.py
"""
Module 7: Visualization utilities for Streamlit
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

_SOURCE_COLOR = {
    "Company": "#4E79A7",
    "RBI": "#E15759",
    "SEBI": "#76B7B2",
    "GDPR": "#59A14F",
    "IT Act": "#F28E2B",
    "Other": "#B07AA1"
}

def _short_label(path_or_name: str) -> str:
    s = (path_or_name or "").split("/")[-1]
    s = s.replace("_", " ")
    sl = s.lower()
    if "company" in sl:
        return "Company"
    if "rbi" in sl:
        return "RBI"
    if "sebi" in sl:
        return "SEBI"
    if "gdpr" in sl:
        return "GDPR"
    if "it act" in sl or "it_act" in sl:
        return "IT Act"
    return "Other"

def show_conflicts_table(conflicts):
    if not conflicts:
        st.success("No conflicts detected.")
        return
    df = pd.DataFrame(conflicts)
    df["Law"] = df["law_file"].apply(_short_label)
    cols = ["company_clause", "Law", "law_clause", "similarity"]
    st.subheader("Conflict Clauses Found")
    st.dataframe(df[cols].rename(columns={
        "company_clause": "Company Clause",
        "law_clause": "Conflicting Law Clause",
        "similarity": "Similarity"
    }))

def show_recommendations(recommendations):
    st.subheader("Resolution Principle Used & Final Output")
    for rec in recommendations:
        st.markdown(f"**{rec['summary']}**")
        st.markdown(f"- Principle: {rec.get('principle', rec.get('reason',''))}")
        st.markdown(f"- Confidence: {rec['confidence']}")
        if rec.get("explanation"):
            st.markdown("- Why: ")
            st.write(rec["explanation"])
        if rec.get("resolved_clause"):
            st.markdown("- Resolved Clause:")
            st.code(rec["resolved_clause"], language="text")
        st.write("---")

def show_clause_decisions(recommendations):
    """Display every detected company clause with the chosen principle and policy name."""
    if not recommendations:
        return
    df = pd.DataFrame(recommendations)
    # Policy short label from 'summary' or 'resolved_by'
    if "resolved_by" in df.columns:
        df["Policy"] = df["resolved_by"].apply(_short_label)
    else:
        # fallback parse from summary string
        df["Policy"] = df["summary"].str.replace("Follow clause from: ", "", regex=False).apply(_short_label)
    out = df[["company_clause", "principle", "Policy", "resolved_clause", "explanation"]].rename(columns={
        "company_clause": "Company Clause",
        "principle": "Suggested Principle",
        "resolved_clause": "Resolved Clause",
        "explanation": "Why Recommended"
    })
    st.subheader("Per-Clause Decisions")
    st.dataframe(out, use_container_width=True)

def plot_conflict_summary(conflicts, recommendations=None):
    if not conflicts:
        return
    df = pd.DataFrame(conflicts)
    df["Law"] = df["law_file"].apply(_short_label)

    # Bar chart with branded colors
    bar_df = df.groupby("Law").size().reset_index(name="Count")
    bar_df["Color"] = bar_df["Law"].map(lambda k: _SOURCE_COLOR.get(k, _SOURCE_COLOR["Other"]))
    bar = go.Figure(data=[go.Bar(
        x=bar_df["Law"], y=bar_df["Count"], marker_color=bar_df["Color"], text=bar_df["Count"], textposition="auto"
    )])
    bar.update_layout(
        title="Conflicts per Policy Source",
        xaxis_title="Source",
        yaxis_title="Number of Conflicts",
        template="plotly_white",
        showlegend=False,
        margin=dict(l=20, r=20, t=40, b=20)
    )
    st.plotly_chart(bar, use_container_width=True)

    # Pie chart of principles if recommendations present
    if recommendations:
        pie_df = pd.DataFrame(recommendations)
        if "principle" not in pie_df.columns and "reason" in pie_df.columns:
            pie_df["principle"] = pie_df["reason"].str.replace("Applied principle: ", "", regex=False)
        counts = pie_df.groupby("principle").size().reset_index(name="Count")
        pie = px.pie(counts, names="principle", values="Count", title="Resolution Principles Used",
                     color="principle", color_discrete_sequence=list(_SOURCE_COLOR.values()))
        pie.update_layout(template="plotly_white", margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(pie, use_container_width=True)



def plot_principle_usage(recommendations):
    """
    Render a chart showing how many times each legal principle was used.
    """
    if not recommendations:
        return
    df = pd.DataFrame(recommendations)
    if "principle" not in df.columns and "reason" in df.columns:
        df["principle"] = df["reason"].str.replace("Applied principle: ", "", regex=False)
    counts = df.groupby("principle").size().reset_index(name="Count")

    # Use a bar chart for clarity and accessibility
    fig = px.bar(
        counts,
        x="principle",
        y="Count",
        title="Legal Principles Used",
        text="Count",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        template="plotly_white",
        xaxis_title="Principle",
        yaxis_title="Occurrences",
        margin=dict(l=20, r=20, t=40, b=20)
    )
    st.plotly_chart(fig, use_container_width=True)

