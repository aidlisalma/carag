import streamlit as st
from src.dashboard.ui import render_result

st.set_page_config(page_title="CARAG", layout="centered")
st.title("CARAG")
st.caption("Confidence-Aware Adaptive RAG for Cybersecurity")

with st.form("query_form"):
    user_query = st.text_area("Ask a cybersecurity question", height=100)
    submitted = st.form_submit_button("Submit")

if submitted and user_query.strip():
    render_result(user_query)
