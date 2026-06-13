import streamlit as st
from src.dashboard.client import query


def render_result(user_query: str):
    with st.spinner("Retrieving and generating..."):
        try:
            result = query(user_query)
        except Exception as e:
            st.error(f"API error: {e}")
            st.stop()

    st.markdown("### Answer")
    st.write(result["answer"])

    label = result["confidence"]["label"]
    score = result["confidence"]["score"]
    color = {"HIGH": "green", "MEDIUM": "orange", "LOW": "red"}.get(label, "gray")
    st.markdown(f"**Confidence:** :{color}[{label}] — {score:.2f}")

    st.markdown("### Signals")
    signals = result["confidence"]["signals"]
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Vector Sim", f"{signals['vector_sim']:.2f}")
    col2.metric("Reranker", f"{signals['reranker_score']:.2f}")
    col3.metric("Logprob", f"{signals['logprob_score']:.2f}")
    col4.metric("Consistency", f"{signals['consistency_score']:.2f}")

    st.markdown("### Sources")
    st.write(" · ".join(result["sources"]))
