"""Interface Streamlit : streamlit run app.py"""
import os

import pandas as pd
import streamlit as st

from agent import build_agent
from tools import set_dataframe

st.set_page_config(page_title="DataPilot", page_icon="🧭", layout="wide")
st.title("🧭 DataPilot : agent de data science (TabPFN + LLM)")

file = st.file_uploader("Charge un fichier CSV", type="csv")
question = st.text_input("Ta demande", "Prédis la colonne 'Survived' et explique les résultats")

if file and st.button("Lancer l'agent"):
    df = pd.read_csv(file)
    set_dataframe(df)
    st.dataframe(df.head())

    with st.spinner("L'agent travaille (boucle ReAct)..."):
        result = build_agent().invoke({"messages": [("user", question)]})

    # Trace ReAct : pensée -> action -> observation
    with st.expander("Trace de l'agent (ReAct)", expanded=True):
        for m in result["messages"]:
            if m.type == "ai" and getattr(m, "tool_calls", None):
                for tc in m.tool_calls:
                    st.markdown(f"**Action** : `{tc['name']}` {tc['args']}")
            elif m.type == "tool":
                st.markdown(f"**Observation** (`{m.name}`)")
                st.code(str(m.content)[:600])

    final = result["messages"][-1].content
    if isinstance(final, list):
        final = " ".join(p.get("text", "") for p in final if isinstance(p, dict))
    st.subheader("Rapport de l'agent")
    st.markdown(final)
    if os.path.exists("plot.png"):
        st.image("plot.png")
