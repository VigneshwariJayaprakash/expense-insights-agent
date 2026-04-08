"""
Streamlit dashboard — natural language interface for the Expense Insights Agent.
"""

import os
import time
import requests
import pandas as pd
import streamlit as st

API_BASE = os.getenv("API_BASE_URL", "http://localhost:8000")

st.set_page_config(
    page_title="Expense Insights Agent",
    page_icon="💳",
    layout="wide",
)

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/f/fa/American_Express_logo_%282018%29.svg", width=80)
    st.title("Expense Insights")
    st.caption("Powered by LangGraph + ChromaDB")
    st.divider()

    st.subheader("Filters")
    account_id = st.text_input("Account ID (optional)", placeholder="AMEX-XXXXXXXX")
    date_from = st.date_input("From date", value=None)
    date_to = st.date_input("To date", value=None)

    st.divider()
    if st.button("🔍 Check API Health"):
        try:
            r = requests.get(f"{API_BASE}/health", timeout=5)
            data = r.json()
            if data.get("status") == "ok":
                st.success(f"✅ API healthy — {data.get('vector_store_records', 0):,} records loaded")
            else:
                st.warning(f"⚠️ {data.get('status')}")
        except Exception as e:
            st.error(f"API unreachable: {e}")

# ─── Main ─────────────────────────────────────────────────────────────────────
st.title("💳 Expense Insights Agent")
st.caption("Ask questions about Amex transaction data in plain English.")

# Example prompts
st.subheader("Try asking...")
examples = [
    "Which merchant categories are trending up this quarter?",
    "Flag any unusual spend patterns in Q2",
    "What's the top expense category overall?",
    "Summarize spending for the Travel category",
    "Are there any suspicious transactions I should review?",
]
cols = st.columns(len(examples))
for col, ex in zip(cols, examples):
    if col.button(ex, use_container_width=True):
        st.session_state["prefill"] = ex

st.divider()

# Query input
question = st.text_area(
    "Your question",
    value=st.session_state.get("prefill", ""),
    height=80,
    placeholder="e.g. 'What are the top 5 merchants by spend this month?'",
)

if st.button("🚀 Ask Agent", type="primary", use_container_width=True):
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        payload = {
            "question": question,
            "account_id": account_id or None,
            "date_from": str(date_from) if date_from else None,
            "date_to": str(date_to) if date_to else None,
            "top_k": 15,
        }

        with st.spinner("Agent is reasoning over your transactions..."):
            start = time.perf_counter()
            try:
                r = requests.post(f"{API_BASE}/query", json=payload, timeout=30)
                r.raise_for_status()
                data = r.json()
                elapsed = (time.perf_counter() - start) * 1000

                st.success(f"✅ Response in {elapsed:.0f}ms via `{data.get('tool_used', 'unknown')}`")
                st.divider()
                st.markdown("### 🤖 Agent Answer")
                st.markdown(data["answer"])

                if data.get("flagged_transactions"):
                    st.warning(f"⚠️ {len(data['flagged_transactions'])} flagged transaction(s) detected")

                if data.get("sources"):
                    with st.expander("📎 Source Transactions"):
                        st.dataframe(pd.DataFrame(data["sources"]))

            except requests.exceptions.ConnectionError:
                st.error("Cannot reach API. Make sure `uvicorn api.main:app` is running.")
            except Exception as e:
                st.error(f"Error: {e}")

# ─── Chat history ─────────────────────────────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
