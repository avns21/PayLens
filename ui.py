import os
import httpx
import streamlit as st

st.set_page_config(page_title="PayLens", layout="wide")
st.title("PayLens")
st.caption("PAYMENT INVESTIGATIONS   /   SYNTHETIC DATA")
url = os.getenv("PAYLENS_API", "http://127.0.0.1:8000")
client = httpx.Client(base_url=url, timeout=210, trust_env=False)
try:
    tx = st.selectbox("Checkout", client.get("/transactions").raise_for_status().json(), index=4)
    path = f"/transactions/{tx}"
    record = client.get(path + "/baseline").raise_for_status().json()
except httpx.HTTPError:
    st.error("Start the FastAPI service first.")
    st.stop()

left, right = st.columns([3, 2])
with left:
    st.subheader("Event timeline")
    st.dataframe(record["timeline"], hide_index=True, width="stretch")
with right:
    st.subheader("Rules baseline")
    for item in record["findings"]:
        st.markdown("**" + item["code"].replace("_", " ").title() + "**")
        st.write(item["next_check"])
        st.caption("Evidence  ·  " + ", ".join(item["evidence"]))
    if not record["findings"]:
        st.write("Inconclusive. No rule matched.")

st.divider()
st.subheader("Ask the investigation agent")
q = st.text_input("Question", "What happened and what evidence is missing?", key=tx)
st.caption("Live mode sends this question and selected synthetic evidence to Groq. Use synthetic data only.")
if st.button("Investigate with Groq", type="primary", disabled=len(q.strip()) < 3):
    st.session_state.pop("last", None)
    try:
        with st.spinner("Checking evidence…"):
            response = client.post(path + "/investigate", json={"question": q})
            if response.is_success:
                st.session_state.last = (tx, q, response.json())
            else:
                st.error(response.json()["detail"])
    except httpx.HTTPError:
        st.error("The investigation did not complete. Check API availability.")
client.close()
if "last" in st.session_state and st.session_state.last[:2] == (tx, q):
    result = st.session_state.last[2]
    st.write(result.get("diagnosis") or result.get("reason"))
    if "next_check" in result:
        st.write(result["next_check"])
        st.caption("Sources  ·  " + ", ".join(result["evidence"]))
    with st.expander("Inspect tool calls and returned evidence"):
        st.json(result["trace"])

with st.expander("Try runbook retrieval locally · no API key"):
    from retrieval import search
    from pathlib import Path
    query = st.text_input("Search guidance", "repeated webhook notification")
    modes = ["keyword"]
    if Path(".cache/model/model.onnx").exists():
        modes.append("hybrid")
    mode = st.radio("Ranking", modes, horizontal=True, index=len(modes)-1)
    if st.button("Retrieve runbooks"):
        matches = search(query, mode)
        for row in matches:
            st.write(row["id"], row["text"])
        if not matches:
            st.info("No matching runbook.")
