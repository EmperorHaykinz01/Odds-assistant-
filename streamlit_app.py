import os
import streamlit as st

# Streamlit secrets -> environment variables, BEFORE importing the engine
for k in ("API_FOOTBALL_KEY", "FOOTBALL_DATA_KEY", "HF_TOKEN"):
    try:
        os.environ[k] = st.secrets[k]
    except Exception:
        pass

import app as engine  # noqa: E402  (app.py holds all the logic)

st.set_page_config(page_title="Odds 2-5 Assistant", page_icon="⚽")
st.title("⚽ Odds 2-5 Assistant")

# Optional password so strangers can't use up your free API limits.
# Add APP_PASSWORD in Streamlit secrets to turn this on.
try:
    pw = st.secrets["APP_PASSWORD"]
except Exception:
    pw = None
if pw:
    if st.session_state.get("ok") is not True:
        entered = st.text_input("Password", type="password")
        if entered == pw:
            st.session_state["ok"] = True
            st.rerun()
        st.stop()

st.caption("Ask: 'best 2-5 odds slip today' or 'tomorrow picks'. Type 'check' to test connections.")

if "msgs" not in st.session_state:
    st.session_state.msgs = []

for m in st.session_state.msgs:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

prompt = st.chat_input("Ask for picks...")
if prompt:
    history = list(st.session_state.msgs)
    st.session_state.msgs.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Analysing matches..."):
            reply = engine.chat(prompt, history)
        st.markdown(reply)
    st.session_state.msgs.append({"role": "assistant", "content": reply})
