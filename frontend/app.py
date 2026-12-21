"""Streamlit entry point for AI Content Copilot."""

import sys
import uuid
from pathlib import Path

# Ensure project-root imports work across local and Docker execution.
_ROOT = Path(__file__).resolve().parent.parent

if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st

from frontend import styles
from frontend.auth import is_admin, logout, render_gate
from frontend.components import admin, chat, content, knowledge, profile


st.set_page_config(
    page_title="AI Content Copilot",
    page_icon="🤖",
    layout="wide",
)

styles.apply()
render_gate()

user = st.session_state.get("user") or {}

with st.sidebar:
    role_label = "🛡️ Admin" if is_admin() else "👤 User"

    st.markdown(
        f"### 👋 Welcome, **{user.get('username', 'user')}**"
    )

    st.caption(
        f"{role_label} · status: `{user.get('status', 'unknown')}`"
    )

    if st.button("🚪 Log out", use_container_width=True):
        logout()

    st.divider()

    st.markdown("### 💬 Chat Session")

    if not st.session_state.get("session_id"):
        st.session_state.session_id = f"chat_{uuid.uuid4().hex[:12]}"

    st.text_input(
        "Conversation ID",
        value=st.session_state.session_id,
        disabled=True,
    )

    if st.button("🔄 New Chat", use_container_width=True):
        st.session_state.session_id = f"chat_{uuid.uuid4().hex[:12]}"
        st.session_state.messages = []
        st.rerun()

    st.divider()

    st.caption(
        "Sessions expire after 30 minutes of inactivity "
        "for security."
    )


tab_specs = [
    ("💬 Chat", chat.render),
]

if is_admin():
    tab_specs.append(("📚 Knowledge Base", knowledge.render))

tab_specs.extend(
    [
        ("📝 Summarize", lambda: content.render("summarize")),
        ("🔍 Analyze", lambda: content.render("analyze")),
        ("💡 Ideas", lambda: content.render("ideas")),
        ("👤 Profile", profile.render),
    ]
)

if is_admin():
    tab_specs.append(("🛡️ Admin", admin.render))

tabs = st.tabs([title for title, _ in tab_specs])

for tab, (_, render_fn) in zip(tabs, tab_specs):
    with tab:
        render_fn()
