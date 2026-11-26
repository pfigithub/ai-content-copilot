"""Authentication flow: login, register, session guard, inactivity,
password reset (security question + admin approval).

Token storage: both access and refresh tokens live in
`st.session_state`, which is server-side. Nothing is written to a
cookie or to localStorage, so a browser inspector cannot read them.
"""

import time

import requests
import streamlit as st

try:
    from streamlit_autorefresh import st_autorefresh
except ImportError:
    # Auto-refresh is optional; if the package is missing, we fall
    # back to a manual "Check status" button.
    st_autorefresh = None

from frontend.config import (
    AUTH_LOGIN,
    AUTH_ME,
    AUTH_PASSWORD_RESET_ANSWER,
    AUTH_PASSWORD_RESET_CONFIRM,
    AUTH_PASSWORD_RESET_INITIATE,
    AUTH_PASSWORD_RESET_STATUS,
    AUTH_REGISTER,
    INACTIVITY_TIMEOUT_SECONDS,
    REQUEST_TIMEOUT,
)


_DEFAULTS = {
    "access_token": None,
    "refresh_token": None,
    "user": None,
    "session_id": None,
    "messages": [],
    "last_activity": None,
    # Password reset flow state
    "reset_request_id": None,
    "reset_question": None,
    "reset_status": None,
}


def _init_state() -> None:
    for key, value in _DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = (
                list(value) if isinstance(value, list) else value
            )


def is_authenticated() -> bool:
    return bool(st.session_state.get("access_token"))


def is_admin() -> bool:
    user = st.session_state.get("user") or {}
    return user.get("role") == "admin"


def logout(reason: str | None = None) -> None:
    """Revoke the refresh token server-side, clear local state, rerun."""
    refresh_token = st.session_state.get("refresh_token")
    if refresh_token:
        try:
            from frontend.config import AUTH_LOGOUT

            requests.post(
                AUTH_LOGOUT,
                json={"refresh_token": refresh_token},
                timeout=(2, 5),
            )
        except requests.RequestException:
            pass

    for key in list(_DEFAULTS.keys()):
        st.session_state.pop(key, None)
    if reason:
        st.session_state["_logout_reason"] = reason
    st.rerun()


def _touch() -> None:
    st.session_state.last_activity = time.time()


def _check_inactivity() -> None:
    last = st.session_state.get("last_activity")
    if last is None:
        _touch()
        return
    if time.time() - last > INACTIVITY_TIMEOUT_SECONDS:
        logout(reason="You were logged out after a period of inactivity.")


def _verify_token() -> None:
    """Confirm the session is valid via /auth/me."""
    from frontend.api_client import get as api_get

    response = api_get(AUTH_ME)

    if response.ok:
        st.session_state.user = response.json()
        return

    if response.status_code == 403:
        logout(reason="Your account is no longer active.")


# ------------------------------------------------------------------ #
# Login                                                              #
# ------------------------------------------------------------------ #


def _render_login() -> None:
    st.subheader("🔐 Login")

    with st.form("login_form"):
        username = st.text_input("Username", max_chars=64)
        password = st.text_input("Password", type="password", max_chars=128)
        submitted = st.form_submit_button("Log in", use_container_width=True)

    if not submitted:
        return

    if not username.strip() or not password:
        st.error("Username and password are required.")
        return

    try:
        response = requests.post(
            AUTH_LOGIN,
            json={"username": username.strip(), "password": password},
            timeout=REQUEST_TIMEOUT,
        )
    except requests.RequestException as exc:
        st.error(f"Connection error: {exc}")
        return

    if response.status_code == 200:
        data = response.json()
        st.session_state.access_token = data["access_token"]
        st.session_state.refresh_token = data.get("refresh_token")
        st.session_state.user = data.get("user")
        st.session_state.last_activity = time.time()
        st.session_state.pop("session_id", None)
        st.session_state.pop("messages", None)
        st.rerun()

    if response.status_code == 401:
        st.error("Invalid username or password.")
        return

    if response.status_code == 403:
        detail = response.json().get("detail", "").lower()
        if "pending" in detail:
            st.warning(
                "Your account is pending admin approval. "
                "Please check back later."
            )
        elif "suspend" in detail:
            st.error("Your account has been suspended.")
        else:
            st.error("Access denied.")
        return

    if response.status_code == 503:
        st.error("Authentication is not configured on the server.")
        return

    st.error(f"Unexpected error ({response.status_code}).")


# ------------------------------------------------------------------ #
# Register                                                           #
# ------------------------------------------------------------------ #


def _render_register() -> None:
    st.subheader("📝 Create Account")
    st.info(
        "After registering, an administrator must approve your account "
        "before you can log in."
    )

    with st.form("register_form"):
        username = st.text_input(
            "Username",
            max_chars=64,
            help="3-64 characters: letters, numbers, underscores.",
        )
        email = st.text_input(
            "Email",
            max_chars=255,
            help="Used by the administrator to contact you if needed.",
        )
        password = st.text_input(
            "Password",
            type="password",
            max_chars=128,
            help="At least 8 characters.",
        )
        confirm = st.text_input(
            "Confirm Password",
            type="password",
            max_chars=128,
        )

        st.markdown("---")
        st.markdown("**Password recovery**")
        st.caption(
            "If you forget your password, you must answer this question "
            "correctly. An administrator will then verify your identity "
            "and approve the reset. Choose a question only you can answer. "
            "The answer is case-insensitive and surrounding spaces are "
            "ignored."
        )

        security_question = st.text_input(
            "Security question",
            max_chars=200,
            help="10-200 characters. Example: 'What was my first pet name?'",
        )
        security_answer = st.text_input(
            "Security answer",
            max_chars=200,
            help="4-200 characters. Case-insensitive.",
        )

        submitted = st.form_submit_button(
            "Create account", use_container_width=True
        )

    if not submitted:
        return

    if not username.strip():
        st.error("Username is required.")
        return

    if not email.strip():
        st.error("Email is required.")
        return

    if len(password) < 8:
        st.error("Password must be at least 8 characters.")
        return

    if password != confirm:
        st.error("Passwords do not match.")
        return

    question_clean = security_question.strip()
    answer_clean = security_answer.strip()

    if not question_clean:
        st.error("Security question is required.")
        return
    if len(question_clean) < 10:
        st.error("Security question must be at least 10 characters.")
        return

    if not answer_clean:
        st.error("Security answer is required.")
        return
    if len(answer_clean) < 4:
        st.error("Security answer must be at least 4 characters.")
        return

    try:
        response = requests.post(
            AUTH_REGISTER,
            json={
                "username": username.strip(),
                "email": email.strip(),
                "password": password,
                "security_question": question_clean,
                "security_answer": answer_clean,
            },
            timeout=REQUEST_TIMEOUT,
        )
    except requests.RequestException as exc:
        st.error(f"Connection error: {exc}")
        return

    if response.status_code == 201:
        st.success(
            "Account created. An administrator must approve it before "
            "you can log in."
        )
        return

    if response.status_code == 409:
        st.error("That username or email is already registered.")
        return

    if response.status_code == 422:
        st.error("Invalid input. Check the username, email, and password rules.")
        return

    st.error(f"Unexpected error ({response.status_code}).")


# ------------------------------------------------------------------ #
# Forgot password (security question + admin approval)              #
# ------------------------------------------------------------------ #


def _clear_reset_state() -> None:
    """Clear all password reset session keys."""
    for key in ("reset_request_id", "reset_question", "reset_status"):
        st.session_state.pop(key, None)


def _render_forgot_password() -> None:
    """Three-step reset flow with admin approval.

    Step 1: username -> request_id + security_question
    Step 2: answer -> status: pending_approval
    Step 3: poll status; when approved, set a new password.
    """
    st.subheader("🔑 Forgot Password")

    # Show the success message from a previous confirm (survives rerun).
    if st.session_state.pop("_password_reset_success", False):
        st.success(
            "Password changed. Please switch to the **Login** tab and "
            "sign in with your new password."
        )
        return

    status = st.session_state.get("reset_status")

    if not st.session_state.get("reset_request_id"):
        _render_reset_step1()
    elif status == "pending_question":
        _render_reset_step2()
    elif status == "pending_approval":
        _render_reset_step3_waiting()
    elif status == "approved":
        _render_reset_step4_set_password()
    elif status in ("rejected", "expired", "consumed"):
        st.error(f"Your reset request status: **{status}**.")
        if st.button("Start over", use_container_width=True):
            _clear_reset_state()
            st.rerun()
    else:
        _render_reset_step1()


def _render_reset_step1() -> None:
    st.markdown("**Step 1 — Enter your username**")
    st.caption("We'll show your security question next.")

    with st.form("reset_step1_form"):
        username = st.text_input("Username", max_chars=64)
        submit = st.form_submit_button("Continue", use_container_width=True)

    if not submit:
        return

    if not username.strip():
        st.error("Username is required.")
        return

    try:
        response = requests.post(
            AUTH_PASSWORD_RESET_INITIATE,
            json={"username": username.strip()},
            timeout=REQUEST_TIMEOUT,
        )
    except requests.RequestException as exc:
        st.error(f"Connection error: {exc}")
        return

    if response.status_code == 200:
        data = response.json()
        st.session_state.reset_request_id = data["request_id"]
        st.session_state.reset_question = data["security_question"]
        st.session_state.reset_status = "pending_question"
        st.rerun()

    if response.status_code == 404:
        st.error("No active account with that username.")
        return

    if response.status_code == 429:
        detail = response.json().get(
            "detail", "Too many attempts. Try again later."
        )
        st.error(detail)
        return

    if response.status_code == 400:
        detail = response.json().get(
            "detail", "Cannot reset this account."
        )
        st.error(detail)
        return

    st.error(f"Unexpected error ({response.status_code}).")


def _render_reset_step2() -> None:
    st.markdown("**Step 2 — Answer your security question**")
    st.info(f"**Question:** {st.session_state.reset_question}")
    st.caption(
        "The answer is case-insensitive. You have 3 attempts before "
        "the account is temporarily locked."
    )

    with st.form("reset_step2_form"):
        answer = st.text_input("Your answer", max_chars=200)
        submit = st.form_submit_button(
            "Submit answer", use_container_width=True
        )

    if not submit:
        return

    if not answer.strip():
        st.error("Answer is required.")
        return

    try:
        response = requests.post(
            AUTH_PASSWORD_RESET_ANSWER,
            json={
                "request_id": st.session_state.reset_request_id,
                "answer": answer,
            },
            timeout=REQUEST_TIMEOUT,
        )
    except requests.RequestException as exc:
        st.error(f"Connection error: {exc}")
        return

    if response.status_code == 200:
        st.session_state.reset_status = "pending_approval"
        st.rerun()

    if response.status_code == 401:
        detail = response.json().get("detail", "Incorrect answer.")
        st.error(detail)
        return

    if response.status_code == 429:
        st.error(
            "Too many failed attempts. Your account is now locked for a "
            "period. Contact the administrator if you need help."
        )
        _clear_reset_state()
        return

    if response.status_code in (400, 404):
        st.error("Reset request is no longer valid. Please start over.")
        _clear_reset_state()
        return

    st.error(f"Unexpected error ({response.status_code}).")


def _render_reset_step3_waiting() -> None:
    st.markdown("**Step 3 — Waiting for admin approval**")
    st.success("✅ Your answer was correct.")

    if st_autorefresh is not None:
        # Auto-poll every 5 seconds. When the admin approves, the next
        # poll sets reset_status="approved", the rerun triggers the
        # state machine, and step 4 renders automatically.
        st_autorefresh(interval=5000, key="reset_poll")
        _refresh_reset_status(silent=True)

        st.info(
            "An administrator has been notified and will review your "
            "request. This page refreshes automatically every 5 seconds."
        )
    else:
        st.info(
            "An administrator has been notified and will review your "
            "request. When they tell you it is approved, click "
            "**Check status**."
        )
        if st.button("🔄 Check status", use_container_width=True):
            _refresh_reset_status(silent=False)
            st.rerun()

    if st.button("Cancel request", use_container_width=True):
        _clear_reset_state()
        st.rerun()


def _refresh_reset_status(silent: bool = False) -> None:
    """Fetch current status from backend and update session_state.

    When `silent=True` (used by auto-poll), errors are not shown to the
    user to avoid spamming the UI every 5 seconds.
    """
    request_id = st.session_state.get("reset_request_id")
    if not request_id:
        return

    try:
        response = requests.get(
            f"{AUTH_PASSWORD_RESET_STATUS}/{request_id}",
            timeout=REQUEST_TIMEOUT,
        )
    except requests.RequestException as exc:
        if not silent:
            st.error(f"Connection error: {exc}")
        return

    if response.status_code == 200:
        st.session_state.reset_status = response.json()["status"]
        return

    if response.status_code == 404:
        st.session_state.reset_status = "expired"
        return

    if not silent:
        st.error(f"Unexpected error ({response.status_code}).")


def _render_reset_step4_set_password() -> None:
    st.markdown("**Step 4 — Set a new password**")
    st.success("✅ Your request has been approved by the administrator.")

    with st.form("reset_step4_form"):
        new_password = st.text_input(
            "New password",
            type="password",
            max_chars=128,
            help="At least 8 characters.",
        )
        confirm = st.text_input(
            "Confirm new password",
            type="password",
            max_chars=128,
        )
        submit = st.form_submit_button(
            "Set new password", use_container_width=True
        )

    if not submit:
        return

    if len(new_password) < 8:
        st.error("Password must be at least 8 characters.")
        return
    if new_password != confirm:
        st.error("Passwords do not match.")
        return

    try:
        response = requests.post(
            AUTH_PASSWORD_RESET_CONFIRM,
            json={
                "request_id": st.session_state.reset_request_id,
                "new_password": new_password,
            },
            timeout=REQUEST_TIMEOUT,
        )
    except requests.RequestException as exc:
        st.error(f"Connection error: {exc}")
        return

    if response.status_code == 204:
        _clear_reset_state()
        st.session_state["_password_reset_success"] = True
        st.rerun()

    if response.status_code == 422:
        detail = response.json().get("detail", "Invalid password.")
        st.error(detail)
        return

    if response.status_code == 400:
        st.error("Request expired or invalid. Please start over.")
        _clear_reset_state()
        st.rerun()

    st.error(f"Unexpected error ({response.status_code}).")


# ------------------------------------------------------------------ #
# Auth gate                                                          #
# ------------------------------------------------------------------ #


def render_gate() -> None:
    """Enforce auth and inactivity, else render login. Calls st.stop()."""
    _init_state()

    reason = st.session_state.pop("_logout_reason", None)
    if reason:
        st.info(reason)

    if is_authenticated():
        _check_inactivity()
        if is_authenticated():
            _verify_token()
        if is_authenticated():
            _touch()

    if is_authenticated():
        return

    st.title("🤖 AI Content Copilot")
    st.caption("A private, local-first AI research assistant.")

    tab_login, tab_register, tab_forgot = st.tabs([
        "🔐 Login",
        "📝 Create Account",
        "🔑 Forgot Password",
    ])
    with tab_login:
        _render_login()
    with tab_register:
        _render_register()
    with tab_forgot:
        _render_forgot_password()

    st.stop()