"""Admin panel: manage user accounts and password reset requests."""

import streamlit as st

try:
    from streamlit_autorefresh import st_autorefresh
except ImportError:
    # If the package is missing, the admin panel falls back to a
    # manual "Refresh" button only.
    st_autorefresh = None

from frontend.api_client import delete, get, post, show_error
from frontend.config import AUTH_ADMIN_PASSWORD_RESETS, AUTH_ADMIN_USERS


def _fetch_users(status: str) -> list[dict]:
    response = get(AUTH_ADMIN_USERS, params={"status_filter": status})
    if not response.ok:
        show_error(response)
        return []
    return response.json()


def _render_section(
    status: str,
    action_label: str,
    action_path: str,
    empty_msg: str,
    show_delete: bool = False,
) -> None:
    users = _fetch_users(status)

    if not users:
        st.info(empty_msg)
        return

    for user in users:
        col1, col2, col3 = st.columns([4, 1, 1])

        with col1:
            st.markdown(
                f"**{user['username']}** · `{user['role']}` · "
                f"status: `{user['status']}` · id: `{user['id'][:8]}…`"
            )

        with col2:
            if st.button(
                action_label,
                key=f"{status}_{user['id']}_{action_label}",
                use_container_width=True,
            ):
                resp = post(f"{AUTH_ADMIN_USERS}/{user['id']}/{action_path}")
                if resp.ok:
                    st.success(f"{action_label} succeeded.")
                    st.rerun()
                else:
                    show_error(resp)

        with col3:
            if show_delete and st.button(
                "Delete",
                key=f"{status}_{user['id']}_delete",
                use_container_width=True,
            ):
                resp = delete(f"{AUTH_ADMIN_USERS}/{user['id']}")
                if resp.status_code == 204:
                    st.success("User deleted.")
                    st.rerun()
                else:
                    show_error(resp)


def _render_password_resets() -> None:
    st.markdown("#### 🔑 Password Reset Requests")
    st.caption(
        "Users who answered their security question correctly appear here. "
        "Before approving, verify the user's identity through a separate "
        "channel (phone, direct message, etc.)."
    )

    response = get(
        AUTH_ADMIN_PASSWORD_RESETS,
        params={"status_filter": "pending_approval"},
    )
    if not response.ok:
        show_error(response)
        return

    requests_list = response.json()

    if not requests_list:
        st.info("No pending password reset requests.")
        return

    for req in requests_list:
        col1, col2, col3 = st.columns([4, 1, 1])

        with col1:
            created = req.get("created_at", "")[:16].replace("T", " ")
            st.markdown(
                f"**{req['username']}** · `{req['email']}` · "
                f"attempts: `{req['attempts']}` · "
                f"created: `{created}`"
            )

        with col2:
            if st.button(
                "Approve",
                key=f"reset_approve_{req['request_id']}",
                use_container_width=True,
            ):
                resp = post(
                    f"{AUTH_ADMIN_PASSWORD_RESETS}/"
                    f"{req['request_id']}/approve"
                )
                if resp.status_code == 204:
                    st.success("Approved.")
                    st.rerun()
                else:
                    show_error(resp)

        with col3:
            if st.button(
                "Reject",
                key=f"reset_reject_{req['request_id']}",
                use_container_width=True,
            ):
                resp = post(
                    f"{AUTH_ADMIN_PASSWORD_RESETS}/"
                    f"{req['request_id']}/reject"
                )
                if resp.status_code == 204:
                    st.success("Rejected.")
                    st.rerun()
                else:
                    show_error(resp)


def render() -> None:
    st.markdown("#### 🛡️ User Management")

    # Auto-refresh the admin panel every 10 seconds so new pending
    # users and password reset requests appear without requiring a
    # browser refresh (which would lose the entire session).
    # if st_autorefresh is not None:
        # st_autorefresh(interval=10000, key="admin_panel_poll")

    if st.button("🔄 Refresh now", key="admin_manual_refresh",
                 use_container_width=False):
        st.rerun()

    st.caption(
        "Approve new accounts, suspend active users, delete accounts, "
        "or handle password reset requests."
    )

    tab_pending, tab_active, tab_suspended, tab_resets = st.tabs(
        ["⏳ Pending", "✅ Active", "⛔ Suspended", "🔑 Password Resets"]
    )

    with tab_pending:
        _render_section(
            status="pending",
            action_label="Approve",
            action_path="approve",
            empty_msg="No accounts awaiting approval.",
        )

    with tab_active:
        _render_section(
            status="active",
            action_label="Suspend",
            action_path="suspend",
            empty_msg="No active users.",
        )

    with tab_suspended:
        _render_section(
            status="suspended",
            action_label="Reactivate",
            action_path="approve",
            empty_msg="No suspended users.",
            show_delete=True,
        )

    with tab_resets:
        _render_password_resets()