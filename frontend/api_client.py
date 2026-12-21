"""Centralised HTTP client with automatic token refresh."""

from typing import Any

import requests
import streamlit as st

from frontend.config import AUTH_REFRESH, REQUEST_TIMEOUT


class _FailedResponse:
    """Synthetic response used when the network call itself failed.

    Why a class instance instead of a closure: Python discards the
    `except ... as exc` variable at the end of the except block, so a
    closure over `exc` would raise NameError. Passing the message
    explicitly through `__init__` sidesteps that.

    Exposes `.ok`, `.status_code`, `.text`, and `.json()` so that all
    callers that only inspect those attributes behave consistently
    with real requests.Response objects.
    """

    ok = False
    status_code = 0

    def __init__(self, message: str) -> None:
        self.text = message
        self._message = message

    def json(self) -> dict:
        return {"detail": self._message}


def _auth_headers() -> dict[str, str]:
    token = st.session_state.get("access_token")
    return {"Authorization": f"Bearer {token}"} if token else {}


def _trigger_logout(reason: str) -> None:
    from frontend.auth import logout

    logout(reason=reason)


def _try_refresh() -> bool:
    refresh_token = st.session_state.get("refresh_token")
    if not refresh_token:
        return False

    try:
        response = requests.post(
            AUTH_REFRESH,
            json={"refresh_token": refresh_token},
            timeout=REQUEST_TIMEOUT,
        )
    except requests.RequestException:
        return False

    if not response.ok:
        return False

    data = response.json()
    st.session_state.access_token = data["access_token"]
    st.session_state.refresh_token = data["refresh_token"]
    if data.get("user"):
        st.session_state.user = data["user"]
    return True


def show_error(response: requests.Response) -> None:
    """Display a user-friendly error without exposing credentials."""
    try:
        detail = response.json().get("detail", response.text)
    except ValueError:
        detail = response.text

    if response.status_code == 0:
        # Network failure (connect refused, read timeout, DNS error).
        st.error(
            f"Connection error: {detail}. "
            "The server may be slow or unreachable. Please try again."
        )
    elif response.status_code == 400:
        st.error(f"Invalid request: {detail}")
    elif response.status_code == 403:
        st.error(f"Access denied: {detail}")
    elif response.status_code == 404:
        st.error("The requested resource was not found.")
    elif response.status_code == 422:
        st.error(f"Validation error: {detail}")
    elif response.status_code == 502:
        st.error(f"Upstream service error: {detail}")
    elif response.status_code == 503:
        st.error("The service is temporarily unavailable.")
    else:
        st.error(f"API error ({response.status_code}): {detail}")


def _raw_request(
    method: str,
    url: str,
    extra_headers: dict[str, str],
    **kwargs: Any,
) -> requests.Response:
    """Execute a single HTTP request with the current access token.

    `timeout` may be overridden per-call (e.g. chat uses a longer read
    timeout because Ollama can take minutes). Otherwise the default
    REQUEST_TIMEOUT applies.
    """
    headers = dict(extra_headers)
    headers.update(_auth_headers())
    kwargs.setdefault("timeout", REQUEST_TIMEOUT)
    return requests.request(method, url, headers=headers, **kwargs)


def request(method: str, url: str, **kwargs: Any) -> requests.Response:
    """Authenticated request with one-shot auto-refresh on 401."""
    extra_headers = dict(kwargs.pop("headers", {}))

    try:
        response = _raw_request(method, url, extra_headers, **kwargs)
    except requests.RequestException as exc:
        return _FailedResponse(str(exc))

    if response.status_code == 401 and st.session_state.get("refresh_token"):
        if _try_refresh():
            try:
                response = _raw_request(method, url, extra_headers, **kwargs)
            except requests.RequestException as exc:
                return _FailedResponse(str(exc))

    if response.status_code == 401 and st.session_state.get("access_token"):
        _trigger_logout("Your session has expired. Please log in again.")

    return response


def get(url: str, **kwargs: Any) -> requests.Response:
    return request("GET", url, **kwargs)


def post(url: str, **kwargs: Any) -> requests.Response:
    return request("POST", url, **kwargs)


def delete(url: str, **kwargs: Any) -> requests.Response:
    return request("DELETE", url, **kwargs)