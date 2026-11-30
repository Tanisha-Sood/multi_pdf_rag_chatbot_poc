"""Thin HTTP client the Streamlit UI uses to talk to the FastAPI backend."""

import json
from urllib.parse import quote

import httpx

LONG_TIMEOUT = httpx.Timeout(300.0, connect=10.0)


class ApiError(Exception):
    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code


def _raise_for_status(response: httpx.Response) -> None:
    if response.is_success:
        return
    try:
        detail = response.json().get("detail", response.text)
    except ValueError:
        detail = response.text
    if isinstance(detail, list):  # FastAPI validation errors
        detail = "; ".join(item.get("msg", str(item)) for item in detail)
    raise ApiError(response.status_code, str(detail))


class ApiClient:
    def __init__(self, base_url: str, token: str | None = None):
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        self._http = httpx.Client(base_url=base_url, headers=headers, timeout=LONG_TIMEOUT)

    def _request(self, method: str, path: str, **kwargs):
        try:
            response = self._http.request(method, path, **kwargs)
        except httpx.ConnectError as error:
            raise ApiError(503, f"Cannot reach the API at {self._http.base_url}. Is it running?") from error
        _raise_for_status(response)
        return response.json() if response.content else None

    # auth
    def register(self, email: str, password: str) -> dict:
        return self._request("POST", "/auth/register", json={"email": email, "password": password})

    def login(self, email: str, password: str) -> str:
        data = self._request("POST", "/auth/token", data={"username": email, "password": password})
        return data["access_token"]

    def me(self) -> dict:
        return self._request("GET", "/auth/me")

    # documents
    def list_documents(self) -> list[dict]:
        return self._request("GET", "/documents")

    def upload(self, filename: str, data: bytes) -> dict:
        return self._request("POST", "/documents", files={"file": (filename, data, "application/pdf")})

    def reindex(self) -> list[dict]:
        return self._request("POST", "/documents/reindex")

    def delete(self, filename: str) -> dict:
        return self._request("DELETE", f"/documents/{quote(filename, safe='')}")

    # features
    def chat(self, question: str, filename: str | None, session_id: str | None) -> dict:
        payload = {"question": question, "filename": filename, "session_id": session_id}
        return self._request("POST", "/chat", json=payload)

    def chat_stream(self, question: str, filename: str | None, session_id: str | None):
        """Yield server-sent events from /chat/stream as dicts."""
        payload = {"question": question, "filename": filename, "session_id": session_id}
        try:
            with self._http.stream("POST", "/chat/stream", json=payload) as response:
                if not response.is_success:
                    response.read()
                    _raise_for_status(response)
                for line in response.iter_lines():
                    if line.startswith("data: "):
                        yield json.loads(line[len("data: "):])
        except httpx.ConnectError as error:
            raise ApiError(503, f"Cannot reach the API at {self._http.base_url}. Is it running?") from error

    def list_sessions(self) -> list[dict]:
        return self._request("GET", "/chat/sessions")

    def get_messages(self, session_id: str) -> list[dict]:
        return self._request("GET", f"/chat/sessions/{session_id}/messages")

    def delete_session(self, session_id: str) -> None:
        self._request("DELETE", f"/chat/sessions/{session_id}")

    def usage(self, days: int = 30) -> dict:
        return self._request("GET", "/usage/me", params={"days": days})

    def summarize(self, filenames: list[str]) -> dict[str, str]:
        return self._request("POST", "/summarize", json={"filenames": filenames})["summaries"]

    def compare(self, filename_1: str, filename_2: str) -> dict:
        return self._request("POST", "/compare", json={"filenames": [filename_1, filename_2]})
