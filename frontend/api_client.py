"""Small HTTP adapter for the Streamlit frontend. No retrieval occurs here."""
import os
import httpx


class ApiError(RuntimeError):
    """User-facing API failure."""


class RagClient:
    def __init__(self, base_url=None, http=None):
        self.base_url = (base_url or os.getenv("API_URL", "http://localhost:8000")).rstrip("/")
        self.http = http if http is not None else httpx

    def _request(self, method, path, timeout, *, allow_degraded=False, **kwargs):
        try:
            response = self.http.request(method, self.base_url + path, timeout=timeout, **kwargs)
        except httpx.TimeoutException as exc:
            raise ApiError("The API took too long. Check service logs and try again.") from exc
        except httpx.RequestError as exc:
            raise ApiError("Cannot reach the backend. Check Docker Compose and refresh status.") from exc
        try:
            data = response.json()
        except ValueError as exc:
            raise ApiError(f"The API returned an invalid response (HTTP {response.status_code}).") from exc
        if not isinstance(data, dict):
            raise ApiError("Unexpected API response format.")
        if response.is_success or (allow_degraded and response.status_code == 503 and "status" in data):
            return data
        detail = data.get("detail")
        message = detail if isinstance(detail, str) else "Check the request and service status."
        raise ApiError(f"HTTP {response.status_code}: {message}")

    def health(self):
        return self._request("GET", "/health", 15, allow_degraded=True)

    def stats(self):
        return self._request("GET", "/stats", 15)

    def ingest(self):
        return self._request("POST", "/ingest", 600)

    def ask(self, question):
        question = question.strip()
        if not question or len(question) > 1000:
            raise ApiError("Enter a question between 1 and 1,000 characters.")
        # Omit optional parameters to use the centralized backend settings.
        data = self._request("POST", "/ask", 300, json={"question": question})
        if not isinstance(data.get("answer"), str) or not isinstance(data.get("sources"), list):
            raise ApiError("The backend returned an incomplete answer.")
        return data
