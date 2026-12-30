"""Azure AI Search error classification for retry policies."""

from azure.core.exceptions import (
    HttpResponseError,
    ServiceRequestError,
    ServiceResponseError,
)


def is_transient_search_error(error: Exception) -> bool:
    """Limit retries to transport failures and transient HTTP responses."""
    return isinstance(
        error,
        (ServiceRequestError, ServiceResponseError, TimeoutError, ConnectionError),
    ) or (
        isinstance(error, HttpResponseError)
        and error.status_code in {408, 429, 500, 502, 503, 504}
    )
