class RagError(Exception):
    """Base class for errors that are safe to show to API clients."""


class ValidationError(RagError):
    """The caller sent something we refuse to process."""


class PayloadTooLargeError(ValidationError):
    pass


class NotFoundError(RagError):
    pass


class ConfigError(RagError):
    pass


class LLMError(RagError):
    """A model provider call failed. The message never contains credentials."""

    def __init__(self, message: str, *, status: int | None = None, retryable: bool = False):
        super().__init__(message)
        self.status = status
        self.retryable = retryable
