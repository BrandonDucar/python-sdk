"""Contain outbound messages that fail to serialize instead of killing the transport.

A message can pass validation yet refuse to serialize: a `str` field holding a
lone surrogate (e.g. text decoded from a non-UTF-8 filename) makes pydantic's
JSON serializer raise. Uncaught, that exception kills the transport's writer
task, and the session hangs or dies with it. Writers therefore serialize
through here and answer a failed message instead of propagating the failure.
"""

import logging

from mcp_types import INTERNAL_ERROR, ErrorData, JSONRPCError, JSONRPCMessage, JSONRPCNotification
from pydantic_core import PydanticSerializationError

logger = logging.getLogger(__name__)


def serialize_message(message: JSONRPCMessage) -> str | None:
    """The message as one JSON document, or None if it cannot be serialized."""
    try:
        return message.model_dump_json(by_alias=True, exclude_unset=True)
    except (PydanticSerializationError, UnicodeEncodeError):
        logger.exception("Outbound message could not be serialized; it was not sent")
        return None


def serialization_error_reply(message: JSONRPCMessage) -> JSONRPCError | None:
    """The internal-error reply standing in for a message that cannot be serialized.

    None for a notification, which has no caller waiting on it and is simply
    dropped. For a response or an error, the reply replaces the message on the
    wire so the peer's wait resolves. For a request, the reply belongs on the
    local read stream, resolving the sender's wait as if the peer had answered
    with an error. The reply is fixed ASCII text, so it always serializes.
    """
    if isinstance(message, JSONRPCNotification):
        return None
    return JSONRPCError(
        jsonrpc="2.0",
        id=message.id,
        error=ErrorData(code=INTERNAL_ERROR, message="Outbound message could not be serialized"),
    )
