from __future__ import annotations

import hashlib
import json
import collections

from inspect_ai.tool import ToolInfo
import jsonpath_ng
import tiktoken
import pygtrie
from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageTool,
    ChatMessageUser,
    ContentReasoning,
)
from inspect_ai.util import StoreModel
from pydantic import Field, BaseModel


_REFERENCE_TOKENIZER = tiktoken.get_encoding("o200k_base")


class TrieUsageTracker(StoreModel):
    # Maps models to tries
    # Each trie maps a tuple[str] for message hashes to the number of API-reported input tokens for that request.
    tries: dict[str, pygtrie.Trie] = Field(
        default_factory=lambda: collections.defaultdict(pygtrie.Trie)
    )
    # Used to track the number of tokens in reasoning content that has been redacted
    # Maps message_id -> number of tokens in redacted reasoning content
    num_redacted_reasoning_tokens_in_message: dict[str, int] = Field(
        default_factory=dict
    )

    def insert_model_input(
        self,
        model: str,
        input_messages: list[ChatMessage],
        tools: list[ToolInfo],
        num_tokens: int,
    ) -> None:
        message_hashes = self._get_message_hashes(input_messages, tools)

        self.tries[model][message_hashes] = num_tokens

    def get_num_cached_tokens(
        self,
        model: str,
        input_messages: list[ChatMessage],
        tools: list[ToolInfo],
        num_tokens: int,
    ) -> int:
        message_hashes = self._get_message_hashes(input_messages, tools)

        # trie stores lists of hashes that have been sent to the api before
        len_longest_prefix = self._len_longest_prefix(message_hashes, model)

        if message_hashes[:len_longest_prefix] in self.tries[model]:
            # If we already recorded this prefix, then return the recorded number of tokens
            return self.tries[model][message_hashes[:len_longest_prefix]]

        else:
            # Otherwise, estimate the number of cached tokens using a heuristic
            token_counts = [
                self._estimate_message_num_tokens(m) for m in input_messages
            ]
            frac_cached = sum(token_counts[:len_longest_prefix]) / sum(token_counts)

            return int(frac_cached * num_tokens)

    def _get_message_hashes(
        self, messages: list[ChatMessage], tools: list[ToolInfo]
    ) -> tuple[str]:
        message_hashes = tuple(hash_chat_message(m) for m in messages)
        if len(tools) > 0:
            tool_dicts = [tool.model_dump() for tool in tools]
            tool_first_message_hash: str = hashlib.sha256(
                (json.dumps(tool_dicts, sort_keys=True) + message_hashes[0]).encode()
            ).hexdigest()

            # Using different tools typically invalidates the whole conversation,
            # so we use the tool hash to modify the hash of the first message
            message_hashes = (tool_first_message_hash,) + message_hashes[1:]

        return message_hashes

    def _len_longest_prefix(self, key: tuple[int], model: str) -> int:
        trie = self.tries[model]

        # Find longest prefix using binary search
        # XXX: We really shouldn't have to do this if pygtrie was a proper trie library...
        lo, hi = 0, len(key)
        while lo < hi:
            mid = (lo + hi + 1) // 2

            if trie.has_node(key[:mid]) > 0:
                # has_node is greater than zero if key[:mid] is a prefix of any node in the trie,
                # even if it is not a node itself.
                lo = mid
            else:
                hi = mid - 1

        return lo

    def _estimate_message_num_tokens(self, message: ChatMessage) -> int:
        """
        Returns the estimated number of tokens in message.

        WARNING: The returned value should only be used to compare the *relative* sizes of messages,
                since we do not do proper chat-template rendering of the message.

        Estimates are computed using the OpenAI o200k_base tokenizer (GPT-5 tokenizer).
        """
        content_blocks = message.content if isinstance(message.content, list) else []
        if any(
            isinstance(content, ContentReasoning) and content.redacted
            for content in content_blocks
        ):
            assert all(
                not isinstance(content, ContentReasoning) or content.redacted
                for content in content_blocks
            ), (
                "Functionality to handle mixed redacted and non-redacted reasoning blocks is not implemented"
            )
            redacted_reasoning_tokens = (
                self.num_redacted_reasoning_tokens_in_message.get(message.id)
            )
            assert redacted_reasoning_tokens is not None, (
                "Redacted reasoning length should be tracked if redacted reasoning content is present"
            )
            # Filter out reasoning content blocks
            message = message.model_copy(
                update=dict(
                    content=[
                        c
                        for c in content_blocks
                        if not (isinstance(c, ContentReasoning) and c.redacted)
                    ]
                )
            )
        else:
            redacted_reasoning_tokens = 0

        json_str = _json_str_of_chat_message(message)
        return len(_REFERENCE_TOKENIZER.encode(json_str)) + redacted_reasoning_tokens


def _json_str_of_chat_message(message: ChatMessage) -> str:
    supported_types = set(
        [ChatMessageSystem, ChatMessageUser, ChatMessageAssistant, ChatMessageTool]
    )
    assert type(message) in supported_types, (
        f"Unsupported message type: {type(message)}"
    )

    message_dict = message.model_dump()

    # Extract reasoning content if it exists

    # Note: we exclude ["tool_calls[*].parse_error"] because we don't think it is shown to the model.
    keys_to_include = [
        "content[*].text",
        "content[*].citations",
        "content[*].reasoning",
        "content[*].image",
        "content[*].audio",
        "content[*].video",
        "content[*].data",
        "content[*].tool_type",
        "content[*].name",
        "content[*].context",
        "content[*].arguments",
        "content[*].result",
        "content[*].error",
        "role",
        # Used by ChatMessageAssistant
        "tool_calls[*].function",
        "tool_calls[*].arguments",
        "tool_calls[*].id",
        # Used by ChatMessageTool
        "error.type",
        "error.message",
        "function",
    ]

    values = []
    for key in keys_to_include:
        results = jsonpath_ng.parse(key).find(message_dict)
        values.extend([match.value for match in results])

    # If content is a string, include it directly, because I don't know of a way to extract it using jsonpath_ng without extracting the whole object if it's a list.
    if isinstance(message.content, str):
        values.append(message.content)
    # Remove null values
    values = [
        v for v in values if v is not None and not (isinstance(v, list) and len(v) == 0)
    ]

    # This is deterministic (https://stackoverflow.com/a/22003440).
    return json.dumps(
        values,
        sort_keys=True,
        indent=None,  # No newlines to
    )


def hash_chat_message(message: ChatMessage) -> str:
    """Returns a sha256 hash of the message object."""
    json_str = _json_str_of_chat_message(message)

    # We use sha256 to get stable hashes which makes hashes reproducible across runs.
    # This makes things easier to debug.
    return hashlib.sha256(json_str.encode()).hexdigest()


class PerfectCacheUsage(BaseModel):
    """Usage if the cache were perfect."""

    cache_read_tokens: int = Field(default=0)
    cache_write_tokens: int = Field(default=0)
    output_tokens: int = Field(default=0)

    def __add__(self, other: PerfectCacheUsage) -> PerfectCacheUsage:
        return PerfectCacheUsage(
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
        )


class MultiModelPerfectCacheUsage(StoreModel):
    """Multi-model variant of PerfectCacheUsage."""

    model_usages: dict[str, PerfectCacheUsage] = Field(
        default_factory=lambda: collections.defaultdict(PerfectCacheUsage)
    )
