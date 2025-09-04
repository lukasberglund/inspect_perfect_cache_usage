import itertools
from inspect_ai.hooks import Hooks, ModelUsageData, hooks
from inspect_ai.log import ModelEvent, transcript
from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageTool,
    ChatMessageUser,
    ModelOutput,
)
from inspect_ai.tool import ToolCall
from inspect_ai.util import store
from inspect_ai.util import StoreModel
import tiktoken
import datrie

# Encoding used by gpt-5
tokenizer = tiktoken.get_encoding("o200k_base")

# Hard-coded valid Unicode ranges (excluding surrogates and non-characters)
VALID_UNICODE_RANGES = [
    # Basic Multilingual Plane (BMP) - before surrogates
    ("\u0020", "\ud7ff"),  # 55,296 characters
    # Basic Multilingual Plane (BMP) - after surrogates
    ("\ue000", "\ufffd"),  # 8,190 characters (excludes U+FFFE, U+FFFF non-characters)
    # # Supplementary Multilingual Plane (SMP)
    ("\U00010000", "\U0001fffd"),  # 65,534 characters (excludes U+1FFFE, U+1FFFF)
    # Supplementary Ideographic Plane (SIP)
    ("\U00020000", "\U0002fffd"),  # 65,534 characters (excludes U+2FFFE, U+2FFFF)
    # Tertiary Ideographic Plane (TIP)
    ("\U00030000", "\U0003fffd"),  # 65,534 characters (excludes U+3FFFE, U+3FFFF)
]
# RANGE =

# Total valid characters: 1,111,998 out of 1,114,112 possible codepoints
# Excluded: 2,048 surrogates + 66 non-characters = 2,114 invalid codepoints


def _int_to_chr(num, valid_ranges=VALID_UNICODE_RANGES):
    """
    Convert an integer to a Unicode character using specified valid ranges.

    Args:
        num: Integer to convert (0 to total_valid_chars - 1)
        valid_ranges: List of tuples (start_char, end_char) defining valid Unicode ranges
                     e.g. [('A', 'Z'), ('a', 'z'), ('0', '9')]

    Returns:
        Single Unicode character from the valid ranges

    Raises:
        AssertionError: If num is out of range or ranges are invalid
        ValueError: If range tuples are malformed
    """
    # Validate and convert ranges to codepoint tuples
    codepoint_ranges = []
    total_chars = 0

    for i, range_tuple in enumerate(valid_ranges):
        if len(range_tuple) != 2:
            raise ValueError(f"Range {i} must be a tuple of (start_char, end_char)")

        start_char, end_char = range_tuple
        start_cp = ord(start_char)
        end_cp = ord(end_char)

        if start_cp > end_cp:
            raise ValueError(
                f"Range {i}: start '{start_char}' (U+{start_cp:04X}) > end '{end_char}' (U+{end_cp:04X})"
            )

        range_size = end_cp - start_cp + 1
        codepoint_ranges.append((start_cp, end_cp, range_size))
        total_chars += range_size

    # Validate input number
    assert 0 <= num < total_chars, f"Integer {num} out of range (0-{total_chars - 1})"

    # Find which range the number falls into
    current_offset = 0
    for start_cp, end_cp, range_size in codepoint_ranges:
        if num < current_offset + range_size:
            # Found the correct range
            position_in_range = num - current_offset
            return chr(start_cp + position_in_range)
        current_offset += range_size


def _get_trie_key(tokenized_input: list[int]) -> str:
    # datrie only supports unicode characters, so we convert each integer token to unicode
    return "".join(_int_to_chr(t) for t in tokenized_input)


class ModelCacheTries(StoreModel):
    tries: dict[str, datrie.Trie] = {}

    def insert_model_input(self, tokenized_input: list[int], model: str) -> None:
        if model not in self.tries:
            self.tries[model] = datrie.Trie(ranges=VALID_UNICODE_RANGES)

        trie = self.tries[model]
        key = _get_trie_key(tokenized_input)
        trie[key] = True

    def get_fraction_of_input_cached(
        self, tokenized_input: list[int], model: str
    ) -> float:
        assert len(tokenized_input) > 0, "Tokenized input must not be empty"
        if model not in self.tries:
            return 0.0

        trie = self.tries[model]
        key = _get_trie_key(tokenized_input)

        print(f"{tokenized_input=}")
        print(f"{key=}")
        print(trie)
        # import pdb

        # pdb.set_trace()
        return len(trie.longest_prefix(key)) / len(key)


class PerfectCacheUsage(StoreModel):
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0

    def __add__(self, other: "PerfectCacheUsage") -> "PerfectCacheUsage":
        return PerfectCacheUsage(
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
        )


def get_last_model_input_and_output() -> tuple[list[ChatMessage], ModelOutput]:
    latest_model_event = [
        event for event in transcript().events if isinstance(event, ModelEvent)
    ][-1]

    return latest_model_event.input, latest_model_event.output


def tokenize_chat_message(message: ChatMessage) -> list[int]:
    """
    Tokenize a chat message into a list of integers.

    Fields present in each type:
      ChatMessageBase (parent class):
          Ignored: id, content (ignored in favor of text), source (ignore), metadata (ignore)
          Used: text
      ChatMessageSystem:
          Ignored: n/a
          Used: role
      ChatMessageUser:
          Ignored: tool_call_id
          Used: role
      ChatMessageAssistant:
          Ignored: model
          Used: role, tool_calls
      ChatMessageTool:
          Ignored: tool_call_id, function
          Used: role, error

    So we always include text and role. When present we also include tool_calls and error.

    Args:
        message: The chat message to tokenize. Must be one of ChatMessageSystem,
                ChatMessageUser, ChatMessageAssistant, or ChatMessageTool.

    Note:
        Currently ignores content that isn't text (e.g. images, videos). This should
        be changed if models start taking in more non-text content.
    """
    supported_types = set(
        [ChatMessageSystem, ChatMessageUser, ChatMessageAssistant, ChatMessageTool]
    )
    assert type(message) in supported_types, (
        f"Unsupported message type: {type(message)}"
    )

    # Use index to convert role to an integer. We assume that models tokenize all roles as a single
    # unique token. This will overlap with the text tokenization, but that's not a big deal since the role will always be at the start of the message in our tokenization scheme.
    supported_roles = [
        message_type(content="").role for message_type in supported_types
    ]
    assert message.role in supported_roles, f"Unsupported role: {message.role}"
    tokenized_role = [supported_roles.index(message.role)]

    # XXX: currently we ignore content that isn't text (e.g. images, videos). We should change this
    # if models start taking in more non-text content.
    tokenized_text = tokenizer.encode(message.text)

    def tokenize_tool_call(tool_call: ToolCall) -> list[int]:
        str_to_tokenize = (
            tool_call.function
            + " "
            + " ".join([f"{k}={v}" for k, v in tool_call.arguments.items()])
            + (f" {tool_call.parse_error}" if tool_call.parse_error is not None else "")
        )
        return tokenizer.encode(str_to_tokenize)

    tokenized_tool_calls = (
        list(itertools.chain(*[tokenize_tool_call(tc) for tc in message.tool_calls]))
        if isinstance(message, ChatMessageAssistant) and message.tool_calls is not None
        else []
    )

    tokenized_error = (
        tokenizer.encode(message.error.message)
        if isinstance(message, ChatMessageTool) and message.error is not None
        else []
    )

    return tokenized_role + tokenized_text + tokenized_tool_calls + tokenized_error


@hooks(
    name="perfect_cache_usage_hook",
    description="Tracks perfect cache usage based on model inputs and outputs",
)
class PerfectCacheUsageHook(Hooks):
    async def on_model_usage(self, data: ModelUsageData) -> None:
        ## Get current state from store
        sample_store = store()
        model_caches: ModelCacheTries = sample_store.get(
            "_cache_trie", ModelCacheTries()
        )
        current_perfect_cache_usage: PerfectCacheUsage = sample_store.get(
            "perfect_cache_usage", PerfectCacheUsage()
        )

        # Get the input and output from the last model call
        input_messages, model_output = get_last_model_input_and_output()
        assert data.usage == model_output.usage and data.model == model_output.model

        input_tokenized = list(
            itertools.chain(*[tokenize_chat_message(m) for m in input_messages])
        )

        ## Calculate tokens read from and written to perfect cache
        # If we use a proxy tokenizer, then calculating token fraction is better
        # because it avoid biasing the number of cached input tokens.
        #
        # For example let's the say the input is 400 tokens with the actual tokenizer,
        # but the proxy tokenizer we use here splits it into 500 tokens and 300 of those tokens
        # are cached according to the proxy tokenizer. If we simply assumed 300 tokens were cached
        # this would bias the cache usage upwards. Instead we calculate the fraction of input
        # that is cached (300/500 = 60%) and then apply that fraction to the actual input token count
        # (60% of 400 = 240 tokens cached).
        fraction_of_input_cached = model_caches.get_fraction_of_input_cached(
            input_tokenized, model_output.model
        )
        cache_read_tokens = int(
            model_output.usage.input_tokens * fraction_of_input_cached
        )
        cache_write_tokens = model_output.usage.input_tokens - cache_read_tokens
        new_perfect_cache_usage = PerfectCacheUsage(
            cache_read_tokens=cache_read_tokens,
            cache_write_tokens=cache_write_tokens,
            output_tokens=model_output.usage.output_tokens,
        )

        ## Insert the input into the cache tries
        model_caches.insert_model_input(input_tokenized, model_output.model)
        sample_store.set("_cache_trie", model_caches)

        transcript().info(
            f"""
Perfect Cache Usage Updated
  New Usage:
    - Read: {new_perfect_cache_usage.cache_read_tokens}
    - Write: {new_perfect_cache_usage.cache_write_tokens}
    - Output: {new_perfect_cache_usage.output_tokens}
  Updated Total:
    - Read: {current_perfect_cache_usage.cache_read_tokens + new_perfect_cache_usage.cache_read_tokens}
    - Write: {current_perfect_cache_usage.cache_write_tokens + new_perfect_cache_usage.cache_write_tokens}
    - Output: {current_perfect_cache_usage.output_tokens + new_perfect_cache_usage.output_tokens}
""".strip()
        )

        ## Store updated perfect cache usage
        sample_store.set(
            "perfect_cache_usage", current_perfect_cache_usage + new_perfect_cache_usage
        )
