import itertools

from perfect_cache_usage.hook import (
    ModelCacheTries,
    tokenize_chat_message,
)

from inspect_ai.model import (
    ChatMessageAssistant,
    ChatMessageTool,
    ChatMessageUser,
)
from inspect_ai.tool import ToolCall, ToolCallError


class TestCacheUnit:
    """Unit tests for the ModelCacheTries cache functionality."""

    def setup_method(self):
        """Set up a fresh ModelCacheTries instance for each test."""
        self.cache = ModelCacheTries()
        self.model_name = "test_model"

    def _tokenize_messages(self, messages):
        """Helper to tokenize a list of messages into a single token list."""
        return list(itertools.chain(*[tokenize_chat_message(m) for m in messages]))

    def test_single_message_cache_invalidation(self):
        """Test cache invalidation for a single message with different changes."""
        # Create and cache a single user message
        msg = ChatMessageUser(content="Hello world")
        tokens = self._tokenize_messages([msg])
        self.cache.insert_model_input(tokens, self.model_name)

        # Test unchanged message is fully cached
        assert (
            self.cache.get_fraction_of_input_cached(tokens, self.model_name) == 1.0
        ), "Unchanged message should be fully cached"

        # Test role change - should be 0% cached
        msg_role_changed = ChatMessageAssistant(content="Hello world")
        tokens_role_changed = self._tokenize_messages([msg_role_changed])
        fraction_role_changed = self.cache.get_fraction_of_input_cached(
            tokens_role_changed, self.model_name
        )
        assert fraction_role_changed == 0, (
            f"Role change should result in 0% cache, got {fraction_role_changed}"
        )

        # Test text change - should be partially cached (0 < x < 1)
        msg_text_changed = ChatMessageUser(content="Hello universe")
        tokens_text_changed = self._tokenize_messages([msg_text_changed])
        fraction_text_changed = self.cache.get_fraction_of_input_cached(
            tokens_text_changed, self.model_name
        )
        assert 0 < fraction_text_changed < 1, (
            f"Text change should result in partial cache, got {fraction_text_changed}"
        )

    def test_assistant_with_tool_calls_cache(self):
        """Test cache invalidation for assistant messages with tool calls."""
        # Create assistant message with tool call
        tool_call = ToolCall(
            function="test_function",
            arguments={"arg1": "value1", "arg2": 42},
            parse_error=None,
            id="",
        )
        msg = ChatMessageAssistant(
            content="I'll help with that", tool_calls=[tool_call]
        )
        tokens = self._tokenize_messages([msg])
        self.cache.insert_model_input(tokens, self.model_name)

        # Unchanged should be fully cached
        assert self.cache.get_fraction_of_input_cached(tokens, self.model_name) == 1.0

        # Change tool function name - should be partially cached
        tool_call_func_changed = ToolCall(
            function="different_function",
            arguments={"arg1": "value1", "arg2": 42},
            parse_error=None,
            id="",
        )
        msg_func_changed = ChatMessageAssistant(
            content="I'll help with that",
            tool_calls=[tool_call_func_changed],
        )
        tokens_func_changed = self._tokenize_messages([msg_func_changed])
        fraction = self.cache.get_fraction_of_input_cached(
            tokens_func_changed, self.model_name
        )
        assert 0 < fraction < 1, (
            f"Tool function change should partially invalidate cache, got {fraction}"
        )

    def test_tool_message_cache(self):
        """Test cache invalidation for tool messages with errors."""
        # Create tool message without error
        msg = ChatMessageTool(content="Result: success")
        tokens = self._tokenize_messages([msg])
        self.cache.insert_model_input(tokens, self.model_name)

        # Unchanged should be fully cached
        assert self.cache.get_fraction_of_input_cached(tokens, self.model_name) == 1.0

        # Add error - should be partially cached
        msg_with_error = ChatMessageTool(
            content="Result: success",
            error=ToolCallError(message="Something went wrong", type="unknown"),
            id="msg1",
        )
        tokens_with_error = self._tokenize_messages([msg_with_error])
        fraction = self.cache.get_fraction_of_input_cached(
            tokens_with_error, self.model_name
        )
        assert 0 < fraction < 1, (
            f"Adding error should partially invalidate cache, got {fraction}"
        )

        # Cache the error version
        self.cache.insert_model_input(tokens_with_error, self.model_name)

        # Change error message - should be partially cached
        msg_error_changed = ChatMessageTool(
            content="Result: success",
            error=ToolCallError(message="Different error occurred", type="unknown"),
        )
        tokens_error_changed = self._tokenize_messages([msg_error_changed])
        fraction = self.cache.get_fraction_of_input_cached(
            tokens_error_changed, self.model_name
        )
        assert 0 < fraction < 1, (
            f"Changing error message should partially invalidate cache, got {fraction}"
        )

    def test_cache_extension(self):
        """Test that extending messages doesn't invalidate existing cache."""
        msg1 = ChatMessageUser(content="First")
        msg2 = ChatMessageAssistant(content="Second")
        msg3 = ChatMessageUser(content="Third")

        # Cache first two messages
        tokens_partial = self._tokenize_messages([msg1, msg2])
        self.cache.insert_model_input(tokens_partial, self.model_name)

        # Extend with third message
        tokens_extended = self._tokenize_messages([msg1, msg2, msg3])

        # The first two messages should be fully cached
        fraction_cached = self.cache.get_fraction_of_input_cached(
            tokens_extended, self.model_name
        )
        msg1_msg2_fraction = len(tokens_partial) / len(tokens_extended)
        assert fraction_cached >= msg1_msg2_fraction, (
            "Extended sequence should maintain cache for prefix"
        )

        # After caching the extended version
        self.cache.insert_model_input(tokens_extended, self.model_name)

        # The full extended sequence should be cached
        assert (
            self.cache.get_fraction_of_input_cached(tokens_extended, self.model_name)
            == 1.0
        )

    def test_message_id_ignored(self):
        """Test that message ID changes don't affect cache."""
        # Create message with ID
        msg1 = ChatMessageUser(content="Test message")
        msg1.id = "original_id"

        tokens_original = self._tokenize_messages([msg1])
        self.cache.insert_model_input(tokens_original, self.model_name)

        # Create identical message with different ID
        msg1_copy = ChatMessageUser(content="Test message")
        msg1_copy.id = "different_id"

        tokens_copy = self._tokenize_messages([msg1_copy])

        # Should be fully cached despite different ID
        assert (
            self.cache.get_fraction_of_input_cached(tokens_copy, self.model_name) == 1.0
        ), "Message ID should not affect caching"

        # Also test with None ID
        msg1_no_id = ChatMessageUser(content="Test message")
        msg1_no_id.id = None

        tokens_no_id = self._tokenize_messages([msg1_no_id])
        assert (
            self.cache.get_fraction_of_input_cached(tokens_no_id, self.model_name)
            == 1.0
        ), "Message with None ID should use same cache"

    def test_cache_ratio_double_send(self):
        """Test that sending the same message twice results in 50% cache ratio."""
        msg1 = ChatMessageUser(content="Test message for ratio")
        tokens = self._tokenize_messages([msg1])

        # First send - nothing cached
        fraction_before = self.cache.get_fraction_of_input_cached(
            tokens, self.model_name
        )
        assert fraction_before == 0.0, "First send should have 0% cached"

        # Cache the message
        self.cache.insert_model_input(tokens, self.model_name)

        # Create a double sequence [msg1, msg1]
        tokens_double = self._tokenize_messages([msg1, msg1])

        # Should be exactly 50% cached (first msg1 is cached, second is not)
        fraction_double = self.cache.get_fraction_of_input_cached(
            tokens_double, self.model_name
        )
        assert fraction_double == 0.5, (
            f"Double send should be 50% cached, got {fraction_double}"
        )

    def test_multiple_models(self):
        """Test that different models maintain separate caches."""
        model_a = "model_a"
        model_b = "model_b"

        msg = ChatMessageUser(content="Shared message")
        tokens = self._tokenize_messages([msg])

        # Cache for model_a
        self.cache.insert_model_input(tokens, model_a)

        # Should be cached for model_a but not model_b
        assert self.cache.get_fraction_of_input_cached(tokens, model_a) == 1.0
        assert self.cache.get_fraction_of_input_cached(tokens, model_b) == 0.0

        # Cache for model_b
        self.cache.insert_model_input(tokens, model_b)

        # Now should be cached for both
        assert self.cache.get_fraction_of_input_cached(tokens, model_a) == 1.0
        assert self.cache.get_fraction_of_input_cached(tokens, model_b) == 1.0
