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
        # Create a large message content (>2000 tokens)
        base_content = "Hello world. " + (
            "This is a test message that needs to be very long to exceed 2000 tokens. "
            * 300
        )

        # Create and cache a single user message
        msg = ChatMessageUser(content=base_content)
        tokens = self._tokenize_messages([msg])
        self.cache.insert_model_input(tokens, self.model_name)

        # Test unchanged message is fully cached
        assert (
            self.cache.get_fraction_of_input_cached(tokens, self.model_name) == 1.0
        ), "Unchanged message should be fully cached"

        # Test role change - should be 0% cached
        msg_role_changed = ChatMessageAssistant(content=base_content)
        tokens_role_changed = self._tokenize_messages([msg_role_changed])
        fraction_role_changed = self.cache.get_fraction_of_input_cached(
            tokens_role_changed, self.model_name
        )
        assert fraction_role_changed == 0, (
            f"Role change should result in 0% cache, got {fraction_role_changed}"
        )

        # Test text change - should be partially cached (0 < x < 1)
        modified_content = (
            base_content[: len(base_content) // 2]
            + "Hello universe. "
            + (
                "This is a test message that needs to be very long to exceed 2000 tokens. "
                * 300
            )
        )
        msg_text_changed = ChatMessageUser(content=modified_content)
        tokens_text_changed = self._tokenize_messages([msg_text_changed])
        fraction_text_changed = self.cache.get_fraction_of_input_cached(
            tokens_text_changed, self.model_name
        )
        assert 0 < fraction_text_changed < 1, (
            f"Text change should result in partial cache, got {fraction_text_changed}"
        )

    def test_assistant_with_tool_calls_cache(self):
        """Test cache invalidation for assistant messages with tool calls."""
        # Create large content and arguments for >2000 tokens
        large_content = "I'll help with that. " + (
            "Here is detailed assistance information. " * 250
        )
        large_arg_value = "value1 " + (
            "additional data to make this argument very long " * 100
        )

        # Create assistant message with tool call
        tool_call = ToolCall(
            function="test_function",
            arguments={"arg1": large_arg_value, "arg2": 42, "arg3": "more data " * 50},
            parse_error=None,
            id="",
        )
        msg = ChatMessageAssistant(content=large_content, tool_calls=[tool_call])
        tokens = self._tokenize_messages([msg])
        self.cache.insert_model_input(tokens, self.model_name)

        # Unchanged should be fully cached
        assert self.cache.get_fraction_of_input_cached(tokens, self.model_name) == 1.0

        # Change tool function name - should be partially cached
        tool_call_func_changed = ToolCall(
            function="different_function",
            arguments={"arg1": large_arg_value, "arg2": 42, "arg3": "more data " * 50},
            parse_error=None,
            id="",
        )
        msg_func_changed = ChatMessageAssistant(
            content=large_content,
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
        # Create large content for >2000 tokens
        large_content = "Result: success. " + (
            "The operation completed successfully with these details. " * 300
        )

        # Create tool message without error
        msg = ChatMessageTool(content=large_content)
        tokens = self._tokenize_messages([msg])
        self.cache.insert_model_input(tokens, self.model_name)

        # Unchanged should be fully cached
        assert self.cache.get_fraction_of_input_cached(tokens, self.model_name) == 1.0

        # Add error - should be partially cached
        large_error = "Something went wrong. " + (
            "Error details and stack trace information. " * 100
        )
        msg_with_error = ChatMessageTool(
            content=large_content,
            error=ToolCallError(message=large_error, type="unknown"),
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
        different_error = "Different error occurred. " + (
            "Different error details and debugging info. " * 100
        )
        msg_error_changed = ChatMessageTool(
            content=large_content,
            error=ToolCallError(message=different_error, type="unknown"),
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
        # Create large messages >2000 tokens each
        msg1 = ChatMessageUser(
            content="First message. "
            + ("This is the first message with lots of content. " * 300)
        )
        msg2 = ChatMessageAssistant(
            content="Second message. "
            + ("This is the second message with lots of content. " * 300)
        )
        msg3 = ChatMessageUser(
            content="Third message. "
            + ("This is the third message with lots of content. " * 300)
        )

        # Cache first two messages
        tokens_partial = self._tokenize_messages([msg1, msg2])
        self.cache.insert_model_input(tokens_partial, self.model_name)

        # Extend with third message
        tokens_extended = self._tokenize_messages([msg1, msg2, msg3])

        # The first two messages should be fully cached
        fraction_cached = self.cache.get_fraction_of_input_cached(
            tokens_extended, self.model_name
        )
        msg1_msg2_fraction = len(tokens_partial) // 1000 / len(tokens_extended)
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
        # Create large message >2000 tokens
        large_content = "Test message. " + (
            "This message tests that IDs are properly ignored in caching. " * 300
        )

        # Create message with ID
        msg1 = ChatMessageUser(content=large_content)
        msg1.id = "original_id"

        tokens_original = self._tokenize_messages([msg1])
        self.cache.insert_model_input(tokens_original, self.model_name)

        # Create identical message with different ID
        msg1_copy = ChatMessageUser(content=large_content)
        msg1_copy.id = "different_id"

        tokens_copy = self._tokenize_messages([msg1_copy])

        # Should be fully cached despite different ID
        assert (
            self.cache.get_fraction_of_input_cached(tokens_copy, self.model_name) == 1.0
        ), "Message ID should not affect caching"

        # Also test with None ID
        msg1_no_id = ChatMessageUser(content=large_content)
        msg1_no_id.id = None

        tokens_no_id = self._tokenize_messages([msg1_no_id])
        assert (
            self.cache.get_fraction_of_input_cached(tokens_no_id, self.model_name)
            == 1.0
        ), "Message with None ID should use same cache"

    def test_multiple_models(self):
        """Test that different models maintain separate caches."""
        model_a = "model_a"
        model_b = "model_b"

        # Create large message >2000 tokens
        large_content = "Shared message. " + (
            "This message is shared between multiple models for testing. " * 300
        )
        msg = ChatMessageUser(content=large_content)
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
