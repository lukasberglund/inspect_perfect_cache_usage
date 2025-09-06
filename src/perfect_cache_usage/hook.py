from inspect_ai.hooks import Hooks, ModelUsageData, hooks
from inspect_ai.log import ModelEvent, transcript
from inspect_ai.model import ChatMessage, ModelOutput
from inspect_ai.tool import ToolInfo
from inspect_ai.util import store

from perfect_cache_usage.tracker import (
    MultiModelPerfectCacheUsage,
    PerfectCacheUsage,
    TrieUsageTracker,
)

_USAGE_TRACKER_STORE_KEY = "perfect_cache_hook__usage_tracker"
_MULTI_MODEL_PERFECT_CACHE_USAGE_STORE_KEY = (
    "perfect_cache_hook__multi_model_perfect_cache_usage"
)


def get_last_model_input_output_and_tools() -> tuple[
    list[ChatMessage], ModelOutput, list[ToolInfo]
]:
    latest_model_event = [
        event for event in transcript().events if isinstance(event, ModelEvent)
    ][-1]

    return latest_model_event.input, latest_model_event.output, latest_model_event.tools


@hooks(
    name="perfect_cache_usage_hook",
    description="Tracks perfect cache usage based on model inputs and outputs",
)
class PerfectCacheUsageHook(Hooks):
    """Hook to track perfect cache usage based on model inputs and outputs.

    Limitation: For performance reasons, we chunk the input into 100 token chunks and hash each chunk.
    This means that we can be off by up to 100 tokens in our cache usage calculation.
    """

    async def on_model_usage(self, data: ModelUsageData) -> None:
        ## Get current state from store
        usage_tracker: TrieUsageTracker = store().get(
            _USAGE_TRACKER_STORE_KEY, TrieUsageTracker()
        )

        # Convenience variable
        model = data.model_name

        ## Get the input and output from the last model call
        input_messages, model_output, tools = get_last_model_input_output_and_tools()
        assert (
            data.usage == model_output.usage and data.model_name == model_output.model
        )

        # Use this instead of data.usage.input_tokens because it some providers include cache reads/writes
        # in input_tokens and others don't.
        total_input_tokens = data.usage.total_tokens - data.usage.output_tokens

        cache_read_tokens = usage_tracker.get_num_cached_tokens(
            model=model,
            input_messages=input_messages,
            num_tokens=total_input_tokens,
            tools=tools,
        )
        new_perfect_cache_usage = PerfectCacheUsage(
            cache_read_tokens=cache_read_tokens,
            cache_write_tokens=total_input_tokens - cache_read_tokens,
            output_tokens=model_output.usage.output_tokens,
        )

        # Update perfect_cache_usage
        current_perfect_cache_usage: MultiModelPerfectCacheUsage = store().get(
            _MULTI_MODEL_PERFECT_CACHE_USAGE_STORE_KEY, MultiModelPerfectCacheUsage()
        )
        current_perfect_cache_usage.model_usages[model] = (
            current_perfect_cache_usage.model_usages[model] + new_perfect_cache_usage
        )

        transcript().info(
            f"""
Perfect Cache Usage Updated for model {model_output.model}:
  New Usage:
    - Read: {new_perfect_cache_usage.cache_read_tokens}
    - Write: {new_perfect_cache_usage.cache_write_tokens}
    - Output: {new_perfect_cache_usage.output_tokens}
  Updated Total:
    - Read: {current_perfect_cache_usage.model_usages[model_output.model].cache_read_tokens}
    - Write: {current_perfect_cache_usage.model_usages[model_output.model].cache_write_tokens}
    - Output: {current_perfect_cache_usage.model_usages[model_output.model].output_tokens}
""".strip()
        )

        ## Insert the input into the cache tries
        usage_tracker.insert_model_input(
            model, input_messages, tools, total_input_tokens
        )


if __name__ == "__main__":
    multi_model_usage = MultiModelPerfectCacheUsage()
    multi_model_usage.model_usages["gpt-4"] = PerfectCacheUsage(
        cache_read_tokens=10, cache_write_tokens=20, output_tokens=30
    )
    print(multi_model_usage)
    multi_model_usage.model_usages["gpt-4"] = PerfectCacheUsage(
        cache_read_tokens=999, cache_write_tokens=999, output_tokens=999
    )
    print(multi_model_usage)
