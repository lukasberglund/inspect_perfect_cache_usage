from inspect_ai import Task, eval
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import (
    ChatMessageUser,
    ModelOutput,
    ModelUsage,
)
from inspect_ai.solver import Generate, TaskState, solver
import inspect_ai.model
from inspect_ai.tool import ToolInfo
from inspect_ai.model

from perfect_cache_usage.hook import _MULTI_MODEL_PERFECT_CACHE_USAGE_STORE_KEY

SINGLE_TOKEN_STR = "the "  # Most tokenizers will tokenize "the " as 1 token.


def _construct_model_output(
    input_tokens: int,
    output_tokens: int,
    reasoning_tokens: int = 0,
    model: str = "mockllm/model",
) -> ModelOutput:
    # For OAI, output tokens includes reasoning tokens
    assert reasoning_tokens <= output_tokens
    # Most tokenizers will tokenize SINGLE_TOKEN_STR as 1 token, so we use that to
    # construct predictable outputs.
    output = ModelOutput.from_content(
        model=model, content=SINGLE_TOKEN_STR * (output_tokens - reasoning_tokens)
    )
    output.usage = ModelUsage(
        input_tokens=input_tokens,
        reasoning_tokens=reasoning_tokens,
        output_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
    )

    return output


TOOL_1 = ToolInfo(name="foo", description="run foo")
TOOL_2 = ToolInfo(name="bar", description="run bar")


@solver
def solver_for_end_to_end_1():
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        input1, tools1 = ChatMessageUser(content=SINGLE_TOKEN_STR * 10), [TOOL_1]
        output1 = _construct_model_output(input_tokens=10, output_tokens=5)
        # Usage delta: (0 cache read, 10 cache write, 5 output) (nothing cached)

        input2, tools2 = ChatMessageUser(content=SINGLE_TOKEN_STR * 6), [TOOL_1]
        output2 = _construct_model_output(input_tokens=21, output_tokens=4)
        # Usage delta: (10 cache read, 11 cache write, 4 output)

        input3, tools3 = ChatMessageUser(content=SINGLE_TOKEN_STR * 10), [TOOL_2]
        output3 = _construct_model_output(input_tokens=35, output_tokens=10)
        # Usage delta: (0 cache read, 35 cache write, 10 output) (nothing cached due to tools changed)

        # Total usage: (10 cache read, 56 cache write, 19 output)

        custom_outputs = [
            output1,
            output2,
            output3,
            # used after
            _construct_model_output(input_tokens=42, output_tokens=8),
            _construct_model_output(input_tokens=61, output_tokens=8),
        ]

        custom_inputs = [
            (input1, tools1),
            (input2, tools2),
            (input3, tools3),
        ]

        model = inspect_ai.model.get_model(
            "mockllm/model", custom_outputs=custom_outputs
        )

        # insert messages sequentially
        msg_history = []
        for inp, tools in custom_inputs:
            msg_history.append(inp)
            msg_history.append(
                (await model.generate(input=msg_history, tools=tools)).message
            )

        # remove last two messages, this message history is fully cached but has no associated usage in the trie
        msg_history = msg_history[:-2]
        input4 = ChatMessageUser(content=SINGLE_TOKEN_STR * 17)
        msg_history.append(input4)
        msg_history.append(
            (await model.generate(input=msg_history, tools=[TOOL_1])).message
        )
        # Should be (25 cache read, 17 cache write, 8 output)

        # New total: (31 cache read, 71 cache write, 27 output)

        return state

    return solve


def test_end_to_end_1():
    log = eval(
        tasks=Task(
            dataset=MemoryDataset(
                [Sample(input="What is the meaning of life?", target="42")]
            ),
            solver=solver_for_end_to_end_1(),
        ),
        # Ignored by our solver
        model="mockllm/not-used-model",
    )[0]
    store = log.samples[0].store
    assert _MULTI_MODEL_PERFECT_CACHE_USAGE_STORE_KEY in store
    usage_tracker = store[_MULTI_MODEL_PERFECT_CACHE_USAGE_STORE_KEY]
    model_usage = usage_tracker["model_usages"]["mockllm/model"]

    print(model_usage)
    assert model_usage["cache_read_tokens"] == 31
    assert model_usage["cache_write_tokens"] == 77
    assert model_usage["output_tokens"] == 27


# TODO: test is currently broken because we don't account for reasoning content properly
@solver
def solver_for_end_to_end_2():
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        input1, tools1 = ChatMessageUser(content=SINGLE_TOKEN_STR * 10), [TOOL_1]
        output1 = _construct_model_output(
            input_tokens=10, reasoning_tokens=8, output_tokens=8
        )
        # Usage delta: (0 cache read, 10 cache write, 8 output)

        input2, tools2 = ChatMessageUser(content=SINGLE_TOKEN_STR * 3), [TOOL_1]
        output2 = _construct_model_output(input_tokens=21, output_tokens=4)
        # Usage delta: (10 cache read, 11 cache write, 4 output)

        # Intermediate total: (10 cache read, 21 cache write, 12 output)

        custom_outputs = [
            output1,
            output2,
            # used after
            _construct_model_output(input_tokens=43, output_tokens=7),
        ]

        custom_inputs = [
            (input1, tools1),
            (input2, tools2),
        ]

        model = inspect_ai.model.get_model(
            "mockllm/model", custom_outputs=custom_outputs
        )

        # insert messages sequentially
        msg_history = []
        for inp, tools in custom_inputs:
            msg_history.append(inp)
            msg_history.append(
                (await model.generate(input=msg_history, tools=tools)).message
            )

        # # remove last two messages, this message history is fully cached but has no associated usage in the trie
        msg_history = msg_history[:-2]
        input4 = ChatMessageUser(content=SINGLE_TOKEN_STR * 17)
        msg_history.append(input4)
        msg_history.append(
            (await model.generate(input=msg_history, tools=[TOOL_1])).message
        )
        # Should be (26 cache read, 17 cache write, 7 output)

        # New total: (36 cache read, 38 cache write, 19 output)
        return state

    return solve


def test_end_to_end_2():
    log = eval(
        tasks=Task(
            dataset=MemoryDataset(
                [Sample(input="What is the meaning of life?", target="42")]
            ),
            solver=solver_for_end_to_end_2(),
        ),
        # Ignored by our solver
        model="mockllm/not-used-model",
    )[0]
    store = log.samples[0].store
    assert _MULTI_MODEL_PERFECT_CACHE_USAGE_STORE_KEY in store
    usage_tracker = store[_MULTI_MODEL_PERFECT_CACHE_USAGE_STORE_KEY]
    model_usage = usage_tracker["model_usages"]["mockllm/model"]

    print(model_usage)
    assert model_usage["cache_read_tokens"] == 31
    assert model_usage["cache_write_tokens"] == 77
    assert model_usage["output_tokens"] == 27
