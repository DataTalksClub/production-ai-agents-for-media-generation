"""The agent helpers from lesson 2.2, for the lessons that start a new notebook (2.3 on).

view_image shows a generated image to the model. NamedCallback prints every tool call an
agent makes. The code is the same as in 2.2.
"""

from pathlib import Path

from pydantic_ai import BinaryContent, ToolReturn
from pydantic_ai.messages import FunctionToolCallEvent


def view_image(path: str) -> ToolReturn:
    """
    Look at an image. Use it to check a generated image before making a video from it.
    """
    return ToolReturn(
        return_value=f"Image {path} is attached",
        content=[BinaryContent(data=Path(path).read_bytes(), media_type="image/png")],
    )


class NamedCallback:

    def __init__(self, agent):
        self.agent_name = agent.name

    async def print_function_calls(self, ctx, event):
        if hasattr(event, "__aiter__"):
            async for sub in event:
                await self.print_function_calls(ctx, sub)
            return

        if isinstance(event, FunctionToolCallEvent):
            tool_name = event.part.tool_name
            args = event.part.args
            print(f"TOOL CALL ({self.agent_name}): {tool_name}({args})")

    async def __call__(self, ctx, event):
        return await self.print_function_calls(ctx, event)
