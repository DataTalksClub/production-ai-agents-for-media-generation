"""Capstone snippet: trace your own PydanticAI agent live (lesson 4.3, shown, not run on screen).

trace_run.py rebuilt traces from files after the run. Here the agent writes them as it runs:
MLflow's PydanticAI auto-tracing records every model call and tool call, and one manual span
around the GPU tool attaches the image it made. Needs TOKEN_FACTORY_API_KEY and an MLflow address.
"""

import os
from pathlib import Path

import mlflow
from mlflow.entities import SpanType
from mlflow.tracing.attachments import Attachment
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
mlflow.set_experiment("my-capstone-agent")
mlflow.pydantic_ai.autolog()  # model and tool calls become spans automatically

provider = OpenAIProvider(
    base_url="https://api.tokenfactory.nebius.com/v1",
    api_key=os.environ.get("TOKEN_FACTORY_API_KEY", ""),
)
agent = Agent(
    OpenAIChatModel("moonshotai/Kimi-K3", provider=provider),
    system_prompt="Write a one-line image prompt for the brief, then call make_image.",
)


@agent.tool_plain
def make_image(prompt: str) -> str:
    """Your GPU call (Endpoint or Job) goes here; this stand-in writes a placeholder file."""
    with mlflow.start_span("gpu image", span_type=SpanType.TOOL) as span:
        span.set_attributes({"workload": "endpoint", "cost_usd": 0.0})  # put the real cost here
        path = Path("out/image.png")  # replace with the file your GPU call returns
        span.set_outputs(
            {"image": Attachment.from_file(path)} if path.exists() else {"missing": str(path)}
        )
        return str(path)


if __name__ == "__main__":
    print(agent.run_sync("A birthday card for Emma, 7, who wants a telescope").output)
