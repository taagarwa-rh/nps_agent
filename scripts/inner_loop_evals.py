import argparse
import asyncio
import logging
import os
from typing import Any
from uuid import uuid4

import mlflow
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage
from mlflow import MlflowClient
from mlflow.genai import evaluate
from mlflow.genai.scorers import Completeness, Correctness, RelevanceToQuery, ToolCallCorrectness, ToolCallEfficiency
from nps_agent.agent import build_agent, format_config, format_context, format_input
from nps_agent.settings import Settings

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse cli arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", type=str, required=False, default=None)
    args = parser.parse_args()
    return args


def get_messages(outputs: dict[str, Any]) -> list[BaseMessage]:
    """Get messages from outputs."""
    messages: list[BaseMessage] = outputs.get("messages", [])
    return messages


async def run_agent(request: str) -> dict[str, Any]:
    """Run the agent. Uses in-memory checkpointer so we run on the same thread as the caller (traces work)."""
    user = "evals"
    input = format_input(content=request, user_identifier=user)
    config = format_config(thread_id=str(uuid4()))
    context = format_context(user_identifier=user)

    agent = await build_agent(use_memory_checkpointer=True)
    try:
        outputs = await agent.ainvoke(input=input, config=config, context=context)
        response = get_messages(outputs)[-1].content
        return {"response": response}
    except Exception as e:
        return {"response": "error", "message": str(e)}


def predict(request: str):
    """Get a prediction from the agent (same thread as caller so MLflow trace context is preserved)."""
    return asyncio.run(run_agent(request=request))


def main():
    """Run eval process."""
    # Load settings
    settings = Settings()
    load_dotenv()
    if settings.MLFLOW_TRACKING_URI is not None:
        mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
    if settings.MLFLOW_EXPERIMENT_NAME is not None:
        mlflow.set_experiment(settings.MLFLOW_EXPERIMENT_NAME)

    # When using Vertex, set env vars so LiteLLM (used by MLflow scorers) uses the same project/region
    if settings.vertex_enabled:
        os.environ["VERTEXAI_PROJECT"] = settings.VERTEX_PROJECT_ID
        os.environ["VERTEXAI_LOCATION"] = settings.VERTEX_REGION

    # Get cli args
    args = parse_args()
    run_name = args.run_name

    # Fetch dataset
    dataset_name = "nps_agent_validation_dataset"
    client = MlflowClient()
    matched_datasets = client.search_datasets(filter_string=f"name LIKE '{dataset_name}'", max_results=5)
    if len(matched_datasets) == 0:
        raise ValueError(f"No dataset matching '{dataset_name}' found")
    dataset = matched_datasets[0]

    # Collect scorers (use same provider as agent: OpenAI or Vertex)
    if settings.openai_enabled:
        model = f"openai:/{settings.OPENAI_MODEL_NAME}"
    else:
        model = f"vertex_ai:/{settings.VERTEX_MODEL_NAME}"
    scorers = [
        # MLflow scorers
        Correctness(name="Correctness", model=model),
        Completeness(name="Completeness", model=model),
        RelevanceToQuery(name="Relevance", model=model),
        ToolCallCorrectness(name="ToolCallCorrectness", model=model),
        ToolCallEfficiency(name="ToolCallEfficiency", model=model),
    ]

    with mlflow.start_run(run_name=run_name):
        results = evaluate(data=dataset, scorers=scorers, predict_fn=predict)
        logger.info("Evaluation results")
        logger.info(f"{results.metrics}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(name)s - %(message)s")
    main()
