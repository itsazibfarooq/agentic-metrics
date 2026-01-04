import weave
from typing import Dict, Any, Tuple, List
from .logging_utils import print_step, create_progress
from weave.trace_server.trace_server_interface import CallsFilter, CallsQueryReq

MODEL_PRICES_DICT = {
    "gpt-4o": {"prompt_tokens": 5.00 / 1e6, "completion_tokens": 15.00 / 1e6},
    "gpt-4-turbo": {"prompt_tokens": 10.00 / 1e6, "completion_tokens": 30.00 / 1e6},
    "gpt-3.5-turbo": {"prompt_tokens": 0.50 / 1e6, "completion_tokens": 1.50 / 1e6},
}

@weave.op()
def get_total_cost(client):
    total_cost = 0
    token_usage = {}

    print_step("Getting token usage data...")
    calls = list(client.server.calls_query_stream(CallsQueryReq(project_id=client._project_id())))

    with create_progress() as progress:
        task = progress.add_task("Processing token usage...", total=len(calls))
        for call in calls:
            summary = getattr(call, "summary", {}) or {}
            usage = summary.get("usage")
            if not usage or not isinstance(usage, dict):
                progress.update(task, advance=1)
                continue

            for model, model_usage in usage.items():
                if model not in token_usage:
                    token_usage[model] = {"prompt_tokens": 0, "completion_tokens": 0}
                
                prompt_tokens = model_usage.get("prompt_tokens", 0)
                completion_tokens = model_usage.get("completion_tokens", 0)

                token_usage[model]["prompt_tokens"] += prompt_tokens
                token_usage[model]["completion_tokens"] += completion_tokens

                if model in MODEL_PRICES_DICT:
                    total_cost += (prompt_tokens * MODEL_PRICES_DICT[model]["prompt_tokens"] +
                                   completion_tokens * MODEL_PRICES_DICT[model]["completion_tokens"])
            progress.update(task, advance=1)
            
    return total_cost, token_usage

def get_weave_calls(client) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    print_step("Getting Weave traces...")
    latency_dict = {}
    processed_calls = []
    
    calls = list(client.server.calls_query_stream(CallsQueryReq(project_id=client._project_id())))

    with create_progress() as progress:
        task = progress.add_task("Processing traces...", total=len(calls))
        for call in calls:
            task_id = call.attributes.get('weave_task_id')
            if task_id and task_id not in latency_dict:
                latency = (call.ended_at - call.started_at).total_seconds() if call.ended_at else 0
                latency_dict[task_id] = {"total_time": latency}
            
            processed_calls.append(call.to_dict())
            progress.update(task, advance=1)
            
    return processed_calls, latency_dict
