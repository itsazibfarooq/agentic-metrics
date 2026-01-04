import os
import re
import click
import yaml
import asyncio
from typing import Any, Dict
import time
from .agent_runner import AgentRunner
from .inspect_runner import inspect_evaluate
from dotenv import load_dotenv
import sys
from .utils.logging_utils import (
    setup_logging, 
    print_header, 
    print_step, 
    print_success, 
    print_error,
    print_results_table,
    print_run_summary,
    terminal_print,
    print_run_config
)
import traceback
from datetime import datetime

load_dotenv()

@click.command()
@click.option(
    "--agent_name",
    required=True,
    help="Name of the agent (e.g. 'GAIA Agent (gpt-4o))".",
)
@click.option(
    "--agent_function",
    required=True,
    help="Path to the agent function. Example: agent.run",
)
@click.option("--agent_dir", required=True, help="Path to the agent directory.")
@click.option(
    "-A",
    multiple=True,
    type=str,
    help="Agent arguments (e.g., -A model_name=openai/gpt-4o)",
)
@click.option("--benchmark", required=True, help="Name of the benchmark to run (gaia or assistantbench)")
@click.option("--run_id", help="Run ID for logging.")
@click.option("--max_concurrent", default=1, help="Maximum concurrent tasks.")
@click.option("--max_tasks", type=int, help="Maximum number of tasks to run.")
@click.option("--docker", is_flag=True, help="Run in Docker containers.")
def main(
    benchmark,
    agent_name,
    agent_function,
    agent_dir,
    run_id,
    max_concurrent,
    docker,
    max_tasks,
    a,
    **kwargs,
):
    """Run agent evaluation on GAIA or AssistantBench."""
    log_dir = ''
    verbose_log_path = ''
    try:
        print_step("Parsing configuration...")
        agent_args = parse_cli_args(a)

        if not run_id:
            benchmark_name = benchmark.split("/")[-1]
            agent_name_run_id = re.sub(r'[^a-zA-Z0-9_]', '', agent_name.replace(" ", "_").replace("(", "").replace(")", "")).lower()
            run_id = f"{benchmark_name}_{agent_name_run_id}_{int(time.time())}"

        log_dir = os.path.join("results", benchmark, run_id)
        os.makedirs(log_dir, exist_ok=True)
        verbose_log_path = os.path.join(log_dir, f"{run_id}_verbose.log")
        setup_logging(log_dir, run_id)
        
        print_header("HAL-Lite Harness")
        agent_args['benchmark_name'] = benchmark

        print_run_config(
            run_id=run_id,
            benchmark=benchmark,
            agent_name=agent_name,
            agent_function=agent_function,
            agent_dir=agent_dir,
            agent_args=agent_args,
            max_concurrent=max_concurrent,
            log_dir=log_dir,
            docker=docker,
        )

        run_command = " ".join(["hal-eval"] + sys.argv[1:])

        if benchmark == "inspect_evals/gaia":
            print_step("Running GAIA evaluation...")
            inspect_evaluate(
                benchmark=benchmark,
                benchmark_args={},
                agent_name=agent_name,
                agent_function=agent_function,
                agent_dir=agent_dir,
                agent_args=agent_args,
                model=agent_args.get('model_name'),
                run_id=run_id,
                upload=False,
                max_concurrent=max_concurrent,
                docker=docker,
                run_command=run_command,
                inspect_eval_args={}
            )
        elif benchmark == "assistantbench":
            print_step("Running AssistantBench evaluation...")
            runner = AgentRunner(
                agent_function=agent_function,
                agent_dir=agent_dir,
                agent_args=agent_args,
                benchmark_name=benchmark,
                run_id=run_id,
                use_docker=docker,
                max_concurrent=max_concurrent,
                run_command=run_command,
                max_tasks=max_tasks
            )
            results = asyncio.run(runner.run(agent_name=agent_name, upload=False))
            print_success("Evaluation completed successfully")
            print_results_table(results)
            if runner.benchmark and runner.benchmark.get_run_dir(run_id):
                print_run_summary(run_id, runner.benchmark.get_run_dir(run_id))
        else:
            print_error(f"Benchmark '{benchmark}' is not supported. Please use 'inspect_evals/gaia' or 'assistantbench'.")
            sys.exit(1)

    except Exception as e:
        full_traceback = traceback.format_exc()
        if verbose_log_path:
            with open(verbose_log_path, 'a') as f:
                f.write("\n=== ERROR TRACEBACK ===\n")
                f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(full_traceback)
                f.write("\n=== END ERROR TRACEBACK ===\n")
        print_error(f"An error occurred: {str(e)}")
        if verbose_log_path:
            print_error(f"For detailed error information, check: {verbose_log_path}")
        sys.exit(1)

def parse_cli_args(args: tuple[str] | list[str] | None) -> Dict[str, Any]:
    params: Dict[str, Any] = {}
    if args:
        for arg in list(args):
            parts = arg.split("=", 1)
            if len(parts) > 1:
                key = parts[0].replace("-", "_")
                value = parts[1]
                try:
                    params[key] = yaml.safe_load(value)
                except yaml.YAMLError:
                    params[key] = value
    return params

if __name__ == "__main__":
    main()
