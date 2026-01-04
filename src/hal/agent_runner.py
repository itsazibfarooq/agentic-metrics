import os
import json
from typing import Dict, Any, Optional
from .benchmark_manager import BenchmarkManager
from .utils.local_runner import LocalRunner
from .utils.docker_runner import DockerRunner
from .utils.logging_utils import print_step, print_success, print_error, create_progress

class AgentRunner:
    """Handles running agents either locally or in Docker containers."""

    def __init__(self, 
                 agent_function: str,
                 agent_dir: str,
                 agent_args: Dict[str, Any],
                 benchmark_name: str,
                 run_id: Optional[str] = None,
                 use_docker: bool = False,
                 max_concurrent: int = 1,
                 run_command: str = None,
                 max_tasks: Optional[int] = None):
        
        if not isinstance(agent_function, str) or '.' not in agent_function:
            raise ValueError("Invalid agent_function format. Must be 'module.function'")
        
        self.benchmark_manager = BenchmarkManager(agent_dir, {})
        self.benchmark = self.benchmark_manager.get_benchmark(benchmark_name)
        self.benchmark.agent_args = agent_args
        
        self.run_command = run_command
        self.run_id = run_id or f"{benchmark_name}_{int(time.time())}"
        
        log_dir = self.benchmark.get_run_dir(self.run_id)

        if use_docker:
            self.runner = DockerRunner(
                max_concurrent=max_concurrent,
                log_dir=log_dir,
                benchmark=self.benchmark
            )
        else:
            self.runner = LocalRunner(
                max_concurrent=max_concurrent,
                log_dir=log_dir,
                benchmark=self.benchmark
            )
        
        self.agent_function = agent_function
        self.agent_dir = agent_dir
        self.agent_args = agent_args
        self.max_tasks = max_tasks

    async def run(self, agent_name: str, upload: bool = False) -> Dict[str, Any]:
        """Run the agent evaluation pipeline."""
        
        dataset = self.benchmark.get_dataset()
        
        if self.max_tasks and self.max_tasks > 0 and self.max_tasks < len(dataset):
            print_step(f"Limiting to the first {self.max_tasks} tasks.")
            task_ids = list(dataset.keys())[:self.max_tasks]
            dataset = {task_id: dataset[task_id] for task_id in task_ids}
            
        with create_progress() as progress:
            task = progress.add_task("Running agents...", total=len(dataset))
            agent_output = await self.runner.run_agent(
                dataset=dataset,
                agent_function=self.agent_function,
                agent_dir=self.agent_dir,
                agent_args=self.agent_args,
                run_id=self.run_id,
                benchmark=self.benchmark,
                task=task,
                progress=progress   
            )
        
        print_step("Evaluating results...")
        eval_results = self.benchmark.evaluate_output(agent_output, self.run_id)
        
        print_step("Processing results...")
        results = self.benchmark.process_results(
            agent_name=agent_name,
            run_id=self.run_id,
            agent_args=self.agent_args,
            run_command=self.run_command,
            eval_results=eval_results,
            upload=upload
        )
        return results
