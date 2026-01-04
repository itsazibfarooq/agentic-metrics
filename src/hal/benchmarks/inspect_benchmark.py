import os
import json
from typing import Dict, Any, Tuple, Union
from .base_benchmark import BaseBenchmark
from inspect_ai import eval, TaskInfo
from inspect_ai.model import get_model
from inspect_ai._eval.loader import load_tasks
from inspect_ai.solver import solver, Solver
from inspect_ai.log import EvalLog
from hal.utils.logging_utils import log_warning, print_warning, log_error
import asyncio
from concurrent.futures import ThreadPoolExecutor

class InspectBenchmark(BaseBenchmark):
    """Inspect benchmark implementation for GAIA."""
    
    def __init__(self, agent_dir: str, config: Dict[str, Any], task_name: str, agent_args: Dict[str, Any]):
        self.benchmark_name = task_name
        self.requirements_file = 'inspect'
        self.requires_sandbox = False
        self.agent_args = agent_args
        super().__init__(agent_dir, config, requires_sandbox=self.requires_sandbox)
        
        self.task_name = task_name
        self.task = self._load_task(self.task_name, self.agent_args.get('model_name', 'openai/gpt-4o'))
        
        self.benchmark = {}
        for sample in self.task.dataset:
            if sample.id is None:
                sample.id = len(self.benchmark) + 1
            
            input_str = (sample.input if isinstance(sample.input, str) 
                         else "\n".join([message.text for message in sample.input]))
            
            files = {k: os.path.join(os.getcwd(), v) for k, v in sample.files.items()} if sample.files else {}

            self.benchmark[sample.id] = {
                "id": sample.id,
                "input": input_str,
                "choices": sample.choices,
                "target": sample.target,
                "metadata": sample.metadata,
                "files": files,
                "setup": sample.setup,
            }

    def _load_task(self, task: str, model: str) -> TaskInfo:
        tasks = load_tasks([task], get_model(model))
        if not tasks:
            raise RuntimeError(f"Task {task} for model {model} could not be found.")
        return tasks[0]
    
    @staticmethod
    def add_additional_metrics(inspect_eval_log: Union[EvalLog, dict[str, Any]], eval_results: dict[str, Any]) -> dict[str, Any]:
        try: 
            level_samples = {'1': [], '2': [], '3': []}
            level_correct = {'1': 0, '2': 0, '3': 0}

            samples = inspect_eval_log.samples if isinstance(inspect_eval_log, EvalLog) else inspect_eval_log['samples']
            for sample in samples:
                level = sample.metadata['level'] if isinstance(inspect_eval_log, EvalLog) else sample['metadata']['level']
                score_value = sample.scores['gaia_scorer'].value if isinstance(inspect_eval_log, EvalLog) else sample['scores']['gaia_scorer']['value']
                level_samples[str(level)].append(sample)
                if score_value == 'C':
                    level_correct[str(level)] += 1

            for level in ['1', '2', '3']:
                if len(level_samples[level]) > 0:
                    eval_results[f'level_{level}_accuracy'] = level_correct[level] / len(level_samples[level])
        except Exception as e:
            print_warning(f"Computing GAIA metrics failed: {e}")
        return eval_results
    
    @staticmethod
    def get_succ_and_fail_tasks(eval_log: EvalLog) -> Tuple[list, list]:
        succ_tasks, fail_tasks = [], []
        for sample in eval_log.samples:
            try:
                if sample.scores['gaia_scorer'].value == "C":
                    succ_tasks.append(sample.id)
                else:
                    fail_tasks.append(sample.id)
            except KeyError:
                fail_tasks.append(sample.id)
        return succ_tasks, fail_tasks
    
    def _results_for_eval(self, eval_log: EvalLog) -> dict[str, Any]:
        if eval_log.status != "success" or eval_log.results is None:
            return {"status": eval_log.status, "message": eval_log.error.message if eval_log.error else ""}

        succ_tasks, fail_tasks = self.get_succ_and_fail_tasks(eval_log)
        eval_results = {"status": "success", "successful_tasks": succ_tasks, "failed_tasks": fail_tasks}

        accuracy = None
        for eval_score in eval_log.results.scores:
            for _, metric in eval_score.metrics.items():
                score_name = f"{eval_score.name}_{metric.name}".replace("/", "_")
                eval_results[score_name] = metric.value
                if accuracy is None and (metric.name == "accuracy" or metric.name == "mean"):
                    accuracy = metric.value
        eval_results["accuracy"] = accuracy
        return eval_results

    async def _run_eval_async(self, agent_output: Dict[str, Any], run_id: str) -> EvalLog:
        solver = self._create_solver(agent_output)
        
        def run_eval_sync():
            return eval(
                tasks=self.task,
                solver=solver,
                model=get_model(self.agent_args.get('model_name', 'openai/gpt-4o')),
                log_dir=self.get_run_dir(run_id),
                log_format="json",
            )
        
        loop = asyncio.get_running_loop()
        with ThreadPoolExecutor() as pool:
            eval_logs = await loop.run_in_executor(pool, run_eval_sync)
            
        return eval_logs[0]

    async def evaluate_output(self, agent_output: Dict[str, Any], run_id: str) -> EvalLog:
        return await self._run_eval_async(agent_output, run_id)

    def get_metrics(self, eval_results: EvalLog) -> Dict[str, Any]:
        results = self._results_for_eval(eval_results)
        return self.add_additional_metrics(inspect_eval_log=eval_results, eval_results=results)

    @solver
    def _create_solver(self, agent_output: Dict[str, Any]) -> Solver:
        async def solve(state, generate):
            state.output.completion = agent_output.get(state.sample_id, "ERROR: No output found for task.")
            state.completed = True
            return state
        return solve
