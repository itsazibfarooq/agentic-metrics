import os
import json
import shutil
import uuid
import asyncio
import logging
from typing import Dict, Any, Optional
from pathlib import Path
from ..benchmarks.base_benchmark import BaseBenchmark
from rich.progress import Progress, TaskID

verbose_logger = logging.getLogger('agent_eval.verbose')

class LocalRunner:
    """Handles running agents locally."""
    
    def __init__(self, log_dir: str, max_concurrent: int = 1, benchmark: Optional[BaseBenchmark] = None):
        self.log_dir = log_dir
        self.max_concurrent = max_concurrent
        self.temp_dirs: list[str] = []
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._file_lock = asyncio.Lock()
        self.benchmark = benchmark

    async def run_agent(self, dataset: Dict[str, Any], agent_function: str, agent_dir: str, agent_args: Dict[str, Any], run_id: str, benchmark: Optional[BaseBenchmark] = None, progress: Optional[Progress] = None, task: Optional[TaskID] = None) -> Dict[str, Any]:
        self.benchmark = benchmark
        run_dir = benchmark.get_run_dir(run_id) if benchmark else f"results/{run_id}"
        submissions_file = os.path.join(run_dir, f"{run_id}_RAW_SUBMISSIONS.jsonl")
        
        tasks = [self._process_task(task_id, input_data, agent_function, agent_dir, agent_args, run_id, submissions_file, progress, task) for task_id, input_data in dataset.items()]
        results = await asyncio.gather(*tasks)
        
        return {k: v for d in results if d for k, v in d.items()}

    async def _process_task(self, task_id: str, input_data: Any, agent_function: str, agent_dir: str, agent_args: Dict[str, Any], run_id: str, submissions_file: str, progress: Optional[Progress] = None, task: Optional[TaskID] = None) -> Optional[Dict[str, Any]]:
        async with self._semaphore:
            result = await self._run_single_task(task_id, input_data, agent_function, agent_dir, agent_args, run_id)
            if result:
                async with self._file_lock:
                    with open(submissions_file, "a") as f:
                        json.dump(result, f)
                        f.write("\n")
            if progress and task is not None:
                progress.update(task, advance=1)
            return result

    async def _run_single_task(self, task_id: str, input_data: Any, agent_function: str, agent_dir: str, agent_args: Dict[str, Any], run_id: str) -> Optional[Dict[str, Any]]:
        temp_dir = Path(f"/tmp/agent_run_{uuid.uuid4()}")
        temp_dir.mkdir(parents=True, exist_ok=True)
        self.temp_dirs.append(str(temp_dir))

        try:
            shutil.copytree(agent_dir, temp_dir, dirs_exist_ok=True)

            with open(temp_dir / "input.json", "w") as f: json.dump({task_id: input_data}, f)
            with open(temp_dir / "agent_args.json", "w") as f: json.dump(agent_args, f)

            if isinstance(input_data, dict) and 'files' in input_data:
                for dest_path, src_path in input_data['files'].items():
                    dest_full_path = temp_dir / dest_path.replace('/root/', '').lstrip('/')
                    dest_full_path.parent.mkdir(parents=True, exist_ok=True)
                    if os.path.isdir(src_path): shutil.copytree(src_path, dest_full_path, dirs_exist_ok=True)
                    else: shutil.copy2(src_path, dest_full_path)

            script = self._create_runner_script(agent_function, task_id, run_id)
            script_path = temp_dir / "run_agent.py"
            with open(script_path, "w") as f: f.write(script)

            process = await asyncio.create_subprocess_exec("python", str(script_path), cwd=str(temp_dir), stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            stdout, stderr = await process.communicate()

            if process.returncode != 0:
                return {task_id: f"ERROR: {stderr.decode() if stderr else 'Unknown error'}"}

            with open(temp_dir / "output.json") as f: return json.load(f)
        except Exception as e:
            return {task_id: f"ERROR: {str(e)}"}
        finally:
            if str(temp_dir) in self.temp_dirs: self.temp_dirs.remove(str(temp_dir))
            shutil.copytree(temp_dir, os.path.join(self.log_dir, task_id), dirs_exist_ok=True)
            shutil.rmtree(temp_dir)

    def _create_runner_script(self, agent_function: str, task_id: str, run_id: str) -> str:
        module_name, function_name = agent_function.rsplit('.', 1)
        return f"""import json, sys, os, importlib.util, traceback, weave

try:
    weave.init('{run_id}')
    with open('input.json') as f: input_data = json.load(f)
    with open('agent_args.json') as f: agent_args = json.load(f)
    spec = importlib.util.spec_from_file_location('{module_name}', os.path.join(os.getcwd(), '{module_name}.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    agent_fn = getattr(module, '{function_name}')
    with weave.attributes({{'weave_task_id': '{task_id}'}}):
        result = agent_fn(input_data, **agent_args)
    with open('output.json', 'w') as f: json.dump(result, f)
except Exception as e:
    with open('error.log', 'w') as f: f.write(f'ERROR: {str(e)}\n{traceback.format_exc()}')
    raise
"""
