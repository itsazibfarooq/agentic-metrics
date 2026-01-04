import os
import json
import asyncio
import shutil
import uuid
import tempfile
import docker
import logging
from typing import Dict, Any, Optional, List
from pathlib import Path
from ..benchmarks.base_benchmark import BaseBenchmark
from rich.progress import Progress, TaskID
from dotenv import dotenv_values

verbose_logger = logging.getLogger('agent_eval.verbose')
DOCKER_IMAGE_NAME = "hal-agent-runner:latest"

class DockerRunner:
    """Handles running agents in Docker containers."""
    
    def __init__(self, log_dir: str, max_concurrent: int = 1, benchmark: Optional[BaseBenchmark] = None):
        self.log_dir = log_dir
        self.max_concurrent = max_concurrent
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._file_lock = asyncio.Lock()
        self.benchmark = benchmark
        self.docker_client = docker.from_env()
        self._check_docker_available()
        self._ensure_docker_image()
        
    def _check_docker_available(self) -> None:
        try:
            self.docker_client.version()
        except docker.errors.DockerException as e:
            raise RuntimeError("Docker is not available. Please install Docker.") from e
    
    def _ensure_docker_image(self) -> None:
        try:
            self.docker_client.images.get(DOCKER_IMAGE_NAME)
        except docker.errors.ImageNotFound:
            dockerfile_dir = os.path.join(os.path.dirname(__file__), "docker")
            if not os.path.exists(dockerfile_dir):
                os.makedirs(dockerfile_dir)
            dockerfile_path = os.path.join(dockerfile_dir, "Dockerfile")
            with open(dockerfile_path, "w") as f:
                f.write("""FROM python:3.12-slim

WORKDIR /workspace

RUN pip install --no-cache-dir poetry

COPY pyproject.toml poetry.lock*
RUN poetry config virtualenvs.create false && poetry install --no-dev --no-root

COPY . .
""")
            self.docker_client.images.build(path=dockerfile_dir, tag=DOCKER_IMAGE_NAME)
        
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
        temp_dir = Path(tempfile.mkdtemp())
        container_id = f"agentrun--{uuid.uuid4()}"
        try:
            shutil.copytree(agent_dir, temp_dir, dirs_exist_ok=True)
            with open(temp_dir / "input.json", "w") as f: json.dump({task_id: input_data}, f)
            with open(temp_dir / "agent_args.json", "w") as f: json.dump(agent_args, f)

            script = self._create_runner_script(agent_function, task_id, run_id)
            with open(temp_dir / "run_agent.py", "w") as f: f.write(script)
            
            container = self.docker_client.containers.run(DOCKER_IMAGE_NAME, name=container_id, detach=True, volumes={str(temp_dir): {'bind': '/workspace', 'mode': 'rw'}}, working_dir='/workspace')
            
            env_vars = dotenv_values(".env")
            exec_log = container.exec_run(f"env {' '.join([f'{k}={v}' for k, v in env_vars.items()])} python run_agent.py")

            if exec_log.exit_code != 0:
                return {task_id: f"ERROR: {exec_log.output.decode('utf-8')}"}

            with open(temp_dir / "output.json") as f:
                return json.load(f)
        except Exception as e:
            return {task_id: f"ERROR: {str(e)}"}
        finally:
            if self.log_dir:
                shutil.copytree(temp_dir, os.path.join(self.log_dir, task_id), dirs_exist_ok=True)
            shutil.rmtree(temp_dir)
            try:
                container = self.docker_client.containers.get(container_id)
                container.stop()
                container.remove()
            except docker.errors.NotFound:
                pass

    def _create_runner_script(self, agent_function: str, task_id: str, run_id: str) -> str:
        module_name, func_name = agent_function.rsplit('.', 1)
        return f"""import json
import sys
import os
from {module_name} import {func_name}

sys.path.append('/workspace')

with open('input.json') as f: task_data = json.load(f)
with open('agent_args.json') as f: agent_args = json.load(f)

result = {func_name}(task_data, **agent_args)

with open('output.json', 'w') as f: json.dump(result, f)
"""
