# benchmark_manager.py

from typing import Dict, Any, Optional
from .benchmarks.base_benchmark import BaseBenchmark
from .benchmarks.inspect_benchmark import InspectBenchmark

class BenchmarkManager:
    def __init__(self, agent_dir: str = 'agent/', config: Optional[Dict[str, Any]] = {}, agent_args: Optional[Dict[str, Any]] = {}):
        self.config = config
        self.agent_dir = agent_dir
        self.agent_args = agent_args
        self.benchmarks = [
                           'inspect_evals/gaia',
                           'assistantbench',
                           ]

    def get_benchmark(self, benchmark_name: str) -> BaseBenchmark:
        """Get benchmark instance for given name"""
        if benchmark_name == "inspect_evals/gaia":
            # GAIA is handled by the inspect benchmark class
            return InspectBenchmark(self.agent_dir, self.config, benchmark_name, self.agent_args)
        elif benchmark_name == 'assistantbench':
            from .benchmarks.assistantbench import AssistantBenchBenchmark
            benchmark = AssistantBenchBenchmark(self.agent_dir, self.config)
        else:
            raise ValueError(f"Unknown benchmark: {benchmark_name}")
        
        return benchmark

    def list_benchmarks(self) -> list[str]:
        return self.benchmarks
