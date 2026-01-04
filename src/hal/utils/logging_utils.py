from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from rich.panel import Panel
from rich.table import Table
from rich import print as rprint
from typing import Optional, Any
import logging
import sys
import os
import json
from datetime import datetime
from rich.box import ROUNDED

console = Console()
main_logger = logging.getLogger('agent_eval')
verbose_logger = logging.getLogger('agent_eval.verbose')

def setup_logging(log_dir: str, run_id: str) -> None:
    log_dir = os.path.abspath(log_dir)
    os.makedirs(log_dir, exist_ok=True)
    
    main_log = os.path.join(log_dir, f"{run_id}.log")
    verbose_log = os.path.join(log_dir, f"{run_id}_verbose.log")
    
    main_logger.setLevel(logging.INFO)
    verbose_logger.setLevel(logging.DEBUG)
    
    main_logger.handlers = [logging.FileHandler(main_log)]
    verbose_logger.handlers = [logging.FileHandler(verbose_log)]
    
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    main_logger.handlers[0].setFormatter(formatter)
    verbose_logger.handlers[0].setFormatter(formatter)

def print_step(message: str):
    console.print(f"[bold cyan]→[/] {message}")
    main_logger.info(f"STEP: {message}")

def print_success(message: str):
    console.print(f"[bold green]✓[/] {message}")
    main_logger.info(f"SUCCESS: {message}")

def print_error(message: str, verbose_log_path: Optional[str] = None):
    console.print(f"[bold red]❌ ERROR: {message}[/]")
    if verbose_log_path:
        console.print(f"[yellow]📝 For details, check: {verbose_log_path}[/]")
    main_logger.error(f"ERROR: {message}")

def print_header(title: str):
    console.print(Panel(f"[bold blue]{title}[/]"))
    main_logger.info(f"=== {title} ===")

def create_progress() -> Progress:
    return Progress(SpinnerColumn(), TextColumn("[bold blue]{task.description}"), BarColumn(), TaskProgressColumn(), console=console)

def print_results_table(results: dict[str, Any]):
    table = Table(title="Evaluation Results", box=ROUNDED)
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    
    metrics = results.get("results", results)
    if isinstance(metrics, dict):
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                table.add_row(key, f"{value:.4f}" if isinstance(value, float) else str(value))
            elif key in ["successful_tasks", "failed_tasks"] and isinstance(value, list):
                table.add_row(key, str(len(value)))

    console.print(table)
    main_logger.info(f"Results: {json.dumps(metrics, indent=2)}")


def print_run_summary(run_id: str, log_dir: str):
    summary = Table(title="Run Summary", show_header=False, box=ROUNDED)
    summary.add_column("Key", style="cyan")
    summary.add_column("Value", style="white")
    summary.add_row("Run ID", run_id)
    summary.add_row("Log Directory", log_dir)
    console.print(summary)
    main_logger.info(f"Run Summary: Run ID={run_id}, Log Directory={log_dir}")

def print_run_config(**kwargs):
    table = Table(title="Run Configuration", show_header=False, box=ROUNDED)
    table.add_column("Parameter", style="cyan")
    table.add_column("Value", style="white")
    for key, value in kwargs.items():
        if value is not None:
            table.add_row(key.replace('_', ' ').title(), str(value))
    console.print(table)
    main_logger.info(f"Run Configuration: {json.dumps(kwargs, indent=2)}")
