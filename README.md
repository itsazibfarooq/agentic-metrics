# HAL-Lite: Streamlined Evaluation for GAIA and AssistantBench

This repository provides a lightweight, focused evaluation harness for running the GAIA and AssistantBench benchmarks with OpenAI models.

## Setup

1. **Clone the repository:**
   ```bash
   git clone <repository_url> hal-harness-lite
   cd hal-harness-lite
   ```

2. **Create a conda environment:**
   ```bash
   conda create -n hal-lite python=3.12
   conda activate hal-lite
   ```

3. **Install the `hal-lite` package:**
   ```bash
   pip install -e .
   ```

4. **Create a `.env` file:**
   ```bash
   cp .env.template .env
   ```
   Add your `OPENAI_API_KEY` to the `.env` file.

## How to Run Evaluations

The harness uses a command-line interface (CLI) to run evaluations. The basic command structure is:

```bash
hal-eval --benchmark <benchmark_name> --agent_dir <agent_directory> --agent_function <agent_function> --agent_name <agent_name> [OPTIONS]
```

### GAIA Example

To run the GAIA benchmark, you can use the following command:

```bash
hal-eval --benchmark inspect_evals/gaia \
  --agent_dir agents/inspect/gaia \
  --agent_function gaia.default_agent \
  --agent_name "GAIA Agent (gpt-4o)" \
  -A model_name=openai/gpt-4o
```

### AssistantBench Example

To run the AssistantBench benchmark, you can use the following command:

```bash
hal-eval --benchmark assistantbench \
  --agent_dir agents/assistantbench \
  --agent_function main.run \
  --agent_name "AssistantBench Agent (gpt-4o)" \
  -A model_name=openai/gpt-4o
```
