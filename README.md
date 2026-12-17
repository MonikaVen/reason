# REASON-CTRL

This repository has two parts: a Python research library and an experiment desk.

The library runs Direct Answer, Chain-of-Thought, and Tree-of-Thoughts against GSM8K, MATH-500, and ProofWriter. The desk configures a comparison, shows each reasoning step, and updates the plots after every graded episode. Comparisons run on a Hugging Face model, an OpenAI model, or local vLLM. Gold labels stay off the solver.

Desk writeups:

- [Experiment design](docs/experiment-design.md)
- [Reasoning techniques](docs/reasoning-techniques.md)
- [Datasets](docs/datasets.md)

## Experiment desk

```bash
npm install
npm test
npm run dev
```

Open the local dev server, pick a preset (Arithmetic, Search, Tools, Belief, or Planning), choose a Hugging Face model, and press **Run comparison**.

Set the Hugging Face token under **Hugging Face token** in the desk, or set `HF_TOKEN` for the app from a token at [Hugging Face access tokens](https://huggingface.co/settings/tokens) with permission to call Inference Providers. A key saved in the desk stays on the server until restart and is not shown again. The desk sends chat requests to `https://router.huggingface.co/v1` for the model you select. It does not accept a model URL.

OpenAI is a third solver. Save a key under **OpenAI API key**, or set `OPENAI_API_KEY` for the app from a key at [OpenAI API keys](https://platform.openai.com/api-keys). The desk calls `https://api.openai.com/v1/chat/completions` for GPT-6 Luna, Terra, Sol, or Astra. It does not accept an API host.

After an answer lands, use the thumbs to mark it correct or incorrect. That label is yours. The automatic grade stays beside it.

**All datasets** and **All techniques** select the full catalog. A technique that does not fit a dataset is skipped.

Each comparison belongs to an experiment id. **New experiment** starts a fresh id. Models you run under the same id share one accuracy graph, and **Export trace** downloads that experiment’s log, with one trace for every model. Each trace keeps the steps, prompts, timestamps, tokens, and the datasets with their datapoint counts.

**Export plots** downloads a matplotlib PNG: technique on the vertical axis, accuracy on the horizontal axis, one color per model. The caption names the experiment, the datasets, the datapoint counts, and the techniques.

The trainer learns a technique for each dataset from the graded episodes in the current experiment. Its reward is accuracy minus a token weight, so a cheaper correct answer outranks an expensive one. It does not call a model.

`npm run startup` starts the desk if it is not already up, then serves the models selected in `models.txt` with vLLM. One model is loaded at a time on `127.0.0.1:8000`. The desk also checks ports 8001–8003. Choose **Local vLLM** and the served-model list fills from whatever those servers report. Press Enter in the startup terminal to unload the current model and load the next one.

```bash
npm run startup -- Qwen/Qwen2.5-7B-Instruct Qwen/Qwen2.5-1.5B-Instruct
```

Install vLLM on this machine with `pip install vllm` before the first start. The startup script does not take an API key, a remote host, or a model URL.

The desk procedures are direct answer, chain-of-thought (single and iterative), tree of thoughts (beam, BFS, DFS), self-consistency, ReAct, reflexion, verification, plan-and-execute, debate, hypothesis trees, Bayesian updating, A*, Monte Carlo tree search, hierarchical task networks, replanning, memory retrieval, tabular Q-learning, and a chain-of-thought-then-verify pipeline. Gold labels stay off the task. Search, planning, belief updates, and Q-learning run as algorithms. Text procedures call the shared model interface.

Bundled desk tasks are word arithmetic, Game of 24, entailment, belief updates, grids, an archive lookup, a delivery domain, case memory, and a three-tile line world. These stand in for the external benchmarks. Full dataset downloads and interactive environments such as ScienceWorld are not bundled in the desk.

## Python library 0.1.0

Research library for RT-01 Direct Answer, RT-02 Chain-of-Thought, and RT-03 Tree-of-Thoughts. This is the first implementation milestone, not the full metareasoning/RL system. Python 3.10+ (3.11/3.12 recommended for optional data/math dependencies).

### Install

```bash
uv sync --extra data --extra math --extra plots --extra dev
uv run pytest -q
uv run reason-ctrl techniques
uv run reason-ctrl datasets
```

Alternatively `python -m pip install -e '.[data,math,plots,dev]'`. Only httpx and PyYAML are required for the core library. Extras enable remote datasets, symbolic grading, figures and tests. No models or full datasets are distributed here. Dependency ranges are specified; a resolved lockfile must be generated on an internet-connected machine (`uv lock`).

### Run with Ollama

Install Ollama separately, then run:

```bash
ollama pull llama3.1:8b
ollama serve   # only if the server is not already running
uv run reason-ctrl run --config configs/ollama.yaml --out results/ollama-01
uv run reason-ctrl plot results/ollama-01
```

### Run with vLLM

Install vLLM separately in a compatible GPU environment. Start the server:

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct --host 127.0.0.1 --port 8000
uv run reason-ctrl run --config configs/vllm.yaml --out results/vllm-01
uv run reason-ctrl plot results/vllm-01
```

If the server uses an API key, set `VLLM_API_KEY` in the environment. A model entry with `model: auto`, or with `model` omitted, runs every id that server returns from `GET /v1/models`. The example configs use different models for convenience, not a fair backend comparison. Use the same model/checkpoint, quantization, template and settings for backend comparisons. For a clean direct-answer baseline use a non-thinking model or disable native thinking consistently if supported. The library logs returned content, not private internal reasoning.

### Dataset importers

| Dataset | Source | Default split | Grading |
|---|---|---|---|
| GSM8K | `openai/gsm8k`, main config | test | exact rational numeric equality |
| MATH-500 | `HuggingFaceH4/MATH-500` | test | normalized exact match, then Math-Verify |
| ProofWriter | AllenAI original V2020.12.3 archive | test, OWA depth-5 | True / False / Unknown label accuracy |

```bash
uv run reason-ctrl download gsm8k
uv run reason-ctrl download math500
uv run reason-ctrl download proofwriter --limit 100
uv run reason-ctrl download proofwriter --config '{"world":"OWA","depth":3}'
```

GSM8K and MATH-500 use Hugging Face Datasets, resolving the requested revision to a commit and recording the fingerprint. Pin `revision` in dataset config for published runs. ProofWriter downloads the original archive once into `.cache/reason-ctrl`, hashes it, selects the requested world/depth/split member, and reads it without extracting paths. A local `meta-*.jsonl` or ZIP can be specified with `config: {local_path: ...}`; GSM8K and MATH-500 also accept local original-schema JSONL. A local file is assumed to belong to the requested split; verify its provenance. Set `expected_sha256` for pinned ProofWriter archive integrity. ProofWriter depth is the release subset, not necessarily every question's minimum proof depth. The implementation evaluates entailment labels, not proof validity. The adapter errors on ambiguous archive layouts rather than silently choosing data. OWA is default; CWA changes the prompt and disallows Unknown labels.

Private grading references are held by `BenchmarkExample`, never provided to `ReasoningExecutor` or search judges. Sampling is deterministic across techniques; all methods in a run receive identical task IDs. Use validation or a disjoint development subset to choose hyperparameters; do not tune on test examples.

### Library API

```python
import asyncio
from reason_ctrl import ReasoningExecutor, OllamaAdapter, ExecutionBudget
from reason_ctrl.datasets import GSM8KAdapter
from reason_ctrl.evaluation import evaluate

example = GSM8KAdapter().load(split='test', limit=1)[0]
result = asyncio.run(ReasoningExecutor().execute(
    example.task, 'tree_of_thought',
    {'strategy': 'beam', 'branching_factor': 3, 'beam_width': 2, 'max_depth': 4},
    model=OllamaAdapter('llama3.1:8b'),
    budget=ExecutionBudget(max_total_tokens=65536), seed=42,
))
print(result.final_answer, result.status, result.usage)
print(evaluate(example.task.task_type, example.grading_reference, result.final_answer))
```

- **Direct Answer:** one generation only. Extracts explicit `FINAL ANSWER`, balanced LaTeX `boxed`, or short single-line output. No automatic retries.
- **CoT:** `mode: single` implements conventional single-response step-by-step prompting. `mode: iterative` runs a real external continuation loop. Each call receives prior structured steps and returns a thought, optional answer and termination flag. Config: `max_steps`, `max_tokens`, `temperature`. Partial results are flagged.
- **ToT:** explicit parent-linked search nodes, configurable branching, separate judge calls for each branch, pruning, duplicate/cycle text filtering, beam/BFS/DFS frontiers, search bounds and best evaluated terminal solution selection. Beam search retains the best nonterminal nodes globally at each depth. DFS/BFS revisit remaining branches after a dead end; beam-pruned nodes are not revisited. Config: `strategy`, `branching_factor`, `beam_width`, `max_depth`, `max_expansions`, `min_score`, `stop_score` (optional early stopping), `evaluation_samples`, `max_tokens`, `judge_tokens`, `temperature`. Judge validity is a model estimate, not formal mathematical or logical proof. No hidden benchmark reference is used. Judge samples use temperature 0 by default; repeated samples may not be independent. Search may return a provisional answer, no solution, or budget-exhausted status.

Each technique implements `initialize`, `step`, `is_finished`, `finalize`, `required_capabilities`. `ReasoningExecutor.advance()` supports bounded stepwise execution for future controllers. `ReasoningState.snapshot()` and `.restore()` are JSON-compatible; when resuming within a process keep the same context to preserve budget and RNG call counters. Persisting/reloading the entire execution context across processes, cross-technique state transfer and RL policy training are not implemented yet.

Register a new algorithm with `TechniqueRegistry.register(name, factory)` and pass the registry to `ReasoningExecutor`. Create fresh instances for each episode. `DatasetRegistry.register` similarly supports new adapters. See `core.py`, `reasoning/base.py`, `datasets/base.py` for protocols.

### Budget semantics

Every generation, including ToT judges, goes through one episode context. Limits include output tokens, input + output tokens, LLM calls, iterations and elapsed time. Preflight uses a conservative byte-based estimate for prompt tokens; this can reserve too much or underestimate server-specific hidden/template tokens. Actual reported usage reconciles reservations; when actual usage exceeds a limit the overshoot is logged and execution stops. Failed calls are charged an estimated reservation. Missing token counts are estimated and flagged. Exact hard token caps require a backend-specific tokenizer; cancellation does not guarantee remote inference stops. No automatic retries are hidden from accounting. Equal maximum budgets do not mean equal actual compute: compare both accuracy and consumed resources.

### Experiment outputs

Each output directory contains:

- `manifest.json`: full config, resolved dataset revisions/checksums, task IDs and sample seed.
- `episodes.jsonl`: answer, gold reference, grading method, correctness, status, resource usage and latency for each episode. Keep this private from the solver.
- `trajectories.jsonl`: model calls, raw returned text, intermediate steps, ToT tree, judge scores, pruning and termination.
- `summary.csv` / `summary.json`: accuracy, completion rate, ungraded count, lower/upper accuracy bounds, task-clustered bootstrap intervals, mean tokens, calls, latency.
- `plots/`: per-dataset/model/budget accuracy bars and token-efficiency scatter plots.

Errors and missing answers count in the accuracy denominator. A correct provisional answer can count as correct, but status and completion rate remain separate; define a strict-completion endpoint if needed. Symbolic equivalence uses Math-Verify when exact match fails. Missing verifier/verification errors are reported as ungraded and conservatively counted as incorrect in the plotted accuracy; inspect `ungraded` before claiming results. Math-Verify is not complete for all mathematical objects. The bootstrap groups repeated seeds by question, not by shared ProofWriter theory; a publication-grade analysis should cluster by theory as appropriate and use paired comparisons. Configure multiple seeds and budget levels for the actual study. `run` refuses to overwrite an existing episode log; interrupted runs retain partial JSONL but automatic resumption is not yet implemented.

### Validation and limitations

Tests use deterministic scripts, mock HTTP transport, and synthetic rows matching expected dataset schemas. This checks algorithm behavior, import normalization and leakage boundaries, HTTP request formats, execution and budget accounting. Live datasets, installed Math-Verify symbolic equivalence, Ollama/vLLM GPU inference and empirical benchmark scores must be validated on the deployment machine. No measured model accuracy is claimed. Full agentic tools/environments, controller training and additional reasoning operators are outside this milestone. The experiment desk covers a wider set of procedures on bundled tasks.

### References

- GSM8K: https://huggingface.co/datasets/openai/gsm8k
- MATH-500: https://huggingface.co/datasets/HuggingFaceH4/MATH-500
- ProofWriter: https://arxiv.org/abs/2012.13048 ; original archive: https://aristo-data-public.s3.amazonaws.com/proofwriter/proofwriter-dataset-V2020.12.3.zip
- Direct answer, the standard-prompting baseline: https://arxiv.org/abs/2201.11903
- Chain of thought: https://arxiv.org/abs/2201.11903 and https://arxiv.org/abs/2205.11916
- Tree of thoughts: https://arxiv.org/abs/2305.10601
- Self-consistency: https://arxiv.org/abs/2203.11171
- ReAct: https://arxiv.org/abs/2210.03629
- Reflexion: https://arxiv.org/abs/2303.11366
- Verification: https://arxiv.org/abs/2309.11495
- Plan and execute: https://arxiv.org/abs/2305.04091
- Debate: https://arxiv.org/abs/2305.14325
- Hypothesis tree: https://arxiv.org/abs/2205.11822
- Bayesian update: https://doi.org/10.1098/rstl.1763.0053
- A*: https://doi.org/10.1109/TSSC.1968.300136
- MCTS: https://doi.org/10.1007/11871842_29
- HTN: https://doi.org/10.1613/jair.1141
- Replanning: https://strathprints.strath.ac.uk/2776
- Memory: https://doi.org/10.3233/AIC-1994-7104
- Tabular Q-learning: https://doi.org/10.1007/BF00992698
- Math-Verify: https://github.com/huggingface/Math-Verify
- Ollama API: https://docs.ollama.com/api/chat
- vLLM: https://docs.vllm.ai/en/stable/serving/openai_compatible_server/

Review upstream dataset/model licenses before redistributing data or weights.
