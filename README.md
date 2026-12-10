# REASON-CTRL 0.1.0

Research library for RT-01 Direct Answer, RT-02 Chain-of-Thought, and RT-03 Tree-of-Thoughts. This is the first implementation milestone, not the full metareasoning/RL system. Python 3.10+ (3.11/3.12 recommended for optional data/math dependencies).

## Install

Clone the repository (or use the extracted source archive):

```bash
git clone https://github.com/MonikaVen/reason.git
cd reason
```

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) first if needed. From the project root:

```bash
uv sync --extra data --extra math --extra plots --extra dev
uv run pytest -q
uv run reason-ctrl techniques
uv run reason-ctrl datasets
```

Alternatively `python -m pip install -e '.[data,math,plots,dev]'`. Only httpx and PyYAML are required for the core library. Extras enable remote datasets, symbolic grading, figures and tests. No models or full datasets are distributed here. Dependency ranges are specified; a resolved lockfile must be generated on an internet-connected machine (`uv lock`).

## Run with Ollama

Install Ollama separately, then run:

```bash
ollama pull llama3.1:8b
ollama serve   # only if the server is not already running
```

In another terminal:

```bash
uv run reason-ctrl run --config configs/ollama.yaml --out results/ollama-01
uv run reason-ctrl plot results/ollama-01
```

## Run with vLLM

Install vLLM separately in a compatible GPU environment. Start the server:

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct --host 127.0.0.1 --port 8000
```

Then use the library environment:

```bash
uv run reason-ctrl run --config configs/vllm.yaml --out results/vllm-01
uv run reason-ctrl plot results/vllm-01
```

If the server uses an API key, set `VLLM_API_KEY` in the environment. The example configs use different models for convenience, not a fair backend comparison. Use the same model/checkpoint, quantization, template and settings for backend comparisons. For a clean direct-answer baseline use a non-thinking model or disable native thinking consistently if supported. The library logs returned content, not private internal reasoning.

## Dataset importers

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

## Library API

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

### Algorithms and configuration

- **Direct Answer:** one generation only. Extracts explicit `FINAL ANSWER`, balanced LaTeX `boxed`, or short single-line output. No automatic retries.
- **CoT:** `mode: single` implements conventional single-response step-by-step prompting. `mode: iterative` runs a real external continuation loop. Each call receives prior structured steps and returns a thought, optional answer and termination flag. Config: `max_steps`, `max_tokens`, `temperature`. Partial results are flagged.
- **ToT:** explicit parent-linked search nodes, configurable branching, separate judge calls for each branch, pruning, duplicate/cycle text filtering, beam/BFS/DFS frontiers, search bounds and best evaluated terminal solution selection. Beam search retains the best nonterminal nodes globally at each depth. DFS/BFS revisit remaining branches after a dead end; beam-pruned nodes are not revisited. Config: `strategy`, `branching_factor`, `beam_width`, `max_depth`, `max_expansions`, `min_score`, `stop_score` (optional early stopping), `evaluation_samples`, `max_tokens`, `judge_tokens`, `temperature`. Judge validity is a model estimate, not formal mathematical or logical proof. No hidden benchmark reference is used. Judge samples use temperature 0 by default; repeated samples may not be independent. Search may return a provisional answer, no solution, or budget-exhausted status.

Each technique implements `initialize`, `step`, `is_finished`, `finalize`, `required_capabilities`. `ReasoningExecutor.advance()` supports bounded stepwise execution for future controllers. `ReasoningState.snapshot()` and `.restore()` are JSON-compatible; when resuming within a process keep the same context to preserve budget and RNG call counters. Persisting/reloading the entire execution context across processes, cross-technique state transfer and RL policy training are not implemented yet.

Register a new algorithm with `TechniqueRegistry.register(name, factory)` and pass the registry to `ReasoningExecutor`. Create fresh instances for each episode. `DatasetRegistry.register` similarly supports new adapters. See `core.py`, `reasoning/base.py`, `datasets/base.py` for protocols.

## Budget semantics

Every generation, including ToT judges, goes through one episode context. Limits include output tokens, input + output tokens, LLM calls, iterations and elapsed time. Preflight uses a conservative byte-based estimate for prompt tokens; this can reserve too much or underestimate server-specific hidden/template tokens. Actual reported usage reconciles reservations; when actual usage exceeds a limit the overshoot is logged and execution stops. Failed calls are charged an estimated reservation. Missing token counts are estimated and flagged. Exact hard token caps require a backend-specific tokenizer; cancellation does not guarantee remote inference stops. No automatic retries are hidden from accounting. Equal maximum budgets do not mean equal actual compute: compare both accuracy and consumed resources.

## Experiment outputs

Each output directory contains:

- `manifest.json`: full config, resolved dataset revisions/checksums, task IDs and sample seed.
- `episodes.jsonl`: answer, gold reference, grading method, correctness, status, resource usage and latency for each episode. Keep this private from the solver.
- `trajectories.jsonl`: model calls, raw returned text, intermediate steps, ToT tree, judge scores, pruning and termination.
- `summary.csv` / `summary.json`: accuracy, completion rate, ungraded count, lower/upper accuracy bounds, task-clustered bootstrap intervals, mean tokens, calls, latency.
- `plots/`: per-dataset/model/budget accuracy bars and token-efficiency scatter plots.

Errors and missing answers count in the accuracy denominator. A correct provisional answer can count as correct, but status and completion rate remain separate; define a strict-completion endpoint if needed. Symbolic equivalence uses Math-Verify when exact match fails. Missing verifier/verification errors are reported as ungraded and conservatively counted as incorrect in the plotted accuracy; inspect `ungraded` before claiming results. Math-Verify is not complete for all mathematical objects. The bootstrap groups repeated seeds by question, not by shared ProofWriter theory; a publication-grade analysis should cluster by theory as appropriate and use paired comparisons. Configure multiple seeds and budget levels for the actual study. `run` refuses to overwrite an existing episode log; interrupted runs retain partial JSONL but automatic resumption is not yet implemented.

## Validation and limitations

Tests use deterministic scripts, mock HTTP transport, and synthetic rows matching expected dataset schemas. This checks algorithm behavior, import normalization and leakage boundaries, HTTP request formats, execution and budget accounting. Live datasets, installed Math-Verify symbolic equivalence, Ollama/vLLM GPU inference and empirical benchmark scores must be validated on the deployment machine. No measured model accuracy is claimed. Full agentic tools/environments, controller training and additional reasoning operators are outside this milestone.

## References / upstream sources

- GSM8K: https://huggingface.co/datasets/openai/gsm8k
- MATH-500: https://huggingface.co/datasets/HuggingFaceH4/MATH-500
- ProofWriter: https://arxiv.org/abs/2012.13048 ; original archive: https://aristo-data-public.s3.amazonaws.com/proofwriter/proofwriter-dataset-V2020.12.3.zip
- CoT: https://arxiv.org/abs/2201.11903
- ToT: https://arxiv.org/abs/2305.10601
- Math-Verify: https://github.com/huggingface/Math-Verify
- Ollama API: https://docs.ollama.com/api/chat
- vLLM: https://docs.vllm.ai/en/stable/serving/openai_compatible_server/

Review upstream dataset/model licenses before redistributing data or weights.
