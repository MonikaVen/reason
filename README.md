# REASON-CTRL

Experiment desk for comparing reasoning procedures on the same questions. You configure the datasets, techniques, and budget, then watch each model call, tool result, and search decision as it happens. Accuracy and token charts update when an episode is graded.

The desk ships with a sample solver so a comparison runs without model weights. Scores on that solver show how the procedures differ on the bundled tasks. They are not published model accuracy.

## Run

```bash
npm install
npm test
npm run dev
```

Open the local dev server, pick a preset (Arithmetic, Search, Tools, Belief, or Planning), and press **Run comparison**.

## Procedures

Direct answer, chain-of-thought (single and iterative), tree of thoughts (beam, BFS, DFS), self-consistency, ReAct, reflexion, verification, plan-and-execute, debate, hypothesis trees, Bayesian updating, A*, Monte Carlo tree search, hierarchical task networks, replanning, memory retrieval, tabular Q-learning, and a chain-of-thought-then-verify pipeline.

Gold labels stay off the task. Search, planning, belief updates, and Q-learning run as algorithms. Text procedures call the shared model interface.

## Local vLLM

Models run on this machine through vLLM. The sample solver stays available when that server is not running.

```bash
npm run vllm
```

That serves `Qwen/Qwen2.5-7B-Instruct` on `http://127.0.0.1:8000/v1` and refuses any other host. In another terminal:

```bash
VLLM_BASE_URL=http://127.0.0.1:8000/v1 npm run dev
```

Optional environment variables, shared by the script and the desk:

- `VLLM_MODEL` (default `Qwen/Qwen2.5-7B-Instruct`)
- `VLLM_PORT` (default `8000`)
- `VLLM_API_KEY` when the server should require a bearer token
- `VLLM_BASE_URL` for the desk, including the `/v1` suffix

The browser cannot choose the URL. Install vLLM on the GPU machine with `pip install vllm` before the first start. Extra server flags go after the npm script, for example `npm run vllm -- --dtype float16`.

## Bundled tasks

Word arithmetic, Game of 24, small entailment theories, belief updates, grids, an archive that must be looked up, a delivery domain, case memory, and a three-tile line world. These stand in for the external benchmarks in the development plan (GSM8K, MATH-500, ProofWriter, Game of 24, HotpotQA, Blocksworld, and the rest). Full dataset downloads and interactive environments such as ScienceWorld are not bundled.
