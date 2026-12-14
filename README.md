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

Gold labels stay off the task. Search, planning, belief updates, and Q-learning run as algorithms. Text procedures call the shared model interface. Ollama and vLLM adapters are included.

## Optional model servers

The hosted desk uses the sample solver. To point a local server at Ollama or vLLM, set the endpoint in the environment before `npm run dev`. The browser cannot choose the URL.

- `OLLAMA_BASE_URL` (optional `OLLAMA_MODEL`)
- `VLLM_BASE_URL` (optional `VLLM_MODEL`, `VLLM_API_KEY`)

## Bundled tasks

Word arithmetic, Game of 24, small entailment theories, belief updates, grids, an archive that must be looked up, a delivery domain, case memory, and a three-tile line world. These stand in for the external benchmarks in the development plan (GSM8K, MATH-500, ProofWriter, Game of 24, HotpotQA, Blocksworld, and the rest). Full dataset downloads and interactive environments such as ScienceWorld are not bundled.
