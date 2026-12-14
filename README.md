# REASON-CTRL

Experiment desk for comparing reasoning procedures on the same questions. You configure the datasets, techniques, and budget, then watch each model call, tool result, and search decision as it happens. Accuracy and token charts update when an episode is graded.

The desk ships with a sample solver so a comparison runs without model weights. Scores on that solver show how the procedures differ on the bundled tasks. They are not published model accuracy.

## Run

```bash
npm install
npm test
npm run dev
```

Open the local dev server, pick a preset (Arithmetic, Search, Tools, Belief, or Planning), and press **Run comparison**. Without vLLM, the sample solver runs the comparison.

## Local models

`npm run startup` starts the desk if it is not already up, then serves the models selected in `models.txt` with vLLM. One model is loaded at a time on `127.0.0.1:8000`. When a model is ready, choose **Local vLLM** in the desk and run a comparison. Press Enter in the startup terminal to unload it and load the next model.

```bash
# models.txt — one id per line
# Qwen/Qwen2.5-7B-Instruct

npm run startup
```

You can also pass the selection on the command line: `npm run startup -- Qwen/Qwen2.5-7B-Instruct Qwen/Qwen2.5-1.5B-Instruct`.

Install vLLM on this machine with `pip install vllm` before the first start. The script does not take an API key, a remote host, or a model URL.

## Procedures

Direct answer, chain-of-thought (single and iterative), tree of thoughts (beam, BFS, DFS), self-consistency, ReAct, reflexion, verification, plan-and-execute, debate, hypothesis trees, Bayesian updating, A*, Monte Carlo tree search, hierarchical task networks, replanning, memory retrieval, tabular Q-learning, and a chain-of-thought-then-verify pipeline.

Gold labels stay off the task. Search, planning, belief updates, and Q-learning run as algorithms. Text procedures call the shared model interface.

## Bundled tasks

Word arithmetic, Game of 24, small entailment theories, belief updates, grids, an archive that must be looked up, a delivery domain, case memory, and a three-tile line world. These stand in for the external benchmarks in the development plan (GSM8K, MATH-500, ProofWriter, Game of 24, HotpotQA, Blocksworld, and the rest). Full dataset downloads and interactive environments such as ScienceWorld are not bundled.
