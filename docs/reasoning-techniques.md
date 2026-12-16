# Reasoning techniques

A technique is a procedure around a task. It may call a model, a tool, or neither. It declares the capabilities it needs. If the task does not have them, the episode is skipped.

Text techniques need `text_generation`. Tool techniques also need `tool_access`. The others need `probabilistic`, `searchable_state`, `planning`, `memory`, or `trainable`.

Parameters shown in the desk are listed below. A few limits are fixed in the procedure and are not sliders.

## Direct

[Wei et al., Chain-of-Thought Prompting (2022)](https://arxiv.org/abs/2201.11903), the standard-prompting baseline.

One model call. The prompt asks for `FINAL ANSWER:` only. Temperature is 0. The episode is completed when an answer parses, and invalid when it does not.

## Chain of thought

[Wei et al., Chain-of-Thought Prompting (2022)](https://arxiv.org/abs/2201.11903). The “solve step by step” wording is [Kojima et al., Large Language Models are Zero-Shot Reasoners (2022)](https://arxiv.org/abs/2205.11916).

**Mode** is `single` or `iterative`. The desk default is `single`. **Steps** is 1 to 6 and defaults to 4. It applies only in iterative mode.

Single mode is one call that asks for a step-by-step solution and a final answer line.

Iterative mode asks for one JSON step at a time: a thought, an optional candidate answer, and `done`. The next prompt includes the earlier steps. The loop stops when the model sets `done` with an answer, or at the step limit. A limit with an answer already in hand is `partial`. A limit with none is `no_solution`.

## Tree of thoughts

[Yao et al., Tree of Thoughts (2023)](https://arxiv.org/abs/2305.10601).

**Frontier** is `beam`, `bfs`, or `dfs`. The desk default is beam. **Branches** is 2 to 4 and defaults to 3. **Depth** is 1 to 4 and defaults to 2.

The search starts at an empty root. Each expansion asks for up to the branch limit of distinct next thoughts. A separate judge call, which is not given the reference, returns `valid` and a score from 0 to 1. A node below 0.2, or marked invalid, is pruned. Beam keeps the two highest-scoring children for the next layer. BFS appends children. DFS puts children at the front.

The episode stops at six expansions, or when the frontier is empty. The kept answer is the highest-scoring terminal solution, then the highest-scoring partial answer. If neither exists the status is `no_solution`.

## Self-consistency

[Wang et al., Self-Consistency Improves Chain of Thought Reasoning (2023)](https://arxiv.org/abs/2203.11171).

**Samples** is 3 to 7 and defaults to 5. Temperature is 0.7.

Each sample is an independent call. Answers are grouped by their canonical form. The winner is the largest group. A tie goes to the group whose first sample appeared earliest. If nothing parses, the status is `invalid_output`.

## ReAct

[Yao et al., ReAct (2023)](https://arxiv.org/abs/2210.03629).

Needs a tool-capable task. Up to four steps. Each step is JSON with a thought, an optional tool action, and an optional answer. The tools are `calculator` and `lookup`. The observation is appended to the next prompt. A repeated action is noted and still executed. The episode ends when the model sets `done` with an answer, or at the step limit.

## Reflexion

[Shinn et al., Reflexion (2023)](https://arxiv.org/abs/2303.11366).

Two attempts. The first is a normal answer. A second call critiques that attempt and is told not to replace the answer. The critique is prefixed to the next attempt. The answer is whatever the last attempt parsed. There is no automatic check that the critique was followed.

## Verification

[Dhuliawala et al., Chain-of-Verification (2023)](https://arxiv.org/abs/2309.11495).

One candidate answer, then one JSON check: `supported`, an optional `revised_answer`, and a confidence. A supported claim is kept. An unsupported claim is replaced by the revision when one is present. Otherwise the episode abstains.

## Plan and execute

[Wang et al., Plan-and-Solve Prompting (2023)](https://arxiv.org/abs/2305.04091).

Needs tools. One call returns a JSON plan of steps with ids, titles, dependencies, and optional calculator expressions. Steps run only after their dependencies. Each expression goes to the calculator. The episode answer is the last tool output, or the last title when a step has no expression. Unresolved dependencies end the plan early.

## Debate

[Du et al., Improving Factuality and Reasoning through Multiagent Debate (2023)](https://arxiv.org/abs/2305.14325).

Three independent opening calls at temperature 0.7, then one rebuttal round at temperature 0.4. A judge call must return JSON with an answer. The judge is kept only when that answer matches one of the opening positions. Otherwise the earliest majority of the openings is kept.

## Hypothesis tree

[Jung et al., Maieutic Prompting (2022)](https://arxiv.org/abs/2205.11822).

One call proposes up to four hypotheses, each with text and an answer. Each hypothesis gets a consistency score from a second call. A hypothesis is dropped when it is marked inconsistent or scores below 0.45. The highest remaining score supplies the answer. If none remain, the episode abstains.

## Bayesian update

[Bayes, An Essay towards solving a Problem in the Doctrine of Chances (1763)](https://doi.org/10.1098/rstl.1763.0053).

No model call. Needs a belief-update task. The procedure reads `P(H)`, `P(E|H)`, and `P(E|not H)` from the prompt and computes

`P(H|E) = P(E|H) P(H) / (P(E|H) P(H) + P(E|not H) (1 - P(H)))`.

The answer is that posterior, rounded to six decimals. The trace records the prior, the posterior, and the entropy of `{P(H|E), 1 - P(H|E)}`.

## A*

[Hart, Nilsson, and Raphael, A Formal Basis for the Heuristic Determination of Minimum Cost Paths (1968)](https://doi.org/10.1109/TSSC.1968.300136).

No model call. Needs a search task: Game of 24 or a grid. A* uses an admissible heuristic, reopens a state when a cheaper path is found, and stops at 2,500 expansions. Game of 24 returns the expression. A grid returns the path cost. An exhausted search is `no_solution`.

## MCTS

[Kocsis and Szepesvári, Bandit Based Monte-Carlo Planning (2006)](https://doi.org/10.1007/11871842_29).

No model call. Needs a search task. **Simulations** is 8 to 40 and defaults to 16. UCT uses exploration 1.4. From the current state the search rolls out, then the first action of the best line is taken. That repeats for up to four steps. Game of 24 returns the expression of the reached state. A grid returns the number of actions taken. Missing the goal is `no_solution`.

## HTN

[Nau et al., SHOP2: An HTN Planning System (2003)](https://doi.org/10.1613/jair.1141).

No model call. Needs the delivery domain. A compound task is decomposed by the first method whose preconditions hold. If a method fails, the search backtracks. The answer is the primitive action names joined by commas, or `no_solution` when no decomposition exists.

## Replanning

[Fox, Gerevini, Long, and Serina, Plan Stability: Replanning versus Plan Repair (2006)](https://strathprints.strath.ac.uk/2776).

No model call. Needs the delivery domain. The procedure builds a plan, then treats the operators listed as blocked as unavailable and searches again. The answer is the alternative primitive sequence. If none exists the status is `no_solution`.

## Memory

[Aamodt and Plaza, Case-Based Reasoning (1994)](https://doi.org/10.3233/AIC-1994-7104).

No model call. Needs a case-memory task. Notes are ranked by word overlap with the question. The top two are retrieved. The answer is read from the best note with a small set of patterns (what opens, who keeps, which river, what color). A best score of zero is `no_solution`. Distractor notes stay in the store and should lose the rank.

## Tabular Q

[Watkins and Dayan, Q-learning (1992)](https://doi.org/10.1007/BF00992698).

No model call. Needs the line world. The procedure trains tabular Q-learning for 160 episodes on three tiles, then follows the greedy policy. The answer is `reached` when that policy gets to the goal tile, and `no_solution` when it does not.

## CoT then verify

[Wei et al. (2022)](https://arxiv.org/abs/2201.11903), then [Dhuliawala et al., Chain-of-Verification (2023)](https://arxiv.org/abs/2309.11495).

Single-pass chain of thought, then the verification procedure. The verification prompt includes the chain-of-thought answer and asks the model to verify it. Grading still uses the withheld reference, not the model’s own support flag.
