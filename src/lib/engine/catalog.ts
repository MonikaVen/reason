export type ParamField = {
  key: string
  label: string
  kind: "number" | "select"
  min?: number
  max?: number
  options?: string[]
  default: number | string
}

export type PaperLink = {
  citation: string
  href: string
}

export type TechniqueMeta = {
  id: string
  label: string
  blurb: string
  capabilities: string[]
  params: ParamField[]
  papers: PaperLink[]
}

export type DatasetMeta = {
  id: string
  label: string
  blurb: string
  count: number
  capabilities: string[]
}

export const DATASET_CATALOG: DatasetMeta[] = [
  { id: "words", label: "Word arithmetic", blurb: "Counts that take more than one quantity.", count: 8, capabilities: ["text", "tools"] },
  { id: "game24", label: "Game of 24", blurb: "Each number once, expression equals 24.", count: 6, capabilities: ["text", "search"] },
  { id: "logic", label: "Entailment", blurb: "Open-world and closed-world labels.", count: 4, capabilities: ["text"] },
  { id: "bayes", label: "Belief update", blurb: "Prior and two likelihoods.", count: 4, capabilities: ["text", "probability"] },
  { id: "grids", label: "Grid paths", blurb: "Shortest path around walls.", count: 2, capabilities: ["text", "search"] },
  { id: "archive", label: "Archive questions", blurb: "Answers live in a passage, not the question.", count: 3, capabilities: ["text", "tools"] },
  { id: "delivery", label: "Delivery planning", blurb: "Load, drive, unload, including a closed road.", count: 2, capabilities: ["planning"] },
  { id: "memory", label: "Case memory", blurb: "Relevant notes mixed with distractors.", count: 3, capabilities: ["text", "memory"] },
  { id: "line", label: "Line world", blurb: "Three tiles. The policy has to learn the goal.", count: 1, capabilities: ["text", "learning"] },
]

export const TECHNIQUE_CATALOG: TechniqueMeta[] = [
  {
    id: "direct",
    label: "Direct",
    blurb: "One generation and an answer extract.",
    capabilities: ["text"],
    params: [],
    papers: [{ citation: "Wei et al. 2022, standard prompting", href: "https://arxiv.org/abs/2201.11903" }],
  },
  {
    id: "chain_of_thought",
    label: "Chain of thought",
    blurb: "One reasoned reply, or a step loop that can stop early.",
    capabilities: ["text"],
    params: [
      { key: "mode", label: "Mode", kind: "select", options: ["single", "iterative"], default: "single" },
      { key: "maxSteps", label: "Steps", kind: "number", min: 1, max: 6, default: 4 },
    ],
    papers: [
      { citation: "Wei et al. 2022", href: "https://arxiv.org/abs/2201.11903" },
      { citation: "Kojima et al. 2022", href: "https://arxiv.org/abs/2205.11916" },
    ],
  },
  {
    id: "tree_of_thought",
    label: "Tree of thoughts",
    blurb: "Branch, judge, prune, then keep the best terminal.",
    capabilities: ["text"],
    params: [
      { key: "strategy", label: "Frontier", kind: "select", options: ["beam", "bfs", "dfs"], default: "beam" },
      { key: "branching", label: "Branches", kind: "number", min: 2, max: 4, default: 3 },
      { key: "maxDepth", label: "Depth", kind: "number", min: 1, max: 4, default: 2 },
    ],
    papers: [{ citation: "Yao et al. 2023, tree of thoughts", href: "https://arxiv.org/abs/2305.10601" }],
  },
  {
    id: "self_consistency",
    label: "Self-consistency",
    blurb: "Independent samples. Ties go to the earliest majority.",
    capabilities: ["text"],
    params: [{ key: "samples", label: "Samples", kind: "number", min: 3, max: 7, default: 5 }],
    papers: [{ citation: "Wang et al. 2023, self-consistency", href: "https://arxiv.org/abs/2203.11171" }],
  },
  {
    id: "react",
    label: "ReAct",
    blurb: "Thought, tool, observation, then the next thought.",
    capabilities: ["text", "tools"],
    params: [],
    papers: [{ citation: "Yao et al. 2023, ReAct", href: "https://arxiv.org/abs/2210.03629" }],
  },
  {
    id: "reflexion",
    label: "Reflexion",
    blurb: "Attempt, critique, then another attempt with that note.",
    capabilities: ["text"],
    params: [],
    papers: [{ citation: "Shinn et al. 2023", href: "https://arxiv.org/abs/2303.11366" }],
  },
  {
    id: "verification",
    label: "Verification",
    blurb: "Check a claim and revise it, or abstain.",
    capabilities: ["text"],
    params: [],
    papers: [{ citation: "Dhuliawala et al. 2023", href: "https://arxiv.org/abs/2309.11495" }],
  },
  {
    id: "plan_execute",
    label: "Plan and execute",
    blurb: "A dependency-ordered plan, then the calculator.",
    capabilities: ["text", "tools"],
    params: [],
    papers: [{ citation: "Wang et al. 2023, plan-and-solve", href: "https://arxiv.org/abs/2305.04091" }],
  },
  {
    id: "debate",
    label: "Debate",
    blurb: "Separate openings, a rebuttal, then a judge.",
    capabilities: ["text"],
    params: [],
    papers: [{ citation: "Du et al. 2023", href: "https://arxiv.org/abs/2305.14325" }],
  },
  {
    id: "hypothesis_tree",
    label: "Hypothesis tree",
    blurb: "Score competing answers and drop the inconsistent ones.",
    capabilities: ["text"],
    params: [],
    papers: [{ citation: "Jung et al. 2022", href: "https://arxiv.org/abs/2205.11822" }],
  },
  {
    id: "bayesian",
    label: "Bayesian update",
    blurb: "Posterior from the stated prior and likelihoods. No model call.",
    capabilities: ["probability"],
    params: [],
    papers: [{ citation: "Bayes 1763", href: "https://doi.org/10.1098/rstl.1763.0053" }],
  },
  {
    id: "astar",
    label: "A*",
    blurb: "Open set, path cost, admissible heuristic, reopening.",
    capabilities: ["search"],
    params: [],
    papers: [{ citation: "Hart, Nilsson, and Raphael 1968", href: "https://doi.org/10.1109/TSSC.1968.300136" }],
  },
  {
    id: "mcts",
    label: "MCTS",
    blurb: "UCT, rollout, and visit-count selection.",
    capabilities: ["search"],
    params: [{ key: "simulations", label: "Simulations", kind: "number", min: 8, max: 40, default: 16 }],
    papers: [{ citation: "Kocsis and Szepesvári 2006", href: "https://doi.org/10.1007/11871842_29" }],
  },
  {
    id: "htn",
    label: "HTN",
    blurb: "Decompose a compound task and backtrack when a method fails.",
    capabilities: ["planning"],
    params: [],
    papers: [{ citation: "Nau et al. 2003", href: "https://doi.org/10.1613/jair.1141" }],
  },
  {
    id: "replanning",
    label: "Replanning",
    blurb: "Drop blocked operators and search for another plan.",
    capabilities: ["planning"],
    params: [],
    papers: [{ citation: "Fox, Gerevini, Long, and Serina 2006", href: "https://strathprints.strath.ac.uk/2776" }],
  },
  {
    id: "memory",
    label: "Memory",
    blurb: "Rank notes by overlap and answer from the top one.",
    capabilities: ["memory"],
    params: [],
    papers: [{ citation: "Aamodt and Plaza 1994", href: "https://doi.org/10.3233/AIC-1994-7104" }],
  },
  {
    id: "tabular_q",
    label: "Tabular Q",
    blurb: "Train on the line world, then follow the greedy policy.",
    capabilities: ["learning"],
    params: [],
    papers: [{ citation: "Watkins and Dayan 1992", href: "https://doi.org/10.1007/BF00992698" }],
  },
  {
    id: "cot_then_verify",
    label: "CoT then verify",
    blurb: "Chain of thought, then a verification pass on that answer.",
    capabilities: ["text"],
    params: [],
    papers: [
      { citation: "Wei et al. 2022", href: "https://arxiv.org/abs/2201.11903" },
      { citation: "Dhuliawala et al. 2023", href: "https://arxiv.org/abs/2309.11495" },
    ],
  },
]

export const OPENAI_MODELS: { id: string; label: string }[] = [
  { id: "gpt-6-luna", label: "GPT-6 Luna" },
  { id: "gpt-6.1-terra", label: "GPT-6.1 Terra" },
  { id: "gpt-6.2-sol", label: "GPT-6.2 Sol" },
  { id: "gpt-6.3-astra", label: "GPT-6.3 Astra" },
]

export const HUGGINGFACE_MODELS: { id: string; label: string }[] = [
  { id: "mistralai/Ministral-3-3B-Instruct-2512", label: "Ministral 3 3B" },
  { id: "meta-llama/Llama-3.1-8B-Instruct", label: "Llama 3.1 8B Instruct" },
  { id: "Qwen/Qwen2.5-7B-Instruct", label: "Qwen2.5 7B Instruct" },
  { id: "Qwen/Qwen2.5-1.5B-Instruct", label: "Qwen2.5 1.5B Instruct" },
  { id: "google/gemma-2-2b-it", label: "Gemma 2 2B Instruct" },
  { id: "mistralai/Mistral-7B-Instruct-v0.3", label: "Mistral 7B Instruct" },
  { id: "HuggingFaceTB/SmolLM2-1.7B-Instruct", label: "SmolLM2 1.7B Instruct" },
]

export const PRESETS: { id: string; label: string; dataset: string; techniques: string[] }[] = [
  { id: "arithmetic", label: "Arithmetic", dataset: "words", techniques: ["direct", "chain_of_thought", "self_consistency", "reflexion"] },
  { id: "search", label: "Search", dataset: "game24", techniques: ["direct", "astar", "mcts"] },
  { id: "tools", label: "Tools", dataset: "archive", techniques: ["direct", "react"] },
  { id: "belief", label: "Belief", dataset: "bayes", techniques: ["direct", "bayesian", "chain_of_thought"] },
  { id: "planning", label: "Planning", dataset: "delivery", techniques: ["htn", "replanning"] },
]
