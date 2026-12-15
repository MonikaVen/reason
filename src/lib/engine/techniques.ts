import {
  baseFinalize,
  baseInitialize,
  finish,
  isFinished,
  type ExecutionContext,
  type ReasoningState,
  type ReasoningTask,
  type Technique,
  InvalidOutput,
} from "./core"
import { extractAnswer, jsonObject, canonicalAnswer } from "./extract"
import { astar, game24Domain, graphDomain, gridDomain, mcts, mulberry32, type GridSpec, type SearchDomain } from "./search"
import { executePlan, htnSolve, retrieveMemories, trainLineWorld, type Method, type Operator } from "./planning"
import { entropy, solveBayes } from "./solvers"

export type Params = Record<string, string | number | boolean>

function num(params: Params, key: string, fallback: number, min: number, max: number) {
  const value = params[key]
  const parsed = typeof value === "number" ? value : fallback
  if (!Number.isFinite(parsed)) return fallback
  return Math.min(max, Math.max(min, Math.round(parsed)))
}

function textParam(params: Params, key: string, fallback: string, allowed: string[]) {
  const value = params[key]
  return typeof value === "string" && allowed.includes(value) ? value : fallback
}

function readJson(text: string) {
  try {
    return jsonObject(text)
  } catch (error) {
    throw new InvalidOutput(error instanceof Error ? error.message : "Invalid JSON")
  }
}

abstract class Base implements Technique {
  abstract name: string
  required = ["text_generation"]
  async initialize(task: ReasoningTask, _context: ExecutionContext) {
    return baseInitialize(task)
  }
  abstract step(state: ReasoningState, context: ExecutionContext): Promise<{ state: ReasoningState; terminal: boolean }>
  isFinished(state: ReasoningState) {
    return isFinished(state)
  }
  finalize(state: ReasoningState, context: ExecutionContext) {
    return baseFinalize(this.name, state, context)
  }
}

class DirectAnswer extends Base {
  name = "direct"
  constructor(private readonly maxTokens: number, private readonly temperature: number) {
    super()
  }
  async step(state: ReasoningState, context: ExecutionContext) {
    const text = await context.call(
      `${state.task.prompt}\nReturn only FINAL ANSWER: <answer>.`,
      { purpose: "direct_answer", maxTokens: this.maxTokens, temperature: this.temperature },
    )
    state.currentAnswer = extractAnswer(text)
    state.candidates.push({ answer: state.currentAnswer })
    finish(state, state.currentAnswer ? "completed" : "invalid_output", "single model invocation")
    return { state, terminal: true }
  }
}

class ChainOfThought extends Base {
  name = "chain_of_thought"
  constructor(
    private readonly mode: "single" | "iterative",
    private readonly maxSteps: number,
    private readonly maxTokens: number,
    private readonly temperature: number,
  ) {
    super()
  }
  async initialize(task: ReasoningTask, context: ExecutionContext) {
    const state = await super.initialize(task, context)
    state.techniqueState = { steps: [] }
    return state
  }
  async step(state: ReasoningState, context: ExecutionContext) {
    const steps = state.techniqueState.steps as Record<string, unknown>[]
    if (this.mode === "single") {
      const text = await context.call(
        `${state.task.prompt}\nSolve step by step, then write FINAL ANSWER: <answer> on its own line.`,
        { purpose: "cot_single", maxTokens: this.maxTokens, temperature: this.temperature },
      )
      steps.push({ thought: text })
      state.currentAnswer = extractAnswer(text)
      state.candidates.push({ answer: state.currentAnswer, step: 1 })
      finish(state, state.currentAnswer ? "completed" : "invalid_output", "single-pass CoT")
      return { state, terminal: true }
    }
    const last = steps.length + 1 >= this.maxSteps
    let prompt = `${state.task.prompt}\nPrior steps (continue or correct):\n${JSON.stringify(steps)}\nProduce one useful reasoning step. Return JSON {"thought":"...","candidate_answer":null,"done":false}.`
    if (last) prompt += " This is the last step; provide your best final answer and done=true if possible."
    const data = readJson(
      await context.call(prompt, { purpose: "cot_step", maxTokens: this.maxTokens, temperature: this.temperature, jsonMode: true }),
    )
    const thought = data.thought
    const done = data.done
    const candidate = data.candidate_answer
    if (typeof thought !== "string" || !thought.trim() || typeof done !== "boolean") throw new InvalidOutput("Malformed CoT step")
    if (candidate != null && typeof candidate !== "string") throw new InvalidOutput("Malformed CoT step")
    const answer = typeof candidate === "string" && candidate.trim() ? candidate.trim() : null
    if (done && !answer) throw new InvalidOutput("Terminal CoT step lacks answer")
    steps.push(data)
    state.candidates.push({ step: steps.length, answer })
    if (answer) state.currentAnswer = answer
    await context.emit("cot_step", { step: steps.length, done, candidate_answer: answer, thought })
    if (done) finish(state, "completed", "model declared completion")
    else if (last) finish(state, state.currentAnswer ? "partial" : "no_solution", "CoT step limit")
    return { state, terminal: isFinished(state) }
  }
}

type TotNode = {
  id: number
  parent: number | null
  depth: number
  thought: string
  answer: string | null
  terminal: boolean
  score: number
  valid: boolean
  status: string
}

class TreeOfThoughts extends Base {
  name = "tree_of_thought"
  constructor(
    private readonly branching: number,
    private readonly beam: number,
    private readonly maxDepth: number,
    private readonly maxExpansions: number,
    private readonly strategy: "beam" | "bfs" | "dfs",
    private readonly minScore: number,
    private readonly temperature: number,
  ) {
    super()
  }
  async initialize(task: ReasoningTask, context: ExecutionContext) {
    const state = await super.initialize(task, context)
    const root: TotNode = {
      id: 0, parent: null, depth: 0, thought: "", answer: null, terminal: false, score: 1, valid: true, status: "frontier",
    }
    state.techniqueState = { nodes: [root], frontier: [0], nextLayer: [] as number[], solutions: [] as number[], expansions: 0 }
    return state
  }
  async step(state: ReasoningState, context: ExecutionContext) {
    const store = state.techniqueState as {
      nodes: TotNode[]
      frontier: number[]
      nextLayer: number[]
      solutions: number[]
      expansions: number
      selected?: number
    }
    const nodes = store.nodes
    if (store.frontier.length === 0 && this.strategy === "beam" && store.nextLayer.length > 0) {
      const ranked = [...store.nextLayer].sort((a, b) => nodes[b].score - nodes[a].score || a - b)
      store.frontier = ranked.slice(0, this.beam)
      for (const id of ranked.slice(this.beam)) {
        nodes[id].status = "beam_pruned"
        await context.emit("tot_prune", { node: id, reason: "beam_width" })
      }
      store.nextLayer = []
    }
    if (store.frontier.length === 0 || store.expansions >= this.maxExpansions) {
      this.close(state, store.frontier.length === 0 ? "search exhausted" : "expansion limit")
      return { state, terminal: true }
    }
    const parent = nodes[store.frontier.shift()!]
    parent.status = "expanded"
    store.expansions += 1
    const prefix = pathOf(nodes, parent)
    let prompt = `${state.task.prompt}\nCurrent reasoning path:\n${JSON.stringify(prefix)}\nPropose up to ${this.branching} distinct next reasoning steps. Return JSON {"branches":[{"thought":"...","answer":null,"terminal":false}]}. A terminal branch must include a string answer.`
    if (parent.depth + 1 >= this.maxDepth) prompt += " Last search depth: propose completed solutions where possible."
    let branches: unknown
    try {
      branches = readJson(
        await context.call(prompt, { purpose: "tot_expand", maxTokens: 500, temperature: this.temperature, jsonMode: true }),
      ).branches
    } catch (error) {
      if (!(error instanceof InvalidOutput)) throw error
      parent.status = "invalid_expansion"
      await context.emit("tot_invalid_expansion", { node: parent.id })
      return { state, terminal: false }
    }
    if (!Array.isArray(branches)) {
      parent.status = "invalid_expansion"
      return { state, terminal: false }
    }
    await context.emit("tot_expand", { parent: parent.id, proposed: branches.length, depth: parent.depth })
    const children: number[] = []
    const seen = new Set<string>()
    for (const branch of branches.slice(0, this.branching)) {
      if (!branch || typeof branch !== "object") continue
      const item = branch as Record<string, unknown>
      const thought = typeof item.thought === "string" ? item.thought.trim() : ""
      const terminal = item.terminal === true
      const answer = typeof item.answer === "string" && item.answer.trim() ? item.answer.trim() : null
      if (!thought || (terminal && !answer)) continue
      const key = thought.toLowerCase().replace(/\s+/g, " ")
      if (seen.has(key) || prefix.some((step) => step.toLowerCase().replace(/\s+/g, " ") === key)) continue
      seen.add(key)
      const node: TotNode = {
        id: nodes.length,
        parent: parent.id,
        depth: parent.depth + 1,
        thought,
        answer,
        terminal,
        score: 0,
        valid: false,
        status: "pending",
      }
      nodes.push(node)
      const judgePrompt = `${state.task.prompt}\nEvaluate this candidate reasoning path. No reference answer is available.\n${JSON.stringify({ path: [...prefix, thought], candidate_answer: answer, terminal })}\nReturn JSON {"valid":true,"score":0.0,"reason":"..."}. score is from 0 to 1.`
      try {
        const vote = readJson(
          await context.call(judgePrompt, { purpose: "tot_evaluate", maxTokens: 200, temperature: 0, jsonMode: true }),
        )
        const score = typeof vote.score === "number" ? vote.score : Number.NaN
        if (typeof vote.valid !== "boolean" || !Number.isFinite(score) || score < 0 || score > 1) {
          throw new InvalidOutput("Invalid judge score")
        }
        node.valid = vote.valid
        node.score = vote.valid ? score : 0
      } catch (error) {
        if (!(error instanceof InvalidOutput)) throw error
        await context.emit("tot_invalid_judge", { node: node.id })
      }
      await context.emit("tot_evaluate", { node: node.id, score: node.score, valid: node.valid, terminal, thought })
      if (!node.valid || node.score < this.minScore) {
        node.status = "pruned"
        await context.emit("tot_prune", { node: node.id, reason: "score" })
        continue
      }
      if (node.terminal && node.answer) {
        node.status = "solution"
        store.solutions.push(node.id)
        state.candidates.push({ node: node.id, answer: node.answer, score: node.score })
        state.currentAnswer = bestSolution(nodes, store.solutions)?.answer ?? node.answer
      } else if (node.depth >= this.maxDepth) node.status = "depth_limit"
      else {
        node.status = "frontier"
        children.push(node.id)
      }
    }
    children.sort((a, b) => nodes[b].score - nodes[a].score || a - b)
    if (this.strategy === "beam") store.nextLayer.push(...children)
    else if (this.strategy === "dfs") store.frontier = [...children, ...store.frontier]
    else store.frontier.push(...children)
    if (store.expansions >= this.maxExpansions || (store.frontier.length === 0 && store.nextLayer.length === 0)) {
      this.close(state, store.expansions >= this.maxExpansions ? "expansion limit" : "search exhausted")
    }
    return { state, terminal: isFinished(state) }
  }
  private close(state: ReasoningState, reason: string) {
    const store = state.techniqueState as { nodes: TotNode[]; solutions: number[]; selected?: number }
    const best = bestSolution(store.nodes, store.solutions)
    if (best?.answer) {
      state.currentAnswer = best.answer
      store.selected = best.id
      finish(state, "completed", reason)
      return
    }
    const partial = store.nodes
      .filter((node) => node.valid && node.answer && node.score >= this.minScore)
      .sort((a, b) => b.score - a.score)[0]
    if (partial?.answer) {
      state.currentAnswer = partial.answer
      store.selected = partial.id
      finish(state, "partial", reason)
    } else finish(state, "no_solution", reason)
  }
}

function pathOf(nodes: TotNode[], node: TotNode) {
  const path: string[] = []
  let cursor: TotNode | undefined = node
  while (cursor && cursor.parent != null) {
    path.push(cursor.thought)
    cursor = nodes[cursor.parent]
  }
  return path.reverse()
}

function bestSolution(nodes: TotNode[], ids: number[]) {
  return ids
    .map((id) => nodes[id])
    .sort((a, b) => b.score - a.score || a.depth - b.depth || a.id - b.id)[0]
}

class SelfConsistency extends Base {
  name = "self_consistency"
  constructor(private readonly samples: number, private readonly temperature: number) {
    super()
  }
  async step(state: ReasoningState, context: ExecutionContext) {
    const groups = new Map<string, { answer: string; count: number; firstIndex: number }>()
    for (let index = 0; index < this.samples; index += 1) {
      const text = await context.call(
        `${state.task.prompt}\nIndependent sample ${index + 1}. Write FINAL ANSWER: <answer>.`,
        { purpose: "self_consistency", maxTokens: 256, temperature: this.temperature },
      )
      const answer = extractAnswer(text)
      if (!answer) continue
      const key = canonicalAnswer(answer)
      const existing = groups.get(key)
      if (existing) existing.count += 1
      else groups.set(key, { answer, count: 1, firstIndex: index })
      state.candidates.push({ index, answer, key })
    }
    const ranked = [...groups.values()].sort((a, b) => b.count - a.count || a.firstIndex - b.firstIndex)
    const winner = ranked[0]
    state.techniqueState = {
      votes: ranked.map((group) => ({ answer: group.answer, count: group.count })),
      tieBreak: "most votes, then the earliest sample",
    }
    if (!winner) finish(state, "invalid_output", "no parseable samples")
    else {
      state.currentAnswer = winner.answer
      finish(state, "completed", `majority ${winner.count}/${this.samples}`)
    }
    await context.emit("self_consistency", { votes: state.techniqueState.votes, selected: state.currentAnswer })
    return { state, terminal: true }
  }
}

class ReAct extends Base {
  name = "react"
  required = ["text_generation", "tool_access"]
  constructor(private readonly maxSteps: number) {
    super()
  }
  async initialize(task: ReasoningTask, context: ExecutionContext) {
    const state = await super.initialize(task, context)
    state.techniqueState = { observations: [] as string[], lastAction: "" }
    return state
  }
  async step(state: ReasoningState, context: ExecutionContext) {
    const store = state.techniqueState as { observations: string[]; lastAction: string }
    const prompt = `${state.task.prompt}\nTools: calculator(expression), lookup(query).\nObservations:\n${store.observations.join("\n") || "(none)"}\nChoose the next action as JSON {"thought":"...","action":{"name":"calculator","arguments":{"expression":"1+1"}},"answer":null,"done":false}. Use done=true only with an answer. Set action to null when you answer.`
    const data = readJson(await context.call(prompt, { purpose: "react_step", maxTokens: 320, temperature: 0, jsonMode: true }))
    const thought = typeof data.thought === "string" ? data.thought : ""
    const done = data.done === true
    const answer = typeof data.answer === "string" && data.answer.trim() ? data.answer.trim() : null
    const action = data.action
    state.observations.push({ kind: "thought", text: thought })
    if (action && typeof action === "object") {
      const name = String((action as { name?: unknown }).name ?? "")
      const args = ((action as { arguments?: unknown }).arguments ?? {}) as Record<string, unknown>
      const signature = `${name}:${JSON.stringify(args)}`
      if (signature === store.lastAction) {
        await context.emit("react_repeat", { action: signature })
      }
      store.lastAction = signature
      const observation = await context.callTool(name, args, "react_tool")
      store.observations.push(`Observation: ${observation}`)
      state.observations.push({ kind: "tool", text: `${name} -> ${observation}` })
    }
    if (answer) state.currentAnswer = answer
    const stepCount = state.observations.filter((item) => item.kind === "thought").length
    if (done && answer) finish(state, "completed", "agent declared completion")
    else if (done && !answer) throw new InvalidOutput("ReAct completion lacks an answer")
    else if (stepCount >= this.maxSteps) finish(state, state.currentAnswer ? "partial" : "no_solution", "ReAct step limit")
    return { state, terminal: isFinished(state) }
  }
}

class Reflexion extends Base {
  name = "reflexion"
  constructor(private readonly maxAttempts: number) {
    super()
  }
  async initialize(task: ReasoningTask, context: ExecutionContext) {
    const state = await super.initialize(task, context)
    state.techniqueState = { attempt: 0, reflections: [] as string[] }
    return state
  }
  async step(state: ReasoningState, context: ExecutionContext) {
    const store = state.techniqueState as { attempt: number; reflections: string[] }
    store.attempt += 1
    const memory = store.reflections.length ? `Reflections:\n${store.reflections.join("\n")}` : "No prior reflection."
    const attempt = await context.call(
      `${state.task.prompt}\nAttempt ${store.attempt}. ${memory}\nWrite FINAL ANSWER: <answer>.`,
      { purpose: "reflexion_attempt", maxTokens: 256, temperature: 0 },
    )
    state.currentAnswer = extractAnswer(attempt)
    state.candidates.push({ attempt: store.attempt, answer: state.currentAnswer })
    if (store.attempt >= this.maxAttempts) {
      finish(state, state.currentAnswer ? "completed" : "no_solution", "attempt limit")
      return { state, terminal: true }
    }
    const critique = await context.call(
      `${state.task.prompt}\nCritique this attempt. Do not give a replacement answer.\nAttempt: ${attempt}\nSay what to reconsider.`,
      { purpose: "reflexion_critique", maxTokens: 200, temperature: 0 },
    )
    store.reflections.push(critique.trim())
    state.memoryRefs.push(`attempt-${store.attempt}`)
    state.observations.push({ kind: "reflection", text: critique.trim() })
    await context.emit("reflexion", { attempt: store.attempt, reflection: critique.trim() })
    return { state, terminal: false }
  }
}

class Verification extends Base {
  name = "verification"
  async step(state: ReasoningState, context: ExecutionContext) {
    const proposed = await context.call(
      `${state.task.prompt}\nState a candidate answer.\nReturn only FINAL ANSWER: <answer>.`,
      { purpose: "verify_candidate", maxTokens: 200, temperature: 0 },
    )
    const claim = extractAnswer(proposed)
    const check = readJson(
      await context.call(
        `${state.task.prompt}\nCheck the claim against the problem. Claim: ${claim ?? "(missing)"}\nReturn JSON {"supported":false,"revised_answer":null,"confidence":0.0}.`,
        { purpose: "verify_check", maxTokens: 220, temperature: 0, jsonMode: true },
      ),
    )
    const supported = check.supported === true
    const revised = typeof check.revised_answer === "string" && check.revised_answer.trim() ? check.revised_answer.trim() : null
    const confidence = typeof check.confidence === "number" ? check.confidence : null
    state.techniqueState = { claim, supported, revised, confidence }
    state.uncertainty = confidence == null ? {} : { verification: confidence }
    await context.emit("verification", { claim, supported, revised, confidence })
    if (supported && claim) {
      state.currentAnswer = claim
      finish(state, "completed", "claim supported")
    } else if (revised) {
      state.currentAnswer = revised
      finish(state, "completed", "revised unsupported claim")
    } else finish(state, "abstained", "unsupported claim and no revision")
    return { state, terminal: true }
  }
}

class PlanExecute extends Base {
  name = "plan_execute"
  required = ["text_generation", "tool_access"]
  async step(state: ReasoningState, context: ExecutionContext) {
    const data = readJson(
      await context.call(
        `${state.task.prompt}\nWrite a structured plan as JSON {"steps":[{"id":"s1","title":"...","dependsOn":[],"expression":"1+1"}]}.`,
        { purpose: "plan", maxTokens: 400, temperature: 0, jsonMode: true },
      ),
    )
    const steps = Array.isArray(data.steps) ? data.steps : []
    const done = new Set<string>()
    const outputs = new Map<string, string>()
    const pending = steps.filter((step) => step && typeof step === "object") as Record<string, unknown>[]
    let guard = 0
    while (pending.length && guard < 12) {
      guard += 1
      const readyIndex = pending.findIndex((step) =>
        (Array.isArray(step.dependsOn) ? (step.dependsOn as unknown[]) : []).every((id) => done.has(String(id))),
      )
      if (readyIndex < 0) break
      const step = pending.splice(readyIndex, 1)[0]
      const id = String(step.id ?? guard)
      let output = ""
      if (typeof step.expression === "string" && step.expression.trim()) {
        output = await context.callTool("calculator", { expression: step.expression }, "plan_tool")
      } else output = String(step.title ?? "")
      done.add(id)
      outputs.set(id, output)
      state.plan.push({ id, title: step.title ?? "", expression: step.expression ?? null, output })
    }
    const last = [...outputs.values()].at(-1) ?? null
    state.currentAnswer = last
    finish(state, last ? "completed" : "no_solution", pending.length ? "unresolved dependencies" : "plan executed")
    await context.emit("plan", { steps: state.plan })
    return { state, terminal: true }
  }
}

class Debate extends Base {
  name = "debate"
  constructor(private readonly agents: number, private readonly rounds: number) {
    super()
  }
  async step(state: ReasoningState, context: ExecutionContext) {
    const answers: string[] = []
    for (let agent = 0; agent < this.agents; agent += 1) {
      const text = await context.call(
        `${state.task.prompt}\nYou are an independent debater ${agent + 1}. Do not refer to other debaters.\nWrite FINAL ANSWER: <answer>.`,
        { purpose: "debate_open", maxTokens: 220, temperature: 0.7 },
      )
      const answer = extractAnswer(text)
      if (answer) answers.push(answer)
      state.candidates.push({ agent, answer })
    }
    let notes = answers.map((answer, index) => `Debater ${index + 1}: ${answer}`).join("\n")
    for (let round = 0; round < this.rounds; round += 1) {
      const critique = await context.call(
        `${state.task.prompt}\nCritique the other answers. Positions:\n${notes}\nWrite one objection, then FINAL ANSWER: <answer>.`,
        { purpose: "debate_rebuttal", maxTokens: 220, temperature: 0.4 },
      )
      notes += `\nRound ${round + 1}: ${critique}`
      state.observations.push({ kind: "rebuttal", text: critique })
    }
    const judged = readJson(
      await context.call(
        `${state.task.prompt}\nArbitrate the debate. Positions:\n${notes}\nReturn JSON {"answer":"..."}.`,
        { purpose: "debate_judge", maxTokens: 160, temperature: 0, jsonMode: true },
      ),
    )
    const vote = majority(answers)
    const judgeAnswer = typeof judged.answer === "string" ? judged.answer.trim() : ""
    const acceptable = answers.some((answer) => canonicalAnswer(answer) === canonicalAnswer(judgeAnswer))
    state.currentAnswer = acceptable ? judgeAnswer : vote
    state.techniqueState = { answers, vote, judge: judgeAnswer, tieBreak: "judge if it matches a position, else earliest majority" }
    finish(state, state.currentAnswer ? "completed" : "no_solution", "debate closed")
    await context.emit("debate", state.techniqueState)
    return { state, terminal: true }
  }
}

function majority(answers: string[]) {
  const groups = new Map<string, { answer: string; count: number; first: number }>()
  answers.forEach((answer, index) => {
    const key = canonicalAnswer(answer)
    const existing = groups.get(key)
    if (existing) existing.count += 1
    else groups.set(key, { answer, count: 1, first: index })
  })
  return [...groups.values()].sort((a, b) => b.count - a.count || a.first - b.first)[0]?.answer ?? null
}

class HypothesisTree extends Base {
  name = "hypothesis_tree"
  constructor(private readonly threshold: number) {
    super()
  }
  async step(state: ReasoningState, context: ExecutionContext) {
    const data = readJson(
      await context.call(
        `${state.task.prompt}\nPropose competing hypotheses. Return JSON {"hypotheses":[{"id":"h1","text":"...","answer":"..."}]}.`,
        { purpose: "hypothesis_propose", maxTokens: 400, temperature: 0.4, jsonMode: true },
      ),
    )
    const hypotheses = Array.isArray(data.hypotheses) ? data.hypotheses : []
    const scored: { id: string; text: string; answer: string; score: number; consistent: boolean }[] = []
    for (const item of hypotheses.slice(0, 4)) {
      if (!item || typeof item !== "object") continue
      const hypothesis = item as Record<string, unknown>
      const id = String(hypothesis.id ?? scored.length + 1)
      const text = String(hypothesis.text ?? "")
      const answer = String(hypothesis.answer ?? "")
      const evidence = readJson(
        await context.call(
          `${state.task.prompt}\nScore this hypothesis for consistency with the problem text. Hypothesis: ${text} Answer: ${answer}\nReturn JSON {"score":0.0,"consistent":true}.`,
          { purpose: "hypothesis_score", maxTokens: 160, temperature: 0, jsonMode: true },
        ),
      )
      const score = typeof evidence.score === "number" ? evidence.score : 0
      const consistent = evidence.consistent !== false
      scored.push({ id, text, answer, score, consistent })
      await context.emit("hypothesis", { id, score, consistent, text })
    }
    const alive = scored.filter((item) => item.consistent && item.score >= this.threshold && item.answer.trim())
    alive.sort((a, b) => b.score - a.score)
    state.techniqueState = { scored, eliminated: scored.filter((item) => !alive.includes(item)).map((item) => item.id) }
    if (!alive[0]) finish(state, "abstained", "no hypothesis survived")
    else {
      state.currentAnswer = alive[0].answer
      state.beliefs = Object.fromEntries(scored.map((item) => [item.id, item.score]))
      finish(state, "completed", "best supported hypothesis")
    }
    return { state, terminal: true }
  }
}

class BayesianUpdate extends Base {
  name = "bayesian"
  required = ["probabilistic"]
  async step(state: ReasoningState, context: ExecutionContext) {
    const posterior = solveBayes(state.task.prompt)
    if (!posterior) {
      finish(state, "invalid_output", "could not read prior and likelihoods")
      return { state, terminal: true }
    }
    const prior = Number(state.task.prompt.match(/P\(H\)\s*=\s*([0-9]+(?:\.[0-9]+)?)/)?.[1] ?? "0")
    const value = Number(posterior)
    state.beliefs = { H: value, not_H: Math.round((1 - value) * 1e6) / 1e6 }
    state.uncertainty = { entropy: Math.round(entropy([value, 1 - value]) * 1e6) / 1e6 }
    state.currentAnswer = posterior
    state.techniqueState = { prior, posterior: value }
    await context.emit("bayes_update", { prior, posterior: value, entropy: state.uncertainty.entropy })
    finish(state, "completed", "posterior updated from the stated likelihoods")
    return { state, terminal: true }
  }
}

class SearchTechnique extends Base {
  constructor(
    readonly name: string,
    private readonly kind: "astar" | "mcts",
    private readonly maxExpansions: number,
    private readonly simulations: number,
  ) {
    super()
    this.required = ["searchable_state"]
  }
  async step(state: ReasoningState, context: ExecutionContext) {
    const domain = domainFromTask(state.task)
    if (!domain) {
      finish(state, "unsupported", "no search domain on this task")
      return { state, terminal: true }
    }
    if (this.kind === "astar") {
      const outcome = astar(domain, this.maxExpansions)
      for (const step of outcome.trace) {
        await context.emit("search_expand", { state: step.state, g: step.g, note: step.note })
      }
      state.plan = outcome.actions.map((action) => ({ action }))
      state.techniqueState = { expansions: outcome.expansions, cost: outcome.cost, path: outcome.path }
      if (outcome.status !== "completed") finish(state, "no_solution", "search exhausted")
      else {
        state.currentAnswer = answerFromSearch(state.task, domain, outcome)
        finish(state, "completed", `${outcome.expansions} expansions`)
      }
      return { state, terminal: true }
    }
    let cursor = domain.initial
    const actions: string[] = []
    let sims = 0
    for (let depth = 0; depth < 4 && !domain.isGoal(cursor); depth += 1) {
      const rooted: SearchDomain = { ...domain, initial: cursor }
      const outcome = mcts(rooted, {
        simulations: this.simulations,
        exploration: 1.4,
        rolloutDepth: 3,
        rng: mulberry32(context.seed + depth * 17),
      })
      sims += outcome.expansions
      for (const step of outcome.trace.slice(0, 4)) {
        await context.emit("mcts_visit", { action: step.action, note: step.note, state: step.state })
      }
      const action = outcome.actions[0]
      if (!action) break
      const next = domain.successors(cursor).find((successor) => successor.action === action)
      if (!next) break
      actions.push(action)
      cursor = next.state
    }
    state.techniqueState = { simulations: sims, actions }
    if (!domain.isGoal(cursor)) finish(state, "no_solution", "rollouts did not reach a goal")
    else {
      state.currentAnswer = answerFromSearch(state.task, domain, {
        path: [],
        actions,
        cost: actions.length,
      })
      if (state.task.metadata.domain === "game24" && "expression" in domain) {
        const expression = (domain as { expression(state: string): string | null }).expression(cursor)
        if (expression) state.currentAnswer = expression
      }
      finish(state, "completed", `${sims} simulations`)
    }
    return { state, terminal: true }
  }
}

function domainFromTask(task: ReasoningTask): (SearchDomain & { expression?(state: string): string | null }) | null {
  if (task.metadata.domain === "game24" && Array.isArray(task.metadata.numbers)) {
    return game24Domain(task.metadata.numbers as number[])
  }
  if (task.metadata.domain === "grid" && task.metadata.grid && typeof task.metadata.grid === "object") {
    return gridDomain(task.metadata.grid as GridSpec)
  }
  if (task.metadata.domain === "graph" && Array.isArray(task.metadata.edges)) {
    const edges = task.metadata.edges as { from: string; to: string; cost: number }[]
    const heuristic = (task.metadata.heuristic ?? {}) as Record<string, number>
    return graphDomain(edges, String(task.metadata.start ?? ""), String(task.metadata.goal ?? ""), heuristic)
  }
  return null
}

function answerFromSearch(
  task: ReasoningTask,
  domain: SearchDomain & { expression?(state: string): string | null },
  outcome: { cost: number; path: string[]; actions: string[] },
) {
  if (task.metadata.domain === "game24") {
    return outcome.actions[outcome.actions.length - 1] ?? null
  }
  if (task.metadata.domain === "grid" || task.metadata.domain === "graph") return String(outcome.cost)
  return domain.describe?.(outcome.path.at(-1) ?? "") ?? String(outcome.cost)
}

class HierarchicalTaskNetwork extends Base {
  name = "htn"
  required = ["planning"]
  async step(state: ReasoningState, context: ExecutionContext) {
    const world = readWorld(state.task)
    if (!world) {
      finish(state, "unsupported", "missing planning operators")
      return { state, terminal: true }
    }
    const plan = htnSolve(world.operators, world.methods, world.facts, world.root)
    await context.emit("htn", { plan })
    if (!plan) finish(state, "no_solution", "no decomposition reached the operators")
    else {
      state.plan = plan.map((action) => ({ action }))
      state.currentAnswer = plan.join(", ")
      finish(state, "completed", "primitive sequence")
    }
    return { state, terminal: true }
  }
}

class Replanning extends Base {
  name = "replanning"
  required = ["planning"]
  async step(state: ReasoningState, context: ExecutionContext) {
    const world = readWorld(state.task)
    if (!world) {
      finish(state, "unsupported", "missing planning operators")
      return { state, terminal: true }
    }
    const blocked = Array.isArray(state.task.metadata.blocked) ? (state.task.metadata.blocked as string[]) : []
    const original = htnSolve(world.operators, world.methods, world.facts, world.root)
    const failed = original ? executePlan(world.operators, world.facts, original.filter((name) => !blocked.includes(name))) : null
    const alternative = htnSolve(world.operators, world.methods, world.facts, world.root, blocked)
    await context.emit("replan", { blocked, original, alternative, failedAt: failed?.failedAt ?? null })
    if (!alternative) finish(state, "no_solution", "no alternative plan")
    else {
      state.plan = alternative.map((action) => ({ action }))
      state.currentAnswer = alternative.join(", ")
      state.observations.push({ kind: "failure", text: `Blocked: ${blocked.join(", ") || "none"}` })
      finish(state, "completed", "replaced the invalidated steps")
    }
    return { state, terminal: true }
  }
}

function readWorld(task: ReasoningTask) {
  const operators = task.metadata.operators
  const methods = task.metadata.methods
  const facts = task.metadata.facts
  const root = task.metadata.root
  if (!Array.isArray(operators) || !Array.isArray(methods) || !Array.isArray(facts) || typeof root !== "string") return null
  return {
    operators: operators as Operator[],
    methods: methods as Method[],
    facts: facts as string[],
    root,
  }
}

class MemoryRetrieval extends Base {
  name = "memory"
  required = ["memory"]
  constructor(private readonly topK: number) {
    super()
  }
  async step(state: ReasoningState, context: ExecutionContext) {
    const memories = Array.isArray(state.task.metadata.memories)
      ? (state.task.metadata.memories as { id: string; text: string }[])
      : []
    const ranked = retrieveMemories(state.task.prompt, memories, this.topK)
    state.memoryRefs = ranked.map((item) => item.memory.id)
    state.techniqueState = { retrieved: ranked.map((item) => ({ id: item.memory.id, score: item.score })) }
    await context.emit("memory_retrieve", { retrieved: state.techniqueState.retrieved })
    const top = ranked[0]
    const answer = top && top.score > 0 ? extractMemoryAnswer(state.task.prompt, top.memory.text) : null
    if (!answer) finish(state, "no_solution", "no relevant memory")
    else {
      state.currentAnswer = answer
      finish(state, "completed", `retrieved ${top?.memory.id}`)
    }
    return { state, terminal: true }
  }
}

function extractMemoryAnswer(question: string, text: string) {
  if (/what opens/i.test(question)) return text.match(/The ([a-z0-9 ]+?) opens/i)?.[1] ?? null
  if (/who keeps/i.test(question)) return text.match(/kept by ([A-Z][a-z]+(?: [A-Z][a-z]+)?)/)?.[1] ?? null
  if (/which river|what river/i.test(question)) return text.match(/on the ([A-Za-z]+) river/i)?.[1] ?? null
  if (/what color/i.test(question)) return text.match(/painted ([a-z]+)/i)?.[1] ?? null
  return null
}

class TabularQ extends Base {
  name = "tabular_q"
  required = ["trainable"]
  constructor(private readonly episodes: number) {
    super()
  }
  async step(state: ReasoningState, context: ExecutionContext) {
    const trained = trainLineWorld(context.seed, this.episodes)
    state.techniqueState = { q: trained.q, actions: trained.actions, episodes: this.episodes }
    await context.emit("q_learn", { reached: trained.reached, actions: trained.actions, episodes: this.episodes })
    if (!trained.reached) finish(state, "no_solution", "greedy policy missed the goal")
    else {
      state.currentAnswer = "reached"
      finish(state, "completed", `${this.episodes} training episodes`)
    }
    return { state, terminal: true }
  }
}

class Pipeline extends Base {
  name = "cot_then_verify"
  private inner: Technique | null = null
  private phase = 0
  async initialize(task: ReasoningTask, context: ExecutionContext) {
    const state = await super.initialize(task, context)
    state.techniqueState = { phase: 0, answer: null as string | null }
    this.phase = 0
    this.inner = buildTechnique("chain_of_thought", { mode: "single", maxTokens: 400 })
    return this.inner.initialize(task, context)
  }
  async step(state: ReasoningState, context: ExecutionContext) {
    if (!this.inner) return { state, terminal: true }
    if (!this.inner.isFinished(state)) {
      const result = await this.inner.step(state, context)
      state = result.state
      if (!this.inner.isFinished(state)) return { state, terminal: false }
    }
    if (this.phase === 0) {
      const prior = state.currentAnswer
      this.phase = 1
      this.inner = buildTechnique("verification", {})
      const nextTask: ReasoningTask = {
        ...state.task,
        prompt: `${state.task.prompt}\nA previous chain-of-thought answer was: ${prior ?? "(none)"}. Verify it.`,
      }
      const next = await this.inner.initialize(nextTask, context)
      next.iteration = state.iteration
      next.observations = state.observations
      return { state: next, terminal: false }
    }
    return { state, terminal: true }
  }
}

const BUILDERS: Record<string, (params: Params) => Technique> = {
  direct: (params) => new DirectAnswer(num(params, "maxTokens", 200, 32, 800), Number(params.temperature ?? 0)),
  chain_of_thought: (params) =>
    new ChainOfThought(
      textParam(params, "mode", "iterative", ["single", "iterative"]) as "single" | "iterative",
      num(params, "maxSteps", 4, 1, 8),
      num(params, "maxTokens", 400, 32, 800),
      Number(params.temperature ?? 0),
    ),
  tree_of_thought: (params) =>
    new TreeOfThoughts(
      num(params, "branching", 3, 1, 4),
      num(params, "beam", 2, 1, 4),
      num(params, "maxDepth", 3, 1, 4),
      num(params, "maxExpansions", 6, 1, 12),
      textParam(params, "strategy", "beam", ["beam", "bfs", "dfs"]) as "beam" | "bfs" | "dfs",
      Math.min(1, Math.max(0, Number(params.minScore ?? 0.2))),
      Number(params.temperature ?? 0.3),
    ),
  self_consistency: (params) => new SelfConsistency(num(params, "samples", 5, 3, 7), Number(params.temperature ?? 0.7)),
  react: (params) => new ReAct(num(params, "maxSteps", 4, 1, 6)),
  reflexion: (params) => new Reflexion(num(params, "maxAttempts", 2, 1, 3)),
  verification: () => new Verification(),
  plan_execute: () => new PlanExecute(),
  debate: (params) => new Debate(num(params, "agents", 3, 2, 3), num(params, "rounds", 1, 0, 2)),
  hypothesis_tree: (params) => new HypothesisTree(Math.min(1, Math.max(0, Number(params.threshold ?? 0.45)))),
  bayesian: () => new BayesianUpdate(),
  astar: (params) => new SearchTechnique("astar", "astar", num(params, "maxExpansions", 2500, 10, 4000), 1),
  mcts: (params) => new SearchTechnique("mcts", "mcts", 1, num(params, "simulations", 24, 4, 40)),
  htn: () => new HierarchicalTaskNetwork(),
  replanning: () => new Replanning(),
  memory: (params) => new MemoryRetrieval(num(params, "topK", 2, 1, 4)),
  tabular_q: (params) => new TabularQ(num(params, "episodes", 160, 20, 400)),
  cot_then_verify: () => new Pipeline(),
}

export function buildTechnique(id: string, params: Params = {}): Technique {
  const builder = BUILDERS[id]
  if (!builder) throw new Error(`Unknown technique ${id}`)
  return builder(params)
}

export const TECHNIQUE_IDS = Object.keys(BUILDERS)
