import assert from "node:assert/strict"
import { describe, it } from "node:test"
import { executeEpisode, snapshot, restore, type Budget } from "./core"
import { assertBundledAnswers, DATASETS } from "./datasets"
import { HUGGINGFACE_CHAT_URL, OPENAI_CHAT_URL, HuggingFaceModel, OpenAIModel, ScriptedModel, VllmModel, isHuggingFaceModelId, isOpenAIModelId, openAIChatBody } from "./demo-model"
import { summarize } from "./experiment"
import { expressionHits24, gradeExample } from "./grade"
import { evalExpr, Frac } from "./math"
import { CurriculumScheduler, executePlan, htnSolve, retrieveMemories, trainLineWorld } from "./planning"
import { astar, graphDomain, mcts, mulberry32 } from "./search"
import { solveBayes } from "./solvers"
import { buildTechnique } from "./techniques"
import { toolsForTask } from "./tools"

const budget: Budget = {
  maxTotalTokens: 20000,
  maxOutputTokens: 8000,
  maxLlmCalls: 40,
  maxToolCalls: 12,
  maxIterations: 20,
  maxSeconds: 20,
}

const shop = DATASETS.find((dataset) => dataset.id === "words")!.examples[0]

describe("arithmetic and grading", () => {
  it("evaluates expressions with fractions and rejects eval tricks", () => {
    assert.equal(evalExpr("(1/2)*8")?.toString(), "4")
    assert.equal(evalExpr("6/(1-3/4)")?.toString(), "24")
    assert.equal(evalExpr("process.exit(1)"), null)
    assert.equal(expressionHits24("(6+(6+(6+6)))", [6, 6, 6, 6]), true)
    assert.equal(expressionHits24("6*4", [6, 6, 6, 6]), false)
  })

  it("matches the bundled references", () => {
    assert.doesNotThrow(() => assertBundledAnswers())
    const posterior = solveBayes("P(H) = 0.2. P(E|H) = 0.8 and P(E|not H) = 0.1.")
    assert.ok(posterior)
    assert.ok(Math.abs(Number(posterior) - 2 / 3) < 1e-5)
  })
})

describe("techniques", () => {
  it("direct makes one call", async () => {
    const model = new ScriptedModel(["FINAL ANSWER: 4", "unused"])
    const result = await executeEpisode(shop.task, buildTechnique("direct"), model, budget, 1, [], {})
    assert.equal(result.finalAnswer, "4")
    assert.equal(result.status, "completed")
    assert.equal(result.usage.llmCalls, 1)
    assert.equal(model.requests.length, 1)
  })

  it("iterative CoT keeps ordered steps and a partial answer", async () => {
    const model = new ScriptedModel([
      JSON.stringify({ thought: "Add the first two", candidate_answer: null, done: false }),
      JSON.stringify({ thought: "The total is 48", candidate_answer: "48", done: true }),
    ])
    const result = await executeEpisode(
      shop.task,
      buildTechnique("chain_of_thought", { mode: "iterative", maxSteps: 4 }),
      model,
      budget,
      1,
      [],
      {},
    )
    assert.equal(result.finalAnswer, "48")
    assert.equal(result.iterations, 2)
    assert.match(model.requests[1][1].content, /Add the first two/)
  })

  it("stops a partial CoT at the step limit", async () => {
    const model = new ScriptedModel([JSON.stringify({ thought: "Maybe", candidate_answer: "48", done: false })])
    const result = await executeEpisode(
      shop.task,
      buildTechnique("chain_of_thought", { mode: "iterative", maxSteps: 1 }),
      model,
      budget,
      1,
      [],
      {},
    )
    assert.equal(result.status, "partial")
    assert.equal(result.finalAnswer, "48")
  })

  it("prunes a low-scoring thought and keeps the solution", async () => {
    const model = new ScriptedModel([
      JSON.stringify({
        branches: [
          { thought: "Bad assumption", answer: "1", terminal: true },
          { thought: "Add two and two", answer: "4", terminal: true },
        ],
      }),
      JSON.stringify({ valid: false, score: 0.1, reason: "no" }),
      JSON.stringify({ valid: true, score: 0.9, reason: "yes" }),
    ])
    const result = await executeEpisode(
      shop.task,
      buildTechnique("tree_of_thought", { branching: 2, maxDepth: 2, minScore: 0.2 }),
      model,
      budget,
      1,
      [],
      {},
    )
    assert.equal(result.status, "completed")
    assert.equal(result.finalAnswer, "4")
    const nodes = (result.artifacts.techniqueState as { nodes: { status: string }[] }).nodes
    assert.equal(nodes[1].status, "pruned")
  })

  it("selects the earliest majority answer", async () => {
    const model = new ScriptedModel(["FINAL ANSWER: 9", "FINAL ANSWER: 4", "FINAL ANSWER: 4", "FINAL ANSWER: 9", "FINAL ANSWER: 4"])
    const result = await executeEpisode(shop.task, buildTechnique("self_consistency", { samples: 5, temperature: 0 }), model, budget, 1, [], {})
    assert.equal(result.finalAnswer, "4")
  })

  it("feeds a tool observation into the next ReAct prompt", async () => {
    const model = new ScriptedModel([
      JSON.stringify({ thought: "multiply", action: { name: "calculator", arguments: { expression: "12*4" } }, answer: null, done: false }),
      JSON.stringify({ thought: "report", action: null, answer: "48", done: true }),
    ])
    const result = await executeEpisode(shop.task, buildTechnique("react", { maxSteps: 3 }), model, budget, 1, toolsForTask(shop.task.metadata), {})
    assert.equal(result.finalAnswer, "48")
    assert.match(model.requests[1][1].content, /Observation: 48/)
    assert.equal(result.usage.toolCalls, 1)
  })

  it("uses the reflection on the next attempt", async () => {
    const model = new ScriptedModel(["FINAL ANSWER: 12", "Reconsider the product.", "FINAL ANSWER: 48"])
    const result = await executeEpisode(shop.task, buildTechnique("reflexion", { maxAttempts: 2 }), model, budget, 1, [], {})
    assert.equal(result.finalAnswer, "48")
    assert.match(model.requests[2][1].content, /Reconsider the product/)
    assert.equal(result.artifacts.memoryRefs && (result.artifacts.memoryRefs as string[]).length, 1)
  })

  it("revises an unsupported claim or abstains", async () => {
    const revised = new ScriptedModel([
      "FINAL ANSWER: 12",
      JSON.stringify({ supported: false, revised_answer: "48", confidence: 0.4 }),
    ])
    const ok = await executeEpisode(shop.task, buildTechnique("verification"), revised, budget, 1, [], {})
    assert.equal(ok.finalAnswer, "48")
    const abstain = new ScriptedModel(["FINAL ANSWER: 12", JSON.stringify({ supported: false, revised_answer: null, confidence: 0.2 })])
    const stopped = await executeEpisode(shop.task, buildTechnique("verification"), abstain, budget, 1, [], {})
    assert.equal(stopped.status, "abstained")
  })

  it("executes plan steps only after their dependencies", async () => {
    const model = new ScriptedModel([
      JSON.stringify({
        steps: [
          { id: "b", title: "second", dependsOn: ["a"], expression: "40+8" },
          { id: "a", title: "first", dependsOn: [], expression: "12*4" },
        ],
      }),
    ])
    const result = await executeEpisode(shop.task, buildTechnique("plan_execute"), model, budget, 1, toolsForTask({}), {})
    assert.deepEqual(
      (result.artifacts as { plan: { id: string }[] }).plan.map((step) => step.id),
      ["a", "b"],
    )
    assert.equal(result.finalAnswer, "48")
  })

  it("rejects a task that lacks the technique capabilities", async () => {
    const model = new ScriptedModel([])
    const bare = { ...shop.task, capabilities: [] }
    const result = await executeEpisode(bare, buildTechnique("direct"), model, budget, 1, [], {})
    assert.equal(result.status, "unsupported")
    assert.equal(model.requests.length, 0)
  })

  it("stops when the call budget is spent", async () => {
    const model = new ScriptedModel([JSON.stringify({ thought: "a", candidate_answer: null, done: false })])
    const tight: Budget = { ...budget, maxLlmCalls: 1 }
    const result = await executeEpisode(shop.task, buildTechnique("chain_of_thought", { maxSteps: 4 }), model, tight, 1, [], {})
    assert.equal(result.status, "budget_exhausted")
  })

  it("restores a snapshot and continues", async () => {
    const model = new ScriptedModel([
      JSON.stringify({ thought: "first", candidate_answer: null, done: false }),
      JSON.stringify({ thought: "second", candidate_answer: "48", done: true }),
    ])
    const technique = buildTechnique("chain_of_thought", { maxSteps: 4 })
    const { ExecutionContext, freshState } = await import("./core")
    void freshState
    const context = new ExecutionContext(model, budget, 3, 0, () => false)
    let state = await technique.initialize(shop.task, context)
    state.iteration = 1
    const first = await technique.step(state, context)
    state = restore(snapshot(first.state))
    state.iteration = 2
    const second = await technique.step(state, context)
    assert.equal(second.state.currentAnswer, "48")
  })
})

describe("search, belief, planning, memory, and learning", () => {
  it("finds the cheaper path and reopens a closed state", () => {
    const domain = graphDomain(
      [
        { from: "S", to: "A", cost: 5 },
        { from: "S", to: "B", cost: 2 },
        { from: "B", to: "A", cost: 1 },
        { from: "A", to: "G", cost: 4 },
      ],
      "S",
      "G",
      { S: 0, A: 0, B: 4, G: 0 },
    )
    const result = astar(domain, 20)
    assert.equal(result.status, "completed")
    assert.equal(result.cost, 7)
    assert.deepEqual(result.actions, ["S->B", "B->A", "A->G"])
  })

  it("handles a zero-cost edge and an unreachable goal", () => {
    const zero = graphDomain(
      [
        { from: "S", to: "A", cost: 0 },
        { from: "A", to: "A", cost: 0 },
        { from: "A", to: "G", cost: 1 },
        { from: "S", to: "G", cost: 5 },
      ],
      "S",
      "G",
    )
    assert.equal(astar(zero, 20).cost, 1)
    const blocked = graphDomain([{ from: "S", to: "A", cost: 1 }], "S", "G")
    assert.equal(astar(blocked, 10).status, "no_solution")
  })

  it("sends more visits to the rewarding branch", () => {
    const domain = {
      initial: "root",
      successors(state: string) {
        if (state !== "root") return []
        return [
          { action: "L", state: "L", cost: 1 },
          { action: "R", state: "R", cost: 1 },
        ]
      },
      isGoal: (state: string) => state === "L" || state === "R",
      heuristic: () => 0,
      reward: (state: string) => (state === "R" ? 1 : 0),
    }
    const outcome = mcts(domain, { simulations: 40, exploration: 1.2, rolloutDepth: 2, rng: mulberry32(7) })
    const visits = outcome.extra?.visits as Record<string, number>
    assert.ok(visits.R > visits.L)
  })

  it("solves 6 6 6 6 with A*", async () => {
    const example = DATASETS.find((dataset) => dataset.id === "game24")!.examples[0]
    const result = await executeEpisode(example.task, buildTechnique("astar"), new ScriptedModel([]), budget, 1, [], {})
    assert.equal(result.status, "completed")
    assert.equal(result.usage.llmCalls, 0)
    assert.equal(gradeExample(example, result.finalAnswer).correct, true)
  })

  it("updates a posterior without calling a model", async () => {
    const example = DATASETS.find((dataset) => dataset.id === "bayes")!.examples[0]
    const model = new ScriptedModel([])
    const result = await executeEpisode(example.task, buildTechnique("bayesian"), model, budget, 1, [], {})
    assert.equal(model.requests.length, 0)
    assert.equal(gradeExample(example, result.finalAnswer).correct, true)
    assert.ok(Math.abs((result.artifacts.beliefs as { H: number }).H - 2 / 3) < 1e-5)
    assert.equal((result.artifacts.techniqueState as { prior: number }).prior, 0.2)
  })

  it("backtracks to a method whose preconditions hold", () => {
    const delivery = DATASETS.find((dataset) => dataset.id === "delivery")!.examples[0]
    const meta = delivery.task.metadata
    const plan = htnSolve(meta.operators as never, meta.methods as never, meta.facts as string[], "deliver")
    assert.deepEqual(plan, ["load", "driveAB", "unloadB"])
    const executed = executePlan(meta.operators as never, meta.facts as string[], plan!)
    assert.equal(executed.ok, true)
    assert.ok(executed.facts.includes("at(pkg,B)"))
  })

  it("replans around a blocked operator", async () => {
    const example = DATASETS.find((dataset) => dataset.id === "delivery")!.examples[1]
    const result = await executeEpisode(example.task, buildTechnique("replanning"), new ScriptedModel([]), budget, 1, [], {})
    assert.equal(gradeExample(example, result.finalAnswer).correct, true)
    assert.match(result.finalAnswer ?? "", /driveAB/)
    assert.doesNotMatch(result.finalAnswer ?? "", /driveAC/)
  })

  it("retrieves the relevant memory and ignores the others", () => {
    const example = DATASETS.find((dataset) => dataset.id === "memory")!.examples[0]
    const memories = example.task.metadata.memories as { id: string; text: string }[]
    const ranked = retrieveMemories(example.task.prompt, memories, 2)
    assert.equal(ranked[0].memory.id, "key")
    assert.ok(ranked[0].score > ranked[1].score)
  })

  it("learns to reach the goal and advances the curriculum only after the threshold", () => {
    const trained = trainLineWorld(4, 180)
    assert.equal(trained.reached, true)
    assert.ok(trained.q[0][1] > trained.q[0][0])
    const curriculum = new CurriculumScheduler(
      [
        { name: "easy", threshold: 0.5 },
        { name: "hard", threshold: 0.5 },
      ],
      2,
    )
    assert.equal(curriculum.record(false), false)
    assert.equal(curriculum.record(false), false)
    assert.equal(curriculum.stage, 0)
    assert.equal(curriculum.record(true), false)
    assert.equal(curriculum.record(true), true)
    assert.equal(curriculum.stage, 1)
  })
})

describe("experiment stream", () => {
  it("keeps the grading reference out of the solver prompt", async () => {
    const example = DATASETS.find((dataset) => dataset.id === "archive")!.examples[0]
    assert.equal(example.gradingReference, "Nemunas")
    assert.equal(example.task.prompt.includes("Nemunas"), false)
    const model = new ScriptedModel([
      JSON.stringify({ thought: "Look up the library.", action: { name: "lookup", arguments: { query: "Amber Library" } }, answer: null, done: false }),
      JSON.stringify({ thought: "Look up the city.", action: { name: "lookup", arguments: { query: "Kaunas" } }, answer: null, done: false }),
      JSON.stringify({ thought: "The passage names the river.", action: null, answer: "Nemunas", done: true }),
    ])
    const result = await executeEpisode(example.task, buildTechnique("react", { maxSteps: 4 }), model, budget, 2, toolsForTask(example.task.metadata), {})
    assert.equal(model.requests[0].map((message) => message.content).join("\n").includes("Nemunas"), false)
    assert.equal(gradeExample(example, result.finalAnswer).correct, true)
  })

  it("updates the summary after every graded episode", () => {
    const rows = summarize([
      episode("direct", true),
      episode("direct", false),
    ])
    assert.equal(rows[0].episodes, 2)
    assert.equal(rows[0].accuracy, 0.5)
  })
})

describe("model adapters", () => {
  it("accepts a hub id and rejects a url", () => {
    assert.equal(isHuggingFaceModelId("Qwen/Qwen2.5-7B-Instruct"), true)
    assert.equal(isHuggingFaceModelId("mistralai/Ministral-3-3B-Instruct-2512"), true)
    assert.equal(isHuggingFaceModelId("Qwen/Qwen2.5-7B-Instruct:featherless-ai"), true)
    assert.equal(isHuggingFaceModelId("https://router.huggingface.co/v1"), false)
    assert.equal(isOpenAIModelId("gpt-6-luna"), true)
    assert.equal(isOpenAIModelId("https://api.openai.com/v1"), false)
    assert.equal(isHuggingFaceModelId("../secrets"), false)
  })

  it("posts chat completions to the Hugging Face router", async () => {
    const calls: { url: string; authorization: string | null; model: string }[] = []
    const fetchImpl: typeof fetch = async (input, init) => {
      const body = JSON.parse(String(init?.body)) as { model: string }
      const headers = new Headers(init?.headers)
      calls.push({ url: String(input), authorization: headers.get("authorization"), model: body.model })
      return new Response(JSON.stringify({ choices: [{ message: { content: "4" }, finish_reason: "stop" }], usage: { prompt_tokens: 3, completion_tokens: 1 } }), { status: 200 })
    }
    const model = new HuggingFaceModel("Qwen/Qwen2.5-7B-Instruct", "hf-test-token", fetchImpl)
    await model.generate([{ role: "user", content: "hi" }], { maxTokens: 8, temperature: 0, seed: 1, jsonMode: false })
    assert.deepEqual(calls, [
      {
        url: HUGGINGFACE_CHAT_URL,
        authorization: "Bearer hf-test-token",
        model: "Qwen/Qwen2.5-7B-Instruct",
      },
    ])
  })

  it("includes the router error and not the token", async () => {
    const fetchImpl: typeof fetch = async () => new Response('{"error":"Chat completion model not found"}', { status: 404 })
    const model = new HuggingFaceModel("mistralai/Ministral-3-3B-Instruct-2512", "hf-test-token", fetchImpl)
    await assert.rejects(
      () => model.generate([{ role: "user", content: "hi" }], { maxTokens: 8, temperature: 0, seed: 1, jsonMode: false }),
      (error: unknown) => {
        assert.ok(error instanceof Error)
        assert.match(error.message, /model not found/)
        assert.equal(error.message.includes("hf-test-token"), false)
        return true
      },
    )
  })

  it("posts chat completions to the OpenAI API", async () => {
    const calls: { url: string; authorization: string | null; model: string }[] = []
    const fetchImpl: typeof fetch = async (input, init) => {
      const body = JSON.parse(String(init?.body)) as { model: string }
      const headers = new Headers(init?.headers)
      calls.push({ url: String(input), authorization: headers.get("authorization"), model: body.model })
      return new Response(JSON.stringify({ choices: [{ message: { content: "4" }, finish_reason: "stop" }], usage: { prompt_tokens: 3, completion_tokens: 1 } }), { status: 200 })
    }
    const model = new OpenAIModel("gpt-6-luna", "sk-test-key-abcdefghijklmnopqrstuvwxyz", fetchImpl)
    await model.generate([{ role: "user", content: "hi" }], { maxTokens: 8, temperature: 0, seed: 1, jsonMode: false })
    assert.deepEqual(calls, [
      {
        url: OPENAI_CHAT_URL,
        authorization: "Bearer sk-test-key-abcdefghijklmnopqrstuvwxyz",
        model: "gpt-6-luna",
      },
    ])
  })

  it("sends GPT-6 the parameters OpenAI accepts", () => {
    const luna = openAIChatBody("gpt-6-luna", [], { maxTokens: 200, temperature: 0, seed: 7, jsonMode: false })
    assert.equal(luna.max_completion_tokens, 200)
    assert.equal(luna.reasoning_effort, "none")
    assert.equal("max_tokens" in luna, false)
    const astra = openAIChatBody("gpt-6.3-astra", [], { maxTokens: 200, temperature: 0, seed: 7, jsonMode: false })
    assert.equal(astra.max_completion_tokens, 1024)
    assert.equal("temperature" in astra, false)
    assert.equal("max_tokens" in astra, false)
  })

  it("posts chat completions to the local vLLM server", async () => {
    const calls: { url: string; authorization: string | null; model: string }[] = []
    const fetchImpl: typeof fetch = async (input, init) => {
      const body = JSON.parse(String(init?.body)) as { model: string }
      const headers = new Headers(init?.headers)
      calls.push({ url: String(input), authorization: headers.get("authorization"), model: body.model })
      return new Response(JSON.stringify({ choices: [{ message: { content: "4" }, finish_reason: "stop" }], usage: { prompt_tokens: 3, completion_tokens: 1 } }), { status: 200 })
    }
    const vllm = new VllmModel("http://127.0.0.1:8000/v1", "Qwen/Qwen2.5-7B-Instruct", fetchImpl)
    await vllm.generate([{ role: "user", content: "hi" }], { maxTokens: 8, temperature: 0, seed: 1, jsonMode: true })
    assert.deepEqual(calls, [
      {
        url: "http://127.0.0.1:8000/v1/chat/completions",
        authorization: null,
        model: "Qwen/Qwen2.5-7B-Instruct",
      },
    ])
  })
})

function episode(technique: string, correct: boolean) {
  return {
    index: 0,
    dataset: "Word arithmetic",
    datasetLabel: "Word arithmetic",
    technique,
    techniqueLabel: technique,
    taskId: "t",
    prompt: "q",
    answer: "1",
    reference: "1",
    correct,
    method: "numeric",
    status: "completed",
    terminationReason: "",
    inputTokens: 10,
    outputTokens: 4,
    llmCalls: 1,
    toolCalls: 0,
    iterations: 1,
    elapsedSeconds: 0.01,
  }
}
