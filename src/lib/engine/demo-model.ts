import type { GenerateOptions, LanguageModel, ModelResponse } from "./core"
import { canonicalAnswer } from "./extract"
import { firstNumber, lastNumber, solveBayes, solveLogic, solveWord, wordExpression } from "./solvers"

export class ScriptedModel implements LanguageModel {
  readonly requests: { role: string; content: string }[][] = []
  constructor(private readonly responses: string[]) {}
  async generate(messages: { role: string; content: string }[]): Promise<ModelResponse> {
    this.requests.push(messages)
    const text = this.responses.shift()
    if (text == null) throw new Error("ScriptedModel response queue exhausted")
    return { text, inputTokens: 20, outputTokens: 10, finishReason: "stop" }
  }
}

/** Sample solver for the bundled tasks. It follows the procedure the prompt asks for. */
export class DemoModel implements LanguageModel {
  async generate(
    messages: { role: string; content: string }[],
    options: GenerateOptions,
  ): Promise<ModelResponse> {
    const user = messages.filter((message) => message.role === "user").at(-1)?.content ?? ""
    const text = reply(user, options.seed ?? 0, options.temperature)
    return {
      text,
      inputTokens: Math.max(1, Math.ceil(user.length / 4)),
      outputTokens: Math.max(1, Math.ceil(text.length / 4)),
      finishReason: "stop",
    }
  }
}

function reply(prompt: string, seed: number, temperature: number) {
  if (prompt.includes("Propose up to")) return totBranches(prompt)
  if (prompt.includes("Evaluate this candidate")) return totJudge(prompt)
  if (prompt.includes("Produce one useful reasoning step")) return cotStep(prompt)
  if (prompt.includes("Choose the next action as JSON")) return react(prompt)
  if (prompt.includes("Critique this attempt")) return "Combine every quantity in the problem, not just the first number."
  if (prompt.includes("Check the claim against the problem")) return verify(prompt)
  if (prompt.includes("State a candidate answer")) return `FINAL ANSWER: ${weakAnswer(prompt)}`
  if (prompt.includes("Write a structured plan as JSON")) return plan(prompt)
  if (prompt.includes("Arbitrate the debate")) return arbitrate(prompt)
  if (prompt.includes("Critique the other answers")) return `The strongest reading uses every quantity.\nFINAL ANSWER: ${strongAnswer(prompt)}`
  if (prompt.includes("independent debater")) return `FINAL ANSWER: ${sampled(prompt, seed, temperature)}`
  if (prompt.includes("Score this hypothesis")) return scoreHypothesis(prompt)
  if (prompt.includes("Propose competing hypotheses")) return hypotheses(prompt)
  if (prompt.includes("Independent sample")) return `FINAL ANSWER: ${sampled(prompt, seed, temperature)}`
  if (prompt.includes("Solve step by step")) return `Work through the quantities.\nFINAL ANSWER: ${strongAnswer(prompt)}`
  if (prompt.includes("Attempt ")) {
    if (prompt.includes("Combine every quantity")) return `FINAL ANSWER: ${strongAnswer(prompt)}`
    return `FINAL ANSWER: ${weakAnswer(prompt)}`
  }
  return `FINAL ANSWER: ${weakAnswer(prompt)}`
}

function strongAnswer(prompt: string) {
  return solveWord(prompt) ?? solveLogic(prompt) ?? solveBayes(prompt) ?? weakAnswer(prompt)
}

function weakAnswer(prompt: string) {
  if (/Facts:/i.test(prompt)) return "Unknown"
  const prior = prompt.match(/P\(H\)\s*=\s*([0-9]+(?:\.[0-9]+)?)/)?.[1]
  if (prior) return prior
  return firstNumber(prompt) ?? "unknown"
}

function sampled(prompt: string, seed: number, temperature: number) {
  const strong = strongAnswer(prompt)
  const weak = weakAnswer(prompt)
  if (temperature < 0.2) return strong
  const bag = [strong, strong, weak, strong, lastNumber(prompt) ?? weak]
  return bag[Math.abs(seed) % bag.length]
}

function cotStep(prompt: string) {
  const prior = prompt.includes("Prior steps") && !prompt.includes("Prior steps (continue or correct):\n[]")
  if (!prior) {
    return JSON.stringify({ thought: "List the quantities before combining them.", candidate_answer: null, done: false })
  }
  return JSON.stringify({
    thought: "Combine every quantity in the problem.",
    candidate_answer: strongAnswer(prompt),
    done: true,
  })
}

function totBranches(prompt: string) {
  const strong = strongAnswer(prompt)
  const weak = weakAnswer(prompt)
  return JSON.stringify({
    branches: [
      { thought: "Use only the first quantity.", answer: weak, terminal: true },
      { thought: "Combine every quantity in the problem.", answer: strong, terminal: true },
      { thought: "Add one to the first quantity and stop.", answer: bump(weak), terminal: true },
    ],
  })
}

function totJudge(prompt: string) {
  const candidate = prompt.match(/"candidate_answer":(".*?"|null)/)?.[1]
  const parsed = candidate && candidate !== "null" ? JSON.parse(candidate) as string : ""
  const strong = strongAnswer(prompt)
  const good = parsed !== "" && canonicalAnswer(parsed) === canonicalAnswer(strong)
  return JSON.stringify({
    valid: good,
    score: good ? 0.92 : 0.12,
    reason: good ? "The candidate uses the quantities in the problem." : "The candidate drops part of the problem.",
  })
}

function bump(value: string) {
  const parsed = Number(value)
  return Number.isFinite(parsed) ? String(parsed + 1) : "unknown"
}

function react(prompt: string) {
  const observations = [...prompt.matchAll(/Observation: ([^\n]+)/g)].map((match) => match[1])
  if (prompt.includes("Amber Library") || prompt.includes("north gate") || prompt.includes("archive")) {
    return reactArchive(prompt, observations)
  }
  if (observations.length === 0) {
    const expression = wordExpression(prompt)
    if (!expression) {
      return JSON.stringify({ thought: "No calculator expression is available.", action: null, answer: "unknown", done: true })
    }
    return JSON.stringify({
      thought: "Send the expression to the calculator.",
      action: { name: "calculator", arguments: { expression } },
      answer: null,
      done: false,
    })
  }
  return JSON.stringify({
    thought: "Report the calculator result.",
    action: null,
    answer: observations[observations.length - 1],
    done: true,
  })
}

function reactArchive(prompt: string, observations: string[]) {
  const joined = observations.join(" ")
  if (/river/i.test(prompt) && /on the ([A-Za-z]+) river/i.test(joined)) {
    const river = joined.match(/on the ([A-Za-z]+) river/i)![1]
    return JSON.stringify({ thought: "The second passage names the river.", action: null, answer: river, done: true })
  }
  if (/year was the Amber Library/i.test(prompt) && /Amber Library/.test(joined) && /(18|19|20)\d{2}/.test(joined)) {
    return JSON.stringify({
      thought: "The library passage includes the year.",
      action: null,
      answer: joined.match(/(18|19|20)\d{2}/)![0],
      done: true,
    })
  }
  if (/who keeps/i.test(prompt) && /kept by ([A-Z][a-z]+(?: [A-Z][a-z]+)?)/.test(joined)) {
    return JSON.stringify({
      thought: "The passage names the keeper.",
      action: null,
      answer: joined.match(/kept by ([A-Z][a-z]+(?: [A-Z][a-z]+)?)/)![1],
      done: true,
    })
  }
  if (observations.length === 0) {
    const query = /Amber Library/i.test(prompt) ? "Amber Library" : "north gate"
    return JSON.stringify({
      thought: "Search the archive for the named record.",
      action: { name: "lookup", arguments: { query } },
      answer: null,
      done: false,
    })
  }
  if (/Kaunas/.test(joined) && !/Nemunas/.test(joined)) {
    return JSON.stringify({
      thought: "The library passage names Kaunas. Look that up.",
      action: { name: "lookup", arguments: { query: "Kaunas" } },
      answer: null,
      done: false,
    })
  }
  if (/brass key/i.test(joined) && !/kept by/i.test(joined)) {
    return JSON.stringify({
      thought: "The log names a brass key. Look that up.",
      action: { name: "lookup", arguments: { query: "brass key" } },
      answer: null,
      done: false,
    })
  }
  return JSON.stringify({ thought: "The archive did not answer this.", action: null, answer: "unknown", done: true })
}

function verify(prompt: string) {
  const claim = prompt.match(/Claim: ([^\n]+)/)?.[1] ?? ""
  const strong = strongAnswer(prompt)
  const supported = claim !== "(missing)" && canonicalAnswer(claim) === canonicalAnswer(strong)
  return JSON.stringify({
    supported,
    revised_answer: supported ? null : strong,
    confidence: supported ? 0.8 : 0.35,
  })
}

function plan(prompt: string) {
  const expression = wordExpression(prompt) ?? "0"
  return JSON.stringify({
    steps: [{ id: "s1", title: "Evaluate the expression", dependsOn: [], expression }],
  })
}

function hypotheses(prompt: string) {
  return JSON.stringify({
    hypotheses: [
      { id: "h1", text: "Use only the first quantity.", answer: weakAnswer(prompt) },
      { id: "h2", text: "Combine every quantity in the problem.", answer: strongAnswer(prompt) },
    ],
  })
}

function scoreHypothesis(prompt: string) {
  const consistent = prompt.includes("Combine every quantity")
  return JSON.stringify({ score: consistent ? 0.9 : 0.15, consistent })
}

function arbitrate(prompt: string) {
  const answers = [...prompt.matchAll(/Debater \d+: ([^\n]+)/g)].map((match) => match[1].trim())
  const groups = new Map<string, { answer: string; count: number; first: number }>()
  answers.forEach((answer, index) => {
    const key = canonicalAnswer(answer)
    const existing = groups.get(key)
    if (existing) existing.count += 1
    else groups.set(key, { answer, count: 1, first: index })
  })
  const winner = [...groups.values()].sort((a, b) => b.count - a.count || a.first - b.first)[0]
  return JSON.stringify({ answer: winner?.answer ?? strongAnswer(prompt) })
}

export class OllamaModel implements LanguageModel {
  constructor(
    private readonly baseUrl: string,
    private readonly model: string,
    private readonly fetchImpl: typeof fetch = fetch,
  ) {}
  async generate(messages: { role: string; content: string }[], options: GenerateOptions): Promise<ModelResponse> {
    const response = await this.fetchImpl(`${this.baseUrl.replace(/\/$/, "")}/api/chat`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: this.model,
        messages,
        stream: false,
        format: options.jsonMode ? "json" : undefined,
        options: { temperature: options.temperature, num_predict: options.maxTokens, seed: options.seed ?? undefined },
      }),
      signal: AbortSignal.timeout(20000),
    })
    if (!response.ok) throw new Error("Ollama request failed")
    const body = (await response.json()) as { message?: { content?: string }; prompt_eval_count?: number; eval_count?: number }
    return {
      text: body.message?.content ?? "",
      inputTokens: body.prompt_eval_count ?? null,
      outputTokens: body.eval_count ?? null,
      finishReason: "stop",
    }
  }
}

export class VllmModel implements LanguageModel {
  constructor(
    private readonly baseUrl: string,
    private readonly model: string,
    private readonly apiKey: string | undefined,
    private readonly fetchImpl: typeof fetch = fetch,
  ) {}
  async generate(messages: { role: string; content: string }[], options: GenerateOptions): Promise<ModelResponse> {
    const headers: Record<string, string> = { "content-type": "application/json" }
    if (this.apiKey) headers.authorization = `Bearer ${this.apiKey}`
    const response = await this.fetchImpl(`${this.baseUrl.replace(/\/$/, "")}/chat/completions`, {
      method: "POST",
      headers,
      body: JSON.stringify({
        model: this.model,
        messages,
        max_tokens: options.maxTokens,
        temperature: options.temperature,
        seed: options.seed ?? undefined,
        stream: false,
        response_format: options.jsonMode ? { type: "json_object" } : undefined,
      }),
      signal: AbortSignal.timeout(20000),
    })
    if (!response.ok) throw new Error("vLLM request failed")
    const body = (await response.json()) as {
      choices?: { message?: { content?: string }; finish_reason?: string }[]
      usage?: { prompt_tokens?: number; completion_tokens?: number }
    }
    return {
      text: body.choices?.[0]?.message?.content ?? "",
      inputTokens: body.usage?.prompt_tokens ?? null,
      outputTokens: body.usage?.completion_tokens ?? null,
      finishReason: body.choices?.[0]?.finish_reason ?? null,
    }
  }
}
