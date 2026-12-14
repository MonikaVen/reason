export type Operator = { name: string; pre: string[]; add: string[]; del: string[] }
export type Method = { task: string; pre: string[]; subtasks: string[] }

export function htnSolve(
  operators: Operator[],
  methods: Method[],
  facts: string[],
  rootTask: string,
  blocked: string[] = [],
): string[] | null {
  const blockedSet = new Set(blocked)
  const opByName = new Map(operators.map((op) => [op.name, op]))

  function holds(state: Set<string>, pre: string[]) {
    return pre.every((fact) => state.has(fact))
  }
  function apply(state: Set<string>, op: Operator) {
    const next = new Set(state)
    for (const fact of op.del) next.delete(fact)
    for (const fact of op.add) next.add(fact)
    return next
  }
  function search(state: Set<string>, tasks: string[]): string[] | null {
    if (tasks.length === 0) return []
    const [head, ...rest] = tasks
    if (blockedSet.has(head)) return null
    const op = opByName.get(head)
    if (op) {
      if (!holds(state, op.pre)) return null
      const tail = search(apply(state, op), rest)
      return tail && [op.name, ...tail]
    }
    for (const method of methods.filter((item) => item.task === head)) {
      if (!holds(state, method.pre)) continue
      if (method.subtasks.some((name) => blockedSet.has(name))) continue
      const plan = search(state, [...method.subtasks, ...rest])
      if (plan) return plan
    }
    return null
  }
  return search(new Set(facts), [rootTask])
}

export function executePlan(operators: Operator[], facts: string[], plan: string[]) {
  const opByName = new Map(operators.map((op) => [op.name, op]))
  let state = new Set(facts)
  for (const name of plan) {
    const op = opByName.get(name)
    if (!op || !op.pre.every((fact) => state.has(fact))) return { ok: false, facts: [...state], failedAt: name }
    for (const fact of op.del) state.delete(fact)
    for (const fact of op.add) state.add(fact)
    state = new Set(state)
  }
  return { ok: true, facts: [...state], failedAt: null as string | null }
}

export function overlapScore(query: string, text: string) {
  const left = tokens(query)
  const right = new Set(tokens(text))
  let score = 0
  for (const token of left) if (right.has(token)) score += 1
  return score
}

export function tokens(text: string) {
  const stop = new Set(["the", "a", "an", "of", "to", "and", "is", "what", "which", "who", "where", "in", "on"])
  return text
    .toLowerCase()
    .split(/[^a-z0-9]+/)
    .filter((token) => token.length > 2 && !stop.has(token))
}

export function retrieveMemories<T extends { id: string; text: string }>(query: string, memories: T[], k: number) {
  return memories
    .map((memory) => ({ memory, score: overlapScore(query, memory.text) }))
    .sort((a, b) => b.score - a.score || a.memory.id.localeCompare(b.memory.id))
    .slice(0, k)
}

export type CurriculumStage = { name: string; threshold: number }

export class CurriculumScheduler {
  stage = 0
  private recent: boolean[] = []

  constructor(
    private readonly stages: CurriculumStage[],
    private readonly window: number,
  ) {}

  record(correct: boolean) {
    this.recent.push(correct)
    if (this.recent.length < this.window) return false
    const accuracy = this.recent.filter(Boolean).length / this.recent.length
    const threshold = this.stages[this.stage]?.threshold ?? 1
    if (accuracy + 1e-9 >= threshold && this.stage < this.stages.length - 1) {
      this.stage += 1
      this.recent = []
      return true
    }
    return false
  }
}

export function trainLineWorld(seed: number, episodes = 160) {
  const q = [
    [0, 0],
    [0, 0],
    [0, 0],
  ]
  let state = seed >>> 0
  const rng = () => {
    state = (state + 0x6d2b79f5) >>> 0
    let t = Math.imul(state ^ (state >>> 15), 1 | state)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
  const alpha = 0.6
  const gamma = 0.9
  const epsilon = 0.25
  const transition = (s: number, action: number) => {
    if (s === 2) return { next: 2, reward: 0, done: true }
    const next = action === 1 ? Math.min(2, s + 1) : Math.max(0, s - 1)
    return { next, reward: next === 2 ? 1 : 0, done: next === 2 }
  }
  for (let episode = 0; episode < episodes; episode += 1) {
    let s = 0
    for (let step = 0; step < 12; step += 1) {
      const action = rng() < epsilon ? (rng() < 0.5 ? 0 : 1) : q[s][1] > q[s][0] ? 1 : q[s][0] > q[s][1] ? 0 : 1
      const { next, reward, done } = transition(s, action)
      const future = done ? 0 : Math.max(q[next][0], q[next][1])
      q[s][action] += alpha * (reward + gamma * future - q[s][action])
      s = next
      if (done) break
    }
  }
  const actions: number[] = []
  let cursor = 0
  for (let step = 0; step < 4 && cursor !== 2; step += 1) {
    const action = q[cursor][1] > q[cursor][0] ? 1 : 0
    actions.push(action)
    cursor = action === 1 ? Math.min(2, cursor + 1) : Math.max(0, cursor - 1)
  }
  return { reached: cursor === 2, q, actions }
}
