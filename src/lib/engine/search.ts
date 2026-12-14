import { Frac } from "./math"

export type Successor = { action: string; state: string; cost: number }

export type SearchDomain = {
  initial: string
  successors(state: string): Successor[]
  isGoal(state: string): boolean
  heuristic(state: string): number
  reward?(state: string): number
  describe?(state: string): string
}

export type SearchTrace = { state: string; action: string | null; g: number; note: string }

export type SearchOutcome = {
  status: "completed" | "no_solution"
  path: string[]
  actions: string[]
  cost: number
  expansions: number
  trace: SearchTrace[]
  extra?: Record<string, unknown>
}

export function astar(domain: SearchDomain, maxExpansions: number): SearchOutcome {
  type OpenNode = { state: string; g: number; f: number }
  const open: OpenNode[] = []
  const gScore = new Map<string, number>([[domain.initial, 0]])
  const parent = new Map<string, { from: string; action: string }>()
  const closed = new Set<string>()
  const trace: SearchTrace[] = []
  open.push({ state: domain.initial, g: 0, f: domain.heuristic(domain.initial) })
  let expansions = 0

  while (open.length > 0 && expansions < maxExpansions) {
    open.sort((a, b) => a.f - b.f || a.g - b.g || a.state.localeCompare(b.state))
    const current = open.shift()!
    if (current.g !== gScore.get(current.state)) continue
    if (domain.isGoal(current.state)) {
      return finish(domain, current.state, parent, gScore.get(current.state) ?? 0, expansions, trace, "completed")
    }
    closed.add(current.state)
    expansions += 1
    if (trace.length < 24) {
      trace.push({
        state: domain.describe?.(current.state) ?? current.state,
        action: null,
        g: current.g,
        note: "expand",
      })
    }
    for (const successor of domain.successors(current.state)) {
      const nextG = current.g + successor.cost
      const best = gScore.get(successor.state)
      if (best !== undefined && nextG >= best) continue
      gScore.set(successor.state, nextG)
      parent.set(successor.state, { from: current.state, action: successor.action })
      if (closed.has(successor.state)) closed.delete(successor.state)
      open.push({
        state: successor.state,
        g: nextG,
        f: nextG + domain.heuristic(successor.state),
      })
    }
  }
  return {
    status: "no_solution",
    path: [],
    actions: [],
    cost: 0,
    expansions,
    trace,
  }
}

function finish(
  domain: SearchDomain,
  goal: string,
  parent: Map<string, { from: string; action: string }>,
  cost: number,
  expansions: number,
  trace: SearchTrace[],
  status: "completed",
): SearchOutcome {
  const states = [goal]
  const actions: string[] = []
  let cursor = goal
  while (parent.has(cursor)) {
    const link = parent.get(cursor)!
    actions.push(link.action)
    states.push(link.from)
    cursor = link.from
  }
  states.reverse()
  actions.reverse()
  return { status, path: states.map((state) => domain.describe?.(state) ?? state), actions, cost, expansions, trace }
}

export type Rng = () => number

export function mulberry32(seed: number): Rng {
  let state = seed >>> 0
  return () => {
    state = (state + 0x6d2b79f5) >>> 0
    let t = Math.imul(state ^ (state >>> 15), 1 | state)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

export function mcts(
  domain: SearchDomain,
  options: { simulations: number; exploration: number; rolloutDepth: number; rng: Rng },
): SearchOutcome {
  type Node = {
    state: string
    parent: Node | null
    action: string | null
    visits: number
    value: number
    children: Node[]
    untried: Successor[]
  }
  const root: Node = {
    state: domain.initial,
    parent: null,
    action: null,
    visits: 0,
    value: 0,
    children: [],
    untried: domain.successors(domain.initial),
  }
  const uct = (node: Node, parentVisits: number) => {
    if (node.visits === 0) return Number.POSITIVE_INFINITY
    return node.value / node.visits + options.exploration * Math.sqrt(Math.log(parentVisits) / node.visits)
  }
  for (let sim = 0; sim < options.simulations; sim += 1) {
    let node = root
    while (node.untried.length === 0 && node.children.length > 0 && !domain.isGoal(node.state)) {
      node = node.children.reduce((best, child) => (uct(child, node.visits) > uct(best, node.visits) ? child : best))
    }
    if (node.untried.length > 0 && !domain.isGoal(node.state)) {
      const index = Math.floor(options.rng() * node.untried.length)
      const successor = node.untried.splice(index, 1)[0]
      const child: Node = {
        state: successor.state,
        parent: node,
        action: successor.action,
        visits: 0,
        value: 0,
        children: [],
        untried: domain.isGoal(successor.state) ? [] : domain.successors(successor.state),
      }
      node.children.push(child)
      node = child
    }
    let state = node.state
    const terminal = (value: string) => domain.successors(value).length === 0 || domain.isGoal(value)
    if (!terminal(state)) {
      for (let depth = 0; depth < options.rolloutDepth; depth += 1) {
        const successors = domain.successors(state)
        if (successors.length === 0) break
        state = successors[Math.floor(options.rng() * successors.length)].state
        if (domain.isGoal(state)) break
      }
    }
    const reward = domain.reward ? domain.reward(state) : domain.isGoal(state) ? 1 : 0
    let cursor: Node | null = node
    while (cursor) {
      cursor.visits += 1
      cursor.value += reward
      cursor = cursor.parent
    }
  }
  if (root.children.length === 0) {
    return { status: "no_solution", path: [], actions: [], cost: 0, expansions: options.simulations, trace: [] }
  }
  const ranked = [...root.children].sort((a, b) => b.visits - a.visits || b.value - a.value)
  const chosen = ranked[0]
  const visits: Record<string, number> = {}
  for (const child of root.children) visits[child.action ?? child.state] = child.visits
  return {
    status: domain.isGoal(chosen.state) || chosen.visits > 0 ? "completed" : "no_solution",
    path: [domain.describe?.(domain.initial) ?? domain.initial, domain.describe?.(chosen.state) ?? chosen.state],
    actions: chosen.action ? [chosen.action] : [],
    cost: chosen.visits,
    expansions: options.simulations,
    trace: ranked.slice(0, 8).map((child) => ({
      state: domain.describe?.(child.state) ?? child.state,
      action: child.action,
      g: child.visits,
      note: `visits ${child.visits}, value ${child.value.toFixed(2)}`,
    })),
    extra: { visits, selected: chosen.action },
  }
}

type Piece = { value: Frac; expr: string }

export function game24Domain(numbers: number[]): SearchDomain & { expression(state: string): string | null } {
  const encode = (pieces: Piece[]) =>
    pieces
      .map((piece) => `${piece.value.toString()}@${piece.expr}`)
      .sort()
      .join(";")
  const decode = (state: string): Piece[] =>
    state.split(";").filter(Boolean).map((part) => {
      const at = part.indexOf("@")
      const value = parsePiece(part.slice(0, at))
      return { value, expr: part.slice(at + 1) }
    })
  const initial = encode(numbers.map((number) => ({ value: new Frac(number), expr: String(number) })))
  return {
    initial,
    expression(state: string) {
      const pieces = decode(state)
      return pieces.length === 1 ? pieces[0].expr : null
    },
    describe(state: string) {
      return decode(state)
        .map((piece) => piece.expr)
        .join(", ")
    },
    isGoal(state: string) {
      const pieces = decode(state)
      return pieces.length === 1 && pieces[0].value.eq(new Frac(24))
    },
    heuristic() {
      return 0
    },
    successors(state: string) {
      const pieces = decode(state)
      const results: Successor[] = []
      const seen = new Set<string>()
      for (let i = 0; i < pieces.length; i += 1) {
        for (let j = i + 1; j < pieces.length; j += 1) {
          const rest = pieces.filter((_, index) => index !== i && index !== j)
          const a = pieces[i]
          const b = pieces[j]
          const candidates: Piece[] = [
            { value: a.value.add(b.value), expr: `(${a.expr}+${b.expr})` },
            { value: a.value.mul(b.value), expr: `(${a.expr}*${b.expr})` },
            { value: a.value.sub(b.value), expr: `(${a.expr}-${b.expr})` },
            { value: b.value.sub(a.value), expr: `(${b.expr}-${a.expr})` },
          ]
          if (b.value.n !== 0) candidates.push({ value: a.value.div(b.value), expr: `(${a.expr}/${b.expr})` })
          if (a.value.n !== 0) candidates.push({ value: b.value.div(a.value), expr: `(${b.expr}/${a.expr})` })
          for (const candidate of candidates) {
            if (!candidate.value.ok) continue
            const next = encode([...rest, candidate])
            if (seen.has(next)) continue
            seen.add(next)
            results.push({ action: candidate.expr, state: next, cost: 1 })
          }
        }
      }
      return results
    },
  }
}

function parsePiece(text: string) {
  const [n, d] = text.split("/").map(Number)
  return new Frac(n, d || 1)
}

export type GridSpec = {
  width: number
  height: number
  start: [number, number]
  goal: [number, number]
  walls: [number, number][]
}

export function gridDomain(spec: GridSpec): SearchDomain {
  const walls = new Set(spec.walls.map(([x, y]) => `${x},${y}`))
  const key = (x: number, y: number) => `${x},${y}`
  const goal = key(spec.goal[0], spec.goal[1])
  return {
    initial: key(spec.start[0], spec.start[1]),
    describe: (state) => state,
    isGoal: (state) => state === goal,
    heuristic(state) {
      const [x, y] = state.split(",").map(Number)
      return Math.abs(x - spec.goal[0]) + Math.abs(y - spec.goal[1])
    },
    successors(state) {
      const [x, y] = state.split(",").map(Number)
      const steps = [
        [1, 0],
        [-1, 0],
        [0, 1],
        [0, -1],
      ]
      const results: Successor[] = []
      for (const [dx, dy] of steps) {
        const nx = x + dx
        const ny = y + dy
        if (nx < 0 || ny < 0 || nx >= spec.width || ny >= spec.height) continue
        const next = key(nx, ny)
        if (walls.has(next)) continue
        results.push({ action: next, state: next, cost: 1 })
      }
      return results
    },
  }
}

export function graphDomain(
  edges: { from: string; to: string; cost: number }[],
  start: string,
  goal: string,
  heuristic: Record<string, number> = {},
): SearchDomain {
  return {
    initial: start,
    isGoal: (state) => state === goal,
    heuristic: (state) => heuristic[state] ?? 0,
    describe: (state) => state,
    successors(state) {
      return edges
        .filter((edge) => edge.from === state)
        .map((edge) => ({ action: `${edge.from}->${edge.to}`, state: edge.to, cost: edge.cost }))
    },
  }
}
