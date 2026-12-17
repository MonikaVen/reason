/** One-step Q-learning over logged episodes. The action is the technique. */

export type TrainRow = {
  dataset: string
  technique: string
  taskId: string
  correct: boolean
  tokens: number
}

export type TrainerOptions = {
  lambda: number
  seed?: number
  learningRate?: number
  epochs?: number
  tokenScale?: number
}

export type TechniqueStat = {
  dataset: string
  technique: string
  episodes: number
  accuracy: number
  meanTokens: number
  meanReward: number
  q: number
}

export type PolicyScore = {
  accuracy: number
  meanTokens: number
  meanReward: number
  episodes: number
  datasets: number
}

export type TrainerResult = {
  lambda: number
  tokenScale: number
  trainEpisodes: number
  heldOutEpisodes: number
  heldOut: boolean
  choices: TechniqueStat[]
  learned: PolicyScore
  accuracyFirst: PolicyScore
  tokensFirst: PolicyScore
  note: string
}

const ALPHA = 0.35
const EPOCHS = 24

export function efficiencyReward(correct: boolean, tokens: number, lambda: number, tokenScale: number) {
  const weight = Number.isFinite(lambda) ? Math.max(0, lambda) : 0
  const scale = tokenScale > 0 ? tokenScale : 1
  const cost = Math.max(0, tokens) / scale
  return (correct ? 1 : 0) - weight * cost
}

export function trainPolicy(rows: TrainRow[], options: TrainerOptions): TrainerResult {
  const lambda = Number.isFinite(options.lambda) ? Math.max(0, options.lambda) : 0
  const graded = rows.filter((row) => row.dataset && row.technique && typeof row.correct === "boolean")
  if (graded.length === 0) {
    return {
      lambda,
      tokenScale: 1,
      trainEpisodes: 0,
      heldOutEpisodes: 0,
      heldOut: false,
      choices: [],
      learned: emptyScore(),
      accuracyFirst: emptyScore(),
      tokensFirst: emptyScore(),
      note: "No graded episodes yet. Run a comparison, then the trainer reads those results. It does not call a model.",
    }
  }
  const seed = options.seed ?? 7
  const { train, held } = splitTrainRows(graded, seed)
  const scale = options.tokenScale && options.tokenScale > 0 ? options.tokenScale : median(train.map((row) => Math.max(0, row.tokens))) || 1
  const stats = learn(train, {
    lambda,
    tokenScale: scale,
    learningRate: options.learningRate ?? ALPHA,
    epochs: options.epochs ?? EPOCHS,
    seed,
  })
  const byDataset = groupStats(stats)
  const learnedPick = pick(byDataset, (item) => item.q, (item) => -item.meanTokens)
  const accuracyPick = pick(byDataset, (item) => item.accuracy, (item) => -item.meanTokens)
  const tokenPick = pick(byDataset, (item) => -item.meanTokens, (item) => item.accuracy)
  const scoreOn = held.length > 0 ? held : train
  const zeroTokens = train.every((row) => row.tokens <= 0)
  const note = [
    held.length > 0
      ? "Scores below are on tasks the trainer did not update on."
      : "Too few tasks to hold any out. Scores use the same episodes the trainer saw.",
    zeroTokens ? "Every training episode recorded 0 tokens, so the token weight does not change the reward." : "",
    "Reward is 1 for a correct answer, minus token weight times tokens divided by the median token count.",
  ]
    .filter(Boolean)
    .join(" ")
  return {
    lambda,
    tokenScale: scale,
    trainEpisodes: train.length,
    heldOutEpisodes: held.length,
    heldOut: held.length > 0,
    choices: learnedPick,
    learned: scorePolicy(scoreOn, learnedPick, lambda, scale),
    accuracyFirst: scorePolicy(scoreOn, accuracyPick, lambda, scale),
    tokensFirst: scorePolicy(scoreOn, tokenPick, lambda, scale),
    note,
  }
}

export function splitTrainRows(rows: TrainRow[], seed: number) {
  const keys = [...new Set(rows.map((row) => taskKey(row)))].sort()
  if (keys.length < 5) return { train: rows, held: [] as TrainRow[] }
  const heldCount = Math.max(1, Math.round(keys.length * 0.2))
  const heldKeys = new Set(shuffle(keys, seed).slice(0, heldCount))
  return {
    train: rows.filter((row) => !heldKeys.has(taskKey(row))),
    held: rows.filter((row) => heldKeys.has(taskKey(row))),
  }
}

function learn(rows: TrainRow[], options: Required<Pick<TrainerOptions, "lambda" | "learningRate" | "epochs" | "seed">> & { tokenScale: number }) {
  const totals = new Map<string, { dataset: string; technique: string; episodes: number; correct: number; tokens: number; reward: number }>()
  for (const row of rows) {
    const id = pairKey(row)
    const bucket = totals.get(id) ?? { dataset: row.dataset, technique: row.technique, episodes: 0, correct: 0, tokens: 0, reward: 0 }
    bucket.episodes += 1
    bucket.correct += row.correct ? 1 : 0
    bucket.tokens += Math.max(0, row.tokens)
    bucket.reward += efficiencyReward(row.correct, row.tokens, options.lambda, options.tokenScale)
    totals.set(id, bucket)
  }
  const q = new Map<string, number>()
  for (let epoch = 0; epoch < options.epochs; epoch += 1) {
    for (const row of shuffle(rows, options.seed + epoch)) {
      const id = pairKey(row)
      const previous = q.get(id) ?? 0
      const reward = efficiencyReward(row.correct, row.tokens, options.lambda, options.tokenScale)
      q.set(id, previous + options.learningRate * (reward - previous))
    }
  }
  return [...totals.values()].map((bucket) => ({
    dataset: bucket.dataset,
    technique: bucket.technique,
    episodes: bucket.episodes,
    accuracy: bucket.correct / bucket.episodes,
    meanTokens: bucket.tokens / bucket.episodes,
    meanReward: bucket.reward / bucket.episodes,
    q: q.get(pairKey(bucket)) ?? 0,
  }))
}

function groupStats(stats: TechniqueStat[]) {
  const groups = new Map<string, TechniqueStat[]>()
  for (const stat of stats) {
    const list = groups.get(stat.dataset) ?? []
    list.push(stat)
    groups.set(stat.dataset, list)
  }
  return groups
}

function pick(groups: Map<string, TechniqueStat[]>, primary: (item: TechniqueStat) => number, secondary: (item: TechniqueStat) => number) {
  const chosen: TechniqueStat[] = []
  for (const dataset of [...groups.keys()].sort()) {
    const items = groups.get(dataset) ?? []
    const best = [...items].sort((a, b) => {
      const main = primary(b) - primary(a)
      if (Math.abs(main) > 1e-9) return main
      const next = secondary(b) - secondary(a)
      if (Math.abs(next) > 1e-9) return next
      return a.technique.localeCompare(b.technique)
    })[0]
    if (best) chosen.push(best)
  }
  return chosen
}

function scorePolicy(rows: TrainRow[], choices: TechniqueStat[], lambda: number, tokenScale: number): PolicyScore {
  const chosen = new Map(choices.map((choice) => [choice.dataset, choice.technique]))
  const matched = rows.filter((row) => chosen.get(row.dataset) === row.technique)
  if (matched.length === 0) return emptyScore()
  const correct = matched.filter((row) => row.correct).length
  const tokens = matched.reduce((sum, row) => sum + Math.max(0, row.tokens), 0)
  const reward = matched.reduce((sum, row) => sum + efficiencyReward(row.correct, row.tokens, lambda, tokenScale), 0)
  return {
    accuracy: correct / matched.length,
    meanTokens: tokens / matched.length,
    meanReward: reward / matched.length,
    episodes: matched.length,
    datasets: new Set(matched.map((row) => row.dataset)).size,
  }
}

function emptyScore(): PolicyScore {
  return { accuracy: 0, meanTokens: 0, meanReward: 0, episodes: 0, datasets: 0 }
}

function median(values: number[]) {
  if (values.length === 0) return 0
  const sorted = [...values].sort((a, b) => a - b)
  const mid = Math.floor(sorted.length / 2)
  if (sorted.length % 2 === 1) return sorted[mid]
  return (sorted[mid - 1] + sorted[mid]) / 2
}

function taskKey(row: TrainRow) {
  return `${row.dataset}\0${row.taskId}`
}

function pairKey(row: { dataset: string; technique: string }) {
  return `${row.dataset}\0${row.technique}`
}

function shuffle<T>(items: T[], seed: number) {
  const copy = [...items]
  let state = seed >>> 0 || 1
  const rng = () => {
    state = (state + 0x6d2b79f5) >>> 0
    let t = Math.imul(state ^ (state >>> 15), 1 | state)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
  for (let index = copy.length - 1; index > 0; index -= 1) {
    const swap = Math.floor(rng() * (index + 1))
    const item = copy[index]
    copy[index] = copy[swap]
    copy[swap] = item
  }
  return copy
}
