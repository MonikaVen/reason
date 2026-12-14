/** Deterministic readers for the bundled task wording. They recompute from the prompt. */

export function firstNumber(text: string) {
  const match = text.match(/\d+/)
  return match ? match[0] : null
}

export function lastNumber(text: string) {
  const matches = text.match(/\d+/g)
  return matches ? matches[matches.length - 1] : null
}

export function solveWord(text: string): string | null {
  let match = text.match(/(\d+) boxes with (\d+) items each/i)
  if (match) return String(Number(match[1]) * Number(match[2]))
  match = text.match(/(\d+) trays with (\d+) rolls each/i)
  if (match) return String(Number(match[1]) * Number(match[2]))
  match = text.match(/had (\d+).+gave away (\d+)/i)
  if (match) return String(Number(match[1]) - Number(match[2]))
  match = text.match(/(\d+) notebooks cost (\d+) dollars each and a pen costs (\d+)/i)
  if (match) return String(Number(match[1]) * Number(match[2]) + Number(match[3]))
  match = text.match(/(\d+) rows of (\d+) chairs and (\d+) extra/i)
  if (match) return String(Number(match[1]) * Number(match[2]) + Number(match[3]))
  return null
}

export function wordExpression(text: string): string | null {
  let match = text.match(/(\d+) boxes with (\d+) items each/i)
  if (match) return `${match[1]}*${match[2]}`
  match = text.match(/(\d+) trays with (\d+) rolls each/i)
  if (match) return `${match[1]}*${match[2]}`
  match = text.match(/had (\d+).+gave away (\d+)/i)
  if (match) return `${match[1]}-${match[2]}`
  match = text.match(/(\d+) notebooks cost (\d+) dollars each and a pen costs (\d+)/i)
  if (match) return `${match[1]}*${match[2]}+${match[3]}`
  match = text.match(/(\d+) rows of (\d+) chairs and (\d+) extra/i)
  if (match) return `${match[1]}*${match[2]}+${match[3]}`
  return null
}

export function solveLogic(text: string): "true" | "false" | "unknown" | null {
  const facts = text.match(/Facts:\s*([\s\S]*?)\nRules:/i)?.[1] ?? ""
  const rules = text.match(/Rules:\s*([\s\S]*?)\nStatement:/i)?.[1] ?? ""
  const statement = text.match(/Statement:\s*([^\n]+)/i)?.[1] ?? ""
  const claim = statement.match(/([A-Za-z]+)\s+is\s+(?:not\s+)?([a-z]+)/i)
  if (!claim) return null
  const name = claim[1]
  const adj = claim[2].toLowerCase()
  const negated = /is\s+not\s+/i.test(statement)
  const derived = new Set<string>()
  for (const fact of facts.matchAll(/([A-Za-z]+)\s+is\s+([a-z]+)/gi)) {
    derived.add(`${fact[1].toLowerCase()} is ${fact[2].toLowerCase()}`)
  }
  const implications = [...rules.matchAll(/if someone is ([a-z]+) then they are ([a-z]+)/gi)].map((match) => [
    match[1].toLowerCase(),
    match[2].toLowerCase(),
  ])
  let changed = true
  while (changed) {
    changed = false
    for (const [cond, conclusion] of implications) {
      for (const atom of [...derived]) {
        const parsed = atom.match(/^([a-z]+) is ([a-z]+)$/)
        if (!parsed || parsed[2] !== cond) continue
        const next = `${parsed[1]} is ${conclusion}`
        if (!derived.has(next)) {
          derived.add(next)
          changed = true
        }
      }
    }
  }
  const key = `${name.toLowerCase()} is ${adj}`
  const closed = /closed world/i.test(text)
  if (derived.has(key)) return negated ? "false" : "true"
  if (closed) return negated ? "true" : "false"
  return "unknown"
}

export function solveBayes(text: string): string | null {
  const number = "([0-9]+(?:\\.[0-9]+)?)"
  const prior = text.match(new RegExp(`P\\(H\\)\\s*=\\s*${number}`))?.[1]
  const like = text.match(new RegExp(`P\\(E\\|H\\)\\s*=\\s*${number}`))?.[1]
  const unlike = text.match(new RegExp(`P\\(E\\|not H\\)\\s*=\\s*${number}`))?.[1]
  if (!prior || !like || !unlike) return null
  const p = Number(prior)
  const l = Number(like)
  const u = Number(unlike)
  const numerator = l * p
  const denominator = numerator + u * (1 - p)
  if (denominator === 0) return null
  const posterior = numerator / denominator
  return String(Math.round(posterior * 1e6) / 1e6)
}

export function entropy(probabilities: number[]) {
  return -probabilities.reduce((sum, p) => (p > 0 ? sum + p * Math.log2(p) : sum), 0)
}
