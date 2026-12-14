import type { Example } from "./datasets"
import { answersMatch } from "./extract"
import { evalExpr, Frac } from "./math"
import { executePlan, type Operator } from "./planning"

export type Grade = { correct: boolean | null; method: string; error?: string }

export function gradeExample(example: Example, answer: string | null): Grade {
  if (answer == null || !answer.trim()) return { correct: false, method: "missing_answer" }
  if (example.task.taskType === "expression") {
    const numbers = example.task.metadata.numbers
    if (!Array.isArray(numbers)) return { correct: false, method: "expression", error: "missing numbers" }
    const valid = expressionHits24(answer, numbers as number[])
    return { correct: valid, method: "expression" }
  }
  if (example.task.taskType === "plan") {
    const operators = example.task.metadata.operators as Operator[] | undefined
    const facts = example.task.metadata.facts as string[] | undefined
    if (!operators || !facts) return { correct: null, method: "plan", error: "missing world" }
    const plan = answer.split(",").map((part) => part.trim()).filter(Boolean)
    const executed = executePlan(operators, facts, plan)
    const reached = executed.ok && executed.facts.includes(example.gradingReference)
    return { correct: reached, method: "plan_execution" }
  }
  if (example.task.taskType === "probabilistic") {
    const left = Number(example.gradingReference)
    const right = Number(String(answer).replace(/[^\d.-]/g, ""))
    if (!Number.isFinite(left) || !Number.isFinite(right)) return { correct: false, method: "posterior" }
    return { correct: Math.abs(left - right) < 1e-4, method: "posterior_tolerance" }
  }
  const matched = answersMatch(example.task.taskType, example.gradingReference, answer)
  return { correct: matched, method: example.task.taskType }
}

export function expressionHits24(expression: string, numbers: number[]) {
  const compact = expression.replace(/\s+/g, "")
  const used = compact.match(/\d+/g)?.map(Number) ?? []
  if (used.length !== numbers.length) return false
  const expected = [...numbers].sort((a, b) => a - b)
  const actual = [...used].sort((a, b) => a - b)
  if (expected.some((value, index) => value !== actual[index])) return false
  const value = evalExpr(compact)
  return Boolean(value?.eq(new Frac(24)))
}
