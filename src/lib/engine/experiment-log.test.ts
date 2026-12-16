import assert from "node:assert/strict"
import { describe, it } from "node:test"
import { appendExperimentRun, experimentDocument, newExperimentId, type ExperimentRun } from "./experiment-log"
import type { TraceDraft } from "./trace"

describe("experiment log", () => {
  it("keeps each model on one experiment and leaves the other experiment alone", () => {
    const first = run("GPT-6 Luna", "What is 2+2?")
    const second = run("Llama 3.1 8B Instruct", "What is 3+3?")
    const other = run("GPT-6.1 Terra", "Other task")
    const experiments = appendExperimentRun(appendExperimentRun([{ id: "exp-aaaa1111", runs: [] }], "exp-aaaa1111", first), "exp-aaaa1111", second)
    const withOther = appendExperimentRun(experiments, "exp-bbbb2222", other)
    const log = experimentDocument(withOther.find((item) => item.id === "exp-aaaa1111")!)
    assert.equal(log.experimentId, "exp-aaaa1111")
    assert.deepEqual(log.runs.map((item) => item.model), ["GPT-6 Luna", "Llama 3.1 8B Instruct"])
    assert.equal(log.runs[0].episodes[0].prompt, "What is 2+2?")
    assert.equal(log.runs[1].episodes[0].prompt, "What is 3+3?")
    assert.equal(withOther.find((item) => item.id === "exp-bbbb2222")?.runs.length, 1)
  })

  it("issues an exp- id", () => {
    assert.match(newExperimentId(), /^exp-[a-z0-9]{8}$/)
  })
})

function run(model: string, prompt: string): ExperimentRun {
  const trace: TraceDraft = {
    model,
    startedAt: "2026-12-16T12:00:00.000Z",
    finishedAt: "2026-12-16T12:00:01.000Z",
    episodes: [
      {
        index: 0,
        dataset: "Word arithmetic",
        technique: "Direct",
        taskId: "sum",
        prompt,
        startedAt: "2026-12-16T12:00:00.000Z",
        finishedAt: "2026-12-16T12:00:01.000Z",
        elapsedSeconds: 1,
        inputTokens: 2,
        outputTokens: 1,
        answer: "4",
        correct: true,
        status: "completed",
        steps: [],
      },
    ],
  }
  return {
    model,
    summary: [
      {
        dataset: "Word arithmetic",
        technique: "direct",
        techniqueLabel: "Direct",
        episodes: 1,
        correct: 1,
        accuracy: 1,
        ciLow: 1,
        ciHigh: 1,
        completionRate: 1,
        meanTokens: 3,
        meanCalls: 1,
        statuses: { completed: 1 },
      },
    ],
    trace,
  }
}
