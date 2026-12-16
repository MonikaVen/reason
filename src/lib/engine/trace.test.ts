import assert from "node:assert/strict"
import { describe, it } from "node:test"
import type { StepView } from "./experiment"
import { finalizeTrace, type TraceDraft } from "./trace"

describe("trace export", () => {
  it("keeps every prompt and step, with totals for time and tokens", () => {
    const step: StepView = {
      id: 0,
      kind: "thought",
      title: "Direct answer",
      body: "4",
      text: "4",
      at: "2026-12-16T12:00:01.000Z",
      elapsedSeconds: 1.2,
      prompt: "What is 2+2?",
      response: "4",
      inputTokens: 11,
      outputTokens: 1,
    }
    const draft: TraceDraft = {
      model: "GPT-6 Luna",
      startedAt: "2026-12-16T12:00:00.000Z",
      finishedAt: "2026-12-16T12:00:03.000Z",
      episodes: [
        {
          index: 0,
          dataset: "Word arithmetic",
          technique: "Direct",
          taskId: "sum",
          prompt: "What is 2+2?",
          startedAt: "2026-12-16T12:00:00.500Z",
          finishedAt: "2026-12-16T12:00:02.000Z",
          elapsedSeconds: 1.5,
          inputTokens: 11,
          outputTokens: 1,
          answer: "4",
          correct: true,
          status: "completed",
          steps: [step],
        },
      ],
    }
    const log = finalizeTrace(draft)
    assert.equal(log.totalTokens, 12)
    assert.equal(log.totalInputTokens, 11)
    assert.equal(log.totalOutputTokens, 1)
    assert.equal(log.totalSeconds, 3)
    assert.equal(log.episodes[0].steps[0].prompt, "What is 2+2?")
    assert.equal(log.episodes[0].steps[0].at, "2026-12-16T12:00:01.000Z")
    assert.equal(log.episodes[0].datapoints, 1)
    assert.deepEqual(log.datasets, [{ dataset: "Word arithmetic", datapoints: 1, techniques: ["Direct"] }])
  })
})