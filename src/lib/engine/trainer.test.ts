import assert from "node:assert/strict"
import { describe, it } from "node:test"
import { efficiencyReward, splitTrainRows, trainPolicy, type TrainRow } from "./trainer"

function row(technique: string, taskId: string, correct: boolean, tokens: number, dataset = "Word arithmetic"): TrainRow {
  return { dataset, technique, taskId, correct, tokens }
}

describe("efficiency reward", () => {
  it("pays 1 for a correct free answer and subtracts token weight", () => {
    assert.equal(efficiencyReward(true, 0, 0.5, 100), 1)
    assert.equal(efficiencyReward(true, 100, 0.5, 100), 0.5)
    assert.equal(efficiencyReward(false, 100, 0.5, 100), -0.5)
  })
})

describe("policy trainer", () => {
  it("keeps the cheaper technique when both are correct", () => {
    const rows = ["a", "b", "c", "d"].flatMap((taskId) => [row("Direct", taskId, true, 40), row("Chain of thought", taskId, true, 400)])
    const trained = trainPolicy(rows, { lambda: 1, tokenScale: 100 })
    assert.equal(trained.choices[0]?.technique, "Direct")
    assert.ok(trained.learned.meanTokens < trained.accuracyFirst.meanTokens || trained.learned.meanTokens === trained.accuracyFirst.meanTokens)
  })

  it("keeps the accurate technique when token weight is zero", () => {
    const rows = ["a", "b", "c", "d"].flatMap((taskId) => [row("Direct", taskId, false, 10), row("Chain of thought", taskId, true, 800)])
    const trained = trainPolicy(rows, { lambda: 0, tokenScale: 100 })
    assert.equal(trained.choices[0]?.technique, "Chain of thought")
    assert.equal(trained.learned.accuracy, 1)
  })

  it("switches to the cheap answer when tokens dominate the reward", () => {
    const rows = ["a", "b", "c", "d"].flatMap((taskId) => [row("Direct", taskId, false, 10), row("Chain of thought", taskId, true, 800)])
    const trained = trainPolicy(rows, { lambda: 20, tokenScale: 100 })
    assert.equal(trained.choices[0]?.technique, "Direct")
    assert.ok(trained.learned.meanReward > trained.accuracyFirst.meanReward)
  })

  it("does not train on the held-out tasks", () => {
    const rows: TrainRow[] = []
    for (let index = 0; index < 8; index += 1) {
      rows.push(row("Direct", `t${index}`, true, 20))
      rows.push(row("Chain of thought", `t${index}`, false, 20))
    }
    const { held } = splitTrainRows(rows, 7)
    assert.ok(held.length > 0)
    for (const episode of held) rows.find((item) => item.taskId === episode.taskId && item.technique === "Direct")!.correct = false
    for (const episode of held) rows.find((item) => item.taskId === episode.taskId && item.technique === "Chain of thought")!.correct = true
    const trained = trainPolicy(rows, { lambda: 0, seed: 7 })
    assert.equal(trained.choices[0]?.technique, "Direct")
    assert.equal(trained.heldOut, true)
    assert.ok(trained.learned.accuracy < 1)
  })

  it("asks for graded episodes when the log is empty", () => {
    const trained = trainPolicy([], { lambda: 0.5 })
    assert.equal(trained.choices.length, 0)
    assert.match(trained.note, /No graded episodes/)
  })
})
