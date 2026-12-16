import assert from "node:assert/strict"
import { describe, it } from "node:test"
import type { SummaryRow, Tick } from "./experiment"
import { accuracyPoints, plotCaption, plotsSvg } from "./plots"

describe("plot export", () => {
  it("writes an svg with accuracy, tokens, and escaped labels", () => {
    const summary: SummaryRow[] = [
      {
        dataset: "Word arithmetic",
        technique: "direct",
        techniqueLabel: "Direct <A>",
        episodes: 2,
        correct: 1,
        accuracy: 0.5,
        ciLow: 0,
        ciHigh: 1,
        completionRate: 1,
        meanTokens: 10,
        meanCalls: 1,
        statuses: { completed: 2 },
      },
    ]
    const ticks: Tick[] = [{ technique: "direct", techniqueLabel: "Direct <A>", tokens: 40, calls: 2 }]
    const svg = plotsSvg(summary, ticks)
    assert.match(svg, /^<\?xml/)
    assert.match(svg, /<svg xmlns="http:\/\/www.w3.org\/2000\/svg"/)
    assert.match(svg, /Direct &lt;A&gt;/)
    assert.match(svg, /50%/)
    assert.match(svg, /40/)
    assert.match(svg, /2 completed/)
    assert.equal(svg.includes("<script"), false)
  })

  it("colors each model on the technique accuracy plot", () => {
    const points = accuracyPoints([
      {
        model: "GPT-6 Luna",
        rows: [
          {
            dataset: "Word arithmetic",
            technique: "direct",
            techniqueLabel: "Direct <A>",
            episodes: 2,
            correct: 1,
            accuracy: 0.5,
            ciLow: 0,
            ciHigh: 1,
            completionRate: 1,
            meanTokens: 10,
            meanCalls: 1,
            statuses: { completed: 2 },
          },
        ],
      },
      {
        model: "Llama 3.1 8B Instruct",
        rows: [
          {
            dataset: "Word arithmetic",
            technique: "direct",
            techniqueLabel: "Direct <A>",
            episodes: 2,
            correct: 2,
            accuracy: 1,
            ciLow: 1,
            ciHigh: 1,
            completionRate: 1,
            meanTokens: 10,
            meanCalls: 1,
            statuses: { completed: 2 },
          },
        ],
      },
    ])
    const svg = plotsSvg([], [], points)
    assert.match(svg, /Direct &lt;A&gt;/)
    assert.match(svg, /GPT-6 Luna/)
    assert.match(svg, /Llama 3.1 8B Instruct/)
    assert.match(svg, /#c45c26/)
    assert.match(svg, /#1e3f5a/)
    assert.equal(svg.includes("<script"), false)
  })

  it("names the datasets, datapoints, and techniques in the caption", () => {
    const caption = plotCaption(
      [
        {
          dataset: "Word arithmetic",
          technique: "direct",
          techniqueLabel: "Direct",
          episodes: 4,
          correct: 2,
          accuracy: 0.5,
          ciLow: 0,
          ciHigh: 1,
          completionRate: 1,
          meanTokens: 10,
          meanCalls: 1,
          statuses: { completed: 4 },
        },
        {
          dataset: "Word arithmetic",
          technique: "chain_of_thought",
          techniqueLabel: "Chain of thought",
          episodes: 4,
          correct: 3,
          accuracy: 0.75,
          ciLow: 0,
          ciHigh: 1,
          completionRate: 1,
          meanTokens: 20,
          meanCalls: 1,
          statuses: { completed: 4 },
        },
      ],
      [{ model: "GPT-6 Luna", technique: "Direct", accuracy: 0.5 }],
    )
    assert.match(caption, /Word arithmetic, 4 datapoints, techniques Direct, Chain of thought/)
    assert.match(caption, /Models GPT-6 Luna/)
    const svg = plotsSvg([], [], [{ model: "GPT-6 Luna", technique: "Direct", accuracy: 0.5 }], caption)
    assert.match(svg, /Word arithmetic, 4 datapoints, techniques Direct, Chain of thought/)
  })
})
