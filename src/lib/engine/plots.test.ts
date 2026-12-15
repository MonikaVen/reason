import assert from "node:assert/strict"
import { describe, it } from "node:test"
import type { SummaryRow, Tick } from "./experiment"
import { plotsSvg } from "./plots"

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
})
