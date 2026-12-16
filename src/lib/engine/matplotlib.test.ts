import assert from "node:assert/strict"
import { spawn } from "node:child_process"
import { join } from "node:path"
import { describe, it } from "node:test"
import { plotCaption } from "./plots"

describe("matplotlib export", () => {
  it("writes a png whose caption names the dataset and techniques", async () => {
    const summary = [
      {
        dataset: "Belief update",
        technique: "bayesian",
        techniqueLabel: "Bayesian update",
        episodes: 1,
        correct: 1,
        accuracy: 1,
        ciLow: 1,
        ciHigh: 1,
        completionRate: 1,
        meanTokens: 0,
        meanCalls: 0,
        statuses: { completed: 1 },
      },
    ]
    const payload = {
      summary,
      ticks: [{ technique: "bayesian", techniqueLabel: "Bayesian update", tokens: 0, calls: 0 }],
      points: [{ model: "GPT-6 Luna", technique: "Bayesian update", accuracy: 1 }],
      caption: plotCaption(summary, [{ model: "GPT-6 Luna", technique: "Bayesian update", accuracy: 1 }]),
    }
    const png = await render(payload)
    assert.equal(png.subarray(0, 4).toString("hex"), "89504e47")
    assert.match(payload.caption, /Belief update, 1 datapoint, techniques Bayesian update/)
  })
})

function render(payload: unknown) {
  const script = join(process.cwd(), "scripts", "export_plots.py")
  return new Promise<Buffer>((resolve, reject) => {
    const child = spawn("python3", [script], { stdio: ["pipe", "pipe", "pipe"] })
    const out: Buffer[] = []
    const err: Buffer[] = []
    child.stdout.on("data", (chunk: Buffer) => out.push(chunk))
    child.stderr.on("data", (chunk: Buffer) => err.push(chunk))
    child.on("error", reject)
    child.on("close", (code) => {
      if (code === 0) resolve(Buffer.concat(out))
      else reject(new Error(Buffer.concat(err).toString("utf8")))
    })
    child.stdin.write(JSON.stringify(payload))
    child.stdin.end()
  })
}
