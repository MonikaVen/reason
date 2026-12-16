import assert from "node:assert/strict"
import { describe, it } from "node:test"
import { discoverVllmModels, isServedModelId, loopbackVllmBase, parseVllmModels } from "./vllm"

describe("vLLM model discovery", () => {
  it("reads every served model id and skips blanks", () => {
    assert.deepEqual(
      parseVllmModels({
        data: [
          { id: "Qwen/Qwen2.5-7B-Instruct" },
          { id: "" },
          { id: "Qwen/Qwen2.5-7B-Instruct" },
          { id: "meta-llama/Llama-3.1-8B-Instruct" },
          { id: "http://evil.example/model" },
        ],
      }),
      ["Qwen/Qwen2.5-7B-Instruct", "meta-llama/Llama-3.1-8B-Instruct"],
    )
  })

  it("accepts only a loopback /v1 base", () => {
    assert.equal(loopbackVllmBase("http://127.0.0.1:8000/v1"), "http://127.0.0.1:8000/v1")
    assert.equal(loopbackVllmBase("http://localhost:9000/v1/"), "http://localhost:9000/v1")
    assert.equal(loopbackVllmBase("http://10.0.0.8:8000/v1"), null)
    assert.equal(loopbackVllmBase("https://127.0.0.1:8000/v1"), null)
    assert.equal(isServedModelId("mistralai/Ministral-3-3B-Instruct-2512"), true)
  })

  it("collects models from every local port that answers", async () => {
    const fetchImpl: typeof fetch = async (input) => {
      const url = String(input)
      if (url.startsWith("http://127.0.0.1:8000/")) {
        return new Response(JSON.stringify({ data: [{ id: "Qwen/Qwen2.5-7B-Instruct" }] }), { status: 200 })
      }
      if (url.startsWith("http://127.0.0.1:8001/")) {
        return new Response(JSON.stringify({ data: [{ id: "Qwen/Qwen2.5-1.5B-Instruct" }, { id: "Qwen/Qwen2.5-7B-Instruct" }] }), { status: 200 })
      }
      throw new Error("down")
    }
    const models = await discoverVllmModels(fetchImpl, {})
    assert.deepEqual(
      models.map((item) => item.id),
      ["Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"],
    )
    assert.equal(models[1]?.baseUrl, "http://127.0.0.1:8001/v1")
  })
})
