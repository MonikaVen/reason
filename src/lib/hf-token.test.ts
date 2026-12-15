import assert from "node:assert/strict"
import { describe, it } from "node:test"
import { isHuggingFaceAccessToken } from "./hf-token"

describe("hugging face access token", () => {
  it("accepts an hf_ token and rejects a url or a sentence", () => {
    assert.equal(isHuggingFaceAccessToken("hf_abcdefghijklmnopqrstuvwxyz"), true)
    assert.equal(isHuggingFaceAccessToken(""), false)
    assert.equal(isHuggingFaceAccessToken("https://router.huggingface.co"), false)
    assert.equal(isHuggingFaceAccessToken("hf_ short"), false)
  })
})
