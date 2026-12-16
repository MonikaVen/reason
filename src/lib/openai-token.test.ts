import assert from "node:assert/strict"
import { describe, it } from "node:test"
import { isOpenAIAccessToken } from "./openai-token"

describe("openai access token", () => {
  it("accepts an sk- key and rejects a url", () => {
    assert.equal(isOpenAIAccessToken("sk-abcdefghijklmnopqrstuvwxyz"), true)
    assert.equal(isOpenAIAccessToken("sk-proj-abcdefghijklmnopqrstuvwxyz"), true)
    assert.equal(isOpenAIAccessToken("https://api.openai.com"), false)
    assert.equal(isOpenAIAccessToken("hf_abcdefghijklmnopqrstuvwxyz"), false)
  })
})
