import assert from "node:assert/strict"
import { describe, it } from "node:test"
import { refusesCrossSite } from "./http"

function request(headers: Record<string, string>) {
  return new Request("https://reason-ctrl.apps.grok.bot/api/experiments", { method: "POST", headers })
}

describe("cross-site writes", () => {
  it("allows same-origin and none, and refuses a missing or null origin", () => {
    assert.equal(refusesCrossSite(request({ "sec-fetch-site": "same-origin" })), false)
    assert.equal(refusesCrossSite(request({ "sec-fetch-site": "none" })), false)
    assert.equal(refusesCrossSite(request({ "sec-fetch-site": "cross-site" })), true)
    assert.equal(refusesCrossSite(request({})), true)
    assert.equal(refusesCrossSite(request({ origin: "null" })), true)
    assert.equal(refusesCrossSite(request({ origin: "https://reason-ctrl.apps.grok.bot" })), false)
  })
})
