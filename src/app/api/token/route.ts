import { requireIdentity } from "../../../../cursor/identity"
import { isHuggingFaceAccessToken } from "@/lib/hf-token"
import { readLimitedJson, refusesCrossSite } from "@/lib/http"
import { isOpenAIAccessToken } from "@/lib/openai-token"
import { rememberHuggingFaceToken, rememberOpenAIToken } from "@/lib/server/runs"

export async function POST(request: Request) {
  if (refusesCrossSite(request)) return Response.json({ error: "Cross-site request refused." }, { status: 403 })
  const identity = await requireIdentity(request)
  if (identity instanceof Response) return identity
  const parsed = await readLimitedJson(request, 2_000)
  if (parsed.error) return parsed.error
  const body = parsed.body
  if (!body || typeof body !== "object" || Array.isArray(body)) {
    return Response.json({ error: "Send a token." }, { status: 400 })
  }
  const record = body as { token?: unknown; provider?: unknown }
  const token = typeof record.token === "string" ? record.token.trim() : ""
  const provider = record.provider === "openai" ? "openai" : "huggingface"
  if (provider === "openai") {
    if (token && !isOpenAIAccessToken(token)) {
      return Response.json({ error: "Paste an OpenAI API key (it starts with sk-)." }, { status: 400, headers: { "cache-control": "private, no-store" } })
    }
    rememberOpenAIToken(identity.sub, token)
  } else {
    if (token && !isHuggingFaceAccessToken(token)) {
      return Response.json({ error: "Paste a Hugging Face access token (it starts with hf_)." }, { status: 400, headers: { "cache-control": "private, no-store" } })
    }
    rememberHuggingFaceToken(identity.sub, token)
  }
  return Response.json({ saved: token.length > 0, provider }, { headers: { "cache-control": "private, no-store" } })
}
