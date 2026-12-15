import { requireIdentity } from "../../../../cursor/identity"
import { isHuggingFaceAccessToken } from "@/lib/hf-token"
import { readLimitedJson, refusesCrossSite } from "@/lib/http"
import { rememberHuggingFaceToken } from "@/lib/server/runs"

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
  const token = typeof (body as { token?: unknown }).token === "string" ? (body as { token: string }).token.trim() : ""
  if (token && !isHuggingFaceAccessToken(token)) {
    return Response.json({ error: "Paste a Hugging Face access token (it starts with hf_)." }, { status: 400, headers: { "cache-control": "private, no-store" } })
  }
  rememberHuggingFaceToken(identity.sub, token)
  return Response.json({ saved: token.length > 0 }, { headers: { "cache-control": "private, no-store" } })
}
