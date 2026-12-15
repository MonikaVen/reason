import { requireIdentity } from "../../../../cursor/identity"
import { readLimitedJson, refusesCrossSite } from "@/lib/http"
import { parseRunRequest, startRun } from "@/lib/server/runs"

const MAX_BODY = 30_000

export async function POST(request: Request) {
  if (refusesCrossSite(request)) return Response.json({ error: "Cross-site request refused." }, { status: 403 })
  const identity = await requireIdentity(request)
  if (identity instanceof Response) return identity
  const parsed = await readLimitedJson(request, MAX_BODY)
  if (parsed.error) return parsed.error
  try {
    const id = await startRun(parseRunRequest(parsed.body), identity.sub)
    return Response.json({ id }, { headers: { "cache-control": "private, no-store" } })
  } catch (error) {
    const message = error instanceof Error ? error.message : "Could not start the run."
    return Response.json({ error: message }, { status: 400, headers: { "cache-control": "private, no-store" } })
  }
}
