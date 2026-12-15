import { requireIdentity } from "../../../../../../cursor/identity"
import { refusesCrossSite } from "@/lib/http"
import { getRun } from "@/lib/server/runs"

export async function POST(request: Request, context: { params: Promise<{ id: string }> }) {
  if (refusesCrossSite(request)) return Response.json({ error: "Cross-site request refused." }, { status: 403 })
  const identity = await requireIdentity(request)
  if (identity instanceof Response) return identity
  const { id } = await context.params
  const run = getRun(id, identity.sub)
  if (!run) return Response.json({ error: "Unknown run." }, { status: 404 })
  run.stop()
  return Response.json({ ok: true }, { headers: { "cache-control": "private, no-store" } })
}
