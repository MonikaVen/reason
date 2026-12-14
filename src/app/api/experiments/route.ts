import { refusesCrossSite } from "@/lib/http"
import { parseRunRequest, startRun } from "@/lib/server/runs"

export async function POST(request: Request) {
  if (refusesCrossSite(request)) return Response.json({ error: "Cross-site request refused." }, { status: 403 })
  const length = Number(request.headers.get("content-length") ?? 0)
  if (length > 30_000) return Response.json({ error: "Configuration is too large." }, { status: 413 })
  let body: unknown
  try {
    body = await request.json()
  } catch {
    return Response.json({ error: "Configuration must be JSON." }, { status: 400 })
  }
  try {
    const id = await startRun(parseRunRequest(body))
    return Response.json({ id })
  } catch (error) {
    const message = error instanceof Error ? error.message : "Could not start the run."
    return Response.json({ error: message }, { status: 400 })
  }
}
