import { requireIdentity } from "../../../../../../cursor/identity"
import { getRun } from "@/lib/server/runs"

export async function GET(request: Request, context: { params: Promise<{ id: string }> }) {
  const identity = await requireIdentity(request)
  if (identity instanceof Response) return identity
  const { id } = await context.params
  const run = getRun(id, identity.sub)
  if (!run) return Response.json({ error: "Unknown run." }, { status: 404, headers: { "cache-control": "private, no-store" } })
  const encoder = new TextEncoder()
  let closed = false
  const stream = new ReadableStream({
    start(controller) {
      const send = (event: unknown) => {
        if (closed) return
        controller.enqueue(encoder.encode(`data: ${JSON.stringify(event)}\n\n`))
      }
      for (const event of run.events) send(event)
      if (run.status !== "running") {
        closed = true
        controller.close()
        return
      }
      const listener = (event: unknown) => {
        send(event)
        const kind = (event as { type?: string }).type
        if (kind === "done" || kind === "error") {
          run.listeners.delete(listener)
          closed = true
          controller.close()
        }
      }
      run.listeners.add(listener)
      request.signal.addEventListener("abort", () => {
        run.listeners.delete(listener)
      })
    },
  })
  return new Response(stream, {
    headers: {
      "Content-Type": "text/event-stream",
      "Cache-Control": "private, no-store",
      Connection: "keep-alive",
    },
  })
}
