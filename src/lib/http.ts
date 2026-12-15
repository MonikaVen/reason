/** Refuse a browser write from another site. A missing fetch-site header is allowed only with a real Origin. */
export function refusesCrossSite(request: Request) {
  const site = request.headers.get("sec-fetch-site")
  if (site) return site !== "same-origin" && site !== "none"
  const origin = request.headers.get("origin")
  return !origin || origin === "null"
}

export async function readLimitedJson(request: Request, maxBytes: number) {
  const declared = Number(request.headers.get("content-length") ?? 0)
  if (Number.isFinite(declared) && declared > maxBytes) {
    return { error: Response.json({ error: "Configuration is too large." }, { status: 413 }) }
  }
  const reader = request.body?.getReader()
  if (!reader) return { error: Response.json({ error: "Configuration must be JSON." }, { status: 400 }) }
  const chunks: Uint8Array[] = []
  let total = 0
  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    total += value.byteLength
    if (total > maxBytes) {
      await reader.cancel()
      return { error: Response.json({ error: "Configuration is too large." }, { status: 413 }) }
    }
    chunks.push(value)
  }
  const text = new TextDecoder().decode(concat(chunks, total))
  if (!text) return { error: Response.json({ error: "Configuration must be JSON." }, { status: 400 }) }
  try {
    return { body: JSON.parse(text) as unknown }
  } catch {
    return { error: Response.json({ error: "Configuration must be JSON." }, { status: 400 }) }
  }
}

function concat(chunks: Uint8Array[], total: number) {
  const out = new Uint8Array(total)
  let offset = 0
  for (const chunk of chunks) {
    out.set(chunk, offset)
    offset += chunk.byteLength
  }
  return out
}
