/** Models reported by a local OpenAI-compatible vLLM server. The browser never supplies the host. */

export type ServedVllmModel = {
  id: string
  baseUrl: string
}

const DEFAULT_PORTS = [8000, 8001, 8002, 8003]

export function isServedModelId(id: string) {
  return /^[A-Za-z0-9_.:/@+-]{1,200}$/.test(id) && !id.includes("://")
}

export function loopbackVllmBase(value: string): string | null {
  let url: URL
  try {
    url = new URL(value)
  } catch {
    return null
  }
  if (url.protocol !== "http:") return null
  if (url.username || url.password || url.search || url.hash) return null
  const host = url.hostname.toLowerCase()
  if (host !== "127.0.0.1" && host !== "localhost") return null
  const port = url.port ? Number(url.port) : 80
  if (!Number.isInteger(port) || port < 1 || port > 65535) return null
  const path = url.pathname.replace(/\/+$/, "") || "/v1"
  if (path !== "/v1") return null
  return `http://${host}:${port}/v1`
}

export function vllmBaseUrls(env: Record<string, string | undefined> = process.env) {
  const explicit = env.VLLM_BASE_URL?.trim()
  if (explicit) {
    const base = loopbackVllmBase(explicit)
    return base ? [base] : DEFAULT_PORTS.map((port) => `http://127.0.0.1:${port}/v1`)
  }
  return DEFAULT_PORTS.map((port) => `http://127.0.0.1:${port}/v1`)
}

export function parseVllmModels(body: unknown) {
  if (!body || typeof body !== "object") return []
  const data = (body as { data?: unknown }).data
  if (!Array.isArray(data)) return []
  const ids: string[] = []
  for (const item of data) {
    if (!item || typeof item !== "object") continue
    const id = (item as { id?: unknown }).id
    if (typeof id !== "string" || !isServedModelId(id) || ids.includes(id)) continue
    ids.push(id)
  }
  return ids
}

export async function discoverVllmModels(
  fetchImpl: typeof fetch = fetch,
  env: Record<string, string | undefined> = process.env,
): Promise<ServedVllmModel[]> {
  const key = env.VLLM_API_KEY?.trim() ?? ""
  const headers: Record<string, string> = {}
  if (key) headers.authorization = `Bearer ${key}`
  const batches = await Promise.all(
    vllmBaseUrls(env).map(async (baseUrl) => {
      try {
        const response = await fetchImpl(`${baseUrl}/models`, { headers, signal: AbortSignal.timeout(800) })
        if (!response.ok) return []
        return parseVllmModels(await response.json()).map((id) => ({ id, baseUrl }))
      } catch {
        return []
      }
    }),
  )
  const seen = new Set<string>()
  const models: ServedVllmModel[] = []
  for (const batch of batches) {
    for (const item of batch) {
      if (seen.has(item.id)) continue
      seen.add(item.id)
      models.push(item)
    }
  }
  return models
}
