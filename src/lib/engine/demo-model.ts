import type { GenerateOptions, LanguageModel, ModelResponse } from "./core"

export class ScriptedModel implements LanguageModel {
  readonly requests: { role: string; content: string }[][] = []
  constructor(private readonly responses: string[]) {}
  async generate(messages: { role: string; content: string }[]): Promise<ModelResponse> {
    this.requests.push(messages)
    const text = this.responses.shift()
    if (text == null) throw new Error("ScriptedModel response queue exhausted")
    return { text, inputTokens: 20, outputTokens: 10, finishReason: "stop" }
  }
}

/** Hub id, optionally with an Inference Providers suffix. Never a URL. */
export function isHuggingFaceModelId(value: string) {
  if (value.includes("..") || value.includes("://") || value.includes("@") || value.includes("\\") || value.includes(" ")) return false
  return /^[A-Za-z0-9][A-Za-z0-9._-]{0,80}\/[A-Za-z0-9][A-Za-z0-9._-]{0,80}(?::[A-Za-z0-9][A-Za-z0-9._-]{0,40})?$/.test(value)
}

export const HUGGINGFACE_CHAT_URL = "https://router.huggingface.co/v1/chat/completions"
export const OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"

/** An OpenAI chat model id. Never a URL. */
export function isOpenAIModelId(value: string) {
  if (value.includes("..") || value.includes("://") || value.includes("/") || value.includes("@") || value.includes(" ") || value.includes("\\")) return false
  return /^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$/.test(value)
}

export class HuggingFaceModel implements LanguageModel {
  constructor(
    private readonly model: string,
    private readonly token: string,
    private readonly fetchImpl: typeof fetch = fetch,
  ) {}
  async generate(messages: { role: string; content: string }[], options: GenerateOptions): Promise<ModelResponse> {
    if (!isHuggingFaceModelId(this.model)) throw new Error("Choose a Hugging Face model id such as Qwen/Qwen2.5-7B-Instruct.")
    if (!this.token) throw new Error("Hugging Face is not configured.")
    const response = await this.fetchImpl(HUGGINGFACE_CHAT_URL, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        authorization: `Bearer ${this.token}`,
      },
      body: JSON.stringify({
        model: this.model,
        messages,
        max_tokens: options.maxTokens,
        temperature: options.temperature,
        seed: options.seed ?? undefined,
        stream: false,
      }),
      signal: AbortSignal.timeout(120000),
    })
    if (!response.ok) {
      const detail = await response.text()
      const message = detail.replace(/\s+/g, " ").slice(0, 180)
      throw new Error(message ? `Hugging Face request failed (${response.status}): ${message}` : `Hugging Face request failed (${response.status}).`)
    }
    const body = (await response.json()) as {
      choices?: { message?: { content?: string }; finish_reason?: string }[]
      usage?: { prompt_tokens?: number; completion_tokens?: number }
    }
    return {
      text: body.choices?.[0]?.message?.content ?? "",
      inputTokens: body.usage?.prompt_tokens ?? null,
      outputTokens: body.usage?.completion_tokens ?? null,
      finishReason: body.choices?.[0]?.finish_reason ?? null,
    }
  }
}

export class OpenAIModel implements LanguageModel {
  constructor(
    private readonly model: string,
    private readonly token: string,
    private readonly fetchImpl: typeof fetch = fetch,
  ) {}
  async generate(messages: { role: string; content: string }[], options: GenerateOptions): Promise<ModelResponse> {
    if (!isOpenAIModelId(this.model)) throw new Error("Choose an OpenAI model such as gpt-6-luna.")
    if (!this.token) throw new Error("OpenAI is not configured.")
    const response = await this.fetchImpl(OPENAI_CHAT_URL, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        authorization: `Bearer ${this.token}`,
      },
      body: JSON.stringify(openAIChatBody(this.model, messages, options)),
      signal: AbortSignal.timeout(120000),
    })
    if (!response.ok) {
      const detail = await response.text()
      const message = detail.replace(/sk-[A-Za-z0-9_\-]+/g, "[key]").replace(/\s+/g, " ").slice(0, 180)
      throw new Error(message ? `OpenAI request failed (${response.status}): ${message}` : `OpenAI request failed (${response.status}).`)
    }
    const body = (await response.json()) as {
      choices?: { message?: { content?: unknown }; finish_reason?: string }[]
      usage?: { prompt_tokens?: number; completion_tokens?: number }
    }
    const choice = body.choices?.[0]
    const text = openAIText(choice?.message?.content)
    if (!text && choice?.finish_reason === "length") {
      throw new Error("OpenAI used the token limit before it wrote an answer.")
    }
    return {
      text,
      inputTokens: body.usage?.prompt_tokens ?? null,
      outputTokens: body.usage?.completion_tokens ?? null,
      finishReason: choice?.finish_reason ?? null,
    }
  }
}

/** GPT-6 rejects max_tokens, and rejects temperature unless reasoning is off. */
export function openAIChatBody(
  model: string,
  messages: { role: string; content: string }[],
  options: GenerateOptions,
) {
  const reasoningOff = model === "gpt-6-luna" || model === "gpt-6.1-terra"
  const body: Record<string, unknown> = {
    model,
    messages,
    max_completion_tokens: reasoningOff ? options.maxTokens : Math.max(options.maxTokens, 1024),
    stream: false,
  }
  if (reasoningOff) {
    body.reasoning_effort = "none"
    body.temperature = options.temperature
    if (options.seed != null) body.seed = options.seed
  }
  return body
}

function openAIText(content: unknown) {
  if (typeof content === "string") return content
  if (!Array.isArray(content)) return ""
  return content
    .map((part) => (part && typeof part === "object" && "text" in part && typeof part.text === "string" ? part.text : ""))
    .join("")
}

export class VllmModel implements LanguageModel {
  constructor(
    private readonly baseUrl: string,
    private readonly model: string,
    private readonly fetchImpl: typeof fetch = fetch,
    private readonly apiKey = "",
  ) {}
  async generate(messages: { role: string; content: string }[], options: GenerateOptions): Promise<ModelResponse> {
    const headers: Record<string, string> = { "content-type": "application/json" }
    const key = this.apiKey.trim()
    if (key) headers.authorization = `Bearer ${key}`
    const response = await this.fetchImpl(`${this.baseUrl.replace(/\/$/, "")}/chat/completions`, {
      method: "POST",
      headers,
      body: JSON.stringify({
        model: this.model,
        messages,
        max_tokens: options.maxTokens,
        temperature: options.temperature,
        seed: options.seed ?? undefined,
        stream: false,
        response_format: options.jsonMode ? { type: "json_object" } : undefined,
      }),
      signal: AbortSignal.timeout(120000),
    })
    if (!response.ok) throw new Error("vLLM request failed")
    const body = (await response.json()) as {
      choices?: { message?: { content?: string }; finish_reason?: string }[]
      usage?: { prompt_tokens?: number; completion_tokens?: number }
    }
    return {
      text: body.choices?.[0]?.message?.content ?? "",
      inputTokens: body.usage?.prompt_tokens ?? null,
      outputTokens: body.usage?.completion_tokens ?? null,
      finishReason: body.choices?.[0]?.finish_reason ?? null,
    }
  }
}
