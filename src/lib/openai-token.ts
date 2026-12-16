/** An OpenAI API key. Empty means clear. The value is never logged. */
export function isOpenAIAccessToken(value: string) {
  return /^sk-[A-Za-z0-9_\-]{20,200}$/.test(value)
}
