/** A Hugging Face access token. Empty means clear. The value is never logged. */
export function isHuggingFaceAccessToken(value: string) {
  return /^hf_[A-Za-z0-9]{8,200}$/.test(value)
}
