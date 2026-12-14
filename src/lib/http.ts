/** Refuse a browser write that declares itself cross-site. A missing header is allowed. */
export function refusesCrossSite(request: Request) {
  const site = request.headers.get("sec-fetch-site")
  if (!site) return false
  return site !== "same-origin" && site !== "none"
}
