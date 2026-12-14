/** Exact rational arithmetic. No eval. */

export class Frac {
  readonly n: number
  readonly d: number

  constructor(n: number, d = 1) {
    if (!Number.isFinite(n) || !Number.isFinite(d) || d === 0) {
      this.n = Number.NaN
      this.d = 1
      return
    }
    const sign = n * d < 0 ? -1 : 1
    const an = Math.abs(Math.trunc(n))
    const ad = Math.abs(Math.trunc(d))
    const g = gcd(an, ad)
    this.n = (sign * an) / g
    this.d = ad / g
  }

  get ok() {
    return Number.isFinite(this.n) && Number.isFinite(this.d) && this.d !== 0
  }

  add(other: Frac) {
    return new Frac(this.n * other.d + other.n * this.d, this.d * other.d)
  }
  sub(other: Frac) {
    return new Frac(this.n * other.d - other.n * this.d, this.d * other.d)
  }
  mul(other: Frac) {
    return new Frac(this.n * other.n, this.d * other.d)
  }
  div(other: Frac) {
    return new Frac(this.n * other.d, this.d * other.n)
  }
  eq(other: Frac) {
    return this.ok && other.ok && this.n === other.n && this.d === other.d
  }
  toString() {
    if (!this.ok) return "invalid"
    return this.d === 1 ? String(this.n) : `${this.n}/${this.d}`
  }
}

function gcd(a: number, b: number): number {
  return b === 0 ? a : gcd(b, a % b)
}

export function parseNumber(text: string): Frac | null {
  const trimmed = text.trim().replace(/,/g, "").replace(/\s+/g, "")
  const percent = trimmed.match(/^(-?\d+(?:\.\d+)?)%$/)
  if (percent) {
    const whole = decimalToFrac(percent[1])
    return whole ? whole.div(new Frac(100)) : null
  }
  const frac = trimmed.match(/^(-?\d+)\s*\/\s*(-?\d+)$/)
  if (frac) {
    const value = new Frac(Number(frac[1]), Number(frac[2]))
    return value.ok ? value : null
  }
  const latex = trimmed.match(/^(-?)\\(?:d|t)?frac\{([+-]?\d+)\}\{([+-]?\d+)\}$/)
  if (latex) {
    const sign = latex[1] === "-" ? -1 : 1
    const value = new Frac(sign * Number(latex[2]), Number(latex[3]))
    return value.ok ? value : null
  }
  if (/^-?\d+(?:\.\d+)?$/.test(trimmed)) return decimalToFrac(trimmed)
  return null
}

function decimalToFrac(text: string): Frac | null {
  const negative = text.startsWith("-")
  const body = negative ? text.slice(1) : text
  const [whole, frac = ""] = body.split(".")
  const scale = 10 ** frac.length
  const n = Number(whole) * scale + Number(frac || "0")
  const value = new Frac((negative ? -1 : 1) * n, scale)
  return value.ok ? value : null
}

export function evalExpr(source: string): Frac | null {
  const tokens = source.match(/\d+(?:\.\d+)?|[()+*/-]/g)
  if (!tokens || tokens.join("") !== source.replace(/\s+/g, "")) return null
  let index = 0
  function peek() {
    return tokens![index]
  }
  function eat() {
    return tokens![index++]
  }
  function parseExpr(): Frac | null {
    let left = parseTerm()
    if (!left) return null
    while (peek() === "+" || peek() === "-") {
      const op = eat()
      const right = parseTerm()
      if (!right) return null
      left = op === "+" ? left.add(right) : left.sub(right)
      if (!left.ok) return null
    }
    return left
  }
  function parseTerm(): Frac | null {
    let left = parseFactor()
    if (!left) return null
    while (peek() === "*" || peek() === "/") {
      const op = eat()
      const right = parseFactor()
      if (!right || !right.ok) return null
      left = op === "*" ? left.mul(right) : left.div(right)
      if (!left.ok) return null
    }
    return left
  }
  function parseFactor(): Frac | null {
    if (peek() === "(") {
      eat()
      const inner = parseExpr()
      if (peek() !== ")") return null
      eat()
      return inner
    }
    if (!peek() || !/^\d/.test(peek())) return null
    return parseNumber(eat())
  }
  const value = parseExpr()
  if (!value || peek() != null) return null
  return value
}
