import { BiliSession } from './session'
import { createHash } from 'node:crypto'
import { existsSync, mkdirSync, renameSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
export type Get = (endpoint: string, params: Record<string, string | number>) => Promise<any>
export function parse(text: string) {
  return JSON.parse(text, (_key, value, context?: { source: string }) =>
    typeof value === 'number' && Number.isInteger(value) && !Number.isSafeInteger(value)
      ? context!.source
      : value,
  )
}
export class Cache {
  constructor(readonly base: string) {}
  has(file: string) {
    return existsSync(join(this.base, file))
  }
  read(file: string) {
    return parse(readFileSync(join(this.base, file), 'utf8'))
  }
  write(file: string, data: string | Uint8Array) {
    const dest = join(this.base, file)
    mkdirSync(dirname(dest), { recursive: true })
    const temp = dest + '.' + process.pid + '.tmp'
    writeFileSync(temp, data, { mode: 0o600 })
    renameSync(temp, dest)
  }
  async load<T>(file: string, fetchData: () => Promise<T>): Promise<T> {
    if (this.has(file)) return this.read(file)
    const value = await fetchData()
    this.write(file, JSON.stringify(value))
    return value
  }
}

// 两种搜索共享队列。前一请求完成（含响应读取和重试）后，下一请求才开始等待发送间隔。
let searchTail = Promise.resolve()
export function serializeSearch(get: Get): Get {
  return (endpoint, params) => {
    if (!isSearch(endpoint)) return get(endpoint, params)
    const result = searchTail.then(() => get(endpoint, params))
    searchTail = result.then(
      () => undefined,
      () => undefined,
    )
    return result
  }
}

const isSearch = (endpoint: string) => endpoint.split('/').includes('search')

const baseInterval = 30_000
const firstBackoff = 18_000
const maxBackoff = 10 * 60_000

export class SearchPace {
  private file = 'search-pace.json'
  private next = 0
  private interval = baseInterval
  private successes = 0

  constructor(private cache: Cache) {
    if (!cache.has(this.file)) return
    const state = cache.read(this.file)
    if (typeof state === 'number') {
      // 旧版只保存截止时间。超过常规间隔的剩余等待说明仍在退避。
      this.next = state
      if (state - Date.now() > baseInterval) this.interval = Math.max(baseInterval, firstBackoff)
    } else {
      this.next = state.next
      this.interval = Math.min(maxBackoff, Math.max(baseInterval, state.interval))
      this.successes = state.successes
    }
  }

  remaining(now: number) {
    return Math.max(0, this.next - now)
  }

  reserve(now: number, delay = this.interval) {
    this.next = Math.max(this.next, now + delay)
    this.cache.write(
      this.file,
      JSON.stringify({
        next: this.next,
        interval: this.interval,
        successes: this.successes,
      }),
    )
  }

  limited(now: number, retryAfter: number) {
    this.interval = Math.min(maxBackoff, Math.max(firstBackoff, this.interval * 2))
    this.successes = 0
    this.reserve(now, Math.max(this.interval, retryAfter))
    return this.remaining(now)
  }

  succeeded(now: number) {
    if (this.interval === baseInterval) return
    if (++this.successes >= 5) {
      this.successes = 0
      this.interval = Math.max(baseInterval, this.interval / 2)
    }
    this.reserve(now)
  }
}

// BACNext 的 Wbi 示例脚本 https://bacnext.apifox.cn/8131560m0
export function mixinKey(nav: { wbi_img: Record<string, string> }) {
  const source = ['img_url', 'sub_url']
    .map((k) => new URL(nav.wbi_img[k]).pathname.split('/').pop()!.split('.')[0])
    .join('')
  const key = [
    46, 47, 18, 2, 53, 8, 23, 32, 15, 50, 10, 31, 58, 3, 45, 35, 27, 43, 5, 49, 33, 9, 42, 19, 29, 28,
    14, 39, 12, 38, 41, 13,
  ]
    .map((i) => source[i])
    .join('')
  if (key.length !== 32) throw Error('WBI 密钥异常')
  return key
}

export function signedQuery(params: Parameters<Get>[1], key: string, now = Date.now()) {
  const values: Record<string, string | number> = { ...params, wts: Math.floor(now / 1000) }
  const query = Object.keys(values)
    .sort()
    .filter((k) => values[k] !== '')
    .map(
      (k) => encodeURIComponent(k) + '=' + encodeURIComponent(String(values[k]).replace(/[!'()*]/g, '')),
    )
    .join('&')
  return (
    query +
    '&w_rid=' +
    createHash('md5')
      .update(query + key)
      .digest('hex')
  )
}

export class WbiKeys {
  private key = ''
  private expires = 0
  private refresh?: Promise<string>
  constructor(
    private load: () => Promise<string>,
    private now = Date.now,
  ) {}

  async current() {
    if (this.now() < this.expires) return this.key
    // 三个评论任务同时跨过过期时间时，只重新请求一次 nav。
    this.refresh ??= this.load()
      .then((key) => {
        this.key = key
        this.expires = this.now() + 600_000
        return key
      })
      .finally(() => {
        this.refresh = undefined
      })
    return this.refresh
  }
}

export function responseIssue(status: number, body: string, data: any) {
  const code = Number.isInteger(data?.code) ? ' API ' + data.code : ''
  const prefix = 'HTTP ' + status + code
  const blocked = (detail: string) => ({ message: prefix + ' ' + detail, retry: false })
  if (
    data?.data?.v_voucher ||
    data?.data?.gaia_data?.v_voucher ||
    data?.data?.is_risk === true ||
    data?.code === -352 ||
    (!data && /risk-captcha|验证码_哔哩哔哩|v_voucher/i.test(body))
  ) {
    return blocked('需要平台验证，请在 B 站完成验证后再续跑')
  }
  if (data?.code === -101) return blocked('登录失效，请更新 SESSDATA')
  if (data?.code === -403) return blocked('访问权限或请求校验失败')
  if (data?.code === -412) return blocked('请求被拦截')
  if (status === 412) {
    const kind = data ? 'JSON' : /^\s*</.test(body) ? 'HTML' : '非 JSON'
    return { message: prefix + ' ' + kind + ' 拦截响应，原因未确认', retry: true }
  }
}

export async function login(token: string, cache: Cache, { singleAttempt = false } = {}): Promise<Get> {
  const pace = new SearchPace(cache)
  const session = new BiliSession(token)
  let next = 0
  const keys = new WbiKeys(async () => {
    const nav = await get('web-interface/nav', {})
    if (!nav.isLogin) throw Error('登录失效')
    return mixinKey(nav)
  })
  const get: Get = async (endpoint, params) => {
    const search = isSearch(endpoint)
    for (let attempt = 0; ; attempt++) {
      await Bun.sleep(2000 + Math.random() * 1000)
      if (search && pace.remaining(Date.now())) {
        console.log('[搜索等待]', Math.ceil(pace.remaining(Date.now()) / 1000), '秒')
        while (pace.remaining(Date.now())) await Bun.sleep(pace.remaining(Date.now()))
      }
      const key = endpoint.includes('/wbi/') ? await keys.current() : undefined
      while (next > Date.now()) await Bun.sleep(Math.max(0, next - Date.now()))
      next = Date.now() + 1000
      if (search) {
        pace.reserve(Date.now())
        console.log(
          new Date().toISOString(),
          '[网络搜索]',
          endpoint,
          params.mid ?? params.keyword,
          '页',
          params.pn ?? params.page,
          '第',
          attempt + 1,
          '次',
        )
      }
      const q = key
        ? signedQuery(params, key)
        : new URLSearchParams(Object.entries(params).map(([k, v]) => [k, String(v)])).toString()
      const url = 'https://api.bilibili.com/x/' + endpoint + '?' + q
      const headers = session.headers(url, params.mid)
      let response: Response, body: string
      try {
        response = await fetch(url, {
          redirect: 'error',
          signal: AbortSignal.timeout(30000),
          headers,
        })
        body = await response.text()
      } catch {
        if (singleAttempt || attempt === 4) throw Error(endpoint + ' 网络请求失败')
        await Bun.sleep(10000 * attempt)
        continue
      }
      session.receive(url, response.headers)
      let result
      if (response.ok || response.status < 500) {
        try {
          result = parse(body)
        } catch {
          /* HTML 验证页由下方单独识别。 */
        }
      }
      const issue = responseIssue(response.status, body, result)
      if (response.ok) {
        if (issue) throw Error(endpoint + ' ' + issue.message)
        if (!result) throw Error(endpoint + ' HTTP ' + response.status + ' 响应不是有效的 API JSON')
        if (result.code !== 0) throw Error(endpoint + ' API ' + result.code + ' ' + result.message)
        if (search) pace.succeeded(Date.now())
        return result.data
      }
      const limited = response.status === 429 || (response.status === 412 && issue?.retry)
      const failure = issue?.message ?? 'HTTP ' + response.status
      if (issue?.retry === false || (!limited && response.status < 500))
        throw Error(endpoint + ' ' + failure)
      const retry = response.headers.get('Retry-After') ?? '0'
      const now = Date.now()
      const retryAfter = /^\d+$/.test(retry) ? Number(retry) * 1000 : Date.parse(retry) - now || 0
      const delay =
        limited && search ? pace.limited(now, retryAfter) : Math.max(6000 * attempt, retryAfter)
      if (limited) next = Math.max(next, now + delay)
      const diagnostic =
        endpoint + ' ' + failure + '，Retry-After ' + (response.headers.get('Retry-After') ?? '未提供')
      if (singleAttempt || attempt === 4) throw Error(diagnostic)
      console.warn(diagnostic, '暂停秒数', delay / 1000)
      await Bun.sleep(delay)
    }
  }
  await keys.current()
  return serializeSearch(get)
}
