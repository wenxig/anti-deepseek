import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, renameSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
export type Get = (endpoint: string, params: Record<string, string | number>) => Promise<any>;
export function parse(text: string) {
  return JSON.parse(text, (_key, value, context?: { source: string }) =>
    typeof value === 'number' && Number.isInteger(value) && !Number.isSafeInteger(value)
      ? context!.source
      : value,
  );
}
export class Cache {
  constructor(readonly base: string) {}
  has(file: string) {
    return existsSync(join(this.base, file));
  }
  read(file: string) {
    return parse(readFileSync(join(this.base, file), 'utf8'));
  }
  write(file: string, data: string | Uint8Array) {
    const dest = join(this.base, file);
    mkdirSync(dirname(dest), { recursive: true });
    const temp = dest + '.' + process.pid + '.tmp';
    writeFileSync(temp, data, { mode: 0o600 });
    renameSync(temp, dest);
  }
  async load<T>(file: string, fetchData: () => Promise<T>): Promise<T> {
    if (this.has(file)) return this.read(file);
    const value = await fetchData();
    this.write(file, JSON.stringify(value));
    return value;
  }
}

export async function login(token: string): Promise<Get> {
  if (!token || /[;\r\n]/.test(token)) throw Error('无效的 SESSDATA');
  let key = '',
    next = 0;
  const get: Get = async (endpoint, params) => {
    for (let attempt = 0; ; attempt++) {
      await Bun.sleep(3000 + Math.random() * 1000);
      while (next > Date.now()) await Bun.sleep(Math.max(0, next - Date.now()));
      next = Date.now() + 1000;
      const q = new URLSearchParams();
      for (const [k, v] of Object.entries(params)) q.set(k, String(v));
      if (endpoint.includes('/wbi/')) {
        q.set('wts', String(Math.floor(Date.now() / 1000)));
        q.sort();
        q.set(
          'w_rid',
          createHash('md5')
            .update(q.toString() + key)
            .digest('hex'),
        );
      }
      const space = endpoint.startsWith('space/');
      let response: Response, body: string;
      try {
        response = await fetch('https://api.bilibili.com/x/' + endpoint + '?' + q, {
          redirect: 'error',
          signal: AbortSignal.timeout(30000),
          headers: {
            Cookie: 'SESSDATA=' + token,
            'User-Agent':
              'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36',
            ...(space
              ? {
                  Origin: 'https://space.bilibili.com',
                  Referer: 'https://space.bilibili.com/' + params.mid + '/upload/video',
                }
              : { Referer: 'https://www.bilibili.com/' }),
          },
        });
        body = await response.text();
      } catch {
        if (attempt === 4) throw Error(endpoint + ' 网络请求失败');
        await Bun.sleep(15000 * 2 ** attempt);
        continue;
      }
      if (response.ok) {
        const result = parse(body);
        if (result.code !== 0) throw Error(endpoint + ' ' + result.code + ' ' + result.message);
        return result.data;
      }
      const limited = [412, 429].includes(response.status);
      if (attempt === 4 || (!limited && response.status < 500))
        throw Error(endpoint + ' HTTP ' + response.status);
      const retry = response.headers.get('Retry-After') ?? '0';
      const delay = Math.max(
        120000 * 2 ** attempt,
        /^\d+$/.test(retry) ? Number(retry) * 1000 : Date.parse(retry) - Date.now() || 0,
      );
      if (limited) next = Math.max(next, Date.now() + delay);
      console.warn(endpoint, response.status, '暂停秒数', delay / 1000);
      await Bun.sleep(delay);
    }
  };
  const nav = await get('web-interface/nav', {});
  if (!nav.isLogin) throw Error('登录失效');
  const source = ['img_url', 'sub_url']
    .map((k) => new URL(nav.wbi_img[k]).pathname.split('/').pop()!.split('.')[0])
    .join('');
  key = [
    46, 47, 18, 2, 53, 8, 23, 32, 15, 50, 10, 31, 58, 3, 45, 35, 27, 43, 5, 49, 33, 9, 42, 19, 29, 28,
    14, 39, 12, 38, 41, 13,
  ]
    .map((i) => source[i])
    .join('');
  if (key.length !== 32) throw Error('WBI 密钥异常');
  return get;
}
