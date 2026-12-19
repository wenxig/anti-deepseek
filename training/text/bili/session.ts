import { CookieJar } from 'tough-cookie';

const api = 'https://api.bilibili.com';
const space = 'https://space.bilibili.com';

// 每次登录独立的内存 CookieJar。只接收当前账号的请求头，不保存到采集缓存。
export class BiliSession {
  private jar = new CookieJar();

  constructor(input: string) {
    if (!input.trim() || /[\x00-\x1f\x7f]/.test(input)) throw Error('登录输入无效');
    const value = input.trim().replace(/^cookie:\s*/i, '');
    const header = value.includes(';') || value.startsWith('SESSDATA=') ? value : 'SESSDATA=' + value;
    let loggedIn = false;
    for (const pair of header.split(';')) {
      if (!pair.trim()) continue;
      const eq = pair.indexOf('=');
      const name = pair.slice(0, eq).trim();
      const content = pair.slice(eq + 1).trim();
      if (eq < 1 || !/^[\w.-]+$/.test(name) || content.includes('SESSDATA='))
        throw Error('Cookie 格式错误，请检查字段之间的分号');
      if (name === 'SESSDATA') {
        if (loggedIn || !content) throw Error('SESSDATA 重复或为空');
        loggedIn = true;
      }
      this.jar.setCookieSync(name + '=' + content + '; Domain=bilibili.com; Path=/; Secure', api, {
        ignoreError: true,
      });
    }
    if (!loggedIn) throw Error('请提供含 SESSDATA 的 B 站 Cookie');
  }

  headers(url: string, mid?: number | string) {
    const target = new URL(url);
    if (target.origin !== api) throw Error('拒绝向非 B 站 API 发送登录信息');
    const cookie = this.jar.getCookieStringSync(url);
    if (!/(?:^|; )SESSDATA=[^;]+/.test(cookie)) throw Error('登录已失效，请更新 Cookie');
    const isSpace = target.pathname.startsWith('/x/space/');
    return {
      Cookie: cookie,
      'User-Agent': isSpace
        ? 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/15.2 Safari/605.1.15'
        : 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36',
      ...(isSpace
        ? { Origin: space, Referer: space + '/' + mid }
        : { Referer: 'https://www.bilibili.com/' }),
    };
  }

  receive(url: string, headers: Headers) {
    for (const line of headers.getSetCookie()) {
      this.jar.setCookieSync(line, url, { ignoreError: true });
    }
  }
}
