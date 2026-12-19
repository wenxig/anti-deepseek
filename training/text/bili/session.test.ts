import { expect, test } from 'bun:test';
import { BiliSession } from './session';

const nav = 'https://api.bilibili.com/x/web-interface/nav';
const space = 'https://api.bilibili.com/x/space/wbi/arc/search';

test('裸 SESSDATA 和完整请求头均能独立发送登录字段，不重复编码', () => {
  expect(new BiliSession('demo%2Ctoken==').headers(nav).Cookie).toBe('SESSDATA=demo%2Ctoken==');
  const account = new BiliSession('Cookie: theme=dark; SESSDATA=demo%2Ctoken==; pref=abc==;');
  const headers = account.headers(space, '652239032');
  expect(headers.Cookie).toBe('theme=dark; SESSDATA=demo%2Ctoken==; pref=abc==');
  expect(new Headers(headers).get('origin')).toBe('https://space.bilibili.com');
  expect(headers.Referer).toBe('https://space.bilibili.com/652239032');
  expect(account.headers(nav).Referer).toBe('https://www.bilibili.com/');
  expect(() => account.headers('https://api.bilibili.com.example.org/x/')).toThrow();
});

test('拒绝粘连、重复、缺失登录字段或换行，不将凭据写进异常', () => {
  for (const input of [
    'foo=1SESSDATA=secret',
    'a=1; b=secret',
    'SESSDATA=secret; SESSDATA=2',
    'SESSDATA=',
    'secret\r\nX-Test: value',
  ]) {
    expect(() => new BiliSession(input)).toThrow(/Cookie|登录|SESSDATA/);
  }
});

test('服务端更新和删除 Cookie，按路径和账号隔离', () => {
  const account = new BiliSession('SESSDATA=example; pref=old');
  const headers = new Headers();
  headers.append('Set-Cookie', 'pref=new; Domain=.bilibili.com; Path=/; Secure');
  headers.append('Set-Cookie', 'scoped=api; Path=/x/space; Secure');
  headers.append('Set-Cookie', 'wrong=invalid; Domain=example.org; Path=/');
  account.receive(nav, headers);
  expect(account.headers(nav).Cookie).toBe('SESSDATA=example; pref=new');
  expect(account.headers(space, 1).Cookie).toContain('scoped=api');
  expect(new BiliSession('other').headers(nav).Cookie).toBe('SESSDATA=other');
  account.receive(
    nav,
    new Headers({ 'Set-Cookie': 'SESSDATA=; Domain=.bilibili.com; Max-Age=0; Path=/' }),
  );
  expect(() => account.headers(nav)).toThrow('登录已失效');
});
