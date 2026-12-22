// The client against a pretended service written here from docs/29, not from the client.
import assert from 'node:assert/strict';
import { createHmac } from 'node:crypto';
import { createServer } from 'node:http';
import type { AddressInfo } from 'node:net';
import { after, test } from 'node:test';
import { NotVerified, Vearl, VearlError, webhookIsGenuine } from '../src/index.ts';

const TEXT = "l'été 🙂 fin";
const receipt = { model: 'ab', root: 'cd', executions: 1 };
let [cut, busy, state, right] = [false, 0, 'submitted', true];
const seen: { path: string; body: any; idem?: string; auth?: string }[] = [];
const server = createServer(async (q, s) => {
  let b = '';
  for await (const x of q) b += x;
  const body = b ? JSON.parse(b) : null;
  seen.push({ path: q.url!, body, idem: q.headers['idempotency-key'] as string, auth: q.headers.authorization });
  const send = (status: number, v: unknown) => s.writeHead(status, { 'Content-Type': 'application/json' }).end(JSON.stringify(v));
  if (busy > 0) return busy--, send(503, { error: { message: 'busy', code: 'overloaded' } });
  if (q.url === '/health') return send(200, { model: 'ab' });
  if (q.url === '/verify' || q.url === '/v1/vearl/verify') return send(200, { ok: right, why: right ? '' : 'token 3' });
  if (q.url!.startsWith('/v1/vearl/receipts/')) return send(200, { id: 'vr-1', state, job: 'j', receipt, note: state === 'failed' ? 'another result' : null });
  if (body.model !== 'm') return send(404, { error: { message: 'unknown model', code: 'model_not_found' } });
  if (q.url === '/v1/embeddings') return send(200, { data: body.input.map((t: string, index: number) => ({ index, embedding: [t.length, body.dimensions ?? 0] })).reverse() });
  const vearl = { id: 'vr-1', state: 'provisional', job: null, receipt, tokens: [1, 2], ...(body.vearl?.return_prompt_tokens && { prompt_token_ids: [9] }) };
  const usage = { prompt_tokens: 1, completion_tokens: 2, total_tokens: 3 };
  if (!body.stream) return send(200, { model: 'm', choices: [{ message: { content: TEXT }, finish_reason: 'stop' }], usage, vearl });
  s.writeHead(200, { 'Content-Type': 'text/event-stream' });
  const one = (delta: object, finish_reason: string | null = null, more = {}) => `data: ${JSON.stringify({ model: 'm', choices: [{ delta, finish_reason }], ...more })}\n\n`;
  const all = Buffer.from([...TEXT].map((c) => one({ content: c })).join('') + (cut ? '' : one({}, 'stop', { vearl }) + `data: ${JSON.stringify({ choices: [], usage })}\n\ndata: [DONE]\n\n`));
  for (let i = 0; i < all.length; i += 7) { // pieces that cut lines and characters in the middle
    s.write(all.subarray(i, i + 7));
    if (i % 70 === 0) await new Promise((r) => setTimeout(r, 1));
  }
  s.end();
});
await new Promise<void>((r) => server.listen(0, '127.0.0.1', r));
const url = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
const v = new Vearl(url + '/', 'vk-x', { retries: 2 });
after(() => server.close());

test('answers and streams', async () => {
  const a = await v.chat('m', 'hi', { max_tokens: 5 });
  assert.deepEqual([a.text, a.state, a.finishReason, a.usage!.total_tokens], [TEXT, 'provisional', 'stop', 3]);
  assert.deepEqual(seen.at(-1)!.body, { model: 'm', messages: [{ role: 'user', content: 'hi' }], max_tokens: 5 });
  const s = v.stream('m', 'hi');
  let [text, n] = ['', await s.next()];
  for (; !n.done; n = await s.next()) text += n.value;
  assert.deepEqual([text, n.value.text, n.value.usage!.total_tokens], [TEXT, TEXT, 3]);
  cut = true;
  await assert.rejects(async () => { for await (const _ of v.stream('m', 'hi')); }, /cut/);
  cut = false;
});

test('a busy service is asked again with the same idempotency key, an error is not', async () => {
  busy = 2;
  seen.length = 0;
  await v.chat('m', 'hi');
  assert.equal(seen.length, 3);
  assert.equal(new Set(seen.map((x) => x.idem)).size, 1);
  seen.length = 0;
  await assert.rejects(v.chat('z', 'hi'), (e: VearlError) => e.status === 404 && e.code === 'model_not_found');
  assert.equal(seen.length, 1);
  busy = 3;
  await assert.rejects(v.chat('m', 'hi'), (e: VearlError) => e.status === 503);
});

test('checks and settlement', async () => {
  const a = await v.chat('m', 'hi', { check: true });
  await v.check(a);
  await v.check(a, url);
  assert.equal(seen.at(-1)!.auth, undefined, 'the key is never sent to an engine');
  right = false;
  await assert.rejects(v.check(a, url), NotVerified);
  await assert.rejects(v.check({ ...a, receipt: { ...a.receipt, model: 'zz' } }, url), /another model/);
  await assert.rejects(v.check(await v.chat('m', 'hi')), /check: true/);
  const o = { timeoutMs: 100, pollMs: 20 };
  await assert.rejects(v.wait(a, 'agreed', o), /still submitted/);
  state = 'agreed';
  assert.equal((await v.wait(a, 'agreed', o)).state, 'agreed');
  await assert.rejects(v.wait(a, 'settled', o), /still agreed/);
  state = 'settled';
  assert.equal((await v.wait(a, 'agreed', o)).state, 'settled');
  state = 'failed';
  await assert.rejects(v.wait(a, 'settled', o), NotVerified);
});

test('webhooks', async () => {
  const [secret, body] = ['0a'.repeat(32), '{"state":"settled"}'];
  const sign = (t: string) => createHmac('sha256', Buffer.from(secret, 'hex')).update(`${t}.${body}`).digest('hex');
  const now = String(Math.floor(Date.now() / 1000));
  const old = String(Number(now) - 1000);
  assert.equal(await webhookIsGenuine(secret, now, sign(now), body), true);
  assert.equal(await webhookIsGenuine(secret, now, sign(now), body + ' '), false);
  assert.equal(await webhookIsGenuine(secret, old, sign(old), body), false);
  assert.equal(await webhookIsGenuine(secret, null, null, body), false);
});

test('embeddings come back in the order of the texts', async () => {
  const v = new Vearl(`http://127.0.0.1:${(server.address() as AddressInfo).port}`, 'k');
  assert.deepEqual(await v.embed('m', ['abc', 'd'], { dimensions: 2 }), [[3, 2], [1, 2]]);
  assert.deepEqual(await v.embed('m', 'abcd'), [[4, 0]]);
});
