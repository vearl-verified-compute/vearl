// Client of the Vearl inference API. No dependency; runs in Node 22.18+, Deno, Bun. NEVER put a key in a web page: call the API from your server.
export type State = 'provisional' | 'submitted' | 'agreed' | 'settled' | 'failed';
export type Message = { role: 'system' | 'user' | 'assistant'; content: string };
export type Sampling = { top_k: number; unit: number; seed: string };
export type Receipt = { model: string; program_version: number; prompt_commitment: string; prompt_tokens: number; generated_tokens: number; steps_root: string; root: string; executions: number; sampling?: Sampling };
export type Answer = { id: string; text: string; finishReason: string; state: State; job: string | null; receipt: Receipt; tokens: number[]; promptTokenIds?: number[]; usage: { prompt_tokens: number; completion_tokens: number; total_tokens: number } | null; model: string };
export type Settlement = { id: string; state: State; job: string | null; receipt: Receipt; note: string | null };
export type AskOptions = {
  max_tokens?: number; temperature?: number; seed?: number; stop?: string | string[]; user?: string;
  /** makes a job of the chain of the request: the prompt becomes PUBLIC, hence `publishPrompt: true` */
  settle?: boolean; publishPrompt?: boolean; webhook?: string;
  /** keeps the token ids of the prompt in the answer, which `check` needs */
  check?: boolean;
  signal?: AbortSignal;
};

export class VearlError extends Error {
  status?: number;
  code?: string;
  constructor(message: string, status?: number, code?: string) {
    super(message);
    this.name = new.target.name;
    this.status = status;
    this.code = code;
  }
}
/** The answer is not what the model gives, or the chain agreed on another one: do not use it. */
export class NotVerified extends VearlError {}

const sleep = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));

export class Vearl {
  readonly url: string;
  #key: string;
  #retries: number;

  constructor(url: string, key: string, options: { retries?: number } = {}) {
    this.url = url.replace(/\/+$/, '');
    this.#key = key;
    this.#retries = options.retries ?? 4;
  }

  /** A request is sent again only when it cannot count twice: the service recognises the idempotency key of a repeated one. */
  async #open(path: string, body?: unknown, o: { base?: string; again?: boolean; signal?: AbortSignal } = {}): Promise<Response> {
    const headers: Record<string, string> = { 'Content-Type': 'application/json' };
    if (!o.base) headers.Authorization = `Bearer ${this.#key}`;
    if (body !== undefined) headers['Idempotency-Key'] = crypto.randomUUID();
    const last = o.again === false ? 0 : this.#retries;
    for (let n = 0; ; n++) {
      let wait = Math.min(30, 0.5 * 2 ** n) * (0.7 + 0.6 * Math.random());
      let r: Response;
      try {
        r = await fetch((o.base ?? this.url) + path, { method: body === undefined ? 'GET' : 'POST', headers, body: body === undefined ? undefined : JSON.stringify(body), signal: o.signal });
      } catch (e) {
        if (o.signal?.aborted) throw e;
        if (n >= last) throw new VearlError(`the service does not answer: ${(e as Error).message}`);
        await sleep(1000 * wait);
        continue;
      }
      if (r.ok) return r;
      const d = await r.json().then((x: any) => x?.error, () => null);
      const [message, code] = typeof d === 'string' ? [d, undefined] : [d?.message ?? `HTTP ${r.status}`, d?.code ?? undefined];
      if (![429, 502, 503].includes(r.status) || code === 'insufficient_quota' || n >= last) throw new VearlError(message, r.status, code);
      wait = Math.max(wait, Math.min(60, Number(r.headers.get('Retry-After')) || 0));
      await sleep(1000 * wait);
    }
  }

  async #json(path: string, body?: unknown, o?: { base?: string }): Promise<any> {
    return (await this.#open(path, body, o)).json();
  }

  static #body(model: string, input: string | Message[], o: AskOptions) {
    const { settle, publishPrompt, webhook, check, signal: _, ...rest } = o;
    const vearl = { ...(settle && { settle }), ...(publishPrompt && { publish_prompt: true }), ...(webhook && { webhook }), ...(check && { return_prompt_tokens: true }) };
    return { model, messages: typeof input === 'string' ? [{ role: 'user', content: input }] : input, ...rest, ...(Object.keys(vearl).length && { vearl }) };
  }

  static #answer(raw: any, text: string, usage: Answer['usage']): Answer {
    const v = raw.vearl;
    return { id: v.id, text, finishReason: raw.choices[0].finish_reason, state: v.state, job: v.job, receipt: v.receipt, tokens: v.tokens, promptTokenIds: v.prompt_token_ids, usage, model: raw.model };
  }

  async chat(model: string, input: string | Message[], options: AskOptions = {}): Promise<Answer> {
    const r = await (await this.#open('/v1/chat/completions', Vearl.#body(model, input, options), { signal: options.signal })).json() as any;
    return Vearl.#answer(r, r.choices[0].message.content, r.usage);
  }

  /** Yields the pieces of text and returns the whole answer. A stream that is cut throws: half an answer is never taken for a whole one. */
  async *stream(model: string, input: string | Message[], options: AskOptions = {}): AsyncGenerator<string, Answer> {
    const r = await this.#open('/v1/chat/completions', { ...Vearl.#body(model, input, options), stream: true, stream_options: { include_usage: true } }, { again: !options.settle, signal: options.signal });
    const decoder = new TextDecoder();
    let [rest, text, last, usage] = ['', '', null as any, null as Answer['usage']];
    for await (const bytes of r.body as unknown as AsyncIterable<Uint8Array>) {
      rest += decoder.decode(bytes, { stream: true });
      const lines = rest.split('\n');
      rest = lines.pop()!;
      for (const line of lines) {
        if (!line.startsWith('data: ')) continue;
        if (line.slice(6).trim() === '[DONE]') {
          if (last) return Vearl.#answer(last, text, usage);
          continue;
        }
        const d = JSON.parse(line.slice(6));
        if (d.error) throw new VearlError(d.error.message, undefined, d.error.code);
        usage = d.usage ?? usage;
        const c = d.choices[0];
        if (c?.finish_reason) last = d;
        if (c?.delta?.content) {
          text += c.delta.content;
          yield c.delta.content;
        }
      }
    }
    throw new VearlError('the stream was cut before the end of the answer');
  }

  /** The vectors of the texts (length 1: their products are cosines), in order. */
  async embed(model: string, texts: string | string[], options: { dimensions?: number } = {}): Promise<number[][]> {
    const r = await this.#json('/v1/embeddings', { model, input: typeof texts === 'string' ? [texts] : texts, ...options });
    return r.data.sort((a: any, b: any) => a.index - b.index).map((x: any) => x.embedding);
  }

  models(): Promise<any[]> {
    return this.#json('/v1/models').then((r) => r.data);
  }
  estimate(model: string, input: string | Message[], options: AskOptions = {}): Promise<{ prompt_tokens: number; max_new_tokens: number; cost: { currency: string; at_most: number } | null }> {
    return this.#json('/v1/vearl/estimate', Vearl.#body(model, input, options));
  }
  receipt(answer: Answer | string): Promise<Settlement> {
    return this.#json(`/v1/vearl/receipts/${encodeURIComponent(typeof answer === 'string' ? answer : answer.id)}`);
  }

  /** Waits for the chain: `agreed` (the drawn executors found the same result, still open to a challenge) or `settled` (the window is over). */
  async wait(answer: Answer | string, until: 'agreed' | 'settled' = 'settled', o: { timeoutMs?: number; pollMs?: number } = {}): Promise<Settlement> {
    const end = Date.now() + (o.timeoutMs ?? 1_800_000);
    for (;;) {
      const r = await this.receipt(answer);
      if (r.state === 'failed') throw new NotVerified(r.note ?? 'the job failed');
      if (r.state === 'provisional') throw new VearlError('this answer is not a job of the chain: ask with settle: true');
      if (r.state === 'settled' || r.state === until) return r;
      if (Date.now() > end) throw new VearlError(`still ${r.state} after the time allowed`);
      await sleep(o.pollMs ?? 5000);
    }
  }

  /** The whole computation again. With `engine` (the address of YOUR `vearl-engine` holding the same model) nobody has to be trusted; without it, it is the service checking itself. */
  async check(answer: Answer, engine?: string): Promise<void> {
    if (!answer.promptTokenIds) throw new VearlError('ask with check: true to be able to check the answer');
    const q = { root: answer.receipt.root, ...(answer.receipt.sampling && { sampling: answer.receipt.sampling }) };
    const base = engine?.replace(/\/+$/, '');
    if (base && (await this.#json('/health', undefined, { base })).model !== answer.receipt.model) throw new VearlError('your engine holds another model than the one of the receipt');
    const r = base
      ? await this.#json('/verify', { ...q, tokens: answer.promptTokenIds, generated: answer.tokens }, { base })
      : await this.#json('/v1/vearl/verify', { ...q, model: answer.model, prompt_tokens: answer.promptTokenIds, tokens: answer.tokens });
    if (!r.ok) throw new NotVerified(r.why || 'another result');
  }
}

/** `body`: the raw text received. False when it was not sent by the service, or is too old (a replay). */
export async function webhookIsGenuine(secret: string, timestamp: string | null, signature: string | null, body: string, toleranceS = 300): Promise<boolean> {
  if (!timestamp || !signature || !/^\d+$/.test(timestamp) || !/^[0-9a-f]{64}$/.test(signature) || Math.abs(Date.now() / 1000 - Number(timestamp)) > toleranceS) return false;
  const bytes = (hex: string) => Uint8Array.from(hex.match(/../g)!, (x) => parseInt(x, 16));
  const key = await crypto.subtle.importKey('raw', bytes(secret), { name: 'HMAC', hash: 'SHA-256' }, false, ['verify']);
  return crypto.subtle.verify('HMAC', key, bytes(signature), new TextEncoder().encode(`${timestamp}.${body}`));
}
