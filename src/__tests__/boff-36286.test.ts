/**
 * BOFF-36286: stopping or reloading the plugin ends requests that are still
 * running, in SDK (HTTP) and CLI mode, and Stop now also ends a request that
 * is not streamed.
 *
 * SDK mode runs against a real local HTTP server that holds the chat request
 * open and records when the connection is aborted. The ollama client is
 * replaced by a small stand-in that sends its requests the way the ollama
 * package does: through the `fetch` given in its options. CLI mode runs a
 * fake `ollama` on PATH that keeps running until it is stopped.
 */
import { afterAll, beforeAll, describe, expect, it, mock } from "bun:test";
import {
  chmodSync,
  existsSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

type FetchLike = (
  input: string | URL | Request,
  init?: RequestInit,
) => Promise<Response>;

mock.module("ollama", () => {
  class FetchingOllama {
    private readonly host: string;
    private readonly fetch: FetchLike;
    constructor(opts: { host?: string; fetch?: FetchLike }) {
      this.host = opts.host ?? "";
      this.fetch = opts.fetch ?? fetch;
    }
    list() {
      return Promise.resolve({ models: [] });
    }
    async chat(params: { stream?: boolean; model?: string }) {
      if (params.model === "buffered" && params.stream) {
        // Five parts that arrived in one network read: the iterator yields
        // them without waiting, also after the request was aborted.
        return {
          abort: () => {},
          async *[Symbol.asyncIterator]() {
            for (let i = 1; i <= 5; i++) {
              yield { message: { content: `part ${i} ` }, done: i === 5 };
            }
          },
        };
      }
      const url = `${this.host}/api/chat`;
      const body = JSON.stringify(params);
      if (!params.stream) {
        // Like the ollama package: no signal of its own for a plain request.
        const res = await this.fetch(url, { method: "POST", body });
        return res.json();
      }
      const own = new AbortController();
      const res = await this.fetch(url, {
        method: "POST",
        body,
        signal: own.signal,
      });
      const reader = res.body!.getReader();
      return {
        abort: () => own.abort(),
        async *[Symbol.asyncIterator]() {
          const decoder = new TextDecoder();
          for (;;) {
            const { done, value } = await reader.read();
            if (done) return;
            // One NDJSON part per chunk is enough for this stand-in.
            yield JSON.parse(decoder.decode(value)) as unknown;
          }
        },
      };
    }
  }
  return { Ollama: FetchingOllama, default: FetchingOllama };
});

const { createPlugin } = await import("../index.js");

interface Provider {
  setMode(m: "sdk" | "cli"): void;
  createSession(c: Record<string, unknown>): Promise<{ id: string }>;
  sendPrompt(id: string, p: string): Promise<{ content: string }>;
  streamPrompt(
    id: string,
    p: string,
    context?: unknown[],
    onChunk?: (c: { type: string; content: string }) => void,
  ): Promise<{ content: string }>;
  cancelRequest(id: string): Promise<void>;
  dispose(): void;
}

/** One held request at the server: resolves when it arrives and when it is aborted. */
interface Held {
  arrived: Promise<void>;
  aborted: Promise<void>;
}

const held: Held[] = [];
let arrive: () => void = () => {};
let abort: () => void = () => {};

function nextHeld(): Held {
  const h: Held = {
    arrived: new Promise((r) => (arrive = r)),
    aborted: new Promise((r) => (abort = r)),
  };
  held.push(h);
  return h;
}

let server: ReturnType<typeof Bun.serve>;
const dir = mkdtempSync(join(tmpdir(), "vibe-ollama-36286-"));
const saved: Record<string, string | undefined> = {};

beforeAll(() => {
  server = Bun.serve({
    port: 0,
    fetch(req) {
      const onAbort = abort;
      arrive();
      req.signal.addEventListener("abort", () => onAbort());
      // Never answers: a reply that is still being written.
      return new Promise<Response>(() => {});
    },
  });
  for (const k of ["OLLAMA_HOST", "OLLAMA_API_KEY", "PATH"])
    saved[k] = process.env[k];
  process.env["OLLAMA_HOST"] = `http://127.0.0.1:${server.port}`;
  delete process.env["OLLAMA_API_KEY"];
});

afterAll(() => {
  server.stop(true);
  for (const [k, v] of Object.entries(saved)) {
    if (v === undefined) delete process.env[k];
    else process.env[k] = v;
  }
  rmSync(dir, { recursive: true, force: true });
});

function provider(mode: "sdk" | "cli"): Provider {
  const p = createPlugin({ name: "t", dataDir: dir }).providers!
    .ai! as unknown as Provider;
  p.setMode(mode);
  return p;
}

async function session(p: Provider): Promise<string> {
  return (
    await p.createSession({
      name: "t",
      agentType: "ollama",
      model: "gpt-oss",
      workingDirectory: dir,
    })
  ).id;
}

function outcome(reply: Promise<unknown>): Promise<string> {
  return reply.then(
    () => "answered",
    (e: unknown) => (e instanceof Error ? e.message : String(e)),
  );
}

describe("SDK mode: stopping the plugin aborts the HTTP request (BOFF-36286)", () => {
  it("a one-shot request", async () => {
    const p = provider("sdk");
    const h = nextHeld();
    const reply = outcome(p.sendPrompt(await session(p), "long story"));
    await h.arrived;
    p.dispose();
    await h.aborted;
    expect(await reply).toBe("Request cancelled");
  });

  it("a streamed request", async () => {
    const p = provider("sdk");
    const h = nextHeld();
    const reply = outcome(p.streamPrompt(await session(p), "long story"));
    await h.arrived;
    p.dispose();
    await h.aborted;
    expect(await reply).toBe("Request cancelled");
  });

  it("no text arrives after the plugin stopped, also from parts already read", async () => {
    const p = provider("sdk");
    const id = (
      await p.createSession({
        name: "t",
        agentType: "ollama",
        model: "buffered",
      })
    ).id;
    const texts: string[] = [];
    const reply = outcome(
      p.streamPrompt(id, "story", undefined, (c) => {
        if (c.type !== "text") return;
        texts.push(c.content);
        if (texts.length === 1) p.dispose();
      }),
    );
    expect(await reply).toBe("Request cancelled");
    expect(texts).toEqual(["part 1 "]);
  });

  it("Stop (cancelRequest) also ends a one-shot request", async () => {
    const p = provider("sdk");
    const id = await session(p);
    const h = nextHeld();
    const reply = outcome(p.sendPrompt(id, "long story"));
    await h.arrived;
    await p.cancelRequest(id);
    await h.aborted;
    expect(await reply).toBe("Request cancelled");
  });
});

describe.skipIf(process.platform === "win32")(
  "CLI mode: stopping the plugin ends `ollama run` (BOFF-36286)",
  () => {
    const pidFile = join(dir, "cli.pid");

    function alive(pid: number): boolean {
      try {
        process.kill(pid, 0);
        return true;
      } catch {
        return false;
      }
    }

    async function waitFor(check: () => boolean, ms = 5000): Promise<void> {
      const end = Date.now() + ms;
      while (!check()) {
        if (Date.now() > end) throw new Error("timed out");
        await Bun.sleep(20);
      }
    }

    beforeAll(() => {
      const bin = join(dir, "ollama");
      writeFileSync(
        bin,
        `#!/bin/sh\nif [ "$1" = "--version" ]; then echo 0.0.0-fake; exit 0; fi\necho $$ > '${pidFile}'\nexec sleep 30\n`,
      );
      chmodSync(bin, 0o755);
      process.env.PATH = `${dir}:${saved["PATH"] ?? ""}`;
    });

    for (const kind of ["one-shot", "streamed"] as const) {
      it(`a ${kind} run`, async () => {
        rmSync(pidFile, { force: true });
        const p = provider("cli");
        const id = await session(p);
        const reply = outcome(
          kind === "one-shot"
            ? p.sendPrompt(id, "hi")
            : p.streamPrompt(id, "hi"),
        );
        await waitFor(() => existsSync(pidFile));
        const pid = Number(readFileSync(pidFile, "utf8").trim());
        expect(alive(pid)).toBe(true);
        p.dispose();
        expect(await reply).toBe("Request cancelled");
        await waitFor(() => !alive(pid));
      });
    }
  },
);
