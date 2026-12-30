/**
 * CLI mode, prerequisite routes and SDK edge cases, run against a fake
 * `ollama` executable on PATH so no real Ollama install is needed.
 */
import { afterAll, beforeAll, describe, expect, it } from "bun:test";
import {
  chmodSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { HostServices } from "@vibecontrols/plugin-sdk";
import { createPlugin } from "../index.js";

// The plugin resolves the CLI path once, when it is loaded. A machine with a
// real `ollama` on PATH would run it, so these tests only run without one.
const realOllama = Bun.which("ollama") !== null || process.platform === "win32";

const FAKE = `#!/bin/sh
if [ "$1" = "--version" ]; then echo "ollama version is 0.0.0-fake"; exit 0; fi
if [ "$1" = "run" ]; then
  printf '%s\n' "$@" > "$(dirname "$0")/last-args"
  if [ "$#" -gt 2 ]; then echo "prompt passed as an argument" >&2; exit 9; fi
  if [ "$2" = "broken" ]; then echo "model not found" >&2; exit 3; fi
  prompt=$(cat)
  printf 'host=%s key=%s model=%s prompt=%s' "$OLLAMA_HOST" "\${OLLAMA_API_KEY:-none}" "$2" "$prompt"
  exit 0
fi
exit 1
`;

function hostServices(host: string, apiKey?: string): HostServices {
  return {
    logger: { info() {}, warn() {}, error() {}, debug() {} },
    getConfig(key: string) {
      if (key === "OLLAMA_HOST") return Promise.resolve(host);
      if (key === "OLLAMA_API_KEY") return Promise.resolve(apiKey);
      return Promise.resolve(undefined);
    },
  } as unknown as HostServices;
}

interface CliProvider {
  setMode(mode: "sdk" | "cli"): void;
  getMode(): "sdk" | "cli";
}

describe.skipIf(realOllama)("Ollama CLI mode (fake binary)", () => {
  let dir = "";
  let savedPath: string | undefined;
  const savedEnv: Record<string, string | undefined> = {};

  beforeAll(() => {
    dir = mkdtempSync(join(tmpdir(), "vibe-ollama-cli-"));
    const bin = join(dir, "ollama");
    writeFileSync(bin, FAKE);
    chmodSync(bin, 0o755);
    savedPath = process.env.PATH;
    process.env.PATH = `${dir}:${savedPath ?? ""}`;
    for (const k of ["OLLAMA_HOST", "OLLAMA_API_KEY"]) {
      savedEnv[k] = process.env[k];
      delete process.env[k];
    }
  });

  afterAll(() => {
    process.env.PATH = savedPath;
    for (const [k, v] of Object.entries(savedEnv)) {
      if (v === undefined) delete process.env[k];
      else process.env[k] = v;
    }
    rmSync(dir, { recursive: true, force: true });
  });

  async function startPlugin(host: string, apiKey?: string) {
    const plugin = createPlugin({ name: "cli", dataDir: dir });
    const hs = hostServices(host, apiKey);
    await plugin.onServerStart?.({}, hs);
    const ai = plugin.providers!.ai!;
    (ai as unknown as CliProvider).setMode("cli");
    return { plugin, hs, ai };
  }

  it("sends a prompt through the CLI with the profile's host and key", async () => {
    const { plugin, hs, ai } = await startPlugin(
      "http://gpu.invalid:11434",
      "synth-key",
    );
    const session = await ai.createSession({
      name: "cli",
      agentType: "ollama",
      model: "llama3.2",
      workingDirectory: dir,
    });
    const reply = await ai.sendPrompt(session.id, "hello");
    expect(reply.content).toContain("host=http://gpu.invalid:11434");
    expect(reply.content).toContain("key=synth-key");
    expect(reply.content).toContain("model=llama3.2");
    expect(reply.content).toContain("prompt=hello");
    await plugin.onServerStop?.(hs);
  });

  it("streams CLI output as text chunks followed by done", async () => {
    const { plugin, hs, ai } = await startPlugin("http://gpu.invalid:11434");
    const session = await ai.createSession({
      name: "cli-stream",
      agentType: "ollama",
      model: "llama3.2",
      workingDirectory: dir,
    });
    const chunks: { type: string; content: string }[] = [];
    const reply = await ai.streamPrompt!(
      session.id,
      "stream me",
      undefined,
      (c) => chunks.push(c),
    );
    expect(reply.content).toContain("prompt=stream me");
    expect(reply.content).toContain("key=none");
    expect(chunks.some((c) => c.type === "text")).toBe(true);
    expect(chunks.at(-1)?.type).toBe("done");
    await plugin.onServerStop?.(hs);
  });

  it("sends the prompt on stdin and never in the argument list (BOFF-36550)", async () => {
    const { plugin, hs, ai } = await startPlugin("http://gpu.invalid:11434");
    const session = await ai.createSession({
      name: "cli-stdin",
      agentType: "ollama",
      model: "llama3.2",
      workingDirectory: dir,
    });
    const secret = "private-words-7731";
    const context = [
      { id: "ctx-1", type: "selection", content: `--flag-like ${secret}` },
    ];
    const reply = await ai.sendPrompt(session.id, `first ${secret}`, context);
    expect(reply.content).toContain(`prompt=first ${secret}`);
    expect(reply.content).toContain(`--flag-like ${secret}`);
    let args = readFileSync(join(dir, "last-args"), "utf8");
    expect(args).toBe("run\nllama3.2\n");
    expect(args).not.toContain(secret);

    const streamed = await ai.streamPrompt!(
      session.id,
      `second ${secret}`,
      context,
      () => {},
    );
    expect(streamed.content).toContain(`prompt=second ${secret}`);
    args = readFileSync(join(dir, "last-args"), "utf8");
    expect(args).toBe("run\nllama3.2\n");
    expect(args).not.toContain(secret);
    await plugin.onServerStop?.(hs);
  });

  it("reports a failing model with the CLI's own error text", async () => {
    const { plugin, hs, ai } = await startPlugin("http://gpu.invalid:11434");
    const session = await ai.createSession({
      name: "cli-broken",
      agentType: "ollama",
      model: "broken",
      workingDirectory: dir,
    });
    await expect(ai.sendPrompt(session.id, "x")).rejects.toThrow(
      /exited with code 3: model not found/,
    );
    await expect(
      ai.streamPrompt!(session.id, "x", undefined, () => {}),
    ).rejects.toThrow(/exited with code 3/);
    await plugin.onServerStop?.(hs);
  });

  it("reports the CLI version in the health check", async () => {
    const { plugin, hs, ai } = await startPlugin("http://gpu.invalid:11434");
    const health = await ai.healthCheck();
    expect(health.ok).toBe(true);
    expect(health.message).toContain("0.0.0-fake");
    await plugin.onServerStop?.(hs);
  });

  it("puts context and attached files into the CLI prompt", async () => {
    const { plugin, hs, ai } = await startPlugin("http://gpu.invalid:11434");
    const session = await ai.createSession({
      name: "cli-files",
      agentType: "ollama",
      model: "llama3.2",
      workingDirectory: dir,
    });
    await ai.attachFiles?.(session.id, [
      {
        filename: "notes.txt",
        mimeType: "text/plain",
        content: Buffer.from("file body"),
        size: 9,
      },
    ]);
    const reply = await ai.sendPrompt(session.id, "summarise", [
      { id: "ctx-1", type: "selection", content: "selected text" },
    ]);
    expect(reply.content).toContain("--- Context (selection): ---");
    expect(reply.content).toContain("selected text");
    expect(reply.content).toContain(
      "--- File: notes.txt (text/plain, 9 bytes) ---",
    );
    expect(reply.content).toContain("file body");
    const stats = await ai.getUsageStats(session.id);
    expect(stats.requestCount).toBe(1);
    await ai.cancelRequest?.(session.id);
    expect(await ai.getSessionStatus(session.id)).toBe("active");
    await plugin.onServerStop?.(hs);
  });

  it("picks CLI mode when only the binary is available", async () => {
    const plugin = createPlugin({ name: "detect", dataDir: dir });
    const hs = {
      logger: { info() {}, warn() {}, error() {}, debug() {} },
      getConfig: () => Promise.resolve(undefined),
    } as unknown as HostServices;
    await plugin.onServerStart?.({}, hs);
    const ai = plugin.providers!.ai! as unknown as CliProvider;
    expect(ai.getMode()).toBe("cli");
    await plugin.onServerStop?.(hs);
  });

  it("serves the prerequisite routes", async () => {
    const plugin = createPlugin({ name: "routes", dataDir: dir });
    const routes = plugin.createRoutes?.() as unknown as {
      handle(req: Request): Promise<Response>;
    };
    const status = (await (
      await routes.handle(new Request("http://localhost/prereqs/status"))
    ).json()) as { satisfied: boolean; missing: unknown[] };
    expect(status.satisfied).toBe(true);
    expect(status.missing).toEqual([]);

    const install = (await (
      await routes.handle(
        new Request("http://localhost/prereqs/install", { method: "POST" }),
      )
    ).json()) as { ok: boolean; installed: string[] };
    expect(install.ok).toBe(true);
    expect(install.installed).toEqual(["ollama"]);
  });
});

describe("Ollama prerequisite routes without the CLI", () => {
  it.skipIf(realOllama)(
    "lists the CLI as missing when it is not on PATH",
    async () => {
      const saved = process.env.PATH;
      process.env.PATH = "/nonexistent";
      try {
        const plugin = createPlugin({ name: "routes", dataDir: tmpdir() });
        const routes = plugin.createRoutes?.() as unknown as {
          handle(req: Request): Promise<Response>;
        };
        const status = (await (
          await routes.handle(new Request("http://localhost/prereqs/status"))
        ).json()) as { satisfied: boolean; missing: { name: string }[] };
        expect(status.satisfied).toBe(false);
        expect(status.missing.map((m) => m.name)).toEqual(["ollama"]);
      } finally {
        process.env.PATH = saved;
      }
    },
  );
});
