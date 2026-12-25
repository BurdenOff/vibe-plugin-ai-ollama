import { afterEach, beforeEach, describe, expect, it } from "bun:test";
import type { HostServices } from "@vibecontrols/plugin-sdk";
import { createPlugin } from "../index.js";

interface ProfileConfig {
  host: string;
  apiKey?: string;
}

function makeHostServices(config: ProfileConfig): HostServices {
  return {
    logger: {
      info() {},
      warn() {},
      error() {},
      debug() {},
    },
    getConfig(key: string) {
      if (key === "OLLAMA_HOST") return Promise.resolve(config.host);
      if (key === "OLLAMA_API_KEY") return Promise.resolve(config.apiKey);
      return Promise.resolve(undefined);
    },
  } as unknown as HostServices;
}

// Private members read through a structural view: the test checks state that
// the provider deliberately does not expose on its public contract.
interface ProviderInternals {
  hostServices?: HostServices | null;
  cachedHost?: string;
  cachedApiKey?: string;
  resolveConnection(): Promise<{ host: string; apiKey?: string }>;
  getCliLaunchSpec(): { binary: string; env?: Record<string, string> } | null;
}

const ENV_KEYS = ["OLLAMA_HOST", "OLLAMA_API_KEY"] as const;

describe("vibe-plugin-ai-ollama per-profile isolation (BOFF-25808)", () => {
  const saved: Partial<Record<(typeof ENV_KEYS)[number], string>> = {};

  beforeEach(() => {
    for (const k of ENV_KEYS) {
      saved[k] = process.env[k];
      delete process.env[k];
    }
  });

  afterEach(() => {
    for (const k of ENV_KEYS) {
      if (saved[k] === undefined) delete process.env[k];
      else process.env[k] = saved[k];
    }
  });

  it("keeps provider instances, hosts, keys and sessions separate per profile", async () => {
    const pluginA = createPlugin({ name: "profile-a", dataDir: "/tmp/vc-a" });
    const pluginB = createPlugin({ name: "profile-b", dataDir: "/tmp/vc-b" });

    expect(pluginA.providers?.ai).toBeDefined();
    expect(pluginB.providers?.ai).toBeDefined();
    expect(pluginA.providers?.ai).not.toBe(pluginB.providers?.ai);
    expect(pluginA.onServerStart).not.toBe(pluginB.onServerStart);
    expect(pluginA.onServerStop).not.toBe(pluginB.onServerStop);

    const hsA = makeHostServices({ host: "http://gpu-a.invalid:11434" });
    const hsB = makeHostServices({
      host: "https://ollama.com",
      apiKey: "synth-key-profile-b",
    });
    await pluginA.onServerStart?.({}, hsA);
    await pluginB.onServerStart?.({}, hsB);
    await new Promise((r) => setTimeout(r, 15));

    const provA = pluginA.providers!.ai! as unknown as ProviderInternals;
    const provB = pluginB.providers!.ai! as unknown as ProviderInternals;
    expect(provA.hostServices).toBe(hsA);
    expect(provB.hostServices).toBe(hsB);
    expect(provA.cachedHost).toBe("http://gpu-a.invalid:11434");
    expect(provA.cachedApiKey).toBeUndefined();
    expect(provB.cachedHost).toBe("https://ollama.com");
    expect(provB.cachedApiKey).toBe("synth-key-profile-b");

    expect(await provA.resolveConnection()).toEqual({
      host: "http://gpu-a.invalid:11434",
    });
    expect(await provB.resolveConnection()).toEqual({
      host: "https://ollama.com",
      apiKey: "synth-key-profile-b",
    });
    expect(provA.getCliLaunchSpec()?.env).toEqual({
      OLLAMA_HOST: "http://gpu-a.invalid:11434",
    });
    expect(provB.getCliLaunchSpec()?.env).toEqual({
      OLLAMA_HOST: "https://ollama.com",
      OLLAMA_API_KEY: "synth-key-profile-b",
    });

    const sessionA = await pluginA.providers!.ai!.createSession({
      name: "session-a",
      agentType: "ollama",
      workingDirectory: "/tmp/vc-a",
    });
    const sessionB = await pluginB.providers!.ai!.createSession({
      name: "session-b",
      agentType: "ollama",
      workingDirectory: "/tmp/vc-b",
    });
    expect(
      (await pluginA.providers!.ai!.listSessions()).map((s) => s.id),
    ).toEqual([sessionA.id]);
    expect(
      (await pluginB.providers!.ai!.listSessions()).map((s) => s.id),
    ).toEqual([sessionB.id]);

    // Stopping profile A ends its sessions and forgets its host and key
    // without touching profile B.
    await pluginA.onServerStop?.(hsA);
    expect(await pluginA.providers!.ai!.listSessions()).toHaveLength(0);
    expect(provA.cachedHost).toBeUndefined();
    expect(provA.hostServices).toBeNull();
    expect(
      (await pluginB.providers!.ai!.listSessions()).map((s) => s.id),
    ).toEqual([sessionB.id]);
    expect(provB.cachedApiKey).toBe("synth-key-profile-b");

    await pluginB.onServerStop?.(hsB);
    expect(await pluginB.providers!.ai!.listSessions()).toHaveLength(0);
  });

  it("gives the CLI process the host and key of its own profile", async () => {
    const pluginA = createPlugin({ name: "profile-a", dataDir: "/tmp/vc-a" });
    const pluginB = createPlugin({ name: "profile-b", dataDir: "/tmp/vc-b" });
    const hsA = makeHostServices({ host: "http://gpu-a.invalid:11434" });
    const hsB = makeHostServices({
      host: "http://gpu-b.invalid:11434",
      apiKey: "synth-key-profile-b",
    });
    await pluginA.onServerStart?.({}, hsA);
    await pluginB.onServerStart?.({}, hsB);

    const provA = pluginA.providers!.ai! as unknown as ProviderInternals & {
      setMode(mode: "sdk" | "cli"): void;
      getAdapter(): { buildEnv(): Promise<Record<string, string>> };
    };
    const provB = pluginB.providers!.ai! as unknown as typeof provA;
    provA.setMode("cli");
    provB.setMode("cli");

    const envA = await provA.getAdapter().buildEnv();
    const envB = await provB.getAdapter().buildEnv();

    expect(envA["OLLAMA_HOST"]).toBe("http://gpu-a.invalid:11434");
    expect(envB["OLLAMA_HOST"]).toBe("http://gpu-b.invalid:11434");
    expect(envA["OLLAMA_API_KEY"]).toBeUndefined();
    expect(envB["OLLAMA_API_KEY"]).toBe("synth-key-profile-b");

    await pluginA.onServerStop?.(hsA);
    await pluginB.onServerStop?.(hsB);
  });
});
