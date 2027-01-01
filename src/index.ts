/**
 * vibe-plugin-ai-ollama
 *
 * Ollama AI agent provider for VibeControls Agent.
 * Implements the AIAgentProvider interface with dual-mode support:
 * - SDK mode: Uses the `ollama` npm package (Ollama JS client) for direct API access
 * - CLI mode: Uses the `ollama` binary with `run` subcommand
 *
 * Supports both Ollama Cloud (https://ollama.com) and self-hosted
 * (e.g. http://localhost:11434) via the OLLAMA_HOST env / config var.
 *
 * Auth: OLLAMA_API_KEY (cloud) or none (self-hosted).
 *
 * Mode auto-detection:
 *   - SDK if OLLAMA_API_KEY or OLLAMA_HOST set, or local daemon reachable
 *   - CLI if `ollama` binary is on PATH
 *   - Default: SDK (with localhost host) — healthCheck reports actual state.
 */

import { readFileSync, statSync } from "node:fs";
import { Elysia } from "elysia";
import type {
  HostServices,
  VibePlugin,
  ProfileContext,
} from "@vibecontrols/plugin-sdk";
import {
  BoundLogger,
  ProviderRegistry,
  TelemetryEmitter,
  createLifecycleHooks,
} from "@vibecontrols/plugin-sdk";

// ── AI Provider Contract Types ──────────────────────────────────────────
// (provider-specific contract — kept inline; not part of the SDK surface)

type ProviderMode = "sdk" | "cli";

interface AIModelInfo {
  id: string;
  name: string;
  provider: string;
  contextWindow: number;
  maxOutputTokens: number;
  supportsVision: boolean;
  supportsStreaming: boolean;
  inputPricePerMToken: number;
  outputPricePerMToken: number;
}

interface AIProviderCapabilities {
  streaming: boolean;
  vision: boolean;
  fileAttachments: boolean;
  toolUse: boolean;
  mcpSupport: boolean;
  voiceMode: boolean;
  cancelSupport: boolean;
  modelListing: boolean;
}

interface AIFileAttachment {
  filename: string;
  mimeType: string;
  content: Buffer | string;
  size: number;
}

type AISessionStatus =
  "active" | "idle" | "processing" | "error" | "terminated";
type AILogType =
  "input" | "output" | "thinking" | "event" | "error" | "metadata";

export type PermissionMode = "plan" | "acceptEdits" | "fullAuto";

interface AISessionConfig {
  name: string;
  agentType: string;
  model?: string;
  maxTokens?: number;
  temperature?: number;
  systemPrompt?: string;
  workingDirectory?: string;
  /** Per-session autonomy level. No-op for ollama (see permissionFlags). */
  permissionMode?: PermissionMode;
  providerConfig?: Record<string, unknown>;
}

/**
 * `ollama run` is a text generator — it has no tool execution, file edits, or
 * shell access — so there is no autonomy concept and every mode is a no-op.
 * The field is accepted for provider-agnostic parity with the other plugins.
 */
export function permissionFlags(_mode: PermissionMode | undefined): string[] {
  return [];
}

/**
 * Argument list of one `ollama run` call. It never holds the prompt: from the
 * second message of a session on, the prompt carries the whole conversation
 * context, and an argument is readable by every local user in the process
 * list (`ps`, `/proc/<pid>/cmdline`) while the run lasts. The prompt goes on
 * stdin instead (see promptStdin); `ollama run` reads stdin to its end when
 * stdin is not a terminal and then answers without an interactive prompt.
 */
function cliRunArgs(model: string, mode: PermissionMode | undefined): string[] {
  return ["run", model, ...permissionFlags(mode)];
}

/**
 * The prompt as the complete stdin of `ollama run`. Bun writes the bytes and
 * closes the pipe, which is the end-of-input that starts the answer.
 */
function promptStdin(prompt: string): Uint8Array {
  return new TextEncoder().encode(prompt);
}

interface AISession {
  id: string;
  name: string;
  status: AISessionStatus;
  agentType: string;
  provider: string;
  config: AISessionConfig;
  stats: AIUsageStats;
  createdAt: string;
  updatedAt: string;
}

interface AIContext {
  id: string;
  type: string;
  content: string;
  metadata?: Record<string, unknown>;
}

interface AIResponse {
  content: string;
  model: string;
  inputTokens: number;
  outputTokens: number;
  thinkingSteps?: string[];
  durationMs: number;
  metadata?: Record<string, unknown>;
}

interface AIStreamChunk {
  type: "text" | "thinking" | "error" | "done";
  content: string;
  tokensUsed?: number;
}

interface AILog {
  id: string;
  sessionId: string;
  type: AILogType;
  content: string;
  tokenCount?: number;
  model?: string;
  durationMs?: number;
  agentMetadata?: Record<string, unknown>;
  createdAt: string;
}

interface AILogFilter {
  types?: AILogType[];
  startDate?: string;
  endDate?: string;
  search?: string;
  limit?: number;
  offset?: number;
}

interface AIUsageStats {
  inputTokens: number;
  outputTokens: number;
  requestCount: number;
  estimatedCostUsd: number;
  modelBreakdown?: Record<
    string,
    { inputTokens: number; outputTokens: number; requestCount: number }
  >;
}

interface AIAgentProvider {
  readonly name: string;
  createSession(config: AISessionConfig): Promise<AISession>;
  sendPrompt(
    sessionId: string,
    prompt: string,
    context?: AIContext[],
  ): Promise<AIResponse>;
  streamPrompt?(
    sessionId: string,
    prompt: string,
    context?: AIContext[],
    onChunk?: (chunk: AIStreamChunk) => void,
  ): Promise<AIResponse>;
  getSessionLogs(sessionId: string, filter?: AILogFilter): Promise<AILog[]>;
  getUsageStats(sessionId: string): Promise<AIUsageStats>;
  configureSession(
    sessionId: string,
    config: Partial<AISessionConfig>,
  ): Promise<void>;
  destroySession(sessionId: string): Promise<void>;
  listSessions(): Promise<AISession[]>;
  getSessionStatus(sessionId: string): Promise<AISessionStatus>;
  healthCheck(): Promise<{ ok: boolean; message?: string }>;
  listModels?(): Promise<AIModelInfo[]>;
  cancelRequest?(sessionId: string): Promise<void>;
  getCapabilities?(): AIProviderCapabilities;
  attachFiles?(sessionId: string, files: AIFileAttachment[]): Promise<void>;
  getMode?(): ProviderMode;
  setMode?(mode: ProviderMode): void;
  getCliLaunchSpec(): {
    binary: string;
    baseArgs?: string[];
    env?: Record<string, string>;
  } | null;
  sdkOneShot(opts: {
    prompt: string;
    model?: string;
    maxTokens?: number;
    extras?: Record<string, unknown>;
  }): Promise<{ text: string; usage?: unknown }>;
}

// Log ingester interface (from ai plugin's service registry)
interface LogIngester {
  append(input: {
    sessionId: string;
    type: AILogType;
    content: string;
    tokenCount?: number;
    model?: string;
    durationMs?: number;
    agentMetadata?: Record<string, unknown>;
  }): unknown;
}

// ── Provider Adapter Interface ──────────────────────────────────────────

interface ProviderAdapter {
  readonly mode: ProviderMode;

  sendPrompt(
    prompt: string,
    config: AISessionConfig,
    signal?: AbortSignal,
  ): Promise<{
    content: string;
    model: string;
    inputTokens: number;
    outputTokens: number;
    durationMs: number;
    metadata?: Record<string, unknown>;
  }>;

  streamPrompt(
    prompt: string,
    config: AISessionConfig,
    onChunk: (chunk: AIStreamChunk) => void,
    signal?: AbortSignal,
  ): Promise<{
    content: string;
    model: string;
    inputTokens: number;
    outputTokens: number;
    durationMs: number;
    metadata?: Record<string, unknown>;
  }>;

  healthCheck(): Promise<{ ok: boolean; message?: string }>;
}

// ── Constants ───────────────────────────────────────────────────────────

const PROVIDER_NAME = "ollama";
const CLI_COMMAND = "ollama";
/**
 * Resolve CLI binary path with platform-correct extension.
 * On Windows, Bun.spawn calls CreateProcess directly (no PATHEXT), so a bare
 * name won't find `name.exe`/`name.cmd`. Bun.which searches PATH like the shell.
 */
function platformExeName(base: string): string {
  return process.platform === "win32" ? `${base}.exe` : base;
}

function resolveCliBin(): string {
  const found =
    typeof Bun !== "undefined" && typeof Bun.which === "function"
      ? Bun.which(CLI_COMMAND, { PATH: process.env.PATH })
      : null;
  if (found) return found;
  return platformExeName(CLI_COMMAND);
}

const DISPLAY_NAME = "Ollama";
const DEFAULT_MODEL = "llama3.2";
const DEFAULT_MAX_TOKENS = 4096;
const API_PREFIX = `/api/ai-${PROVIDER_NAME}`;
const SUPPORTED_MODES: ProviderMode[] = ["sdk", "cli"];
const DEFAULT_CLOUD_HOST = "https://ollama.com";
const DEFAULT_LOCAL_HOST = "http://localhost:11434";
// Per https://docs.ollama.com/cli the canonical install method on
// Linux/macOS is the upstream install script.
const CLI_INSTALL_COMMAND = [
  "sh",
  "-c",
  "curl -fsSL https://ollama.com/install.sh | sh",
];

// Reasonable static fallback for environments where listModels()/SDK
// list() cannot be reached (e.g., before any host is configured).
const OLLAMA_FALLBACK_MODELS: AIModelInfo[] = [
  {
    id: "llama3.2",
    name: "Llama 3.2",
    provider: PROVIDER_NAME,
    contextWindow: 128_000,
    maxOutputTokens: 4_096,
    supportsVision: false,
    supportsStreaming: true,
    inputPricePerMToken: 0,
    outputPricePerMToken: 0,
  },
  {
    id: "llama3.1",
    name: "Llama 3.1",
    provider: PROVIDER_NAME,
    contextWindow: 128_000,
    maxOutputTokens: 4_096,
    supportsVision: false,
    supportsStreaming: true,
    inputPricePerMToken: 0,
    outputPricePerMToken: 0,
  },
  {
    id: "qwen2.5",
    name: "Qwen 2.5",
    provider: PROVIDER_NAME,
    contextWindow: 128_000,
    maxOutputTokens: 4_096,
    supportsVision: false,
    supportsStreaming: true,
    inputPricePerMToken: 0,
    outputPricePerMToken: 0,
  },
];

// ── Cancelling requests ─────────────────────────────────────────────────

/** The error of a request that was stopped (Stop, a deleted session, a stopped plugin). */
const REQUEST_CANCELLED = "Request cancelled";

/** How long `ollama run` gets to exit after SIGTERM before SIGKILL. */
export const KILL_GRACE_MS = 5_000;

/**
 * Stop the process when `signal` aborts: SIGTERM, then SIGKILL after
 * `KILL_GRACE_MS`. Returns the function that removes the listener once the
 * process has ended (BOFF-36286).
 */
function stopProcessOnAbort(
  proc: { kill(signal?: NodeJS.Signals | number): void },
  signal: AbortSignal | undefined,
): () => void {
  if (!signal) return () => {};
  let killTimer: ReturnType<typeof setTimeout> | undefined;
  const onAbort = (): void => {
    proc.kill("SIGTERM");
    killTimer ??= setTimeout(() => proc.kill("SIGKILL"), KILL_GRACE_MS);
  };
  if (signal.aborted) onAbort();
  else signal.addEventListener("abort", onAbort, { once: true });
  return () => {
    signal.removeEventListener("abort", onAbort);
    if (killTimer) clearTimeout(killTimer);
  };
}

// ── SDK Adapter ─────────────────────────────────────────────────────────

/**
 * Minimal structural type for the `Ollama` class from the `ollama` npm
 * package. We only model what we use here so we don't pull the type
 * surface in at module level.
 */
interface OllamaListModelEntry {
  name: string;
  model?: string;
  modified_at?: string | Date;
  size?: number;
  details?: {
    family?: string;
    parameter_size?: string;
    quantization_level?: string;
  };
}

interface OllamaListResponse {
  models: OllamaListModelEntry[];
}

interface OllamaChatMessage {
  role: "system" | "user" | "assistant" | "tool";
  content: string;
}

interface OllamaChatResponse {
  model: string;
  message: { role: string; content: string };
  done: boolean;
  prompt_eval_count?: number;
  eval_count?: number;
}

interface OllamaChatStream extends AsyncIterable<OllamaChatResponse> {
  abort?: () => void;
}

interface OllamaClient {
  list(): Promise<OllamaListResponse>;
  chat(params: {
    model: string;
    messages: OllamaChatMessage[];
    stream?: false;
    options?: Record<string, unknown>;
  }): Promise<OllamaChatResponse>;
  chat(params: {
    model: string;
    messages: OllamaChatMessage[];
    stream: true;
    options?: Record<string, unknown>;
  }): Promise<OllamaChatStream>;
}

type OllamaConstructor = new (opts: {
  host?: string;
  headers?: Record<string, string>;
  fetch?: (
    input: string | URL | Request,
    init?: RequestInit,
  ) => Promise<Response>;
}) => OllamaClient;

interface OllamaConnection {
  host: string;
  apiKey?: string;
}
type OllamaConnectionResolver = () => Promise<OllamaConnection>;

/**
 * A host for messages: any user name, password or token written into
 * OLLAMA_HOST (`https://user:secret@proxy`) and any query string are left
 * out, so an error text or health message never shows a credential.
 */
export function displayOllamaHost(host: string): string {
  // Without "scheme://" the URL parser would read "user:pw@host" as a scheme.
  if (!/^[a-z][a-z0-9+.-]*:\/\//i.test(host)) {
    return host.replace(/^[^@/]*@/, "").replace(/[?#].*$/, "");
  }
  try {
    const url = new URL(host);
    url.username = "";
    url.password = "";
    url.search = "";
    url.hash = "";
    return url.toString().replace(/\/$/, "");
  } catch {
    // Not a URL (for example "localhost:11434"): drop anything up to an "@".
    return host.replace(/^[^@/]*@/, "").replace(/[?#].*$/, "");
  }
}

/**
 * The ollama client throws a refused request with the server's bare text, so
 * the app showed "Error: Unauthorized" for a wrong Ollama Cloud key. Name the
 * cause, the host and the next step (BOFF-25808); other errors pass through.
 */
export function describeOllamaError(
  err: unknown,
  host: string,
  model: string,
): unknown {
  const status =
    err !== null &&
    typeof err === "object" &&
    typeof (err as { status_code?: unknown }).status_code === "number"
      ? (err as { status_code: number }).status_code
      : undefined;
  const raw = err instanceof Error ? err.message : String(err);
  const cloud = /ollama\.com/i.test(host);
  host = displayOllamaHost(host);
  let text: string | undefined;
  if (
    status === 401 ||
    status === 403 ||
    /^(unauthorized|forbidden)$/i.test(raw.trim())
  ) {
    text = cloud
      ? `Ollama Cloud refused the API key (${status ?? 401}: ${raw}). Next step: give the agent a valid OLLAMA_API_KEY from https://ollama.com/settings/keys, then send the message again.`
      : `The Ollama server at ${host} refused the request (${status ?? 401}: ${raw}). Next step: check OLLAMA_HOST and any API key or proxy in front of that server.`;
  } else if (status === 404 && /not found/i.test(raw)) {
    text = cloud
      ? `Ollama Cloud has no model "${model}" (404: ${raw}). Next step: pick another model.`
      : `The Ollama server at ${host} has no model "${model}" (404: ${raw}). Next step: run \`ollama pull ${model}\` on that machine, or pick another model.`;
  }
  if (!text) return err;
  const described = new Error(text, { cause: err });
  described.name = "OllamaRequestError";
  return described;
}

class OllamaSdkAdapter implements ProviderAdapter {
  readonly mode: ProviderMode = "sdk";
  private client: OllamaClient | null = null;
  private clientCtor: OllamaConstructor | null = null;
  private clientHost: string | null = null;
  private clientApiKey: string | undefined;
  private resolveConnection: OllamaConnectionResolver;

  constructor(resolveConnection: OllamaConnectionResolver) {
    this.resolveConnection = resolveConnection;
  }

  private async getClient(): Promise<OllamaClient> {
    const conn = await this.resolveConnection();
    if (
      this.client &&
      this.clientHost === conn.host &&
      this.clientApiKey === conn.apiKey
    ) {
      return this.client;
    }

    let mod: unknown;
    try {
      mod = await import("ollama");
    } catch {
      throw new Error(
        "Failed to load ollama npm package. Install it with: bun add ollama",
      );
    }

    const m = mod as {
      Ollama?: OllamaConstructor;
      default?: unknown;
    };
    const OllamaCtor = m.Ollama;
    if (!OllamaCtor) {
      throw new Error(
        "ollama npm package did not export the Ollama class as expected",
      );
    }

    const headers: Record<string, string> | undefined = conn.apiKey
      ? { Authorization: `Bearer ${conn.apiKey}` }
      : undefined;

    this.client = new OllamaCtor({ host: conn.host, headers });
    this.clientCtor = OllamaCtor;
    this.clientHost = conn.host;
    this.clientApiKey = conn.apiKey;
    return this.client;
  }

  /**
   * A client for one request whose HTTP calls end when `signal` aborts.
   * The ollama client cannot cancel a request that is not streamed, and a
   * streamed one only through its own `abort()`; its `fetch` option lets
   * every request of this client carry the request's signal instead, so
   * Stop, a deleted session and a stopped plugin end the HTTP request in
   * both cases (BOFF-36286).
   */
  private async requestClient(signal?: AbortSignal): Promise<OllamaClient> {
    const shared = await this.getClient();
    if (!signal || !this.clientCtor || !this.clientHost) return shared;
    const headers: Record<string, string> | undefined = this.clientApiKey
      ? { Authorization: `Bearer ${this.clientApiKey}` }
      : undefined;
    return new this.clientCtor({
      host: this.clientHost,
      headers,
      fetch: (input, init) =>
        fetch(input, {
          ...init,
          signal: init?.signal
            ? AbortSignal.any([init.signal, signal])
            : signal,
        }),
    });
  }

  async listModels(): Promise<AIModelInfo[]> {
    const client = await this.getClient();
    const resp = await client.list();
    return resp.models.map((m) => ({
      id: m.name,
      name: m.name,
      provider: PROVIDER_NAME,
      // Ollama does not advertise context windows via /api/tags. Use a
      // sensible default; callers can override per-session.
      contextWindow: 128_000,
      maxOutputTokens: 4_096,
      supportsVision: false,
      supportsStreaming: true,
      inputPricePerMToken: 0,
      outputPricePerMToken: 0,
    }));
  }

  private buildMessages(
    prompt: string,
    config: AISessionConfig,
  ): OllamaChatMessage[] {
    const messages: OllamaChatMessage[] = [];
    if (config.systemPrompt) {
      messages.push({ role: "system", content: config.systemPrompt });
    }
    messages.push({ role: "user", content: prompt });
    return messages;
  }

  private buildOptions(config: AISessionConfig): Record<string, unknown> {
    const opts: Record<string, unknown> = {};
    if (config.maxTokens) opts["num_predict"] = config.maxTokens;
    if (typeof config.temperature === "number") {
      opts["temperature"] = config.temperature;
    }
    return opts;
  }

  async sendPrompt(
    prompt: string,
    config: AISessionConfig,
    signal?: AbortSignal,
  ): Promise<{
    content: string;
    model: string;
    inputTokens: number;
    outputTokens: number;
    durationMs: number;
    metadata?: Record<string, unknown>;
  }> {
    if (signal?.aborted) throw new Error(REQUEST_CANCELLED);
    const client = await this.requestClient(signal);
    const startTime = Date.now();
    const model = config.model || DEFAULT_MODEL;

    let response: OllamaChatResponse;
    try {
      response = await client.chat({
        model,
        messages: this.buildMessages(prompt, config),
        stream: false,
        options: this.buildOptions(config),
      });
    } catch (err) {
      if (signal?.aborted) throw new Error(REQUEST_CANCELLED, { cause: err });
      throw describeOllamaError(err, this.clientHost ?? "", model);
    }

    const durationMs = Date.now() - startTime;

    if (signal?.aborted) {
      throw new Error(REQUEST_CANCELLED);
    }

    return {
      content: response.message?.content ?? "",
      model: response.model,
      inputTokens: response.prompt_eval_count ?? Math.ceil(prompt.length / 4),
      outputTokens:
        response.eval_count ??
        Math.ceil((response.message?.content ?? "").length / 4),
      durationMs,
      metadata: { provider: PROVIDER_NAME, mode: "sdk" },
    };
  }

  async streamPrompt(
    prompt: string,
    config: AISessionConfig,
    onChunk: (chunk: AIStreamChunk) => void,
    signal?: AbortSignal,
  ): Promise<{
    content: string;
    model: string;
    inputTokens: number;
    outputTokens: number;
    durationMs: number;
    metadata?: Record<string, unknown>;
  }> {
    if (signal?.aborted) throw new Error(REQUEST_CANCELLED);
    const client = await this.requestClient(signal);
    const startTime = Date.now();
    const model = config.model || DEFAULT_MODEL;

    let stream: OllamaChatStream;
    try {
      stream = await client.chat({
        model,
        messages: this.buildMessages(prompt, config),
        stream: true,
        options: this.buildOptions(config),
      });
    } catch (err) {
      if (signal?.aborted) throw new Error(REQUEST_CANCELLED, { cause: err });
      const described = describeOllamaError(err, this.clientHost ?? "", model);
      onChunk({
        type: "error",
        content:
          described instanceof Error ? described.message : "stream error",
      });
      throw described;
    }

    const onAbort = () => {
      try {
        stream.abort?.();
      } catch {
        // best-effort; ignore
      }
    };
    signal?.addEventListener("abort", onAbort, { once: true });

    let content = "";
    let outputTokens = 0;
    let inputTokens = 0;
    let finalModel = model;

    try {
      for await (const part of stream) {
        // Parts already read when the request was stopped are not shown:
        // no text arrives after Stop (BOFF-36286).
        if (signal?.aborted) break;
        const piece = part.message?.content ?? "";
        if (piece) {
          content += piece;
          onChunk({ type: "text", content: piece });
        }
        if (part.model) finalModel = part.model;
        if (part.done) {
          inputTokens = part.prompt_eval_count ?? inputTokens;
          outputTokens = part.eval_count ?? outputTokens;
        }
      }
    } catch (err) {
      if (signal?.aborted) throw new Error(REQUEST_CANCELLED, { cause: err });
      const described = describeOllamaError(err, this.clientHost ?? "", model);
      const msg =
        described instanceof Error ? described.message : "stream error";
      onChunk({ type: "error", content: msg });
      throw described;
    } finally {
      signal?.removeEventListener("abort", onAbort);
    }
    if (signal?.aborted) throw new Error(REQUEST_CANCELLED);

    const durationMs = Date.now() - startTime;
    onChunk({ type: "done", content: "" });

    return {
      content,
      model: finalModel,
      inputTokens: inputTokens || Math.ceil(prompt.length / 4),
      outputTokens: outputTokens || Math.ceil(content.length / 4),
      durationMs,
      metadata: { provider: PROVIDER_NAME, mode: "sdk" },
    };
  }

  async healthCheck(): Promise<{ ok: boolean; message?: string }> {
    try {
      const client = await this.getClient();
      await client.list();
      const host = this.clientHost
        ? displayOllamaHost(this.clientHost)
        : "(unknown)";
      return {
        ok: true,
        message: `${DISPLAY_NAME} SDK ready (host: ${host}${
          this.clientApiKey ? ", auth: bearer" : ""
        })`,
      };
    } catch (err) {
      return {
        ok: false,
        message:
          err instanceof Error ? err.message : "SDK initialization failed",
      };
    }
  }
}

// ── CLI Adapter ─────────────────────────────────────────────────────────

class OllamaCliAdapter implements ProviderAdapter {
  readonly mode: ProviderMode = "cli";
  private resolveConnection: OllamaConnectionResolver;

  constructor(resolveConnection: OllamaConnectionResolver) {
    this.resolveConnection = resolveConnection;
  }

  /**
   * Environment for one `ollama` process. The host and API key come from the
   * profile that owns this adapter, so two profiles of one agent never talk to
   * each other's Ollama server or use each other's key.
   */
  private async buildEnv(): Promise<Record<string, string>> {
    const env: Record<string, string> = {};
    for (const [k, v] of Object.entries(process.env)) {
      if (typeof v === "string") env[k] = v;
    }
    const conn = await this.resolveConnection();
    env["OLLAMA_HOST"] = conn.host;
    if (conn.apiKey) env["OLLAMA_API_KEY"] = conn.apiKey;
    else delete env["OLLAMA_API_KEY"];
    return env;
  }

  async sendPrompt(
    prompt: string,
    config: AISessionConfig,
    signal?: AbortSignal,
  ): Promise<{
    content: string;
    model: string;
    inputTokens: number;
    outputTokens: number;
    durationMs: number;
    metadata?: Record<string, unknown>;
  }> {
    if (signal?.aborted) throw new Error(REQUEST_CANCELLED);
    const startTime = Date.now();
    const model = config.model || DEFAULT_MODEL;

    // `ollama run <model>` reads the prompt from stdin when stdin is not a
    // terminal, prints the response to stdout and exits.
    const args = cliRunArgs(model, config.permissionMode);

    const proc = Bun.spawn([resolveCliBin(), ...args], {
      stdin: promptStdin(prompt),
      stdout: "pipe",
      stderr: "pipe",
      cwd: config.workingDirectory || process.cwd(),
      env: await this.buildEnv(),
      timeout: (config.providerConfig?.["timeoutMs"] as number) || 300_000,
    });

    const stopOnAbort = stopProcessOnAbort(proc, signal);
    let stdout: string;
    let stderr: string;
    let exitCode: number;
    try {
      [stdout, stderr, exitCode] = await Promise.all([
        new Response(proc.stdout).text(),
        new Response(proc.stderr).text(),
        proc.exited,
      ]);
    } finally {
      stopOnAbort();
    }
    if (signal?.aborted) throw new Error(REQUEST_CANCELLED);
    const durationMs = Date.now() - startTime;

    if (exitCode !== 0 && !stdout) {
      throw new Error(
        `${DISPLAY_NAME} CLI exited with code ${exitCode}: ${stderr}`,
      );
    }

    const content = stdout.trim() || stderr.trim();
    // CLI does not provide real token counts; approximate from char lengths.
    const inputTokens = Math.ceil(prompt.length / 4);
    const outputTokens = Math.ceil(content.length / 4);

    return {
      content,
      model,
      inputTokens,
      outputTokens,
      durationMs,
      metadata: { exitCode, provider: PROVIDER_NAME, mode: "cli" },
    };
  }

  async streamPrompt(
    prompt: string,
    config: AISessionConfig,
    onChunk: (chunk: AIStreamChunk) => void,
    signal?: AbortSignal,
  ): Promise<{
    content: string;
    model: string;
    inputTokens: number;
    outputTokens: number;
    durationMs: number;
    metadata?: Record<string, unknown>;
  }> {
    if (signal?.aborted) throw new Error(REQUEST_CANCELLED);
    // `ollama run` does stream tokens to stdout; we forward each decoded
    // chunk as a text event so the UI sees incremental output.
    const startTime = Date.now();
    const model = config.model || DEFAULT_MODEL;
    const args = cliRunArgs(model, config.permissionMode);

    const proc = Bun.spawn([resolveCliBin(), ...args], {
      stdin: promptStdin(prompt),
      stdout: "pipe",
      stderr: "pipe",
      cwd: config.workingDirectory || process.cwd(),
      env: await this.buildEnv(),
      timeout: (config.providerConfig?.["timeoutMs"] as number) || 300_000,
    });

    const stopOnAbort = stopProcessOnAbort(proc, signal);
    const decoder = new TextDecoder();
    let content = "";
    const stderrText = new Response(proc.stderr).text();
    let exitCode: number;

    try {
      for await (const piece of proc.stdout as ReadableStream<Uint8Array>) {
        // Output already read when the run was stopped is not shown.
        if (signal?.aborted) break;
        const text = decoder.decode(piece, { stream: true });
        if (text) {
          content += text;
          onChunk({ type: "text", content: text });
        }
      }
      exitCode = await proc.exited;
    } catch (err) {
      if (signal?.aborted) throw new Error(REQUEST_CANCELLED, { cause: err });
      const msg = err instanceof Error ? err.message : "cli stream error";
      onChunk({ type: "error", content: msg });
      throw err;
    } finally {
      stopOnAbort();
    }
    if (signal?.aborted) throw new Error(REQUEST_CANCELLED);

    const stderr = await stderrText;
    const durationMs = Date.now() - startTime;

    if (exitCode !== 0 && !content) {
      throw new Error(
        `${DISPLAY_NAME} CLI exited with code ${exitCode}: ${stderr}`,
      );
    }

    onChunk({ type: "done", content: "" });

    const trimmed = content.trim();
    return {
      content: trimmed,
      model,
      inputTokens: Math.ceil(prompt.length / 4),
      outputTokens: Math.ceil(trimmed.length / 4),
      durationMs,
      metadata: { exitCode, provider: PROVIDER_NAME, mode: "cli" },
    };
  }

  async healthCheck(): Promise<{ ok: boolean; message?: string }> {
    const check = await checkCliVersion();
    switch (check.state) {
      case "ok":
        return { ok: true, message: `${DISPLAY_NAME} CLI ${check.version}` };
      case "missing":
        return {
          ok: false,
          message: `${DISPLAY_NAME} CLI not installed or not in PATH`,
        };
      case "timeout":
        // Installed, but too slow to answer on a busy machine: that is no
        // reason to call it "not installed" (BOFF-36504). The status tracker
        // of vibe-plugin-ai keeps the last known state for this error.
        throw new StatusCheckTimeoutError(
          `${DISPLAY_NAME} CLI is installed but did not answer \`${CLI_COMMAND} --version\` in time; the agent's machine is busy. Checking again.`,
        );
      case "failed":
        return {
          ok: false,
          message: `${DISPLAY_NAME} CLI not available (exit code ${check.exitCode})`,
        };
    }
  }
}

// ── Provider Implementation ─────────────────────────────────────────────

interface ManagedSession {
  id: string;
  config: AISessionConfig;
  status: AISessionStatus;
  stats: AIUsageStats;
  abortController: AbortController | null;
  files: AIFileAttachment[];
  createdAt: string;
  updatedAt: string;
}

class OllamaProvider implements AIAgentProvider {
  readonly name = PROVIDER_NAME;
  private sessions = new Map<string, ManagedSession>();
  private logIngester: LogIngester | null = null;
  private hostServices: HostServices | null = null;
  private logger: BoundLogger | null = null;
  private activeMode: ProviderMode | null = null;
  private adapter: ProviderAdapter | null = null;
  private cachedApiKey: string | undefined;
  private cachedHost: string | undefined;

  setHostServices(hs: HostServices): void {
    this.hostServices = hs;
    this.logger = new BoundLogger(hs.logger, `${PROVIDER_NAME}-provider`);
    const registry = new ProviderRegistry(hs);
    this.logIngester =
      registry.getProvider<LogIngester>("ai", "log-ingester") ?? null;

    // Warm the cache so detectMode() can see DB-stored credentials.
    void Promise.all([
      Promise.resolve(hs.getConfig?.("OLLAMA_API_KEY")),
      Promise.resolve(hs.getConfig?.("OLLAMA_HOST")),
    ])
      .then(([apiKey, host]) => {
        const trimmedKey = apiKey?.trim();
        const trimmedHost = host?.trim();
        if (trimmedKey) this.cachedApiKey = trimmedKey;
        if (trimmedHost) this.cachedHost = trimmedHost;
      })
      .catch(() => {});
  }

  /** Ends every session of this profile; one failing session does not stop the rest. */
  async destroyAllSessions(): Promise<void> {
    await Promise.all(
      Array.from(this.sessions.keys()).map((id) =>
        this.destroySession(id).catch(() => {}),
      ),
    );
  }

  /** Drops every per-profile reference so a stopped profile keeps nothing in memory. */
  dispose(): void {
    // A request still running when the plugin stops or reloads is aborted:
    // the HTTP request in SDK mode, the `ollama run` process in CLI mode
    // (BOFF-36286).
    for (const session of this.sessions.values()) {
      session.abortController?.abort();
      session.abortController = null;
    }
    this.sessions.clear();
    this.cachedApiKey = undefined;
    this.cachedHost = undefined;
    this.adapter = null;
    this.activeMode = null;
    this.hostServices = null;
    this.logIngester = null;
    this.logger = null;
  }

  getSupportedModes(): ProviderMode[] {
    return [...SUPPORTED_MODES];
  }

  getDisplayName(): string {
    return DISPLAY_NAME;
  }

  getPrereqApiPrefix(): string {
    return API_PREFIX;
  }

  private async resolveConnection(): Promise<OllamaConnection> {
    const envApiKey = process.env["OLLAMA_API_KEY"]?.trim();
    const envHost = process.env["OLLAMA_HOST"]?.trim();

    let apiKey = envApiKey || this.cachedApiKey;
    let host = envHost || this.cachedHost;

    if ((!apiKey || !host) && this.hostServices?.getConfig) {
      try {
        if (!apiKey) {
          const dbKey = (
            await this.hostServices.getConfig("OLLAMA_API_KEY")
          )?.trim();
          if (dbKey) {
            this.cachedApiKey = dbKey;
            apiKey = dbKey;
          }
        }
        if (!host) {
          const dbHost = (
            await this.hostServices.getConfig("OLLAMA_HOST")
          )?.trim();
          if (dbHost) {
            this.cachedHost = dbHost;
            host = dbHost;
          }
        }
      } catch {
        // swallow — treat as no config
      }
    }

    // If an API key is provided and host is unset, default to Ollama Cloud.
    // Otherwise default to local self-hosted.
    if (!host) {
      host = apiKey ? DEFAULT_CLOUD_HOST : DEFAULT_LOCAL_HOST;
    }

    return apiKey ? { host, apiKey } : { host };
  }

  // ── Mode Management ──────────────────────────────────────────────────

  getMode(): ProviderMode {
    if (this.activeMode) return this.activeMode;
    return this.detectMode();
  }

  setMode(mode: ProviderMode): void {
    if (!SUPPORTED_MODES.includes(mode)) {
      throw new Error(`${DISPLAY_NAME} does not support ${mode} mode`);
    }
    this.activeMode = mode;
    this.adapter = null; // Force re-creation on next use
    this.log("info", `Mode explicitly set to: ${mode}`);
  }

  private detectMode(): ProviderMode {
    if (
      process.env["OLLAMA_API_KEY"]?.trim() ||
      process.env["OLLAMA_HOST"]?.trim() ||
      this.cachedApiKey ||
      this.cachedHost
    ) {
      return "sdk";
    }

    try {
      // Cross-platform binary discovery via Bun.which (handles PATHEXT on Windows).
      if (Bun.which(CLI_COMMAND, { PATH: process.env.PATH })) return "cli";
    } catch {
      // CLI not found
    }

    // Default to SDK mode pointing at localhost; healthCheck will report
    // whether the local daemon is actually reachable.
    return "sdk";
  }

  private getAdapter(): ProviderAdapter {
    if (this.adapter) return this.adapter;

    const mode = this.getMode();
    this.adapter =
      mode === "sdk"
        ? new OllamaSdkAdapter(() => this.resolveConnection())
        : new OllamaCliAdapter(() => this.resolveConnection());
    this.activeMode = mode;
    this.log("info", `Adapter initialized in ${mode} mode`);
    return this.adapter;
  }

  // ── Session Management ───────────────────────────────────────────────

  async createSession(config: AISessionConfig): Promise<AISession> {
    const id =
      (config.providerConfig?.["sessionId"] as string) || crypto.randomUUID();
    const now = new Date().toISOString();

    const existing = this.sessions.get(id);
    if (existing) {
      existing.status = "active";
      existing.updatedAt = now;
      return this.toAISession(existing);
    }

    const session: ManagedSession = {
      id,
      config,
      status: "active",
      stats: {
        inputTokens: 0,
        outputTokens: 0,
        requestCount: 0,
        estimatedCostUsd: 0,
      },
      abortController: null,
      files: [],
      createdAt: now,
      updatedAt: now,
    };

    this.sessions.set(id, session);
    this.log("info", `Session created: ${id} (${config.name})`);

    return this.toAISession(session);
  }

  async sendPrompt(
    sessionId: string,
    prompt: string,
    context?: AIContext[],
  ): Promise<AIResponse> {
    const session = this.getSession(sessionId);
    session.status = "processing";
    session.updatedAt = new Date().toISOString();

    const abortController = new AbortController();
    session.abortController = abortController;

    const fullPrompt = this.buildFullPrompt(prompt, context, session.files);

    this.logIngester?.append({
      sessionId,
      type: "input",
      content: prompt,
    });

    try {
      const adapter = this.getAdapter();
      const result = await adapter.sendPrompt(
        fullPrompt,
        session.config,
        abortController.signal,
      );

      this.updateSessionStats(session, result.inputTokens, result.outputTokens);

      this.logIngester?.append({
        sessionId,
        type: "output",
        content: result.content,
        tokenCount: result.outputTokens,
        model: result.model,
        durationMs: result.durationMs,
      });

      return {
        content: result.content,
        model: result.model,
        inputTokens: result.inputTokens,
        outputTokens: result.outputTokens,
        durationMs: result.durationMs,
        metadata: result.metadata,
      };
    } catch (err) {
      session.status = "error";
      session.updatedAt = new Date().toISOString();

      const errorMsg = err instanceof Error ? err.message : "Unknown error";
      this.logIngester?.append({
        sessionId,
        type: "error",
        content: errorMsg,
      });

      throw err;
    } finally {
      // Only this request's controller: a newer request may own the field.
      if (session.abortController === abortController) {
        session.abortController = null;
      }
    }
  }

  async streamPrompt(
    sessionId: string,
    prompt: string,
    context?: AIContext[],
    onChunk?: (chunk: AIStreamChunk) => void,
  ): Promise<AIResponse> {
    const session = this.getSession(sessionId);
    session.status = "processing";
    session.updatedAt = new Date().toISOString();

    const abortController = new AbortController();
    session.abortController = abortController;

    const fullPrompt = this.buildFullPrompt(prompt, context, session.files);

    this.logIngester?.append({
      sessionId,
      type: "input",
      content: prompt,
    });

    try {
      const adapter = this.getAdapter();
      const chunkHandler = onChunk ?? ((_c: AIStreamChunk) => {});

      const result = await adapter.streamPrompt(
        fullPrompt,
        session.config,
        chunkHandler,
        abortController.signal,
      );

      this.updateSessionStats(session, result.inputTokens, result.outputTokens);

      this.logIngester?.append({
        sessionId,
        type: "output",
        content: result.content,
        tokenCount: result.outputTokens,
        model: result.model,
        durationMs: result.durationMs,
      });

      return {
        content: result.content,
        model: result.model,
        inputTokens: result.inputTokens,
        outputTokens: result.outputTokens,
        durationMs: result.durationMs,
        metadata: result.metadata,
      };
    } catch (err) {
      session.status = "error";
      session.updatedAt = new Date().toISOString();

      const errorMsg = err instanceof Error ? err.message : "Unknown error";
      this.logIngester?.append({
        sessionId,
        type: "error",
        content: errorMsg,
      });

      throw err;
    } finally {
      // Only this request's controller: a newer request may own the field.
      if (session.abortController === abortController) {
        session.abortController = null;
      }
    }
  }

  // ── Extended Methods ─────────────────────────────────────────────────

  async listModels(): Promise<AIModelInfo[]> {
    // Try a live SDK list() first regardless of active mode (we can build
    // a temporary SDK adapter from cached/env config). If that fails, fall
    // back to a static recommended set so the UI still has something.
    try {
      const tmp = new OllamaSdkAdapter(() => this.resolveConnection());
      return await tmp.listModels();
    } catch {
      return [...OLLAMA_FALLBACK_MODELS];
    }
  }

  async cancelRequest(sessionId: string): Promise<void> {
    const session = this.sessions.get(sessionId);
    if (!session) throw new Error(`Session ${sessionId} not found`);

    if (session.abortController) {
      session.abortController.abort();
      session.abortController = null;
      session.status = "active";
      session.updatedAt = new Date().toISOString();
      this.log("info", `Request cancelled for session: ${sessionId}`);
    }
  }

  getCapabilities(): AIProviderCapabilities {
    return {
      streaming: true,
      vision: false,
      fileAttachments: true,
      // The plugin sends plain chat prompts and does not run tool calls, so it
      // does not claim tool use even though some Ollama models support it.
      toolUse: false,
      mcpSupport: false,
      voiceMode: false,
      cancelSupport: true,
      modelListing: true,
    };
  }

  async attachFiles(
    sessionId: string,
    files: AIFileAttachment[],
  ): Promise<void> {
    const session = this.getSession(sessionId);
    session.files.push(...files);
    session.updatedAt = new Date().toISOString();
    this.log(
      "debug",
      `Attached ${files.length} file(s) to session ${sessionId}`,
    );
  }

  // ── Standard Methods ─────────────────────────────────────────────────

  async getSessionLogs(
    _sessionId: string,
    _filter?: AILogFilter,
  ): Promise<AILog[]> {
    return [];
  }

  async getUsageStats(sessionId: string): Promise<AIUsageStats> {
    const session = this.sessions.get(sessionId);
    return (
      session?.stats ?? {
        inputTokens: 0,
        outputTokens: 0,
        requestCount: 0,
        estimatedCostUsd: 0,
      }
    );
  }

  async configureSession(
    sessionId: string,
    config: Partial<AISessionConfig>,
  ): Promise<void> {
    const session = this.getSession(sessionId);
    Object.assign(session.config, config);
    session.updatedAt = new Date().toISOString();
  }

  async destroySession(sessionId: string): Promise<void> {
    const session = this.sessions.get(sessionId);
    if (session) {
      if (session.abortController) {
        session.abortController.abort();
        session.abortController = null;
      }
      session.status = "terminated";
      session.files = [];
      session.updatedAt = new Date().toISOString();
      this.log("info", `Session terminated: ${sessionId}`);
    }
  }

  async listSessions(): Promise<AISession[]> {
    return Array.from(this.sessions.values()).map((s) => this.toAISession(s));
  }

  async getSessionStatus(sessionId: string): Promise<AISessionStatus> {
    return this.sessions.get(sessionId)?.status ?? "terminated";
  }

  async healthCheck(): Promise<{ ok: boolean; message?: string }> {
    const adapter = this.getAdapter();
    return adapter.healthCheck();
  }

  // ── `vibe ai run` / `vibe ai sdk` integration ────────────────────────

  getCliLaunchSpec(): {
    binary: string;
    baseArgs?: string[];
    env?: Record<string, string>;
  } | null {
    const env: Record<string, string> = {};
    const apiKey = process.env["OLLAMA_API_KEY"]?.trim() || this.cachedApiKey;
    const host = process.env["OLLAMA_HOST"]?.trim() || this.cachedHost;
    if (apiKey) env["OLLAMA_API_KEY"] = apiKey;
    if (host) env["OLLAMA_HOST"] = host;
    return { binary: CLI_COMMAND, env };
  }

  async sdkOneShot(opts: {
    prompt: string;
    model?: string;
    maxTokens?: number;
    extras?: Record<string, unknown>;
  }): Promise<{ text: string; usage?: unknown }> {
    const adapter = new OllamaSdkAdapter(() => this.resolveConnection());
    const config: AISessionConfig = {
      name: "vibe-ai-sdk",
      agentType: PROVIDER_NAME,
      model: opts.model ?? DEFAULT_MODEL,
      maxTokens: opts.maxTokens ?? DEFAULT_MAX_TOKENS,
      providerConfig: opts.extras,
    };
    const result = await adapter.sendPrompt(opts.prompt, config);
    return {
      text: result.content,
      usage: {
        inputTokens: result.inputTokens,
        outputTokens: result.outputTokens,
        model: result.model,
        durationMs: result.durationMs,
      },
    };
  }

  // ── Private Helpers ──────────────────────────────────────────────────

  private getSession(sessionId: string): ManagedSession {
    const session = this.sessions.get(sessionId);
    if (!session) throw new Error(`Session ${sessionId} not found`);
    if (session.status === "terminated")
      throw new Error("Session is terminated");
    return session;
  }

  private buildFullPrompt(
    prompt: string,
    context?: AIContext[],
    files?: AIFileAttachment[],
  ): string {
    let fullPrompt = prompt;

    if (context && context.length > 0) {
      const contextStr = context
        .map((c) => `--- Context (${c.type}): ---\n${c.content}`)
        .join("\n\n");
      fullPrompt = `${prompt}\n\n${contextStr}`;
    }

    if (files && files.length > 0) {
      const fileStr = files
        .map((f) => {
          const textContent =
            typeof f.content === "string"
              ? f.content
              : f.content.toString("utf-8");
          return `--- File: ${f.filename} (${f.mimeType}, ${f.size} bytes) ---\n${textContent}`;
        })
        .join("\n\n");
      fullPrompt = `${fullPrompt}\n\n${fileStr}`;
    }

    return fullPrompt;
  }

  private updateSessionStats(
    session: ManagedSession,
    inputTokens: number,
    outputTokens: number,
  ): void {
    const model = session.config.model || DEFAULT_MODEL;

    session.stats.inputTokens += inputTokens;
    session.stats.outputTokens += outputTokens;
    session.stats.requestCount += 1;
    // Ollama is free for self-hosted; cloud pricing varies and is not
    // exposed via API. Leave estimatedCostUsd at 0 unless caller wires
    // pricing in via providerConfig in the future.

    if (!session.stats.modelBreakdown) {
      session.stats.modelBreakdown = {};
    }
    const breakdown = session.stats.modelBreakdown[model] ?? {
      inputTokens: 0,
      outputTokens: 0,
      requestCount: 0,
    };
    breakdown.inputTokens += inputTokens;
    breakdown.outputTokens += outputTokens;
    breakdown.requestCount += 1;
    session.stats.modelBreakdown[model] = breakdown;

    session.status = "active";
    session.updatedAt = new Date().toISOString();
  }

  private toAISession(s: ManagedSession): AISession {
    return {
      id: s.id,
      name: s.config.name,
      status: s.status,
      agentType: s.config.agentType,
      provider: PROVIDER_NAME,
      config: s.config,
      stats: s.stats,
      createdAt: s.createdAt,
      updatedAt: s.updatedAt,
    };
  }

  private log(level: "info" | "error" | "debug", msg: string): void {
    this.logger?.[level](msg);
  }
}

// Re-export to silence "declared but never read" lint on the constant
// (used in jsdoc + future cost wiring).
void DEFAULT_MAX_TOKENS;

// ── Plugin Export ────────────────────────────────────────────────────────

/**
 * Error of a status check that ran out of time. vibe-plugin-ai's status
 * tracker keeps the provider's last known state for it, or shows it as
 * still being checked, instead of "not installed" (BOFF-36504).
 */
export class StatusCheckTimeoutError extends Error {
  readonly code = "STATUS_CHECK_TIMEOUT";
  constructor(message: string) {
    super(message);
    this.name = "StatusCheckTimeoutError";
  }
}

/**
 * First and second time limit of `ollama --version`. The second one is
 * longer than vibe-plugin-ai's 20 s status wait and shorter than the 60 s
 * after which it gives a check up.
 */
export const VERSION_TIMEOUTS_MS = [8_000, 45_000] as const;

export type CliVersionCheck =
  | { state: "ok"; version: string }
  | { state: "missing" }
  | { state: "timeout" }
  | { state: "failed"; exitCode: number | null };

/** The last version a binary answered, by path and modification time. */
const lastGoodVersion = new Map<string, { mtimeMs: number; version: string }>();

/** Forget remembered versions (after an install, and in tests). */
export function clearCliVersionCache(): void {
  lastGoodVersion.clear();
}

interface VersionRun {
  exitCode: number | null;
  stdout: string;
  timedOut: boolean;
}

async function runVersion(bin: string, timeoutMs: number): Promise<VersionRun> {
  const proc = Bun.spawn([bin, "--version"], {
    stdin: "ignore",
    stdout: "pipe",
    stderr: "ignore",
  });
  let timedOut = false;
  const timer = setTimeout(() => {
    timedOut = true;
    proc.kill("SIGKILL");
  }, timeoutMs);
  const output = new Response(proc.stdout).text();
  const exitCode = await proc.exited;
  clearTimeout(timer);
  if (timedOut && exitCode !== 0) {
    // A child of a shell wrapper can keep the pipe open after the kill;
    // nobody waits for its output.
    void output.catch(() => undefined);
    return { exitCode, stdout: "", timedOut: true };
  }
  // A clean exit closes the pipe at once, unless a grandchild still holds it.
  const stdout = await Promise.race([output, Bun.sleep(1_000).then(() => "")]);
  return { exitCode, stdout, timedOut: false };
}

/**
 * `ollama --version` without blocking the agent's event loop. It used to run
 * with `Bun.spawnSync` and a 5 s limit, which held the whole agent while it
 * ran and reported a CLI that is only slow on a busy machine as "not
 * available (exit code null)" (BOFF-36504). Now it runs asynchronously, a
 * timeout is tried once more with a longer limit, and a binary that answered
 * before and has not changed keeps its version when a later check only runs
 * out of time. `bin`, `run` and `mtimeOf` are replaceable for tests.
 */
export async function checkCliVersion(
  timeoutsMs: readonly number[] = VERSION_TIMEOUTS_MS,
  deps: {
    bin?: string;
    run?: (bin: string, timeoutMs: number) => Promise<VersionRun>;
    mtimeOf?: (bin: string) => number;
  } = {},
): Promise<CliVersionCheck> {
  const bin = deps.bin ?? resolveCliBin();
  const run = deps.run ?? runVersion;
  let mtimeMs: number;
  try {
    mtimeMs = (deps.mtimeOf ?? ((p: string) => statSync(p).mtimeMs))(bin);
  } catch {
    return { state: "missing" };
  }
  let last: VersionRun = { exitCode: null, stdout: "", timedOut: true };
  for (const timeoutMs of timeoutsMs) {
    try {
      last = await run(bin, timeoutMs);
    } catch (err) {
      // The file was there a moment ago. Only a file that is gone now is
      // missing; a file that cannot be started (for example no execute
      // permission) is a CLI that fails, and its install is offered as such.
      const code = (err as { code?: unknown } | null)?.code;
      return code === "ENOENT"
        ? { state: "missing" }
        : { state: "failed", exitCode: null };
    }
    if (!last.timedOut) break;
  }
  if (last.exitCode === 0) {
    const version = last.stdout.trim() || "installed";
    lastGoodVersion.set(bin, { mtimeMs, version });
    return { state: "ok", version };
  }
  if (last.timedOut) {
    const known = lastGoodVersion.get(bin);
    if (known && known.mtimeMs === mtimeMs) {
      return { state: "ok", version: known.version };
    }
    return { state: "timeout" };
  }
  return { state: "failed", exitCode: last.exitCode };
}

function createPrereqsRoutes() {
  return new Elysia({ prefix: "/prereqs" })
    .get("/status", async () => {
      const check = await checkCliVersion();
      if (check.state === "timeout") {
        // Still being checked: nothing is missing as far as we know, and
        // nothing should be installed over a CLI that is only slow.
        return { satisfied: false, checking: true, missing: [] };
      }
      const version = check.state === "ok" ? check.version : null;
      return {
        satisfied: Boolean(version),
        missing: version
          ? []
          : [
              {
                name: CLI_COMMAND,
                kind: "binary" as const,
                requiresSudo: false,
                description: `${DISPLAY_NAME} CLI for CLI mode`,
              },
            ],
      };
    })
    .post("/install", async () => {
      const check = await checkCliVersion();
      if (check.state === "ok") {
        return {
          ok: true,
          installed: [CLI_COMMAND],
          pendingSudo: [],
          errors: [],
        };
      }
      if (check.state === "timeout") {
        // A CLI that is only slow to answer is not installed again.
        return {
          ok: false,
          installed: [],
          pendingSudo: [],
          errors: [
            {
              name: CLI_COMMAND,
              message: `${DISPLAY_NAME} CLI is installed but did not answer \`${CLI_COMMAND} --version\` in time. Nothing was installed; check again in a minute.`,
            },
          ],
        };
      }

      // The upstream `curl ... | sh` installer requires a POSIX shell, which
      // is absent on native Windows. Guide the user to the Windows installer
      // rather than attempting to run `sh`.
      if (process.platform === "win32") {
        return {
          ok: false,
          installed: [],
          pendingSudo: [],
          errors: [
            {
              name: CLI_COMMAND,
              message:
                `${DISPLAY_NAME} cannot be auto-installed on Windows. ` +
                "Download and run the official Windows installer from " +
                "https://ollama.com/download/windows, then retry.",
            },
          ],
        };
      }

      const proc = Bun.spawnSync(CLI_INSTALL_COMMAND, {
        timeout: 300_000,
        stdout: "pipe",
        stderr: "pipe",
      });
      if (proc.exitCode === 0) {
        return {
          ok: true,
          installed: [CLI_COMMAND],
          pendingSudo: [],
          errors: [],
        };
      }
      return {
        ok: false,
        installed: [],
        pendingSudo: [],
        errors: [
          {
            name: CLI_COMMAND,
            message:
              proc.stderr.toString().trim() ||
              `Run manually: ${CLI_INSTALL_COMMAND.join(" ")}`,
          },
        ],
      };
    });
}

const PLUGIN_NAME = "ollama";

/** The version in package.json, so `vibe plugin list` shows the released version (BOFF-25807). */
function readPackageVersion(): string {
  try {
    const pkgPath = new URL("../package.json", import.meta.url);
    const parsed = JSON.parse(readFileSync(pkgPath, "utf-8")) as {
      version?: unknown;
    };
    if (typeof parsed.version === "string" && parsed.version.trim()) {
      return parsed.version.trim();
    }
  } catch {
    /* fallback below if package.json is unavailable */
  }
  return "0.0.0";
}

const PLUGIN_VERSION = readPackageVersion();

type OllamaVibePlugin = VibePlugin & {
  providers?: { ai?: AIAgentProvider };
};

/**
 * One provider per profile: each profile gets its own sessions, cached host
 * and key, adapter and lifecycle, and stopping one profile leaves the others
 * running (BOFF-25808, the same fix as BOFF-17650 for the other providers).
 */
export const createPlugin = (_ctx: ProfileContext): OllamaVibePlugin => {
  const provider = new OllamaProvider();

  const lifecycle = createLifecycleHooks({
    name: PLUGIN_NAME,
    telemetryEventName: "ai.provider.ready",
    onInit: (hostServices: HostServices) => {
      provider.setHostServices(hostServices);
      new TelemetryEmitter(PLUGIN_NAME, PLUGIN_VERSION, hostServices).emit(
        "ai.provider.ready",
        { provider: PLUGIN_NAME },
      );
    },
    onShutdown: async () => {
      await provider.destroyAllSessions();
      provider.dispose();
    },
  });

  return {
    capabilities: {
      secrets: "read",
      subprocess: true,
      gateway: false,
      telemetry: true,
    },
    name: PLUGIN_NAME,
    version: PLUGIN_VERSION,
    description:
      "Ollama AI agent provider for VibeControls (dual-mode: SDK + CLI, Cloud + self-hosted)",
    tags: ["provider", "integration"],
    apiPrefix: API_PREFIX,
    prerequisites: [
      {
        name: CLI_COMMAND,
        kind: "binary",
        requiresSudo: false,
      },
    ],
    providers: { ai: provider },
    createRoutes: () => createPrereqsRoutes(),
    onServerStart: lifecycle.onServerStart,
    onServerStop: lifecycle.onServerStop,
  };
};
