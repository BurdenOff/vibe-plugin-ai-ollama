/**
 * BOFF-36504: on a busy machine `ollama --version` can take several
 * seconds. The provider ran it with `Bun.spawnSync` and a 5 s limit, which
 * blocked the agent while it ran and reported the CLI as "not available
 * (exit code null)" when it was only slow. A timeout must now raise the
 * STATUS_CHECK_TIMEOUT error the status tracker understands, keep a version
 * the binary already answered, and never block the event loop.
 */
import { afterAll, beforeAll, describe, expect, it } from "bun:test";
import { chmodSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  checkCliVersion,
  clearCliVersionCache,
  StatusCheckTimeoutError,
  VERSION_TIMEOUTS_MS,
} from "../index.js";

const posix = process.platform !== "win32";

describe.skipIf(!posix)(
  "BOFF-36504: ollama --version on a busy machine",
  () => {
    let dir = "";
    let slow = "";
    let fast = "";
    let broken = "";

    beforeAll(() => {
      dir = mkdtempSync(join(tmpdir(), "vibe-ollama-36504-"));
      const script = (name: string, body: string) => {
        const p = join(dir, name);
        writeFileSync(p, `#!/bin/sh\n${body}\n`);
        chmodSync(p, 0o755);
        return p;
      };
      slow = script("slow", 'sleep 5; echo "ollama version is 0.9.0"');
      fast = script("fast", 'echo "ollama version is 0.9.0"');
      broken = script("broken", "echo nope >&2; exit 3");
    });

    afterAll(() => {
      rmSync(dir, { recursive: true, force: true });
    });

    it("reports a timeout, not a failure, and tries once more first", async () => {
      clearCliVersionCache();
      const limits: number[] = [];
      const check = await checkCliVersion([8_000, 45_000], {
        bin: "/opt/ollama",
        mtimeOf: () => 1,
        run: async (_bin, timeoutMs) => {
          limits.push(timeoutMs);
          return { exitCode: null, stdout: "", timedOut: true };
        },
      });
      expect(check).toEqual({ state: "timeout" });
      expect(limits).toEqual([8_000, 45_000]);
    });

    it("waits longer than the status tracker's 20 s before it gives up", () => {
      expect(VERSION_TIMEOUTS_MS[0]).toBeGreaterThan(5_000);
      expect(VERSION_TIMEOUTS_MS[1]).toBeGreaterThan(20_000);
      expect(VERSION_TIMEOUTS_MS[1]).toBeLessThan(60_000);
    });

    it("stops a real slow binary and keeps the event loop running", async () => {
      clearCliVersionCache();
      let ticks = 0;
      const ticker = setInterval(() => {
        ticks += 1;
      }, 20);
      const started = Date.now();
      const check = await checkCliVersion([150, 300], { bin: slow });
      clearInterval(ticker);
      expect(check).toEqual({ state: "timeout" });
      expect(Date.now() - started).toBeLessThan(4_000);
      // spawnSync would have held the loop for the whole check: no ticks.
      expect(ticks).toBeGreaterThan(5);
    });

    it("keeps the version an unchanged binary answered before", async () => {
      clearCliVersionCache();
      expect(await checkCliVersion([2_000], { bin: fast })).toEqual({
        state: "ok",
        version: "ollama version is 0.9.0",
      });
      const later = await checkCliVersion([50], {
        bin: fast,
        run: async () => ({ exitCode: null, stdout: "", timedOut: true }),
      });
      expect(later).toEqual({
        state: "ok",
        version: "ollama version is 0.9.0",
      });
    });

    it("does not keep a version once the binary changed", async () => {
      clearCliVersionCache();
      let mtime = 1;
      const deps = {
        bin: "/opt/ollama",
        mtimeOf: () => mtime,
        run: async () => ({
          exitCode: 0,
          stdout: "ollama version is 0.9.0\n",
          timedOut: false,
        }),
      };
      expect((await checkCliVersion([50], deps)).state).toBe("ok");
      mtime = 2;
      const later = await checkCliVersion([50], {
        ...deps,
        run: async () => ({ exitCode: null, stdout: "", timedOut: true }),
      });
      expect(later).toEqual({ state: "timeout" });
    });

    it("still reports a CLI that answers with an error as failed", async () => {
      clearCliVersionCache();
      expect(await checkCliVersion([2_000], { bin: broken })).toEqual({
        state: "failed",
        exitCode: 3,
      });
    });

    it("reports a binary that is not there as missing", async () => {
      clearCliVersionCache();
      expect(
        await checkCliVersion([50], { bin: join(dir, "not-there") }),
      ).toEqual({ state: "missing" });
    });

    it("reports a file that exists but cannot be started as failed, not missing", async () => {
      clearCliVersionCache();
      const denied = Object.assign(new Error("EACCES"), { code: "EACCES" });
      expect(
        await checkCliVersion([50], {
          bin: fast,
          run: () => Promise.reject(denied),
        }),
      ).toEqual({ state: "failed", exitCode: null });
      const gone = Object.assign(new Error("ENOENT"), { code: "ENOENT" });
      expect(
        await checkCliVersion([50], {
          bin: fast,
          run: () => Promise.reject(gone),
        }),
      ).toEqual({ state: "missing" });
    });

    it("gives the status tracker the STATUS_CHECK_TIMEOUT code", () => {
      const err = new StatusCheckTimeoutError("slow");
      expect(err.code).toBe("STATUS_CHECK_TIMEOUT");
      expect(err.name).toBe("StatusCheckTimeoutError");
      expect(err).toBeInstanceOf(Error);
    });
  },
);
