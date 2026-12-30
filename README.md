# @vibecontrols/vibe-plugin-ai-ollama

<!-- VIBECONTROLS_OSS_BODY_START -->

> Ollama (local + cloud) — self-hosted models, BYOK API key.

## Install

```bash
vibe plugin install @vibecontrols/vibe-plugin-ai-ollama
```

Or install the npm package directly into an existing project that hosts the VibeControls agent:

```bash
bun add @vibecontrols/vibe-plugin-ai-ollama
# or
npm install @vibecontrols/vibe-plugin-ai-ollama
```

## How it works

AI **providers** implement the `AIProvider` contract from `@vibecontrols/vibe-plugin-ai` (meta). Once installed and registered, the agent can route prompts, hooks and MCP requests through this provider alongside any others you have configured. The meta plugin handles fan-out, provider selection and capability negotiation.

This package is a **provider** registered against the `@vibecontrols/vibe-plugin-ai` meta plugin. Install the meta plugin first; this provider plugs into it.

## Configure

| Setting          | Meaning                                                                                                                                                                                                       |
| ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `OLLAMA_HOST`    | Address of the Ollama server, for example `http://localhost:11434` or a GPU box on your network. Defaults to `http://localhost:11434`, or to Ollama Cloud (`https://ollama.com`) when only an API key is set. |
| `OLLAMA_API_KEY` | Only for Ollama Cloud.                                                                                                                                                                                        |

Store them in the agent config (per profile) or the environment. The plugin talks to the server through the `ollama` npm client (SDK mode, the default) or runs `ollama run` when you switch to CLI mode. Each agent profile keeps its own host, key, sessions and settings, and the CLI gets the profile's host and key in its environment.

The plugin sends plain chat prompts: attached files are added to the prompt as text, and it does not run tool calls.

In CLI mode the prompt, including the conversation context, goes to `ollama run` on standard input. It is never part of the command line, so other users of the machine cannot read it in the process list.

### Stopping a reply

Stop in the app, deleting a session and stopping or reloading the plugin all end a reply that is still running: in SDK mode the HTTP request to the Ollama server is aborted (also for a reply that is not streamed), and in CLI mode the `ollama run` process gets SIGTERM, then SIGKILL after five seconds.

## Upstream

- **Ollama** — <https://github.com/ollama/ollama>

## More

- npm: <https://www.npmjs.com/package/@vibecontrols/vibe-plugin-ai-ollama>
- Source: <https://github.com/BurdenOff/vibe-plugin-ai-ollama>
- Plugin contract / SDK: <https://github.com/BurdenOff/vibecontrols-plugin-sdk>
- Plugin catalogue: <https://vibecontrols.com/plugins/ai-ollama>

<!-- VIBECONTROLS_OSS_BODY_END -->

<!-- VIBECONTROLS_OSS_FOOTER_START -->

---

## About VibeControls

**VibeControls** is the agentic engineering mission control for AI-native teams. Vibe-plugins extend the VibeControls agent with new providers, tools, sessions, tunnels, storage backends, and security stages.

- Website: <https://vibecontrols.com>
- Documentation: <https://docs.vibecontrols.com>
- Plugin SDK: <https://github.com/BurdenOff/vibecontrols-plugin-sdk>
- All plugins: <https://github.com/BurdenOff?q=vibe-plugin-&type=all>

## Credits

This plugin builds on the following upstream open-source projects. All trademarks and copyrights remain with their respective owners.

- **Ollama** — <https://github.com/ollama/ollama>

## License

Released under the [MIT License](./LICENSE).

Copyright (c) 2026 Burdenoff Consultancy Services Private Limited, Algoshred Technologies Private Limited, and all its sister companies.

Maintainer: **Vignesh T.V** — <https://github.com/tvvignesh>

**Note**: this plugin is open source under MIT. The `@vibecontrols/agent` runtime that loads and orchestrates plugins is **closed source** and proprietary to Burdenoff Consultancy Services Pvt. Ltd. If you want a fully self-hostable agent, please open an issue or contact the maintainer.

<!-- VIBECONTROLS_OSS_FOOTER_END -->
