/**
 * @fileoverview LLM adapter factory.
 *
 * Re-exports the {@link LLMAdapter} interface and provides a
 * {@link createAdapter} factory that returns the correct concrete
 * implementation based on the requested provider.
 *
 * @example
 * ```ts
 * import { createAdapter } from './adapter.js'
 *
 * const anthropic = createAdapter('anthropic')
 * const openai    = createAdapter('openai', process.env.OPENAI_API_KEY)
 * const gemini    = createAdapter('gemini', process.env.GEMINI_API_KEY)
 * ```
 */

export type {
  LLMAdapter,
  LLMChatOptions,
  LLMStreamOptions,
  LLMToolDef,
  LLMMessage,
  LLMResponse,
  StreamEvent,
  TokenUsage,
  ContentBlock,
  TextBlock,
  ToolUseBlock,
  ToolResultBlock,
  ImageBlock,
} from '../types.js'

import type { LLMAdapter } from '../types.js'

/**
 * The set of LLM providers supported out of the box.
 * Use {@link registerAdapter} to add custom providers at runtime.
 */
export type BuiltInProvider = 'anthropic' | 'copilot' | 'grok' | 'openai' | 'gemini'

/**
 * Any recognised provider name — built-in or custom-registered.
 */
export type SupportedProvider = BuiltInProvider | (string & {})

/**
 * Factory function that creates an {@link LLMAdapter} for a custom provider.
 *
 * @param apiKey  - API key passed through from agent/orchestrator config.
 * @param baseURL - Optional base URL passed through from config.
 */
export type AdapterFactory = (apiKey?: string, baseURL?: string) => LLMAdapter | Promise<LLMAdapter>

// ---------------------------------------------------------------------------
// Custom adapter registry
// ---------------------------------------------------------------------------

const customAdapters = new Map<string, AdapterFactory>()

/**
 * Register a custom LLM adapter factory under the given provider name.
 *
 * Once registered, the provider name can be used anywhere a built-in provider
 * is accepted — in {@link AgentConfig.provider}, {@link OrchestratorConfig.defaultProvider},
 * and directly via {@link createAdapter}.
 *
 * @example
 * ```ts
 * import { registerAdapter } from 'open-multi-agent'
 *
 * registerAdapter('deepseek', (apiKey, baseURL) => {
 *   // Return any object implementing LLMAdapter
 *   return new MyDeepSeekAdapter(apiKey, baseURL)
 * })
 *
 * // Now use it like any built-in provider:
 * const team = orchestrator.createTeam('demo', {
 *   agents: [{ name: 'coder', model: 'deepseek-coder', provider: 'deepseek' }],
 * })
 * ```
 *
 * @param name    - Provider name (must not collide with built-in names).
 * @param factory - Factory function that returns an {@link LLMAdapter}.
 * @throws {Error} When the name collides with a built-in provider.
 */
export function registerAdapter(name: string, factory: AdapterFactory): void {
  const builtIn: ReadonlySet<string> = new Set<BuiltInProvider>(['anthropic', 'copilot', 'grok', 'openai', 'gemini'])
  if (builtIn.has(name)) {
    throw new Error(
      `Cannot register adapter "${name}": it is a built-in provider. ` +
      `Choose a different name for your custom adapter.`,
    )
  }
  customAdapters.set(name, factory)
}

/**
 * Remove a previously registered custom adapter.
 *
 * @returns `true` if the adapter was found and removed, `false` otherwise.
 */
export function unregisterAdapter(name: string): boolean {
  return customAdapters.delete(name)
}

/**
 * Return the names of all currently registered custom adapters.
 */
export function getRegisteredAdapters(): readonly string[] {
  return [...customAdapters.keys()]
}

/**
 * Instantiate the appropriate {@link LLMAdapter} for the given provider.
 *
 * API keys fall back to the standard environment variables when not supplied
 * explicitly:
 * - `anthropic` → `ANTHROPIC_API_KEY`
 * - `openai`    → `OPENAI_API_KEY`
 * - `gemini`    → `GEMINI_API_KEY` / `GOOGLE_API_KEY`
 * - `grok`      → `XAI_API_KEY`
 * - `copilot`   → `GITHUB_COPILOT_TOKEN` / `GITHUB_TOKEN`, or interactive
 *                  OAuth2 device flow if neither is set
 *
 * Custom providers registered via {@link registerAdapter} are also supported.
 * Adapters are imported lazily so that projects using only one provider
 * are not forced to install the SDK for the other.
 *
 * @param provider - Which LLM provider to target.
 * @param apiKey   - Optional API key override; falls back to env var.
 * @param baseURL  - Optional base URL for OpenAI-compatible APIs (Ollama, vLLM, etc.).
 * @throws {Error} When the provider string is not recognised.
 */
export async function createAdapter(
  provider: SupportedProvider,
  apiKey?: string,
  baseURL?: string,
): Promise<LLMAdapter> {
  switch (provider) {
    case 'anthropic': {
      const { AnthropicAdapter } = await import('./anthropic.js')
      return new AnthropicAdapter(apiKey, baseURL)
    }
    case 'copilot': {
      if (baseURL) {
        console.warn('[open-multi-agent] baseURL is not supported for the copilot provider and will be ignored.')
      }
      const { CopilotAdapter } = await import('./copilot.js')
      return new CopilotAdapter(apiKey)
    }
    case 'gemini': {
      const { GeminiAdapter } = await import('./gemini.js')
      return new GeminiAdapter(apiKey)
    }
    case 'openai': {
      const { OpenAIAdapter } = await import('./openai.js')
      return new OpenAIAdapter(apiKey, baseURL)
    }
    case 'grok': {
      const { GrokAdapter } = await import('./grok.js')
      return new GrokAdapter(apiKey, baseURL)
    }
    default: {
      // Check custom adapter registry before throwing.
      const factory = customAdapters.get(provider)
      if (factory) {
        return factory(apiKey, baseURL)
      }
      throw new Error(`Unsupported LLM provider: "${provider}". Use registerAdapter() to add custom providers.`)
    }
  }
}
