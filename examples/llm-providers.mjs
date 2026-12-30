#!/usr/bin/env node
// Shared pre-redaction helper and minimal provider wrappers for Claude,
// OpenAI and Gemini. Zero external dependencies, requires Node 20+.

import { pathToFileURL } from "node:url"

const DEFAULT_KETUM_URL = "http://127.0.0.1:8092"

async function postJson(url, headers, body, failureLabel) {
  let response
  try {
    response = await fetch(url, {
      method: "POST",
      redirect: "error",
      headers: {
        "Content-Type": "application/json",
        ...headers,
      },
      body: JSON.stringify(body),
    })
  } catch {
    throw new Error(`${failureLabel} request failed`)
  }

  if (!response.ok) {
    throw new Error(`${failureLabel} returned HTTP ${response.status}`)
  }

  try {
    return await response.json()
  } catch {
    throw new Error(`${failureLabel} returned invalid JSON`)
  }
}

function parseStringMappings(value) {
  if (!value || typeof value !== "object") return null
  const prototype = Object.getPrototypeOf(value)
  if (prototype !== Object.prototype && prototype !== null) return null
  const map = new Map()
  for (const [key, item] of Object.entries(value)) {
    if (typeof item !== "string") return null
    map.set(key, item)
  }
  return map
}

/**
 * Redact one string or an array of strings through a local ketum-server.
 * Repeated values reuse the same placeholder inside one request or batch.
 * Set includeMappings to get the raw values for local restoration.
 */
export async function redactWithKetum(input, options = {}) {
  const {
    ketumUrl = process.env.KETUM_URL || DEFAULT_KETUM_URL,
    identities,
    counters,
    profile,
    includeMappings = false,
  } = options

  if (typeof includeMappings !== "boolean") {
    throw new Error("ketum includeMappings must be a boolean")
  }

  const isBatch = Array.isArray(input)
  if (isBatch) {
    if (input.length === 0 || !input.every((item) => typeof item === "string")) {
      throw new Error("ketum input batch must be a non-empty array of strings")
    }
  } else if (typeof input !== "string") {
    throw new Error("ketum input must be a string or array of strings")
  }

  const payload = isBatch ? { texts: input } : { text: input }
  if (identities?.length) payload.identities = identities
  if (counters) payload.counters = counters
  if (profile) payload.profile = profile
  if (includeMappings) payload.include_mappings = true

  const endpoint = `${ketumUrl.replace(/\/+$/, "")}/redact`
  const result = await postJson(endpoint, {}, payload, "ketum redaction")

  if (!result || typeof result !== "object" || Array.isArray(result)) {
    throw new Error("ketum returned an unexpected payload")
  }
  if (isBatch) {
    if (
      !Array.isArray(result.texts) ||
      result.texts.length !== input.length ||
      !result.texts.every((item) => typeof item === "string")
    ) {
      throw new Error("ketum returned an unexpected batch payload")
    }
  } else if (typeof result.text !== "string") {
    throw new Error("ketum returned an unexpected single payload")
  }
  if (Object.hasOwn(result, "mappings") && !parseStringMappings(result.mappings)) {
    throw new Error("ketum returned invalid mappings")
  }
  return result
}

export function restoreWithMappings(text, mappings = {}) {
  const map = typeof text === "string" ? parseStringMappings(mappings) : null
  if (!map) {
    throw new Error("Invalid restoration input")
  }
  if (map.size === 0) return text
  return text.replace(/\[[^[\]]*\]/g, (token) => map.get(token) ?? token)
}

function buildClaudeRequest(redactedPrompt, model) {
  return {
    url: "https://api.anthropic.com/v1/messages",
    body: {
      model,
      max_tokens: 512,
      messages: [{ role: "user", content: redactedPrompt }],
    },
  }
}

function buildOpenAIRequest(redactedPrompt, model) {
  return {
    url: "https://api.openai.com/v1/responses",
    body: {
      model,
      input: redactedPrompt,
    },
  }
}

function buildGeminiRequest(redactedPrompt, model) {
  return {
    url: `https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent`,
    body: {
      contents: [{ parts: [{ text: redactedPrompt }] }],
    },
  }
}

function requireSinglePromptAndKey(prompt, apiKey, keyName) {
  if (typeof prompt !== "string") {
    throw new Error("prompt must be a string")
  }
  if (!apiKey) {
    throw new Error(`missing ${keyName}`)
  }
  return apiKey
}

export async function askClaude(prompt, options = {}) {
  const apiKey = requireSinglePromptAndKey(
    prompt,
    options.apiKey || process.env.ANTHROPIC_API_KEY,
    "ANTHROPIC_API_KEY",
  )
  const { text } = await redactWithKetum(prompt, {
    ...options,
    includeMappings: false,
  })
  const model = options.model || process.env.ANTHROPIC_MODEL || "claude-sonnet-4-5"
  const { url, body } = buildClaudeRequest(text, model)

  return postJson(
    url,
    {
      "x-api-key": apiKey,
      "anthropic-version": "2023-06-01",
    },
    body,
    "Anthropic API",
  )
}

export async function askOpenAI(prompt, options = {}) {
  const apiKey = requireSinglePromptAndKey(
    prompt,
    options.apiKey || process.env.OPENAI_API_KEY,
    "OPENAI_API_KEY",
  )
  const { text } = await redactWithKetum(prompt, {
    ...options,
    includeMappings: false,
  })
  const model = options.model || process.env.OPENAI_MODEL || "gpt-5-mini"
  const { url, body } = buildOpenAIRequest(text, model)

  return postJson(
    url,
    {
      Authorization: `Bearer ${apiKey}`,
    },
    body,
    "OpenAI API",
  )
}

export async function askGemini(prompt, options = {}) {
  const apiKey = requireSinglePromptAndKey(
    prompt,
    options.apiKey || process.env.GEMINI_API_KEY,
    "GEMINI_API_KEY",
  )
  const { text } = await redactWithKetum(prompt, {
    ...options,
    includeMappings: false,
  })
  const model = options.model || process.env.GEMINI_MODEL || "gemini-2.5-flash"
  const { url, body } = buildGeminiRequest(text, model)

  return postJson(
    url,
    {
      "x-goog-api-key": apiKey,
    },
    body,
    "Gemini API",
  )
}

async function runDryRunDemo() {
  const messages = [
    "Alice Morgan · €4,200 · Sprint 6",
    "Primary IBAN: DE89 3704 0044 0532 0130 00",
    "Backup IBAN: GB29 NWBK 6016 1331 9268 19",
    "Confirm IBAN: DE89 3704 0044 0532 0130 00",
    "Live api_key=sk-live-9f8a2c4e1b7d",
    "Test api_key=sk-test-4c7e1a2b9f0d",
  ]
  const redacted = await redactWithKetum(messages, { includeMappings: true })
  const joined = redacted.texts.join("\n")
  const simulatedReply = "Verify [ACCOUNT_1] and [ACCOUNT_2]. Rotate [SECRET_1] and [SECRET_2]."

  const preview = {
    redacted_prompt: joined,
    simulated_reply: simulatedReply,
    restored_local_reply: restoreWithMappings(simulatedReply, redacted.mappings),
    redacted_spans: redacted.redacted_spans,
    placeholder_counts: redacted.placeholder_counts,
    counters: redacted.counters,
    requests: {
      claude: buildClaudeRequest(joined, "claude-sonnet-4-5"),
      openai: buildOpenAIRequest(joined, "gpt-5-mini"),
      gemini: buildGeminiRequest(joined, "gemini-2.5-flash"),
    },
  }
  process.stdout.write(`${JSON.stringify(preview, null, 2)}\n`)
}

const isDirectRun =
  process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href

if (isDirectRun) {
  runDryRunDemo().catch((err) => {
    process.stderr.write(`llm-providers: ${err.message}\n`)
    process.exit(1)
  })
}
