#!/usr/bin/env node
// Unified local CLI pipe that redacts stdin or files via ketum-server before
// text reaches Claude Code, Codex, Antigravity or any other tool.

import { readFile, writeFile } from "node:fs/promises"
import { redactWithKetum } from "./llm-providers.mjs"

function fail(message) {
  process.stderr.write(`ketum-redact: ${message}\n`)
  process.exit(1)
}

function parseArgs(argv) {
  const options = {
    url: undefined,
    profile: undefined,
    identities: [],
    countersFile: undefined,
    files: [],
  }

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i]
    if (arg === "--profile") {
      const value = argv[++i]
      if (!value) fail("missing value for --profile")
      options.profile = value
    } else if (arg === "--identity") {
      const value = argv[++i]
      if (!value) fail("missing value for --identity")
      options.identities.push(value)
    } else if (arg === "--counters-file") {
      const value = argv[++i]
      if (!value) fail("missing value for --counters-file")
      options.countersFile = value
    } else if (arg === "--url") {
      const value = argv[++i]
      if (!value) fail("missing value for --url")
      options.url = value
    } else if (arg === "--help" || arg === "-h") {
      process.stdout.write(
        "Usage: ketum-redact [--url URL] [--profile NAME] [--identity VALUE]... [--counters-file PATH] [FILE...]\n",
      )
      process.exit(0)
    } else if (arg.startsWith("-")) {
      fail("unknown option")
    } else {
      options.files.push(arg)
    }
  }

  return options
}

async function readStdin() {
  const chunks = []
  for await (const chunk of process.stdin) {
    chunks.push(chunk)
  }
  return Buffer.concat(chunks).toString("utf8")
}

async function readInput(files) {
  if (files.length === 0) return readStdin()
  if (files.length === 1) return readFile(files[0], "utf8")
  return Promise.all(files.map((file) => readFile(file, "utf8")))
}

async function loadCounters(countersFile) {
  if (!countersFile) return undefined
  try {
    const raw = await readFile(countersFile, "utf8")
    const parsed = JSON.parse(raw)
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      fail("counters file must contain a JSON object")
    }
    return parsed
  } catch (err) {
    if (err && err.code === "ENOENT") return undefined
    fail("failed to read counters file")
  }
}

async function main() {
  const options = parseArgs(process.argv.slice(2))
  const [counters, input] = await Promise.all([
    loadCounters(options.countersFile),
    readInput(options.files),
  ])

  let result
  try {
    result = await redactWithKetum(input, {
      ketumUrl: options.url,
      profile: options.profile,
      identities: options.identities,
      counters,
    })
  } catch (err) {
    fail(err instanceof Error ? err.message : "local redaction failed")
  }

  if (options.countersFile && result.counters) {
    await writeFile(
      options.countersFile,
      `${JSON.stringify(result.counters, null, 2)}\n`,
      "utf8",
    )
  }

  if (Array.isArray(input)) {
    process.stdout.write(result.texts.join("\n"))
  } else {
    process.stdout.write(result.text)
  }
}

main().catch(() => {
  fail("local redaction failed")
})
