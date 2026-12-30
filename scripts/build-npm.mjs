#!/usr/bin/env node
// Build and smoke-test the dual Node and browser WASM package under packages/npm.

import assert from "node:assert/strict"
import { execFileSync } from "node:child_process"
import { copyFileSync, mkdtempSync, rmSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { dirname, join, resolve } from "node:path"
import { fileURLToPath } from "node:url"

const rootDir = resolve(dirname(fileURLToPath(import.meta.url)), "..")
const npmDir = resolve(rootDir, "packages", "npm")
const crateDir = resolve(rootDir, "crates", "ketum-wasm")

function runWasmPack(target, outName) {
  const outDir = resolve(npmDir, outName)
  rmSync(outDir, { recursive: true, force: true })
  execFileSync(
    "wasm-pack",
    ["build", crateDir, "--release", "--no-pack", "--no-gitignore", "--target", target, "--out-dir", outDir],
    { cwd: rootDir, stdio: "inherit" },
  )
}

runWasmPack("nodejs", "node")
runWasmPack("web", "web")
// Keep the generated CommonJS Node glue scoped cleanly under the ESM package root.
writeFileSync(resolve(npmDir, "node", "package.json"), '{\n  "type": "commonjs"\n}\n')
copyFileSync(resolve(rootDir, "README.md"), resolve(npmDir, "README.md"))
copyFileSync(resolve(rootDir, "LICENSE"), resolve(npmDir, "LICENSE"))

const tempDir = mkdtempSync(join(tmpdir(), "ketum-npm-check-"))
try {
  const packed = execFileSync("npm", ["pack", "--silent", "--pack-destination", tempDir], {
    cwd: npmDir,
    encoding: "utf8",
  })
    .trim()
    .split("\n")
    .pop()
  assert.ok(packed, "npm pack produced no tarball")

  writeFileSync(join(tempDir, "package.json"), '{\n  "name": "ketum-smoke",\n  "type": "module",\n  "private": true\n}\n')
  execFileSync("npm", ["install", "--no-audit", "--no-fund", join(tempDir, packed)], {
    cwd: tempDir,
    stdio: "inherit",
  })
  execFileSync(
    "node",
    [
      "--input-type=module",
      "-e",
      `
      import assert from "node:assert/strict"
      import * as ketum from "ketum"
      const input = "Send IBAN DE89 3704 0044 0532 0130 00 and api_key=sk-demo-1234567890abcdef"
      const single = ketum.redact_rules_only(input, { include_mappings: true })
      assert.equal(single.text, "Send IBAN [ACCOUNT_1] and api_key=[SECRET_1]")
      assert.equal(ketum.restore(single.text, single.mappings), input)
      const batch = ketum.redact_batch_rules_only(
        ["IBAN DE89 3704 0044 0532 0130 00", "Repeat DE89370400440532013000"],
        { include_mappings: true },
      )
      assert.deepEqual(batch.texts, ["IBAN [ACCOUNT_1]", "Repeat [ACCOUNT_1]"])
      assert.equal(ketum.restore(batch.texts[0], batch.mappings), "IBAN DE89 3704 0044 0532 0130 00")
      assert.throws(() => ketum.restore("keep [ACCOUNT_1]", new Date()), /Invalid mappings/)
      `,
    ],
    { cwd: tempDir, stdio: "inherit" },
  )
  console.log("npm WASM package packed, installed, and verified via public exports")
} finally {
  rmSync(tempDir, { recursive: true, force: true })
}
