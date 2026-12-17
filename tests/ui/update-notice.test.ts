import { expect, test } from "bun:test"
import { mkdirSync, mkdtempSync, renameSync, rmSync } from "node:fs"
import { tmpdir } from "node:os"
import path from "node:path"
import { installedVersion, setupUpdateNotice } from "../../src/localcode/ui/plugin/tui"

function install(version: string) {
  const site = mkdtempSync(path.join(tmpdir(), "lc-site-"))
  mkdirSync(path.join(site, `localcode-${version}.dist-info`))
  const plugin = path.join(site, "localcode", "ui", "plugin")
  mkdirSync(plugin, { recursive: true })
  return { site, plugin }
}

function context() {
  const shown: { title?: string; message: string }[] = []
  return { shown, ui: { toast: { show: (t: { title?: string; message: string }) => void shown.push(t) } } } as any
}

const tick = () => new Promise((resolve) => setTimeout(resolve, 40))

test("reads the installed version from the package metadata beside the plugin", () => {
  const { site } = install("0.5.50rc3")
  expect(installedVersion(site)).toBe("0.5.50rc3")
  expect(installedVersion(path.join(site, "missing"))).toBeUndefined()
  rmSync(site, { recursive: true })
})

test("an upgrade while the app is open asks once for a restart, naming the new version", async () => {
  const { site, plugin } = install("0.5.50rc3")
  const ctx = context()
  const stop = setupUpdateNotice(ctx, plugin, 10)
  await tick()
  expect(ctx.shown).toEqual([])
  renameSync(path.join(site, "localcode-0.5.50rc3.dist-info"), path.join(site, "localcode-0.5.51.dist-info"))
  await tick()
  await tick()
  expect(ctx.shown).toHaveLength(1)
  expect(ctx.shown[0]).toMatchObject({ title: "LocalCode was updated", message: "Restart LocalCode to use 0.5.51." })
  stop()
  rmSync(site, { recursive: true })
})

test("files removed mid-upgrade still say restart, without a terminal command", async () => {
  const { site, plugin } = install("0.5.50rc3")
  const ctx = context()
  const stop = setupUpdateNotice(ctx, plugin, 10)
  rmSync(path.join(site, "localcode"), { recursive: true })
  await tick()
  await tick()
  expect(ctx.shown).toHaveLength(1)
  expect(ctx.shown[0].message).toBe("Restart LocalCode to finish the update.")
  stop()
  rmSync(site, { recursive: true })
})

test("a source checkout (no package metadata) never polls", async () => {
  const site = mkdtempSync(path.join(tmpdir(), "lc-src-"))
  const plugin = path.join(site, "localcode", "ui", "plugin")
  mkdirSync(plugin, { recursive: true })
  const ctx = context()
  const stop = setupUpdateNotice(ctx, plugin, 10)
  rmSync(path.join(site, "localcode"), { recursive: true })
  await tick()
  expect(ctx.shown).toEqual([])
  stop()
  rmSync(site, { recursive: true })
})
