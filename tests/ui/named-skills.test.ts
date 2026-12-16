import { expect, test } from "bun:test"
import fs from "node:fs/promises"
import os from "node:os"
import path from "node:path"
import LocalcodePlugin from "../../src/localcode/ui/plugin/localcode"

const { manualSkills, namedSkills } = LocalcodePlugin as any

test("a manual-only skill named in the user's message is attached to that message only", async () => {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), "localcode-skills-"))
  const directory = await fs.mkdtemp(path.join(os.tmpdir(), "localcode-proj-"))
  const cfg = path.join(root, "cfg.json")
  const old = { cfg: process.env.OPENCODE_CONFIG, xdg: process.env.XDG_CONFIG_HOME }
  try {
    const write = async (dir: string, md: string) => { await fs.mkdir(path.join(root, dir), { recursive: true }); await fs.writeFile(path.join(root, dir, "SKILL.md"), md) }
    await write("changelog-style", "---\nname: changelog-style\ndescription: x\ndisable-model-invocation: true\n---\n\nTag every entry [sk-7731].\n")
    await write("listed", "---\nname: listed\ndescription: the model sees this one already\n---\n\nbody\n")
    await write("review", "---\nname: review\ndisable-model-invocation: true\n---\n\nReview body.\n")
    await fs.writeFile(cfg, JSON.stringify({ skills: { paths: [root] } }))
    process.env.OPENCODE_CONFIG = cfg
    process.env.XDG_CONFIG_HOME = path.join(root, "nothing")

    const skills = manualSkills()
    expect(skills.map((s: any) => s.name).sort()).toEqual(["changelog-style", "review"])
    const names = (t: string) => namedSkills(t, skills).map((s: any) => s.name)
    expect(names("Use my changelog-style skill to add an entry")).toEqual(["changelog-style"])
    expect(names("add an entry following my skill Changelog-Style.")).toEqual(["changelog-style"])
    // no "skill" in the message, part of a longer name, a path, or an @ mention (the runtime attaches that)
    expect(names("review this file")).toEqual([])
    expect(names("use the changelog-style-v2 skill")).toEqual([])
    expect(names("skill docs are in docs/changelog-style")).toEqual([])
    expect(names("@changelog-style skill please")).toEqual([])
    expect(names("use my review skill")).toEqual(["review"])

    const hooks = await LocalcodePlugin({ client: {}, directory } as any)
    const output = { parts: [{ type: "text", text: "Use my changelog-style skill to add a changelog entry." }] as any[] }
    await hooks["chat.message"]!({ sessionID: "s1", messageID: "m1" } as any, output)
    const added = output.parts.filter((p) => p.synthetic).map((p) => p.text).join("\n")
    expect(added).toContain("[sk-7731]")
    expect(added).toContain('The user named the skill "changelog-style"')
    const configDir = path.join(root, "nothing", "localcode-agent")
    await fs.mkdir(configDir, { recursive: true })
    const cli = path.join(configDir, "cli.json")
    await write("friendly-id", "---\nname: friendly\ndisable-model-invocation: true\n---\n\nDisabled body")
    await fs.writeFile(cli, '{"session":{"disabled_skills":["changelog-style","friendly-id"],}}')
    expect(manualSkills().map((s: any) => s.name)).toEqual(["review"])
    const off = { parts: [{ type: "text", text: "Use the changelog-style skill" }] as any[] }
    await hooks["chat.message"]!({ sessionID: "s1", messageID: "off" } as any, off)
    expect(off.parts.some((p) => String(p.text).includes("sk-7731"))).toBe(false)
    await fs.writeFile(cli, "{}")
    expect(manualSkills().map((s: any) => s.name)).toContain("changelog-style")
    const plain = { parts: [{ type: "text", text: "Add a changelog entry." }] as any[] }
    await hooks["chat.message"]!({ sessionID: "s1", messageID: "m2" } as any, plain)
    expect(plain.parts.some((p) => String(p.text).includes("sk-7731"))).toBe(false)
  } finally {
    if (old.cfg === undefined) delete process.env.OPENCODE_CONFIG; else process.env.OPENCODE_CONFIG = old.cfg
    if (old.xdg === undefined) delete process.env.XDG_CONFIG_HOME; else process.env.XDG_CONFIG_HOME = old.xdg
    await fs.rm(root, { recursive: true, force: true }); await fs.rm(directory, { recursive: true, force: true })
  }
})
