import { describe, expect, test } from "bun:test"
import { ALTERNATE_SCREEN, fileReference, paste, waitForInterface } from "./bridge"

describe("fileReference", () => {
  test("whole file", () => {
    expect(fileReference("src/app.ts")).toBe("@src/app.ts")
  })
  test("one line is 1-based", () => {
    expect(fileReference("src/app.ts", { start: 0, end: 0 })).toBe("@src/app.ts#L1")
  })
  test("a range", () => {
    expect(fileReference("a.py", { start: 9, end: 23 })).toBe("@a.py#L10-24")
  })
})

describe("paste", () => {
  test("wraps in a bracketed paste with a trailing space", () => {
    expect(paste("In @a.ts")).toBe("\x1b[200~In @a.ts \x1b[201~")
  })
  test("a file name cannot end the paste early or press Enter", () => {
    const text = paste("@evil\x1b[201~\rrm -rf\n.ts")
    expect(text.indexOf("\x1b[201~")).toBe(text.length - 6)
    expect(text).not.toContain("\r")
    expect(text).not.toContain("\n")
  })
})

async function* stream(chunks: string[]) {
  for (const chunk of chunks) yield chunk
}

describe("waitForInterface", () => {
  test("sees LocalCode take over the screen", async () => {
    expect(await waitForInterface(stream(["loading…\r\n", `x${ALTERNATE_SCREEN}y`]))).toBe(true)
  })
  test("sees the switch when it is split across chunks", async () => {
    const half = ALTERNATE_SCREEN.length >> 1
    expect(
      await waitForInterface(stream(["a" + ALTERNATE_SCREEN.slice(0, half), ALTERNATE_SCREEN.slice(half) + "b"])),
    ).toBe(true)
  })
  test("false when LocalCode exits without drawing", async () => {
    expect(await waitForInterface(stream(["localcode: not found\r\n"]))).toBe(false)
  })
})
