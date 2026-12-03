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

// Terminal output: the given chunks, `gapMs` apart, then silence while LocalCode runs
// (or the end of the stream, when `exits` is set).
async function* stream(chunks: string[], gapMs = 0, exits = false) {
  for (const chunk of chunks) {
    if (gapMs) await new Promise((resolve) => setTimeout(resolve, gapMs))
    yield chunk
  }
  if (!exits) await new Promise(() => {})
}

describe("waitForInterface", () => {
  test("ready once LocalCode has switched screens and stopped drawing", async () => {
    const started = Date.now()
    expect(await waitForInterface(stream(["loading\r\n", `x${ALTERNATE_SCREEN}`, "frame 1", "frame 2"], 20), { quietMs: 100 })).toBe(true)
    // waited for the frames after the switch, then for the quiet period
    expect(Date.now() - started).toBeGreaterThanOrEqual(150)
  })
  test("sees the switch when it is split across chunks", async () => {
    const half = ALTERNATE_SCREEN.length >> 1
    expect(
      await waitForInterface(stream(["a" + ALTERNATE_SCREEN.slice(0, half), ALTERNATE_SCREEN.slice(half) + "b"]), { quietMs: 20 }),
    ).toBe(true)
  })
  test("does not wait for quiet forever when LocalCode keeps drawing", async () => {
    async function* busy() {
      yield ALTERNATE_SCREEN
      for (;;) {
        await new Promise((resolve) => setTimeout(resolve, 10))
        yield "spinner"
      }
    }
    const started = Date.now()
    expect(await waitForInterface(busy(), { quietMs: 100, maxSettleMs: 300 })).toBe(true)
    expect(Date.now() - started).toBeLessThan(1000)
  })
  test("false when LocalCode exits without drawing", async () => {
    expect(await waitForInterface(stream(["localcode: not found\r\n"], 0, true))).toBe(false)
  })
  test("false when LocalCode exits right after switching screens", async () => {
    expect(await waitForInterface(stream([ALTERNATE_SCREEN], 0, true), { quietMs: 100 })).toBe(false)
  })
})
