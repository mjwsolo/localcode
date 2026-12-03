// What the extension types into a LocalCode terminal. No `vscode` import here,
// so this file is unit-tested on its own (bridge.test.ts).

/** `@path`, `@path#L7` or `@path#L7-12`, the reference form the prompt understands. */
export function fileReference(relativePath: string, selection?: { start: number; end: number }): string {
  let reference = `@${relativePath}`
  if (selection) {
    // Lines arrive 0-based, as VS Code counts them.
    const start = selection.start + 1
    const end = Math.max(start, selection.end + 1)
    reference += start === end ? `#L${start}` : `#L${start}-${end}`
  }
  return reference
}

/**
 * Text wrapped as a bracketed paste, followed by a space so the next word the
 * user types is separate. LocalCode's prompt takes a paste as plain text: no
 * key in it can submit the prompt, open a menu or trigger a shortcut.
 */
export function paste(text: string): string {
  const clean = text.replace(/\x1b\[20[01]~/g, "").replace(/[\r\n]+/g, " ")
  return `\x1b[200~${clean} \x1b[201~`
}

/** LocalCode draws its interface on the terminal's alternate screen: seeing the switch means it is starting to draw. */
export const ALTERNATE_SCREEN = "\x1b[?1049h"

/**
 * Watch a stream of terminal output until LocalCode's interface is drawn: it
 * has switched to the alternate screen and then stopped writing for `quietMs`
 * (the first frame is done, so the prompt takes input). Resolves false if the
 * stream ends first (LocalCode exited or never started). Waits at most
 * `maxSettleMs` for the quiet after the switch.
 */
export async function waitForInterface(
  output: AsyncIterable<string>,
  options: { quietMs?: number; maxSettleMs?: number } = {},
): Promise<boolean> {
  const { quietMs = 300, maxSettleMs = 3000 } = options
  const iterator = output[Symbol.asyncIterator]()
  let tail = ""
  for (;;) {
    const next = await iterator.next()
    if (next.done) return false
    // Keep a short tail so a sequence split across two chunks is still seen.
    const seen = tail + next.value
    if (seen.includes(ALTERNATE_SCREEN)) break
    tail = seen.slice(-ALTERNATE_SCREEN.length)
  }
  const deadline = Date.now() + maxSettleMs
  let pending = iterator.next()
  while (Date.now() < deadline) {
    const timer = new Promise<"quiet">((resolve) => setTimeout(() => resolve("quiet"), quietMs))
    const result = await Promise.race([pending, timer])
    if (result === "quiet") break
    if (result.done) return false
    pending = iterator.next()
  }
  // Keep reading for the rest of the session: output nobody reads would be
  // held in memory for as long as LocalCode runs.
  void (async () => {
    for (let result = await pending; !result.done; result = await iterator.next()) {}
  })()
  return true
}
