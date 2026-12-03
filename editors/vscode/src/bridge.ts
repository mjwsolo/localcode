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

/** LocalCode draws its interface on the terminal's alternate screen: seeing the switch means it is up. */
export const ALTERNATE_SCREEN = "\x1b[?1049h"

/**
 * Watch a stream of terminal output for LocalCode taking over the screen.
 * Resolves true once it has, false if the stream ends first (LocalCode exited
 * or never started).
 */
export async function waitForInterface(output: AsyncIterable<string>): Promise<boolean> {
  let tail = ""
  for await (const chunk of output) {
    // Keep a short tail so a sequence split across two chunks is still seen.
    const seen = tail + chunk
    if (seen.includes(ALTERNATE_SCREEN)) return true
    tail = seen.slice(-ALTERNATE_SCREEN.length)
  }
  return false
}
