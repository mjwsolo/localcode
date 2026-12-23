// A short index of the docs for AI agents (https://llmstxt.org), built from the docs themselves.
import { INTRO, pages } from '../lib/llms';

export async function GET() {
  const list = (await pages()).map((p) => `- [${p.title}](${p.url}): ${p.description}`).join('\n');
  return new Response(`${INTRO}\n## Docs\n\n${list}\n`, { headers: { 'Content-Type': 'text/plain; charset=utf-8' } });
}
