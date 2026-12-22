// Every docs page as one text file for AI agents.
import { INTRO, pages } from '../lib/llms';

export async function GET() {
  const all = (await pages()).map((p) => `# ${p.title}\n\nSource: ${p.url}\n\n${p.body.trim()}`).join('\n\n---\n\n');
  return new Response(`${INTRO}\n---\n\n${all}\n`, { headers: { 'Content-Type': 'text/plain; charset=utf-8' } });
}
