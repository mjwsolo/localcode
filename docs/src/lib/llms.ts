import { getCollection } from 'astro:content';

const SITE = 'https://mjwsolo.github.io/localcode';
export const INTRO = `# LocalCode

> An open source (Apache 2.0) coding agent that runs open models on Apple Silicon Macs. It edits files, runs commands and tests in a macOS sandbox, and needs no account or API key. Once a model is downloaded it works offline.

- Install: \`uv tool install localcode\`, then run \`localcode\` in a project folder
- Needs: an Apple Silicon Mac, macOS 13 or newer, 16 GB of memory or more, Python 3.10 or newer
- Run one task from a script: \`localcode run "task" --dir folder\`
- Use it from another agent over MCP: \`claude mcp add localcode -- localcode mcp serve\` or \`codex mcp add localcode -- localcode mcp serve\`
- Source: https://github.com/mjwsolo/localcode
- Not for: Intel Macs, Linux or Windows
`;

export async function pages() {
  const docs = await getCollection('docs');
  return docs
    .filter((d) => !d.id.startsWith('development/'))
    .sort((a, b) => a.id.localeCompare(b.id))
    .map((d) => ({ url: `${SITE}/${d.id}/`, title: d.data.title, description: d.data.description ?? '', body: d.body ?? '' }));
}
