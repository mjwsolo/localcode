---
title: Local API
description: Use a running LocalCode model from another application.
---

While LocalCode is open, its model server offers an OpenAI compatible API on `127.0.0.1`. It requires a different random API key for each run. Get the current address and model with:

```bash
localcode api
```

In a session, open `/server` or click the dot beside **localcode** in the bottom bar.
The dot is green when the model server is ready, amber while downloading or loading,
and grey when unavailable. Status refreshes every two seconds; a failed request
can take another 1.5 seconds to time out. The menu shows the endpoint and model,
and offers explicit actions to copy the API key or an authenticated curl example.
Copying a key puts a secret on your system clipboard.

### Stop and start the model server

Open `/server` and choose **Stop model server** to release the model's memory.
Your chat history and the LocalCode interface stay open. This stops inference
for **all LocalCode windows and API clients sharing that server**.

Stop is refused if a request is active or the server's activity cannot be
verified. Cancel requests in the other clients before retrying. Do not submit
new requests while stopping. Downloads and model switches must finish first.

Choose **Start model server** to reload the previously selected model. No new
model download is triggered. If no previous model exists, or its file was
removed, use `/models` to select one. Reloading the weights and processing the
conversation can take time; this is not instant resume of the inference cache.

The menu shows stopped, stopping, loading, ready or error status. Use **Refresh**
to check progress or the result after a timeout. A failed load can be retried.
The supervisor and API listener stay alive, and the port and key remain unchanged.
Inference requests while the model is stopped receive an unavailable response.

### Choose a fixed port

Use **Change API port now** in `/server`, or:

```bash
localcode api --port 9234
# Restore automatic port selection:
localcode api --port auto
```

With LocalCode running, the change takes effect immediately without reloading the
model or closing your conversation. LocalCode windows use a stable internal
connection. Existing external connections can finish on the old listener; new
connections must use the new address. Update the base URL in other apps. The API
key stays the same during a port change.

Ports must be between 1024 and 65535. Invalid, occupied or internal service ports
are rejected without changing the current endpoint. The new listener starts
before the old one retires. If saving the preference fails, the new listener is
closed and the original remains active. Concurrent changes are rejected; refresh
`/server` before retrying. After a timeout, refresh to check whether the change
completed before trying again.

The preference is saved in `server-port.json` in LocalCode's runtime directory.
When no LocalCode service is running, the CLI saves it for the next launch.
An occupied saved port produces a startup error; `localcode api --port auto`
restores automatic selection. The API key still changes between runs.

The public API is a loopback TCP forwarding listener. It preserves the model
server's authentication and streaming responses, with bounded buffers, up to 64
simultaneous external connections and a 30-minute inactivity timeout. LocalCode's
own inference does not pass through this listener.

### Connect another application

For an application that needs the key, request machine readable details explicitly:

```bash
localcode api --json --show-key
```

For example, a Python application using the OpenAI SDK can use the same model:

```python
import json
import subprocess
from openai import OpenAI

info = json.loads(subprocess.check_output(
    ["localcode", "api", "--json", "--show-key"], text=True
))
client = OpenAI(base_url=info["base_url"], api_key=info["api_key"])
answer = client.chat.completions.create(
    model=info["model"],
    messages=[{"role": "user", "content": "Summarize this change."}],
)
print(answer.choices[0].message.content)
```

Start LocalCode and load a model before using the API. The first LocalCode window owns the model service. Closing that window stops the endpoint, even if other attached windows remain open. Closing an attached window does not stop the service. The port and key can change on the next run. Keep the key private. The server listens only on your Mac, so another machine cannot connect to it.

To use it from VS Code extensions such as Continue or Cline, see [VS Code and other editors](/localcode/guides/vs-code).

This is the model inference API. Open `/connect` in a session for the base URL, model ID, API key
and ready-to-copy curl examples in one place.

### Call LocalCode itself (the agent)

The API above is the bare model. To give another program the whole agent (LocalCode's tools,
instructions, plugin and sandbox), run one task without the terminal UI:

```bash
localcode run "add a test for parse_date" --dir ~/code/myproject
```

It prints the agent's answer when the task is done (`--json` prints its events as JSON lines). With
LocalCode open, the task uses the model it has loaded; otherwise it loads the model named with
`--model`, or the one LocalCode would load by itself, and frees it when the task ends. Steps that would ask for permission (a command outside the sandbox, a protected file, a
package install) are refused, since no one is there to answer.

For an agent that speaks MCP, `localcode mcp serve` is a stdio MCP server with three tools:
`localcode_task` (run a task in a folder, as above), `ask_local_model` (ask the loaded model a
question) and `localcode_control` (change LocalCode itself: MCP servers, skills, thinking level,
model, permissions, or open a menu). Adding, removing or turning something on, and auto-accepting
permissions, asks you first: in the open LocalCode window, or in a macOS dialog while it is closed.
While it is closed, asking for a model opens LocalCode with it; menus need a window.
It switches between downloaded models only and never starts a download. For Claude Code or Codex:

```bash
claude mcp add localcode -- localcode mcp serve
codex mcp add localcode -- localcode mcp serve
```

Other MCP clients take the same command in their config:

```json
{ "mcpServers": { "localcode": { "command": "localcode", "args": ["mcp", "serve"] } } }
```

Nothing listens on the network for either: the client starts `localcode` as a child process.

