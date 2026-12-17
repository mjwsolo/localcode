# Exec'd inside tests/e2e/mock_server.py's namespace (see capture_mock.py):
# realistic catalog data for docs captures, and a scripted retry-decorator turn.
import os as _os
import sys as _sys

_sys.path.insert(0, _os.environ["CAP_SRC"])
from localcode.fit import comfortable as _comfortable, free_gb as _free_gb  # noqa: E402
from localcode.hf_quants import fit_badge as _fit_badge  # noqa: E402

RAM = 64
ALIAS = "Qwen3.6-35B-A3B-UD-Q8_K_XL"

_G = [
    # key, name, maker, repo, installed, vision
    ("qwen-3.6-35b-a3b", "Qwen 3.6 35B-A3B", "Alibaba", "unsloth/Qwen3.6-35B-A3B-GGUF", 2, "ready", 0.9),
    ("gemma-4-12b", "Gemma 4 12B", "Google", "unsloth/gemma-4-12b-it-GGUF", 1, "ready", 0.18),
    ("gemma-4-26b-a4b", "Gemma 4 26B-A4B", "Google", "unsloth/gemma-4-26B-A4B-it-GGUF", 0, "included", 0.0),
    ("qwen-4-35b-a3b", "Qwen 4 35B-A3B", "Alibaba", "unsloth/Qwen4-35B-A3B-GGUF", 0, "included", 0.0),
    ("qwen-3.8-27b", "Qwen 3.8 27B", "Alibaba", "unsloth/Qwen3.8-27B-GGUF", 0, "included", 0.0),
    ("flint-1.1", "Flint 1.1 40B-A2.5B", "Recursive", "unsloth/flint-v1.1-GGUF", 0, "none", 0.0),
    ("inkling-2-mini", "Inkling 2 Mini 26B-A5B", "Thinking Machines", "unsloth/Inkling-2-Mini-GGUF", 0, "included", 0.0),
    ("north-mini-code-1.0", "North-Mini-Code 1.0 30B-A3B", "Cohere", "unsloth/North-Mini-Code-1.0-GGUF", 0, "none", 0.0),
    ("muse-glimmer-30b", "Muse Glimmer 30B", "Meta", "unsloth/Muse-Glimmer-30B-GGUF", 0, "included", 0.0),
    ("diffusiongemma-26b-a4b", "Gemma 4 Diffusion 26B-A4B", "Google", "unsloth/diffusiongemma-26B-A4B-it-GGUF", 0, "none", 0.0),
    ("kolibri-1", "Kolibri 1 78B-A3B", "Aleph Alpha", "Hob-forge/Kolibri-1-GGUF", 0, "none", 0.0),
    ("deepseek-v4-flash", "DeepSeek V4 Flash 284B-A13B", "DeepSeek", "unsloth/DeepSeek-V4-Flash-Vision-Exp-GGUF", 0, "included", 0.0),
]
GROUPS = [
    {"key": k, "display_name": n, "maker": mk, "license": "apache-2.0", "hf_repo": r,
     "recommended": k == "qwen-3.6-35b-a3b", "current": k == "qwen-3.6-35b-a3b", "loaded": k == "qwen-3.6-35b-a3b",
     "installed_count": inst, "downloading": False, "pct": None, "vision": v, "vision_size_gb": vg}
    for k, n, mk, r, inst, v, vg in _G
]

# Qwen 3.6 35B-A3B quants as /quants reports them (size includes the drafter and image support).
_Q = [("UD-IQ1_M", 11.4, False), ("UD-IQ2_XXS", 12.1, False), ("UD-IQ2_M", 12.8, False), ("UD-Q2_K_XL", 13.6, False),
      ("UD-Q4_K_XL", 23.7, True),
      ("UD-Q8_K_XL", 39.8, True)]


def quants(key):
    g = next((g for g in GROUPS if g["key"] == key), GROUPS[0])
    rows = []
    for label, size, dl in _Q:
        fn = f"Qwen3.6-35B-A3B-{label}.gguf"
        rows.append({"filename": fn, "alias": fn[:-5], "label": label, "size_gb": size,
                     "fit": _fit_badge(size, RAM, fn), "tok_s": None, "recommended": label == "UD-Q8_K_XL",
                     "comfortable": _comfortable(size, RAM, fn), "free_gb": round(max(_free_gb(size, RAM, fn), 0.0), 1),
                     "downloaded": dl, "current": label == "UD-Q8_K_XL", "loaded": label == "UD-Q8_K_XL",
                     "downloading": False, "pct": None})
    fits = [i for i, r in enumerate(rows) if r["fit"] == "fits"]
    return {"group": g["key"], "display_name": g["display_name"], "maker": g["maker"], "license": g["license"],
            "ram_gb": RAM, "listing": False, "drafter_size_gb": 0.0, "vision_size_gb": 0.0,
            "largest_fit_idx": max(fits) if fits else None, "quants": rows}


IMPORT_ITEMS = [
    {"id": "0", "kind": "mcp", "source": "claude", "label": "Claude Code", "name": "memory", "status": "new", "final_name": "memory",
     "warnings": [], "transport": "local", "command": "npx -y @modelcontextprotocol/server-memory", "env_names": []},
    {"id": "1", "kind": "mcp", "source": "claude", "label": "Claude Code", "name": "playwright", "status": "new", "final_name": "playwright",
     "warnings": [], "transport": "local", "command": "npx -y @playwright/mcp", "env_names": []},
    {"id": "2", "kind": "mcp", "source": "codex", "label": "Codex", "name": "filesystem", "status": "new", "final_name": "filesystem",
     "warnings": [], "transport": "local", "command": "npx -y @modelcontextprotocol/server-filesystem .", "env_names": []},
    {"id": "3", "kind": "mcp", "source": "cursor", "label": "Cursor", "name": "github", "status": "new", "final_name": "github",
     "warnings": [], "transport": "remote", "url": "https://api.githubcopilot.com/mcp/", "header_names": []},
    {"id": "4", "kind": "skill", "source": "claude", "label": "Claude Code", "name": "changelog-style", "status": "new",
     "final_name": "changelog-style", "warnings": [], "size": "2 KB", "tokens": 400, "has_scripts": False},
]

_RETRY = '''import functools


def retry(times):
    """Call the function up to `times` times; re-raise the last error."""
    def decorate(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            for attempt in range(times):
                try:
                    return fn(*args, **kwargs)
                except Exception:
                    if attempt == times - 1:
                        raise
        return wrapper
    return decorate
'''
_DONE = ("retry.py now calls the function up to `times` times and re-raises the last error. "
         "`python3 -m pytest -q` passes: 1 passed.")


def script(body):
    msgs = body.get("messages", [])
    if not body.get("tools"):
        return {"text": "Retry decorator"}
    users = [m for m in msgs if m.get("role") == "user"]
    said = json.dumps(users[-1].get("content")) if users else ""
    ws = os.environ.get("E2E_WS", "")
    if "retry" in said:
        start = max(i for i, m in enumerate(msgs) if m.get("role") == "user")
        done = sum(1 for m in msgs[start:] if m.get("role") == "tool")
        steps = [
            {"tool": "read", "args": {"path": f"{ws}/retry.py"}, "delay": 1.0},
            {"tool": "read", "args": {"path": f"{ws}/test_retry.py"}, "delay": 0.8},
            {"tool": "write", "args": {"path": f"{ws}/retry.py", "content": _RETRY}, "delay": 1.5},
            {"tool": "shell", "args": {"command": "python3 -m pytest -q", "description": "Run the tests"}, "delay": 1.0},
            {"text": _DONE, "delay": 1.2},
        ]
        return steps[min(done, len(steps) - 1)]
    if "notes" in said and not (msgs and msgs[-1].get("role") == "tool"):
        return {"tool": "shell", "args": {"command": "echo 'release notes' > ~/notes.txt",
                                          "description": "Write notes to the home folder"}}
    if msgs and msgs[-1].get("role") == "tool":
        return {"text": "Done."}
    return {"text": "Hello. Which file should I start with?"}
