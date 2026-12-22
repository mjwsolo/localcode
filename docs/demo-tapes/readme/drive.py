"""Drive the real LocalCode take through tmux while VHS films the attached client.
Types like a person, answers LocalCode's own permission prompts with "Allow once" (logged), and detaches
the client a few seconds after the agent goes idle, which ends the VHS take.
Usage: drive.py DEMO_HOME PROMPT_FILE LOG.json"""
import json, sqlite3, subprocess, sys, time
from pathlib import Path

HOME, PROMPT, LOG = Path(sys.argv[1]), Path(sys.argv[2]).read_text().strip(), Path(sys.argv[3])
T = ["tmux", "-L", "lcdemo"]
DB = HOME / ".local/share/localcode-agent/opencode.db"
events, t0 = [], None


def ev(name, **kw):
    events.append({"t": round(time.time() - t0, 2), "event": name, **kw}); print(events[-1], flush=True)
    LOG.write_text(json.dumps(events, indent=1))


def screen():
    return subprocess.run(T + ["capture-pane", "-p", "-t", "demo"], capture_output=True, text=True).stdout


def keys(*k):
    subprocess.run(T + ["send-keys", "-t", "demo", *k], check=True)


def typ(s, cps=50):
    for ch in s:
        subprocess.run(T + ["send-keys", "-t", "demo", "-l", ch], check=True); time.sleep(1 / cps)


def wait_for(text, timeout):
    end = time.time() + timeout
    while time.time() < end:
        if text in screen():
            return True
        time.sleep(0.25)
    return False


def idle():
    if not DB.exists():
        return False
    try:
        con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=1)
        r = con.execute("select type from session_message order by time_created desc, seq desc limit 1").fetchone()
        con.close()
        return bool(r) and r[0] == "idle"
    except sqlite3.Error:
        return False


# wait for VHS to attach (the client count goes to 1)
while subprocess.run(T + ["list-clients", "-t", "demo"], capture_output=True, text=True).stdout.strip() == "":
    time.sleep(0.2)
t0 = time.time()
ev("attached")
time.sleep(2.0)
typ("localcode --model qwen4", 14); time.sleep(0.4); keys("Enter"); ev("launch")
assert wait_for("Ask anything", 240), "never reached the prompt"
ev("ready"); time.sleep(1.5)
typ(PROMPT, 60); time.sleep(0.8); keys("Enter"); ev("sent")
time.sleep(5)
while True:
    s = screen()
    if "Permission required" in s:
        ev("permission", screen=s[-900:]); time.sleep(1.2); keys("Enter"); time.sleep(2); continue
    if idle():
        ev("idle"); break
    if time.time() - t0 > 1500:
        ev("timeout"); break
    time.sleep(0.5)
time.sleep(6)
ev("detach")
subprocess.run(T + ["detach-client", "-s", "demo"])
