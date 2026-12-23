"""Drive the real model picker while VHS films it. Logs the second of each beat to picker.events.json."""
import json, subprocess, time
T = ["tmux", "-L", "lcdemo"]
ev = {}
def sh(*a): return subprocess.run(T + list(a), capture_output=True, text=True).stdout
def keys(*k): sh("send-keys", "-t", "demo", *k)
def typ(s, cps=14):
    for c in s: sh("send-keys", "-t", "demo", "-l", c); time.sleep(1 / cps)
def screen(): return sh("capture-pane", "-p", "-t", "demo")
def wait(x, s=20):
    end = time.time() + s
    while time.time() < end:
        if x in screen(): return
        time.sleep(0.1)
    raise SystemExit(f"never saw {x!r}:\n{screen()}")
def mark(n): ev[n] = round(time.time() - t0, 2); print(n, ev[n], flush=True)
try:
    while not sh("list-clients", "-t", "demo").strip(): time.sleep(0.1)
    t0 = time.time()
    time.sleep(1.5); typ("localcode"); keys("Enter"); wait("Ask anything"); time.sleep(1); mark("home")
    time.sleep(1.2); mark("type"); typ("/models"); time.sleep(0.5); keys("Enter"); wait("Supported"); mark("list")
    time.sleep(2.5); mark("hf"); keys("/"); time.sleep(0.3); typ("devstral"); wait("Search Hugging Face for"); time.sleep(0.5)
    keys("Enter"); mark("hf_enter"); time.sleep(5); print(screen()); mark("hf_end")
    for _ in range(3):
        if "Supported" in screen(): break
        keys("Escape"); time.sleep(0.6)
    if "Supported" not in screen(): typ("/models"); keys("Enter"); wait("Supported")
    mark("list2"); time.sleep(1); print(screen())
    for _ in range(12):
        row = next((l for l in screen().splitlines() if "Qwen 4 35B-A3B" in l), "")
        break
    keys("Home"); time.sleep(0.3); mark("down")
    for _ in range(3): keys("Down"); time.sleep(0.45)
    time.sleep(0.6); keys("Enter"); mark("sizes"); wait("UD-Q4_K_XL"); time.sleep(2.0)
    print(screen()); mark("size_down"); keys("Down"); time.sleep(2.5); mark("end")
finally:
    json.dump(ev, open("picker.events.json", "w"), indent=1); sh("detach-client", "-s", "demo")
