import os, sys
src = open(os.environ["CAP_MOCK"]).read()
src = src.replace('"ram_gb": 32, "current"', '"ram_gb": RAM, "current"')
tail = 'Loopback(("127.0.0.1", PORT), H).serve_forever()'
assert tail in src
src = src.replace(tail, 'exec(open(os.environ["CAP_OVERRIDES"]).read())\n' + tail)
exec(compile(src, "capture_mock", "exec"), {"__name__": "__main__"})
