import { expect, test } from "bun:test"
import path from "node:path"
import { python, pythonEnv, loopbackAvailable } from "./support/python"

test.skipIf(!loopbackAvailable)("an existing picker prevents a second launch, while unrelated listeners reserve ports", () => {
  const result = Bun.spawnSync([python, "-c", `
import json, os, socket, threading
from unittest.mock import patch
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from localcode.ui import run_dir
from localcode.ui.auth import write_auth_file
from localcode.ui.ports import choose_ports, write_identity
with socket.socket() as future, socket.socket() as busy, socket.socket() as free:
    future.bind(('127.0.0.1', 0))
    reserved = future.getsockname()[1]
    future.close()
    busy.bind(('127.0.0.1', 0))
    occupied = busy.getsockname()[1]
    free.bind(('127.0.0.1', 0))
    unused = free.getsockname()[1]
    free.close()
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            if self.path == '/whoami':
                body = {'service': 'localcode-supervisor', 'pid': os.getpid(), 'nonce': 'picker-nonce'}
            else:
                body = {'state': 'idle', 'port': reserved}
            self.wfile.write(json.dumps(body).encode())
        def log_message(self, *args): pass
    # The HTTPServer hostname label does not need runner reverse DNS.
    with patch('socket.getfqdn', return_value='localhost'):
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    with socket.socket() as control:
        control.bind(('127.0.0.1', 0))
        next_control = control.getsockname()[1]
    try:
        # A listener that has not proved it is LocalCode's picker never blocks a launch.
        assert choose_ports([occupied, unused], [server.server_port, next_control]) == (unused, next_control)
        # The running picker records its port and nonce in the run directory.
        write_auth_file(run_dir(), 'token', 'key')
        write_identity(run_dir(), server.server_port, 'picker-nonce')
        try:
            choose_ports([reserved, occupied, unused], [server.server_port, next_control])
            raise AssertionError('second launch accepted')
        except RuntimeError as error:
            assert 'already running' in str(error)
        assert choose_ports([occupied, unused], [next_control]) == (unused, next_control)
    finally:
        (run_dir() / 'supervisor.json').unlink(missing_ok=True)
        server.shutdown()
        server.server_close()
`], { cwd: path.resolve(import.meta.dir, ".."), env: pythonEnv })
  expect(result.stderr.toString()).toBe("")
  expect(result.exitCode).toBe(0)
})
