"""The Telegram connector: setup, pairing, strangers, prompts, replies, permission buttons, and the token's
privacy. Telegram, the agent server and the model service are all faked; nothing touches the network."""
from __future__ import annotations

import io
import json
import stat
import threading
import time
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from localcode.ui import telegram, telegram_bridge
from localcode.ui.telegram_bridge import Bridge, split_text

# A made-up token, built at run time so secret scanners do not mistake it for a real one.
TOKEN = "123456789" + ":" + "AAE" + "example" * 4 + "_xyz"
OWNER, CHAT = 1001, 1001
STRANGER = 2002


@pytest.fixture(autouse=True)
def state(tmp_path, monkeypatch):
    monkeypatch.setattr(telegram, "config_path", lambda: tmp_path / "telegram.json")
    monkeypatch.setattr(telegram, "experimental_enabled", lambda: True)
    monkeypatch.setattr(telegram_bridge, "TURN_POLL_S", 0.01)
    return tmp_path


class FakeBot:
    """The Bot API: records every call; getUpdates hands out queued batches, then stops the bridge."""

    def __init__(self, token, updates=None, stopping=None, fail=None):
        self.token = token
        self.calls: list[tuple[str, dict, dict | None]] = []
        self.updates = list(updates or [])
        self.stopping = stopping
        self.fail = fail
        self.next_id = 100
        self.bridge = None

    def call(self, method, params=None, *, files=None, timeout=30.0):
        self.calls.append((method, params or {}, files))
        if method == "getMe":
            if self.fail:
                raise self.fail
            return {"id": 42, "is_bot": True, "username": "my_mac_bot"}
        if method == "getUpdates":
            if self.fail:
                error, self.fail = self.fail, None
                raise error
            # Hand out queued batches; when none are left, let a reply in progress finish (it may queue more,
            # like a button tap), then stop the bridge.
            deadline = time.monotonic() + 5
            while not self.updates and time.monotonic() < deadline:
                turn = self.bridge.turn if self.bridge else None
                if turn is None or not turn.is_alive():
                    break
                time.sleep(0.01)
            if self.updates:
                return self.updates.pop(0)
            if self.stopping:
                self.stopping.set()
            return []
        if method == "getFile":
            return {"file_path": "photos/file_1.jpg"}
        if method in ("sendMessage", "sendPhoto"):
            self.next_id += 1
            return {"message_id": self.next_id}
        return True

    def download(self, path, **_kw):
        return b"\xff\xd8jpeg"

    def sent(self, method="sendMessage"):
        return [p for m, p, _ in self.calls if m == method]

    def texts(self):
        return [p["text"] for p in self.sent()]


def message(text, *, user=OWNER, chat=None, chat_type="private", **extra):
    chat = user if chat is None else chat
    return {"update_id": 1, "message": {"message_id": 5, "date": 2_000_000_000, "text": text,
                                         "from": {"id": user}, "chat": {"id": chat, "type": chat_type}, **extra}}


class FakeAgent:
    """The agent server's session routes, with a scripted conversation."""

    def __init__(self):
        self.prompts: list[tuple[str, str, list]] = []
        self.msgs: list[dict] = []
        self.perms: list[dict] = []
        self.replies: list[tuple[str, str, str]] = []
        self.interrupted: list[str] = []
        self.sessions = 0
        self.closed = 0
        self.on_prompt = None

    def create_session(self):
        self.sessions += 1
        return f"ses_{self.sessions}"

    def session_exists(self, sid):
        return sid.startswith("ses_")

    def prompt(self, sid, text, files):
        self.prompts.append((sid, text, files))
        if self.on_prompt:
            self.on_prompt(self)

    def messages(self, sid, limit=100):
        return list(self.msgs)[-limit:]

    def active(self, sid):
        return False

    def permissions(self, sid):
        return list(self.perms)

    def reply_permission(self, sid, rid, decision):
        self.replies.append((sid, rid, decision))
        self.perms = [p for p in self.perms if p["id"] != rid]

    def interrupt(self, sid):
        self.interrupted.append(sid)
        return True

    def media(self, digest):
        return b"png"

    def close(self):
        self.closed += 1


class FakeControl:
    def __init__(self, status=None):
        self.status_value = status if status is not None else {"current": "qwen", "state": "ready", "vision": True}
        self.selected = []

    def status(self):
        return self.status_value

    def installed(self):
        return [{"group": "qwen", "filename": "qwen-q4.gguf", "alias": "qwen-q4", "name": "Qwen Q4", "size_gb": 5.0,
                 "current": True},
                {"group": "gemma", "filename": "gemma-q4.gguf", "alias": "gemma-q4", "name": "Gemma Q4",
                 "size_gb": 7.0, "current": False}]

    def select(self, group, filename):
        self.selected.append((group, filename))
        return {"ok": True, "state": "loading"}


def paired(**extra):
    telegram.update(lambda d: d.update(token=TOKEN, bot_username="my_mac_bot", user_id=OWNER, chat_id=CHAT, **extra))


def make_bridge(updates, *, agent=None, control=None, log=None):
    stopping = threading.Event()
    bots: list[FakeBot] = []

    def factory(token):
        bot = FakeBot(token, updates, stopping)
        bot.bridge = bridge
        bots.append(bot)
        return bot

    lines = log if log is not None else []
    bridge = Bridge(agent=agent, control=control or FakeControl(), log=lines.append, stopping=stopping,
                    api_factory=factory, enabled=lambda: True, wall=lambda: 2_000_000_000)
    return bridge, bots, lines


def run_bridge(bridge):
    bridge.run()
    if bridge.turn is not None:
        bridge.turn.join(5)


# ── setup and pairing ────────────────────────────────────────────────


def test_setup_checks_the_token_keeps_it_private_and_returns_a_code(state):
    result = telegram.setup(TOKEN, api_factory=FakeBot)
    assert result["bot_username"] == "my_mac_bot"
    assert len(result["pair_code"]) == 6 and result["pair_code"].isdigit()
    assert TOKEN not in json.dumps(result)
    path = state / "telegram.json"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert json.loads(path.read_text())["token"] == TOKEN
    info = telegram.status_info()
    assert info == {"configured": True, "bot_username": "my_mac_bot", "paired": False, "pair_code": result["pair_code"]}


def test_setup_rejects_bad_tokens_in_plain_english():
    with pytest.raises(telegram.SetupError, match="doesn't look like a bot token"):
        telegram.setup("hello", api_factory=FakeBot)
    with pytest.raises(telegram.SetupError, match="did not accept"):
        telegram.setup(TOKEN, api_factory=lambda t: FakeBot(t, fail=telegram.TelegramError(401, "Unauthorized")))
    with pytest.raises(telegram.SetupError, match="Could not reach Telegram"):
        telegram.setup(TOKEN, api_factory=lambda t: FakeBot(t, fail=telegram.NetworkError("down")))
    assert telegram.load() == {}


def test_pairing_wrong_code_then_right_code():
    code = telegram.setup(TOKEN, api_factory=FakeBot)["pair_code"]
    wrong = "000000" if code != "000000" else "111111"
    bridge, bots, log = make_bridge([[message(f"/pair {wrong}")], [message("hello")], [message(f"/pair {code}")]])
    run_bridge(bridge)
    texts = bots[0].texts()
    assert texts[0] == "That code is not right."
    assert texts[1].startswith("Send /pair")
    assert texts[2].startswith("Paired.")
    data = telegram.load()
    assert data["user_id"] == OWNER and data["chat_id"] == CHAT and "pair_code" not in data
    assert telegram.status_info() == {"configured": True, "bot_username": "my_mac_bot", "paired": True}


def test_too_many_wrong_codes_burn_the_code_and_status_shows_a_new_one():
    code = telegram.setup(TOKEN, api_factory=FakeBot)["pair_code"]
    wrong = "000000" if code != "000000" else "111111"
    for _ in range(telegram.PAIR_MISSES):
        assert telegram.try_pair(wrong, STRANGER, STRANGER) == "wrong"
    assert telegram.try_pair(code, STRANGER, STRANGER) == "expired"
    fresh = telegram.status_info()["pair_code"]
    assert telegram.try_pair(fresh, OWNER, CHAT) == "paired"
    assert telegram.try_pair(fresh, STRANGER, STRANGER) == "taken"


def test_strangers_get_one_line_and_nothing_else():
    paired()
    agent = FakeAgent()
    bridge, bots, _ = make_bridge([[message("run rm -rf /", user=STRANGER)], [message("/models", user=STRANGER)],
                                   [message("/pair 123456", user=STRANGER)]], agent=agent)
    run_bridge(bridge)
    assert bots[0].texts() == [telegram.PRIVATE]       # once a minute at most
    assert agent.prompts == []


def test_group_chats_are_refused_even_for_the_owner():
    paired()
    agent = FakeAgent()
    bridge, bots, _ = make_bridge([[message("hi", chat=-500, chat_type="group")]], agent=agent)
    run_bridge(bridge)
    assert bots[0].texts() == [telegram.PRIVATE] and agent.prompts == []


def test_off_forgets_everything(capsys):
    paired(session_id="ses_1")
    telegram.cmd_off()
    assert telegram.load() == {}
    assert "forgotten" in capsys.readouterr().out


# ── prompts and replies ──────────────────────────────────────────────


def finished(text, outcome="succeeded", tools=()):
    def respond(agent):
        agent.msgs += [
            {"id": "msg_002", "type": "user", "text": "q"},
            {"id": "msg_003", "type": "assistant", "content": [*tools, {"type": "text", "text": text}]},
            {"id": "msg_004", "type": "idle", "outcome": outcome},
        ]
    return respond


def test_a_message_becomes_a_prompt_and_the_answer_comes_back():
    paired()
    agent = FakeAgent()
    agent.msgs = [{"id": "msg_001", "type": "idle", "outcome": "succeeded"}]   # an earlier turn: ignored
    tool = {"type": "tool", "id": "t1", "name": "bash",
            "state": {"status": "completed", "input": {"command": "ls"}, "content": [
                {"type": "text", "text": "a b"},
                {"type": "file", "uri": "data:image/png;base64,iVBORw0KGgo=", "mime": "image/png"}]}}
    agent.on_prompt = finished("Here are your files.", tools=[tool])
    bridge, bots, _ = make_bridge([[message("list my files")]], agent=agent)
    run_bridge(bridge)
    assert agent.prompts == [("ses_1", "list my files", [])]
    assert telegram.load()["session_id"] == "ses_1"
    assert "Here are your files." in bots[0].texts()
    assert any(p["action"] == "typing" for p in bots[0].sent("sendChatAction"))
    photo = [f for m, _p, f in bots[0].calls if m == "sendPhoto"]
    assert photo and photo[0]["photo"][2] == "image/png"


def test_long_answers_are_split_at_the_limit():
    pieces = split_text(("word " * 3000).strip())
    assert len(pieces) == 4 and all(len(p) <= 4096 for p in pieces)
    assert " ".join(pieces).split() == ["word"] * 3000
    paragraphs = split_text("a" * 3000 + "\n\n" + "b" * 3000)
    assert paragraphs == ["a" * 3000, "b" * 3000]
    assert split_text("x" * 5000) == ["x" * 4096, "x" * 904]


def test_new_starts_a_fresh_session_and_errors_are_plain_english():
    paired(session_id="ses_9")
    agent = FakeAgent()
    agent.on_prompt = lambda a: a.msgs.append({"id": "msg_009", "type": "idle", "outcome": "failed",
                                               "error": {"message": "context full"}})
    bridge, bots, _ = make_bridge([[message("/new")], [message("go")]], agent=agent)
    run_bridge(bridge)
    assert "Started a new conversation." in bots[0].texts()
    assert agent.prompts[0][0] == "ses_1"
    assert "LocalCode stopped with an error: context full" in bots[0].texts()


def test_no_model_loaded_says_what_to_do():
    paired()
    agent = FakeAgent()
    bridge, bots, _ = make_bridge([[message("hi")]], agent=agent, control=FakeControl({"current": None, "state": "idle"}))
    run_bridge(bridge)
    assert bots[0].texts() == ["The Mac's model isn't loaded. Send /models to pick one."]
    assert agent.prompts == []


def test_photos_go_to_the_prompt_only_when_the_model_can_see():
    paired()
    agent = FakeAgent()
    agent.on_prompt = finished("A cat.")
    photo = [{"file_id": "small", "file_size": 10}, {"file_id": "big", "file_size": 99}]
    bridge, bots, _ = make_bridge([[message("", photo=photo, caption="what is this")]], agent=agent)
    run_bridge(bridge)
    sid, text, files = agent.prompts[0]
    assert text == "what is this" and files[0]["uri"].startswith("data:image/jpeg;base64,")
    assert ("getFile", {"file_id": "big"}, None) in bots[0].calls

    agent2 = FakeAgent()
    blind = FakeControl({"current": "qwen", "state": "ready", "vision": False})
    bridge, bots, _ = make_bridge([[message("", photo=photo)]], agent=agent2, control=blind)
    run_bridge(bridge)
    assert agent2.prompts == [] and "can't see images" in bots[0].texts()[0]


def test_models_lists_downloaded_files_and_model_switches_with_force():
    paired()
    control = FakeControl()
    bridge, bots, _ = make_bridge([[message("/models")], [message("/model 2")]], agent=FakeAgent(), control=control)
    run_bridge(bridge)
    listing = bots[0].texts()[0]
    assert "1. Qwen Q4, 5.0 GB  (loaded)" in listing and "2. Gemma Q4" in listing
    assert control.selected == [("gemma", "gemma-q4.gguf")]
    assert bots[0].texts()[1].startswith("Loading Gemma Q4")


def test_stop_interrupts_the_session():
    paired(session_id="ses_3")
    agent = FakeAgent()
    bridge, _bots, _ = make_bridge([[message("/stop")]], agent=agent)
    run_bridge(bridge)
    assert agent.interrupted == ["ses_3"]


# ── permission buttons ───────────────────────────────────────────────


def test_permission_requests_become_buttons_and_the_owners_tap_answers_them():
    paired()
    agent = FakeAgent()
    request = {"id": "per_1", "sessionID": "ses_1", "action": "bash", "resources": ["git push"]}
    agent.on_prompt = lambda a: a.perms.append(request)
    bridge, bots, _ = make_bridge([[message("push it")]], agent=agent)
    bot_holder = {}

    # Run the poll loop until the button shows, then tap it as a stranger and as the owner.
    orig = FakeBot.call

    def call(self, method, params=None, **kw):
        result = orig(self, method, params, **kw)
        if method == "sendMessage" and params.get("reply_markup") and not bot_holder:
            bot_holder["markup"] = params["reply_markup"]
            buttons = params["reply_markup"]["inline_keyboard"][0]
            always = next(b for b in buttons if b["text"] == "Always")["callback_data"]
            self.updates += [
                [{"update_id": 7, "callback_query": {"id": "c1", "from": {"id": STRANGER}, "data": always,
                                                       "message": {"message_id": 9, "chat": {"id": STRANGER}}}}],
                [{"update_id": 8, "callback_query": {"id": "c2", "from": {"id": OWNER}, "data": always,
                                                       "message": {"message_id": 9, "chat": {"id": CHAT},
                                                                   "text": "LocalCode wants to run a command."}}}],
            ]
        if method == "answerCallbackQuery" and params.get("callback_query_id") == "c2":
            agent.msgs.append({"id": "msg_010", "type": "idle", "outcome": "succeeded"})
        return result

    FakeBot.call = call
    try:
        run_bridge(bridge)
    finally:
        FakeBot.call = orig
    labels = [b["text"] for b in bot_holder["markup"]["inline_keyboard"][0]]
    assert labels == ["Allow once", "Always", "Deny"]
    assert agent.replies == [("ses_1", "per_1", "always")]
    answers = bots[0].sent("answerCallbackQuery")
    assert answers[0]["text"] == telegram.PRIVATE and answers[1]["text"] == "Always allowed."


# ── the token stays secret, the switch is honoured ───────────────────


def test_token_is_never_logged_or_printed(capsys, monkeypatch):
    # Telegram's own error text that quotes the token, and a urllib error that quotes the URL, are scrubbed.
    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    def refusing(request, timeout=None):
        return Response(json.dumps({"ok": False, "error_code": 400,
                                    "description": f"bad request to {request.full_url}"}).encode())

    with pytest.raises(telegram.TelegramError) as info:
        telegram.BotAPI(TOKEN, opener=refusing).call("sendMessage", {"chat_id": 1, "text": "x"})
    assert TOKEN not in str(info.value) and "[token]" in str(info.value)

    def unreachable(request, timeout=None):
        raise urllib.error.URLError(f"cannot open {request.full_url}")

    with pytest.raises(telegram.NetworkError) as info:
        telegram.BotAPI(TOKEN, opener=unreachable).call("getMe")
    assert TOKEN not in str(info.value)

    # The bridge's log, through a send that fails and a token Telegram stops accepting.
    paired()
    log: list[str] = []
    bridge, _bots, _ = make_bridge([], log=log)
    bridge.api_factory = lambda token: telegram.BotAPI(token, opener=refusing)
    bridge.token, bridge.api = TOKEN, telegram.BotAPI(TOKEN, opener=refusing)
    bridge.send(CHAT, "hello")
    rejected = telegram.TelegramError(401, "Unauthorized")
    bridge.token = None

    def wait(_t=None):
        bridge.stopping.set()
        return True

    bridge.stopping.wait = wait
    bridge.api_factory = lambda token: SimpleNamespace(call=lambda m, p=None, **k: (_ for _ in ()).throw(rejected))
    bridge.run()
    joined = "\n".join(log)
    assert "sendMessage failed" in joined and "no longer accepts the bot token" in joined
    assert TOKEN not in joined

    # The CLI reads it hidden and never prints it.
    telegram.forget()
    monkeypatch.setattr(telegram, "_serving", lambda: False)
    code = telegram.cmd_setup(ask=lambda _p: "n", secret=lambda _p: TOKEN, api_factory=FakeBot, interactive=False)
    out = capsys.readouterr().out
    assert code == 0 and TOKEN not in out and "/pair " in out


def test_bridge_waits_while_experimental_features_are_off():
    paired()
    switch = {"on": False}
    bridge, bots, _ = make_bridge([], agent=FakeAgent())
    bridge.enabled = lambda: switch["on"]
    rounds = {"n": 0}

    real_wait = bridge.stopping.wait

    def wait(_t=None):
        rounds["n"] += 1
        if rounds["n"] == 2:
            switch["on"] = True
        return real_wait(0)

    bridge.stopping.wait = wait
    bridge.run()
    assert rounds["n"] >= 2
    methods = [m for m, _p, _f in bots[0].calls]
    assert "getUpdates" in methods     # resumed once the switch came back on


def test_cli_setup_refuses_while_experimental_is_off(monkeypatch, capsys):
    monkeypatch.setattr(telegram, "experimental_enabled", lambda: False)
    assert telegram.cmd_setup(secret=lambda _p: TOKEN, api_factory=FakeBot, interactive=False) == 1
    assert telegram.EXPERIMENTAL_OFF in capsys.readouterr().out
    assert telegram.load() == {}


def test_cli_setup_can_turn_experimental_on(monkeypatch, tmp_path, capsys):
    from localcode import hf_community
    monkeypatch.setattr(hf_community, "config_dir", lambda: tmp_path / "cfg")
    monkeypatch.setattr(telegram, "experimental_enabled", lambda: hf_community.enabled())
    monkeypatch.setattr(telegram, "_serving", lambda: False)
    assert telegram.cmd_setup(ask=lambda _p: "y", secret=lambda _p: TOKEN, api_factory=FakeBot,
                              interactive=True, wait_s=0) == 0
    assert hf_community.enabled()
    assert telegram.load()["bot_username"] == "my_mac_bot"


# ── the supervisor routes ────────────────────────────────────────────


def control_request(path, *, method="GET", body=None):
    from localcode.ui.supervisor import make_handler
    sup = SimpleNamespace(control_token="t", control_port=8323)
    payload = json.dumps(body).encode() if body is not None else b""
    wire = (f"{method} {path} HTTP/1.0\r\nHost: 127.0.0.1:8323\r\nX-Localcode-Token: t\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(payload)}\r\n\r\n").encode() + payload

    class Connection:
        output = b""

        def makefile(self, *_a):
            return io.BytesIO(wire)

        def sendall(self, data):
            self.output += bytes(data)

    connection = Connection()
    make_handler(sup)(connection, ("127.0.0.1", 1), None)
    head, result = connection.output.split(b"\r\n\r\n", 1)
    return int(head.split()[1]), json.loads(result)


def test_supervisor_routes(monkeypatch):
    original = telegram.setup
    monkeypatch.setattr(telegram, "setup", lambda token: original(token, api_factory=FakeBot))
    assert control_request("/telegram/status") == (200, {"configured": False, "bot_username": None, "paired": False})
    assert control_request("/telegram/setup", method="POST", body={})[0] == 400
    code, data = control_request("/telegram/setup", method="POST", body={"token": "nope"})
    assert code == 400 and "bot token" in data["error"]
    code, data = control_request("/telegram/setup", method="POST", body={"token": TOKEN})
    assert code == 200 and data["bot_username"] == "my_mac_bot" and len(data["pair_code"]) == 6
    code, status = control_request("/telegram/status")
    assert status == {"configured": True, "bot_username": "my_mac_bot", "paired": False, "pair_code": data["pair_code"]}
    assert TOKEN not in json.dumps(status)
    assert control_request("/telegram/off", method="POST", body={}) == (200, {"ok": True})
    assert telegram.load() == {}
    monkeypatch.setattr(telegram, "experimental_enabled", lambda: False)
    code, data = control_request("/telegram/status")
    assert code == 409 and data["error"] == telegram.EXPERIMENTAL_OFF


# ── the agent server's HTTP routes ───────────────────────────────────


def test_agent_client_uses_the_session_routes(tmp_path):
    seen: list[tuple[str, str, object, str]] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_a):
            pass

        def _answer(self, body, code=200):
            data = json.dumps(body).encode() if body is not None else b""
            self.send_response(code if body is not None else 204)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            seen.append(("GET", self.path, None, self.headers.get("Authorization")))
            if self.path.startswith("/api/session/ses_x/message"):
                return self._answer({"data": [{"id": "msg_2"}, {"id": "msg_1"}], "cursor": {}})
            if self.path == "/api/session/active":
                return self._answer({"data": {"ses_x": {"type": "running"}}})
            if self.path == "/api/session/ses_x/permission":
                return self._answer({"data": [{"id": "per_1"}]})
            if self.path == "/api/session/ses_gone":
                return self._answer({"message": "not found"}, 404)
            return self._answer({"data": {"id": "ses_x"}})

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n)) if n else None
            seen.append(("POST", self.path, body, self.headers.get("Authorization")))
            if self.path == "/api/session":
                return self._answer({"data": {"id": "ses_x"}})
            if self.path.endswith("/interrupt"):
                return self._answer({"interrupted": True})
            return self._answer(None)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        server = telegram_bridge.AgentServer(tmp_path, lambda: {"LOCALCODE_CONFIG": "c"}, tmp_path, print)
        server.process = SimpleNamespace(poll=lambda: None)
        server.url, server.auth, server.key = f"http://127.0.0.1:{httpd.server_port}", "Basic abc", ("c", None)
        agent = telegram_bridge.Agent(server, tmp_path)
        assert agent.create_session() == "ses_x"
        assert seen[-1][2] == {"title": "Telegram", "location": {"directory": str(tmp_path)}}
        agent.prompt("ses_x", "hi", [{"uri": "data:image/png;base64,AA==", "name": "p.png"}])
        assert seen[-1][:3] == ("POST", "/api/session/ses_x/prompt",
                                {"text": "hi", "files": [{"uri": "data:image/png;base64,AA==", "name": "p.png"}]})
        assert [m["id"] for m in agent.messages("ses_x")] == ["msg_1", "msg_2"]
        assert agent.active("ses_x") and not agent.active("ses_y")
        assert agent.permissions("ses_x") == [{"id": "per_1"}]
        agent.reply_permission("ses_x", "per_1", "once")
        assert seen[-1][:3] == ("POST", "/api/session/ses_x/permission/per_1/reply", {"decision": "once"})
        assert agent.interrupt("ses_x") is True
        assert not agent.session_exists("ses_gone")
        assert all(auth == "Basic abc" for *_x, auth in seen)
    finally:
        httpd.shutdown()
