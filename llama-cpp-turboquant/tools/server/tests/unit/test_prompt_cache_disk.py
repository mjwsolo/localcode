# The disk tier of the prompt cache (LocalCode patch 0025): a state that does not fit in --cache-ram, or that a slot
# holds when the server stops, is kept as a file in --cache-disk and restored when a request shares its prefix.
import os
import stat
import pytest
from utils import *

server: ServerProcess


def make_server(kind: str, cache_dir, log_path, ram: int = 0, disk_mib: int = 256, keep_free_mib: int = 0) -> ServerProcess:
    if kind == "hybrid":
        s = ServerPreset.tinyopenjev()   # qwen35: recurrent state + attention, needs context checkpoints
        s.n_slots = 1
        s.n_ctx = 2048
    else:
        s = ServerPreset.tinyllama2()    # plain attention
        s.n_slots = 1
        s.n_ctx = 1024
    s.offline = False
    s.temperature = 0.0
    s.n_batch = 16
    # one token per ubatch, like the generated tokens: runs with and without the cache go through the same kernels
    s.n_ubatch = 1
    s.cache_ram = ram
    s.cache_disk = str(cache_dir)
    s.cache_disk_mib = disk_mib
    s.cache_disk_keep_free_mib = keep_free_mib
    s.debug = True
    s.log_path = str(log_path)
    return s


def complete(s: ServerProcess, prompt, cache_prompt=True, n_predict=8):
    res = s.make_request("POST", "/completion", data={
        "prompt": prompt,
        "n_predict": n_predict,
        "n_probs": 5,
        "cache_prompt": cache_prompt,
        "return_tokens": True,
    })
    assert res.status_code == 200, res.body
    return res.body


def top_logprobs(body):
    return [[(p["id"], p["logprob"]) for p in step["top_logprobs"]] for step in body["completion_probabilities"]]


def assert_same_output(actual, expected):
    assert actual["tokens"] == expected["tokens"]
    assert top_logprobs(actual) == top_logprobs(expected)


def state_files(d):
    return sorted(p for p in os.listdir(d) if p.endswith(".state"))


def log_text(path):
    with open(path) as f:
        return f.read()


def random_tokens(seed: int, n: int) -> list[int]:
    # ids that every test model knows (stories260K has 512)
    import random
    rng = random.Random(seed)
    return [rng.randrange(10, 500) for _ in range(n)]


PROMPT_A = random_tokens(1, 300)
PROMPT_B = random_tokens(2, 300)
PROMPT_C = random_tokens(3, 300)
SUFFIX   = random_tokens(4, 20)


@pytest.mark.parametrize("kind", ["hybrid", "plain"])
def test_disk_restore_after_another_chat(kind, tmp_path):
    """Chat A, then chat B in the only slot (A goes to disk), then A again: A comes back from disk and continues
    exactly like a cold run."""
    cache_dir = tmp_path / "cache"
    s = make_server(kind, cache_dir, tmp_path / "server.log")
    s.start()
    try:
        expected = complete(s, PROMPT_A + SUFFIX, cache_prompt=False)
        complete(s, PROMPT_A)
        complete(s, PROMPT_B)                      # A is written to disk
        assert len(state_files(cache_dir)) == 1
        actual = complete(s, PROMPT_A + SUFFIX)    # A is read back
        assert actual["timings"]["cache_n"] >= len(PROMPT_A) - 4
        assert_same_output(actual, expected)
    finally:
        s.stop()
    log = log_text(tmp_path / "server.log")
    assert "__TEST_TAG_PROMPT_DISK_RESTORE__" in log
    # every file is private to the user
    for name in state_files(cache_dir):
        assert stat.S_IMODE(os.stat(cache_dir / name).st_mode) == 0o600
    assert stat.S_IMODE(os.stat(cache_dir).st_mode) == 0o700


@pytest.mark.parametrize("kind", ["hybrid", "plain"])
def test_disk_state_survives_restart(kind, tmp_path):
    """The state a slot holds when the server stops is saved, and a new server continues from it."""
    cache_dir = tmp_path / "cache"
    s = make_server(kind, cache_dir, tmp_path / "server1.log")
    s.start()
    try:
        expected = complete(s, PROMPT_A + SUFFIX, cache_prompt=False)
        first = complete(s, PROMPT_A)
    finally:
        s.stop()                                    # SIGTERM: the idle slot is written to disk
    assert len(state_files(cache_dir)) == 1

    s = make_server(kind, cache_dir, tmp_path / "server2.log")
    s.start()
    try:
        actual = complete(s, PROMPT_A + SUFFIX)
        assert actual["timings"]["cache_n"] >= len(PROMPT_A) - 4
        assert_same_output(actual, expected)
        # continuing after the generated tokens uses the restored state as it is
        prompt = PROMPT_A + first["tokens"] + SUFFIX
        expected2 = complete(s, prompt, cache_prompt=False)
    finally:
        s.stop()
    s = make_server(kind, cache_dir, tmp_path / "server3.log")
    s.start()
    try:
        complete(s, PROMPT_B)                       # the slot starts somewhere else
        actual2 = complete(s, prompt)
        assert actual2["timings"]["cache_n"] >= len(PROMPT_A)
        assert_same_output(actual2, expected2)
    finally:
        s.stop()


def test_unreadable_files_are_deleted(tmp_path):
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    (cache_dir / "garbage.state").write_bytes(b"not a state file at all")
    (cache_dir / "partial.state.tmp").write_bytes(b"\0" * 100)
    s = make_server("plain", cache_dir, tmp_path / "server1.log")
    s.start()
    try:
        assert os.listdir(cache_dir) == []
        complete(s, PROMPT_A)
    finally:
        s.stop()
    files = state_files(cache_dir)
    assert len(files) == 1
    # a state cut short (a full disk, a kill during the write) is deleted unread
    path = cache_dir / files[0]
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 2])
    s = make_server("plain", cache_dir, tmp_path / "server2.log")
    s.start()
    try:
        assert not path.exists()
        complete(s, PROMPT_A + SUFFIX)
    finally:
        s.stop()


def test_least_recently_used_state_is_evicted(tmp_path):
    cache_dir = tmp_path / "cache"
    s = make_server("hybrid", cache_dir, tmp_path / "probe.log")
    s.start()
    try:
        complete(s, PROMPT_A)
    finally:
        s.stop()
    one = os.path.getsize(cache_dir / state_files(cache_dir)[0])
    for name in state_files(cache_dir):
        os.remove(cache_dir / name)

    # room for two states, not three
    limit_mib = max(1, (2 * one + one // 2) // (1024 * 1024))
    if limit_mib * 1024 * 1024 < 2 * one or limit_mib * 1024 * 1024 >= 3 * one:
        pytest.skip(f"a state of {one} bytes cannot be bounded to two by a MiB limit")
    s = make_server("hybrid", cache_dir, tmp_path / "server.log", disk_mib=limit_mib)
    s.start()
    try:
        complete(s, PROMPT_A)
        complete(s, PROMPT_B)    # A to disk
        complete(s, PROMPT_C)    # B to disk
        complete(s, PROMPT_A)    # C to disk, A is read back and becomes the most recently used
        complete(s, PROMPT_B)    # B is read back (A is on disk already), the least recently used left is C
        complete(s, PROMPT_A)
        assert len(state_files(cache_dir)) <= 2
    finally:
        s.stop()
    log = log_text(tmp_path / "server.log")
    assert "deleting the least recently used state" in log


def test_free_space_floor_is_kept(tmp_path):
    cache_dir = tmp_path / "cache"
    # keep more free than any disk has: nothing may be written
    s = make_server("plain", cache_dir, tmp_path / "server.log", keep_free_mib=1 << 30)
    s.start()
    try:
        complete(s, PROMPT_A)
        complete(s, PROMPT_B)
    finally:
        s.stop()
    assert state_files(cache_dir) == []
    assert "no room for" in log_text(tmp_path / "server.log")


def test_ram_tier_spills_evicted_states(tmp_path):
    """With a RAM tier, a state evicted from RAM goes to disk instead of being dropped."""
    cache_dir = tmp_path / "cache"
    s = make_server("plain", cache_dir, tmp_path / "server.log", ram=1)
    s.start()
    try:
        expected = complete(s, PROMPT_A + SUFFIX, cache_prompt=False)
        complete(s, PROMPT_A)
        complete(s, PROMPT_B)    # A to RAM
        complete(s, PROMPT_C)    # B to RAM, A evicted to disk when the 1 MiB fills
        actual = complete(s, PROMPT_A + SUFFIX)
        assert actual["timings"]["cache_n"] >= len(PROMPT_A) - 4
        assert_same_output(actual, expected)
    finally:
        s.stop()
