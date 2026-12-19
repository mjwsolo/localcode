from localcode.ui import load_failure as lf


def test_classify_reads_the_failed_launch():
    assert lf.classify("ggml_metal_buffer: error: failed to allocate buffer, size = 20000 MiB")[0] == "memory"
    assert lf.classify("llama_init_from_model: failed to initialize the context")[0] == "memory"
    assert lf.classify("kIOGPUCommandBufferCallbackErrorOutOfMemory")[0] == "memory"
    assert lf.classify("llama_model_load: error loading model: unknown model architecture: 'gemma9'") == ("architecture", "gemma9")
    assert lf.classify("gguf_init_from_file_impl: failed to read magic")[0] == "file"
    assert lf.classify("tensor 'blk.3' data is not within the file bounds")[0] == "file"
    # A compressed format this engine does not know: the file is good, whatever the next line says.
    assert lf.classify("gguf_init_from_reader: tensor 'blk.0.ffn_gate_exps.weight' has invalid ggml type 146. should be in [0, 144)\n"
                       "gguf_init_from_reader: failed to read tensor info")[0] == "format"
    assert "Keep the file" in lf.describe("format", "M") and "damaged" not in lf.describe("format", "M")
    assert lf.classify("couldn't bind HTTP server socket, hostname: 127.0.0.1")[0] == "port"
    assert lf.classify("main: loading model\n")[0] == "unknown"
    assert lf.classify("")[0] == "unknown"


def test_memory_message_says_what_and_what_to_do():
    text = lf.describe("memory", "Qwen 3.8 27B", need_gb=18.2, free_gb=6.4, hog=("Xcode", 9.1))
    assert text == ("Not enough memory on this Mac to load Qwen 3.8 27B (it needs about 18 GB, about 6.4 GB is free). "
                    "Xcode is using 9.1 GB. Close other apps or pick a smaller version, then try again.")
    assert lf.describe("memory", "M").startswith("Not enough memory on this Mac to load M. Close other apps")


def test_other_messages_are_plain():
    for kind in ("architecture", "file", "port", "unknown"):
        text = lf.describe(kind, "Gemma 4", extra="gemma9")
        assert "llama" not in text.lower() and "server.log" not in text and "—" not in text
        assert text.endswith(".")
    assert "stopped making progress" in lf.describe("unknown", "Gemma 4", stalled=True)
    assert "(gemma9)" in lf.describe("architecture", "Gemma 4", extra="gemma9")


def test_vm_stat_and_ps_parsing():
    vm = ("Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
          "Pages free:                               100000.\n"
          "Pages active:                             900000.\n"
          "Pages inactive:                           200000.\n"
          "Pages speculative:                         50000.\n"
          "Pages purgeable:                           10000.\n")
    assert round(lf.parse_vm_stat(vm), 2) == round(360000 * 16384 / 1e9, 2)
    assert lf.parse_vm_stat("nothing") is None
    ps = ("  204800 /usr/sbin/mds\n 9000000 /Applications/Xcode.app/Contents/MacOS/Xcode\n"
          "  500000 /opt/tools/bin/tool\n bad line\n")
    name, gb = lf.parse_ps(ps)
    assert name == "Xcode" and round(gb, 1) == 9.2
    assert lf.parse_ps("  1000 /bin/small\n") is None


def test_explain_adds_memory_facts_only_for_memory(monkeypatch):
    monkeypatch.setattr(lf, "free_memory_gb", lambda: 4.0)
    monkeypatch.setattr(lf, "biggest_program", lambda: ("Docker", 12.0))
    text = lf.explain("failed to allocate buffer", "Gemma 4 12B", 9.5)
    assert "about 9.5 GB" in text and "Docker is using 12 GB" in text
    assert lf.explain("unknown model architecture: 'x'", "Gemma 4 12B", 9.5).startswith("Gemma 4 12B uses a model type (x)")
