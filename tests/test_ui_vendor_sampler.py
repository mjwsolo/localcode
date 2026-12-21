from localcode.ui.server_cmd import vendor_sampler_flags


class _Gateway:
    @staticmethod
    def _sampler_params(family, thinking):
        from localcode.runtime import LocalCodeRuntimeGateway
        return LocalCodeRuntimeGateway._sampler_params(None, family, thinking)


def _flags(name, control="server", thinking=False):
    out = vendor_sampler_flags(_Gateway(), f"/m/{name}", control, thinking=thinking)
    return dict(zip(out[::2], out[1::2]))


def test_qwen_thinking_off_gets_non_thinking_sampler():
    f = _flags("Qwen3.6-35B-A3B-UD-IQ2_M.gguf")
    assert f == {"--temp": "0.7", "--top-p": "0.8", "--top-k": "20", "--min-p": "0.0",
                 "--presence-penalty": "1.5", "--repeat-penalty": "1.0"}


def test_qwen_thinking_on_gets_thinking_sampler():
    assert _flags("Qwen3.8-27B-UD-Q4_K_XL.gguf", thinking=True)["--temp"] == "0.6"


def test_gemma4_gets_its_vendor_sampler():
    f = _flags("gemma-4-12b-it-UD-Q4_K_XL.gguf")
    assert (f["--temp"], f["--top-k"], f["--min-p"]) == ("1.0", "64", "0.0")


def test_other_models_keep_their_shipped_defaults():
    for name in ("Inkling-2-Mini-UD-Q4_K_XL.gguf", "Muse-Glimmer-30B-UD-Q4_K_XL.gguf",
                 "diffusiongemma-26B-A4B-it-Q4_K_M.gguf", "North-Mini-Code-1.0-UD-Q4_K_M.gguf"):
        assert _flags(name) == {}
