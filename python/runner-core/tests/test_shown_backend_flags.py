"""The backend options that are sent say how the model was run, and name no folder and no key."""
import own_folders  # noqa: F401  first, see there

import unittest

from infergrade.shown_backend_flags import shown_backend_flags

W = "[redacted]"
CASES = [  # as recorded, as sent
    (["--lora", "/Users/zetaquill/Secret Lab/a.gguf", "--ctx-size", "8192"], ["--lora", W, "--ctx-size", "8192"]),
    (["--mmproj", "C:\\Users\\zetaquill\\m.gguf", "--lora", "../zetaquill/a"], ["--mmproj", W, "--lora", W]),
    (["--chat-template-file", "zetaquill/chat.jinja"], ["--chat-template-file", W]),
    (["--chat-template-file=zetaquill\\chat.tpl"], ["--chat-template-file=" + W]),
    (["--api-key-file=zetaquill/keys.txt"], ["--api-key-file=" + W]),
    (["--lora-scaled", "zetaquill/v.gguf:0.75", "--jinja"], ["--lora-scaled", W, "--jinja"]),
    (["--lora-modules", "adapter=zetaquill/LoRA", "b=zetaquill"], ["--lora-modules", W, W]),
    (["--ctx-size 8192 --lora /Users/zetaquill/Secret Lab/a.gguf --jinja"], ["--ctx-size 8192 --lora " + W + " --jinja"]),
    (["--api-key", "zetaquill", "zetaquill", "--jinja"], ["--api-key", W, W, "--jinja"]),
    (["--api-key", "--zetaquill", "--jinja"], ["--api-key", W, "--jinja"]),
    (["--api-key", "--zetaquill=8192", "8192"], ["--api-key", W, W]),
    (["--api-key=zetaquill", "zetaquill", "-hft", "-zetaquill"], ["--api-key=" + W, W, "-hft", W]),
    (["--api_key", 918273, "--hf-token zetaquill"], ["--api_key", W, "--hf-token " + W]),
    (["HF_TOKEN=zetaquill", "file:///Users/zetaquill/x"], [W, W]),
    (["--model-url", "https://example.test/a.gguf?key=zetaquill"], ["--model-url", W]),
    (["--model-url=https://example.test/a.gguf#zetaquill"], ["--model-url=" + W]),
    (["--model-url", "https://example.test/a.gguf,/Users/zetaquill/b"], ["--model-url", W]),
    # A plain address can name a private machine or carry its access in the path.
    (["--model-url", "https://zetaquill.local/files/a.gguf", "--jinja"], ["--model-url", W, "--jinja"]),
    (["--mmproj-url=https://example.test/download/zetaquill/p.gguf"], ["--mmproj-url=" + W]),
    (["-mu", "https://example.test/zetaquill/a.gguf", "-mmu=https://zetaquill.test/a"], ["-mu", W, "-mmu=" + W]),
    # A repository's option takes one value.
    (["--hf-repo", "Example/Name", "zetaquill/relative.gguf"], ["--hf-repo", "Example/Name", W]),
    (["-hf=Example/Name", "zetaquill/relative.gguf", "--jinja"], ["-hf=Example/Name", W, "--jinja"]),
    (["--hf-repo Example/Name zetaquill/relative.gguf"], ["--hf-repo Example/Name " + W]),
    # Not on any list, or not a value that the option takes.
    (["--new-option", "zetaquill", "--api-k=zetaquill", "--top-k", "40"], [W, W, W, "--top-k", "40"]),
    (["--ctx-size", "zetaquill", "8192", "--jinja", "zetaquill"], ["--ctx-size", W, W, "--jinja", W]),
    (["--device", "CUDA0,zetaquill", "--seed=1/zetaquill"], ["--device", W, "--seed=" + W]),
    (["--hf-repo", "/zetaquill/a", "--hf-repo", "zetaquill/a/b"], ["--hf-repo", W, "--hf-repo", W]),
    (["--override-tensor", "zetaquill=CPU", "-ot", r"\.ffn_.*=CPU,zetaquill=CPU"], ["--override-tensor", W, "-ot", W]),
    (["--chat-template-kwargs", '{"enable_thinking": "zetaquill"}'], ["--chat-template-kwargs", W]),
    (["--chat-template-kwargs", '{"zetaquill": true}'], ["--chat-template-kwargs", W]),
    (["--chat-template-kwargs", '{"thinking": "zetaquill", "thinking": true}'], ["--chat-template-kwargs", W]),
]
UNCHANGED = [
    [], ["--n-gpu-layers", "0"], ["--n-gpu-layers=99"], ["--tensor-parallel-size=1"], ["--fit", "on"], ["--tensor-split", "3,1"],
    ["--device", "CUDA0,CUDA1"], ["--seed", "-1", "--temp", "0.7"], ["--hf-repo", "Example/Tiny-GGUF:Q4_K_M"],
    ["-hf=Example/Name", "--hf-repo-draft", "Example/Draft", "--jinja"],
    ["--cache-type-k", "q8_0", "-ctv", "f16"], ["--max_model_len", "8192"],
    ["--override-tensor", r"\.ffn_.*_exps\.=CPU"],
    ["--override-tensor", r"blk\.\d+\.ffn_(up|down)_exps\.=CPU,.*\.attn_k.*=CUDA1"],
    ["--chat-template-kwargs", '{"enable_thinking": false, "reasoning_effort": "high"}'], ["--ctx-size 8192 --jinja"],
]


class ShownBackendFlagsTests(unittest.TestCase):
    def test_only_options_and_values_that_are_known_to_be_harmless_are_sent(self):
        for flags, shown in CASES + [(flags, flags) for flags in UNCHANGED]:
            with self.subTest(flags=flags):
                self.assertEqual(shown_backend_flags(flags), shown)
                self.assertEqual(shown_backend_flags(shown), shown)  # the Hub applies the rule once more


if __name__ == "__main__":
    unittest.main()
