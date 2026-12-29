import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import sys
import unittest

sys.path.insert(0, "python/runner-core/src")

from infergrade import __version__
from infergrade.templates import build_run_request_template


class TemplateTests(unittest.TestCase):
    def test_standard_template_defaults_use_case(self):
        payload = build_run_request_template(tier="standard")
        self.assertEqual(payload["run"]["use_case"], "general_assistant")
        self.assertEqual(payload["runtime"]["backend_image"], f"ghcr.io/bfogels/infergrade-llama-cpp:{__version__}")
        self.assertEqual(
            payload["artifacts"]["quantized_weights"]["uri"],
            "hf://bartowski/Qwen2.5-7B-Instruct-GGUF/Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        )


if __name__ == "__main__":
    unittest.main()
