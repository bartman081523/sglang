"""The intervention profile named by ``model=<profile model name>`` must reach
the engine as ``GenerateReqInput.intervention_profile_idx`` on BOTH OpenAI
endpoints. A dropped value silently serves the request on profile 0 (baseline).

Regression test for BUG-140: an upstream merge dropped the wiring from
serving_chat.py while serving_completions.py kept it, so every
/v1/chat/completions request ran the baseline profile."""

from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()  # must precede any import that pulls in sgl_kernel

import json
import os
import tempfile
import unittest
from unittest.mock import Mock, patch

import sglang.srt.entrypoints.openai.serving_base as serving_base
from sglang.srt.entrypoints.openai.protocol import (
    ChatCompletionRequest,
    CompletionRequest,
    MessageProcessingResult,
)
from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
from sglang.srt.entrypoints.openai.serving_completions import OpenAIServingCompletion
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

SERVED_MODEL_NAME = "test-model"

PROCESSED_MESSAGES = MessageProcessingResult(
    prompt="rendered",
    prompt_ids=[1, 2, 3],
    image_data=None,
    audio_data=None,
    video_data=None,
    modalities=[],
    stop=[],
)


class _MockTokenizerManager:
    """The manager attributes the two serving constructors and conversions read."""

    def __init__(self):
        self.server_args = Mock(
            model_path="dummy",
            revision=None,
            enable_cache_report=False,
            tool_call_parser=None,
            reasoning_parser=None,
            default_chat_template_kwargs=None,
        )
        self.model_path = self.server_args.model_path
        self.served_model_name = SERVED_MODEL_NAME
        self.model_config = Mock(is_multimodal=False)
        self.model_config.get_default_sampling_params.return_value = {}
        self.model_config.hf_config = Mock(
            model_type="llama", architectures=["LlamaForCausalLM"]
        )
        self.model_config.hf_config.to_dict.return_value = {}
        self.tokenizer = Mock()
        self.tokenizer.encode.return_value = [1, 2, 3]
        self.tokenizer.decode.return_value = "decoded"
        self.tokenizer.chat_template = None
        self.tokenizer.bos_token_id = 1

    def config_value(self, name):
        return getattr(self.server_args, name)


class _MockTemplateManager:
    def __init__(self):
        self.chat_template_name = "llama-3"
        self.jinja_template_content_format = None
        self.completion_template_name = None
        self.reasoning_config = None
        self.force_reasoning = False
        self.jinja_template_may_reorder_tool_results = False
        self.python_chat_template = None


INTERVENTION_CONFIG = {
    "profiles": {
        "baseline": {},
        "cyber": {},
        "other": {},
    },
    "model_name_to_profile": {
        SERVED_MODEL_NAME: "baseline",
        "test-model-cyber": "cyber",
        "test-model-other": "other",
    },
}

# request model -> intervention_profile_idx the engine must receive
CASES = {
    "baseline name": (SERVED_MODEL_NAME, 0),
    "non-zero profile": ("test-model-cyber", 1),
    "second non-zero profile": ("test-model-other", 2),
    "unmapped name falls back to 0": ("unknown-model", 0),
}


class TestServingInterventionProfile(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")
        self.tokenizer_manager = _MockTokenizerManager()
        self.template_manager = _MockTemplateManager()

        # Point the loader at a private temp file; never touch the real
        # /tmp/intervention_control.json a live server may be using.
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        config_path = os.path.join(tmpdir.name, "intervention_control.json")
        with open(config_path, "w") as f:
            json.dump(INTERVENTION_CONFIG, f)
        patcher = patch.object(serving_base, "_INTERVENTION_CONFIG_PATH", config_path)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_chat_completion_carries_intervention_profile(self):
        chat = OpenAIServingChat(self.tokenizer_manager, self.template_manager)
        for name, (model, expected) in CASES.items():
            with self.subTest(name):
                request = ChatCompletionRequest(
                    model=model,
                    messages=[{"role": "user", "content": "Hi"}],
                    max_tokens=1,
                )
                with patch.object(
                    chat, "_process_messages", return_value=PROCESSED_MESSAGES
                ):
                    adapted, _ = chat._convert_to_internal_request(request)
                self.assertEqual(adapted.intervention_profile_idx, expected)

    def test_completion_carries_intervention_profile(self):
        completion = OpenAIServingCompletion(
            self.tokenizer_manager, self.template_manager
        )
        for name, (model, expected) in CASES.items():
            with self.subTest(name):
                request = CompletionRequest(model=model, prompt="Hi", max_tokens=1)
                adapted, _ = completion._convert_to_internal_request(request)
                self.assertEqual(adapted.intervention_profile_idx, expected)


if __name__ == "__main__":
    unittest.main()
