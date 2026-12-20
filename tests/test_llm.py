from unittest.mock import Mock

import pytest
import torch
from fastapi import HTTPException

from app.llm import generate_text


@pytest.mark.parametrize(
    "generation_options",
    [
        {},
        {"max_new_tokens": 80, "do_sample": False, "top_p": 0.8, "temperature": 0.4},
    ],
    ids=["defaults", "custom"],
)
def test_generate_text_formats_prompt_and_decodes_only_new_tokens(generation_options):
    model = Mock(device="cpu")
    tokenizer = Mock()
    tokenizer.apply_chat_template.return_value = "<s>[INST] Question [/INST]"
    inputs = {
        "input_ids": torch.tensor([[11, 12, 13]]),
        "attention_mask": torch.tensor([[1, 1, 1]]),
    }
    tokenizer.return_value.to.return_value = inputs
    generated = torch.tensor([[11, 12, 13, 21, 22]])

    def fake_generate(**kwargs):
        assert torch.is_inference_mode_enabled()
        return generated

    model.generate.side_effect = fake_generate
    tokenizer.decode.return_value = "  Grounded answer.\n"

    response = generate_text("Question", model, tokenizer, **generation_options)

    tokenizer.apply_chat_template.assert_called_once_with(
        [{"role": "user", "content": "Question"}],
        tokenize=False,
        add_generation_prompt=True,
    )
    tokenizer.assert_called_once_with(
        "<s>[INST] Question [/INST]", return_tensors="pt", add_special_tokens=False
    )
    tokenizer.return_value.to.assert_called_once_with("cpu")
    model.generate.assert_called_once()
    actual = model.generate.call_args.kwargs
    assert actual["input_ids"] is inputs["input_ids"]
    assert actual["attention_mask"] is inputs["attention_mask"]
    expected = {
        "max_new_tokens": 300,
        "do_sample": True,
        "top_p": 0.9,
        "temperature": 0.7,
        **generation_options,
    }
    assert {key: actual[key] for key in expected} == expected
    tokenizer.decode.assert_called_once()
    decoded_tokens = tokenizer.decode.call_args.args[0]
    assert decoded_tokens.tolist() == [21, 22]
    assert tokenizer.decode.call_args.kwargs == {"skip_special_tokens": True}
    assert response == "Grounded answer."


@pytest.mark.parametrize("failure_stage", ["template", "tokenization", "generation", "decode"])
def test_generate_text_translates_failures_to_http_exception(failure_stage):
    model = Mock(device="cpu")
    tokenizer = Mock()
    tokenizer.apply_chat_template.return_value = "Formatted question"
    tokenizer.return_value.to.return_value = {"input_ids": torch.tensor([[11, 12]])}
    model.generate.return_value = torch.tensor([[11, 12, 21]])
    tokenizer.decode.return_value = "Answer"
    failing_call = {
        "template": tokenizer.apply_chat_template,
        "tokenization": tokenizer,
        "generation": model.generate,
        "decode": tokenizer.decode,
    }[failure_stage]
    failing_call.side_effect = RuntimeError("Generation test failure")

    with pytest.raises(HTTPException) as exc:
        generate_text("Question", model, tokenizer)

    assert exc.value.status_code == 500
    assert exc.value.detail == "Generation test failure"
