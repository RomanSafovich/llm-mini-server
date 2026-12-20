import torch
from fastapi import HTTPException


def generate_text(
    prompt_str, model, tokenizer, max_new_tokens=300, do_sample=True, top_p=0.9, temperature=0.7
):
    try:
        messages = [{"role": "user", "content": prompt_str}]
        formatted_prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(formatted_prompt, return_tensors="pt", add_special_tokens=False).to(
            model.device
        )
        input_len = inputs["input_ids"].shape[1]
        with torch.inference_mode():
            output_tokens = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                top_p=top_p,
                temperature=temperature,
            )
            new_tokens = output_tokens[0][input_len:]
            response = tokenizer.decode(new_tokens, skip_special_tokens=True)
        return response.strip()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from None
