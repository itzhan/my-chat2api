from __future__ import annotations

from typing import Any, Iterator

from services.protocol.conversation import (
    ConversationRequest,
    ImageGenerationError,
    collect_image_outputs,
    count_text_tokens,
    encode_images,
    stream_image_outputs_with_pool,
)


# Mirror of the generations patch: synthesize usage tokens so downstream
# gateways billing by token can compute non-zero cost. ChatGPT web protocol
# does not return token counts for image edits either. Estimation is based
# on the text prompt (input) and output image size + quality (output).
_KNOWN_SIZE_TOKENS = {
    '1024x1024': 1056,
    '1024x1536': 1584,
    '1536x1024': 1584,
    '1024x2048': 2112,
    '2048x1024': 2112,
    '1:1': 1056,
    '16:9': 1584,
    '9:16': 1584,
    '4:3': 1056,
    '3:4': 1056,
}
_DEFAULT_IMAGE_TOKENS = 1056

# Quality multipliers aligned with OpenAI gpt-image-1 published per-quality
# image token counts at 1024x1024 (272/1056/4160). Applied only to billing;
# upstream ChatGPT web image_gen tool does not honor a quality knob.
_QUALITY_MULTIPLIER = {
    'low': 0.258,
    'medium': 1.0,
    'high': 3.94,
    'auto': 1.0,
    '': 1.0,
}


def _quality_multiplier(quality: Any) -> float:
    key = str(quality or '').strip().lower()
    return _QUALITY_MULTIPLIER.get(key, 1.0)


def _image_output_tokens(size: Any, count: int, quality: Any = None) -> int:
    if count <= 0:
        return 0
    key = str(size or '').strip().lower()
    if key in _KNOWN_SIZE_TOKENS:
        base = _KNOWN_SIZE_TOKENS[key]
    else:
        base = _DEFAULT_IMAGE_TOKENS
        try:
            w_str, h_str = key.split('x', 1)
            w, h = int(w_str), int(h_str)
            if w > 0 and h > 0:
                base = max(1, round(w * h / 992))
        except (ValueError, AttributeError):
            pass
    return max(1, int(round(base * _quality_multiplier(quality)))) * count


def _build_usage(prompt: str, model: str, size: Any, image_count: int, quality: Any = None) -> dict[str, Any]:
    input_tokens = count_text_tokens(prompt, model) if prompt else 0
    image_output_tokens = _image_output_tokens(size, image_count, quality)
    return {
        'input_tokens': input_tokens,
        'output_tokens': image_output_tokens,
        'total_tokens': input_tokens + image_output_tokens,
        'input_tokens_details': {'text_tokens': input_tokens, 'image_tokens': 0, 'cached_tokens': 0},
        'output_tokens_details': {'image_tokens': image_output_tokens},
    }


def _stream_image_chunks_with_usage(
        outputs: Iterator[Any], prompt: str, model: str, size: Any, quality: Any,
) -> Iterator[dict[str, Any]]:
    image_count = 0
    for output in outputs:
        chunk = output.to_chunk()
        if getattr(output, 'kind', '') == 'result':
            image_count += len(output.data or [])
        yield chunk
    yield {
        'object': 'image.generation.completed',
        'model': model,
        'data': [],
        'usage': _build_usage(prompt, model, size, image_count, quality),
    }


def handle(body: dict[str, Any]) -> dict[str, Any] | Iterator[dict[str, Any]]:
    prompt = str(body.get('prompt') or '')
    images = body.get('images') or []
    model = str(body.get('model') or 'gpt-image-2')
    n = int(body.get('n') or 1)
    size = body.get('size')
    quality = body.get('quality')
    response_format = str(body.get('response_format') or 'b64_json')
    base_url = str(body.get('base_url') or '') or None
    encoded_images = encode_images(images)
    if not encoded_images:
        raise ImageGenerationError('image is required')
    outputs = stream_image_outputs_with_pool(ConversationRequest(
        prompt=prompt,
        model=model,
        n=n,
        size=size,
        response_format=response_format,
        base_url=base_url,
        images=encoded_images,
        message_as_error=True,
    ))
    if body.get('stream'):
        return _stream_image_chunks_with_usage(outputs, prompt, model, size, quality)

    result = collect_image_outputs(outputs)
    image_count = len(result.get('data') or [])
    result['usage'] = _build_usage(prompt, model, size, image_count, quality)
    return result
