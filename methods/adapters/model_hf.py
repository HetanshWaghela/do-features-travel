"""Hook and tokenize with a caller-supplied transformer and tokenizer."""

import torch

from .base import BatchTokens, ForwardResult, ModelAdapter


def _move_output(
    tensor: torch.Tensor | None, output_device: str | torch.device | None
) -> torch.Tensor | None:
    if tensor is None:
        return None
    tensor = tensor.detach()
    if output_device is None:
        return tensor
    return tensor.to(output_device)


class HFModelAdapter(ModelAdapter):
    def __init__(self, model, tokenizer, model_name: str):
        """Use an already placed model and a right-padded tokenizer."""
        if tokenizer.pad_token_id is None or tokenizer.padding_side != "right":
            raise ValueError("Supply a tokenizer configured for right padding")
        self._model_name = model_name
        self.model = model.eval()
        self.tokenizer = tokenizer
        self._device = next(model.parameters()).device
        self._backbone, self._layers = self._resolve_backbone()

    def _resolve_backbone(self):
        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            return self.model.model, self.model.model.layers
        if hasattr(self.model, "transformer") and hasattr(self.model.transformer, "h"):
            return self.model.transformer, self.model.transformer.h
        if hasattr(self.model, "gpt_neox") and hasattr(self.model.gpt_neox, "layers"):
            return self.model.gpt_neox, self.model.gpt_neox.layers
        raise AttributeError(
            f"Unsupported transformer layout for {self._model_name}: unable to locate decoder layers."
        )

    def tokenize(
        self, texts: list[str], return_offsets: bool = False, max_length: int = 128
    ) -> BatchTokens:
        kwargs = dict(
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        if return_offsets:
            kwargs["return_offsets_mapping"] = True

        enc = self.tokenizer(texts, **kwargs)

        offset_mapping = None
        if "offset_mapping" in enc:
            om = enc["offset_mapping"]  # [B, T, 2] tensor
            offset_mapping = [[(int(s), int(e)) for s, e in seq] for seq in om]

        return BatchTokens(
            input_ids=enc["input_ids"].to(self._device),
            attention_mask=enc["attention_mask"].to(self._device),
            offset_mapping=offset_mapping,
        )

    def _run_backbone(self, tokens: BatchTokens):
        try:
            return self._backbone(
                input_ids=tokens.input_ids,
                attention_mask=tokens.attention_mask,
                use_cache=False,
            )
        except TypeError:
            return self.model(
                tokens.input_ids,
                attention_mask=tokens.attention_mask,
                use_cache=False,
            )

    def get_mlp_down_module(self, layer: int):
        """Return the MLP down-projection submodule for a layer.

        Its input is the post-activation MLP hidden state (d_mlp), i.e. the
        TransformerLens ``blocks.{L}.mlp.hook_post`` tensor. Handles gated MLPs
        (Llama/Gemma: ``mlp.down_proj``) and GPT-2 style (``mlp.c_proj``).
        """
        mlp = self._layers[layer].mlp
        for attr in ("down_proj", "c_proj"):
            if hasattr(mlp, attr):
                return getattr(mlp, attr)
        raise AttributeError(
            f"Unable to locate MLP down-projection for layer {layer} of {self._model_name}"
        )

    def forward(
        self,
        tokens: BatchTokens,
        capture_layer: int,
        capture_logits: bool = True,
        output_device: str | torch.device | None = "cpu",
        capture_mlp_post: bool = False,
    ) -> ForwardResult:
        if capture_layer < 0 or capture_layer >= self.num_layers():
            raise ValueError(
                f"capture_layer={capture_layer} out of bounds for {self.num_layers()} layers"
            )

        captured = {}

        if capture_mlp_post:
            # Capture the input to the MLP down-projection (post-activation hidden,
            # d_mlp) via a forward pre-hook, this is where SNMF factors live.
            def hook_fn(module, args, kwargs=None):
                captured["h"] = args[0].detach()

            hook = self.get_mlp_down_module(capture_layer).register_forward_pre_hook(hook_fn)
        else:

            def hook_fn(module, _input, output):
                out = output[0] if isinstance(output, tuple) else output
                captured["h"] = out.detach()

            hook = self._layers[capture_layer].register_forward_hook(hook_fn)

        try:
            with torch.inference_mode():
                if capture_logits:
                    out = self.model(
                        tokens.input_ids,
                        attention_mask=tokens.attention_mask,
                        use_cache=False,
                    )
                else:
                    out = self._run_backbone(tokens)

            if "h" not in captured:
                raise RuntimeError(f"Failed to capture hidden states at layer {capture_layer}")

            return ForwardResult(
                hidden_states=_move_output(captured["h"], output_device),
                logits=_move_output(getattr(out, "logits", None), output_device),
            )
        finally:
            hook.remove()

    def num_layers(self) -> int:
        return len(self._layers)

    def d_model(self) -> int:
        return self.model.config.hidden_size

    def model_name(self) -> str:
        return self._model_name

    def get_layer_module(self, layer: int):
        """Get the nn.Module for a specific transformer layer."""
        return self._layers[layer]
