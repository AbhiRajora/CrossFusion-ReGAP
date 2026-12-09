"""Neural architecture definitions for CrossFusion-ReGAP, Failure-Aware APR, and PPO."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForSeq2SeqLM
from transformers.modeling_outputs import BaseModelOutput


class FusionMixin:
    """Cross-attention hunk-to-context fusion, ReGAP pooling, and decoder memory construction."""

    def regap(self, hidden: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Residual Gated Attention Pooling (ReGAP) with PAD masking."""
        scores = self.att_vector(hidden).squeeze(-1)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1)
        attn_vec = torch.bmm(weights.unsqueeze(1), hidden).squeeze(1)

        if mask is None:
            mean_vec = hidden.mean(dim=1)
        else:
            m = mask.unsqueeze(-1).to(hidden.dtype)
            mean_vec = (hidden * m).sum(dim=1) / m.sum(dim=1).clamp(min=1)

        gate = torch.sigmoid(self.gate_layer(torch.cat([attn_vec, mean_vec], dim=-1)))
        return gate * attn_vec + (1.0 - gate) * mean_vec

    def encode_fused(
        self,
        buggy_input_ids: torch.Tensor,
        buggy_attention_mask: torch.Tensor,
        hunk_input_ids: torch.Tensor,
        hunk_attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Encode full function and repair hunk, then fuse via multi-head cross-attention."""
        h_ctx = self.encoder(
            input_ids=buggy_input_ids,
            attention_mask=buggy_attention_mask,
        ).last_hidden_state
        self._H_ctx = h_ctx
        h_hunk = self.encoder(
            input_ids=hunk_input_ids,
            attention_mask=hunk_attention_mask,
        ).last_hidden_state
        fused, _ = self.cross_attn(
            query=h_hunk,
            key=h_ctx,
            value=h_ctx,
            key_padding_mask=(buggy_attention_mask == 0),
            need_weights=False,
        )
        return F.layer_norm(h_hunk + fused, (self.d_model,))

    def _memory(
        self,
        h_fuse: torch.Tensor,
        buggy_attention_mask: torch.Tensor,
        hunk_attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Concatenate fused hunk states and raw context states as decoder memory."""
        mem = torch.cat([h_fuse, self._H_ctx], dim=1)
        mask = torch.cat([hunk_attention_mask, buggy_attention_mask], dim=1)
        return mem, mask

    def encode_memory(self, **inputs):
        """Return (H_fuse, decoder_memory, decoder_attention_mask)."""
        h_fuse = self.encode_fused(**inputs)
        mem, mask = self._memory(
            h_fuse,
            inputs["buggy_attention_mask"],
            inputs["hunk_attention_mask"],
        )
        return h_fuse, mem, mask


class CrossFusionReGAPAPR(FusionMixin, nn.Module):
    """CodeT5+ encoder-decoder with cross-attention fusion, ReGAP pooling, and edit-type head."""

    uses_failure = False

    def __init__(
        self,
        model_name: str = "Salesforce/codet5p-770m",
        num_labels: int = 4,
        lambda_gen: float = 0.7,
        num_heads: int = 16,
    ):
        super().__init__()
        self.backbone = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        self.encoder = self.backbone.encoder
        self.config = self.backbone.config
        self.d_model = self.config.d_model
        self.cross_attn = nn.MultiheadAttention(self.d_model, num_heads, batch_first=True)
        self.att_vector = nn.Linear(self.d_model, 1)
        self.gate_layer = nn.Linear(2 * self.d_model, self.d_model)
        self.cls_head = nn.Linear(self.d_model, num_labels)
        self.lambda_gen = lambda_gen
        self.lambda_cls = 1.0 - lambda_gen
        self.register_buffer("cls_weights", torch.ones(num_labels), persistent=False)
        self.pad_token_id = self.config.pad_token_id
        self._H_ctx = None

    def set_class_weights(self, weights) -> None:
        self.cls_weights = torch.as_tensor(
            weights, dtype=torch.float, device=self.cls_weights.device
        )

    def forward(
        self,
        buggy_input_ids: torch.Tensor,
        buggy_attention_mask: torch.Tensor,
        hunk_input_ids: torch.Tensor,
        hunk_attention_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
        cls_labels: torch.Tensor | None = None,
        **extra,
    ):
        h_fuse = self.encode_fused(
            buggy_input_ids,
            buggy_attention_mask,
            hunk_input_ids,
            hunk_attention_mask,
            **extra,
        )
        cls_logits = self.cls_head(self.regap(h_fuse, hunk_attention_mask))

        loss_gen = loss_cls = gen_out = None
        if labels is not None:
            lab = labels.clone()
            lab[lab == self.pad_token_id] = -100
            mem, mem_mask = self._memory(h_fuse, buggy_attention_mask, hunk_attention_mask)
            gen_out = self.backbone(
                encoder_outputs=BaseModelOutput(last_hidden_state=mem),
                attention_mask=mem_mask,
                labels=lab,
                return_dict=True,
            )
            loss_gen = gen_out.loss

        if cls_labels is not None:
            loss_cls = F.cross_entropy(
                cls_logits,
                cls_labels,
                weight=self.cls_weights.to(cls_logits.dtype),
            )

        if loss_gen is not None and loss_cls is not None:
            loss = self.lambda_gen * loss_gen + self.lambda_cls * loss_cls
        else:
            loss = loss_gen if loss_gen is not None else loss_cls

        return {
            "loss": loss,
            "gen_loss": loss_gen,
            "cls_loss": loss_cls,
            "cls_logits": cls_logits,
            "gen_outputs": gen_out,
        }

    @torch.no_grad()
    def generate_patch(
        self,
        buggy_input_ids: torch.Tensor,
        buggy_attention_mask: torch.Tensor,
        hunk_input_ids: torch.Tensor,
        hunk_attention_mask: torch.Tensor,
        num_beams: int = 4,
        max_length: int = 1024,
        n_best: int = 1,
        no_repeat_ngram_size: int = 0,
        **extra,
    ):
        h_fuse = self.encode_fused(
            buggy_input_ids,
            buggy_attention_mask,
            hunk_input_ids,
            hunk_attention_mask,
            **extra,
        )
        mem, mem_mask = self._memory(h_fuse, buggy_attention_mask, hunk_attention_mask)
        return self.backbone.generate(
            encoder_outputs=BaseModelOutput(last_hidden_state=mem),
            attention_mask=mem_mask,
            max_length=max_length,
            num_beams=max(num_beams, n_best),
            num_return_sequences=n_best,
            early_stopping=True,
            no_repeat_ngram_size=no_repeat_ngram_size,
        )


class FailureAwareCrossFusionAPR(CrossFusionReGAPAPR):
    """CrossFusion-ReGAP extended with a zero-gated cross-attention failure-signal branch."""

    uses_failure = True

    def __init__(
        self,
        model_name: str = "Salesforce/codet5p-770m",
        num_labels: int = 4,
        lambda_gen: float = 0.7,
        num_heads: int = 8,
    ):
        super().__init__(model_name, num_labels, lambda_gen, num_heads)
        self.cross_attn_fail = nn.MultiheadAttention(self.d_model, num_heads, batch_first=True)
        self.fail_gate = nn.Parameter(torch.zeros(1))

    def encode_fused(
        self,
        buggy_input_ids: torch.Tensor,
        buggy_attention_mask: torch.Tensor,
        hunk_input_ids: torch.Tensor,
        hunk_attention_mask: torch.Tensor,
        failure_input_ids: torch.Tensor,
        failure_attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        h_base = super().encode_fused(
            buggy_input_ids,
            buggy_attention_mask,
            hunk_input_ids,
            hunk_attention_mask,
        )
        h_fail = self.encoder(
            input_ids=failure_input_ids,
            attention_mask=failure_attention_mask,
        ).last_hidden_state
        fail_ctx, _ = self.cross_attn_fail(
            query=h_base,
            key=h_fail,
            value=h_fail,
            key_padding_mask=(failure_attention_mask == 0),
            need_weights=False,
        )
        return F.layer_norm(h_base + self.fail_gate * fail_ctx, (self.d_model,))


class PPOActorCriticAPR(FailureAwareCrossFusionAPR):
    """Actor-critic extension adding a ReGAP-pooled scalar value head V(s) for PPO."""

    def __init__(
        self,
        model_name: str = "Salesforce/codet5p-770m",
        num_labels: int = 4,
        lambda_gen: float = 0.7,
    ):
        super().__init__(model_name, num_labels, lambda_gen)
        self.value_head = nn.Sequential(
            nn.Linear(self.d_model, self.d_model // 2),
            nn.Tanh(),
            nn.Linear(self.d_model // 2, 1),
        )

    def get_value(
        self,
        buggy_input_ids: torch.Tensor,
        buggy_attention_mask: torch.Tensor,
        hunk_input_ids: torch.Tensor,
        hunk_attention_mask: torch.Tensor,
        **extra,
    ) -> torch.Tensor:
        h_fuse = self.encode_fused(
            buggy_input_ids,
            buggy_attention_mask,
            hunk_input_ids,
            hunk_attention_mask,
            **extra,
        )
        pooled = self.regap(h_fuse, hunk_attention_mask)
        return self.value_head(pooled).squeeze(-1)
