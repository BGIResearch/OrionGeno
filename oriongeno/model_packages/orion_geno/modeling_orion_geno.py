import math
import logging
from dataclasses import dataclass
from functools import partial
from typing import Optional, Tuple, Union

import torch
from torch import nn
from transformers import PreTrainedModel
from transformers.utils import ModelOutput
from ...gene_tracks import configured_gene_tracks, select_gene_tracks, track_module_name

from .configuration_orion_geno import OrionGenoConfig, validate_hite_repeat_settings
from .sequence_pyramid import (
    SequencePyramidDecoder,
    SequencePyramidEncoder,
    encode_tokens_as_one_hot,
)
from .species_conditioning import prepare_frozen_species_embedding


logger = logging.getLogger(__name__)

try:
    from mamba_ssm.modules.block import Block
    from mamba_ssm.modules.mamba2 import Mamba2
    from mamba_ssm.modules.mamba2_simple import Mamba2Simple
    from mamba_ssm.modules.mamba_simple import Mamba
    from mamba_ssm.modules.mha import MHA
    from mamba_ssm.modules.mlp import GatedMLP
except ImportError as import_error:
    Block = None
    Mamba2 = None
    Mamba2Simple = None
    Mamba = None
    MHA = None
    GatedMLP = None
    _MAMBA_SSM_IMPORT_ERROR = import_error
else:
    _MAMBA_SSM_IMPORT_ERROR = None

try:
    from mamba_ssm.ops.triton.layer_norm import RMSNorm, layer_norm_fn, rms_norm_fn
except ImportError:
    RMSNorm = None
    layer_norm_fn = None
    rms_norm_fn = None


@dataclass
class OrionGenoOutput(ModelOutput):
    logits: Optional[Tuple[torch.Tensor, ...]] = None
    gene_logits: Optional[torch.Tensor] = None
    gene_logits2: Optional[torch.Tensor] = None
    gene_track_logits: Optional[dict] = None
    repeat_logits: Optional[torch.Tensor] = None
    hidden_states: Optional[torch.Tensor] = None


def _require_mamba_ssm_dependencies() -> None:
    if all(
        dependency is not None
        for dependency in (Block, Mamba2, Mamba2Simple, Mamba, MHA, GatedMLP)
    ):
        return
    raise ImportError(
        "OrionGeno's sequence backbone requires the `mamba_ssm` "
        "package. Install a compatible `mamba_ssm` build before training or "
        "loading OrionGeno checkpoints."
    ) from _MAMBA_SSM_IMPORT_ERROR


def _resolve_state_space_layer(ssm_layer_name: str):
    _require_mamba_ssm_dependencies()
    if ssm_layer_name == "Mamba2":
        return Mamba2
    if ssm_layer_name == "Mamba2Simple":
        return Mamba2Simple
    if ssm_layer_name == "Mamba1":
        return Mamba
    raise ValueError(
        f"Unsupported sequence state-space layer: {ssm_layer_name}. "
        "Expected one of Mamba1, Mamba2, or Mamba2Simple."
    )


class DirectionalSequenceMixer(nn.Module):
    def __init__(
        self,
        d_model: int,
        ssm_layer_type: str = "Mamba2",
        bidirectional: bool = True,
        bidirectional_strategy: Optional[str] = "add",
        bidirectional_weight_tie: bool = True,
        **mamba_kwargs,
    ):
        super().__init__()
        _require_mamba_ssm_dependencies()

        if bidirectional and bidirectional_strategy is None:
            bidirectional_strategy = "add"
        if bidirectional and bidirectional_strategy not in ("add", "ew_multiply"):
            raise NotImplementedError(
                f"Unsupported bidirectional strategy: {bidirectional_strategy}"
            )

        self.bidirectional = bidirectional
        self.bidirectional_strategy = bidirectional_strategy
        self.ssm_layer_type = _resolve_state_space_layer(ssm_layer_type)
        self.mamba_fwd = self.ssm_layer_type(d_model=d_model, **mamba_kwargs)
        if bidirectional:
            self.mamba_rev = self.ssm_layer_type(d_model=d_model, **mamba_kwargs)
            if bidirectional_weight_tie:
                self.mamba_rev.in_proj.weight = self.mamba_fwd.in_proj.weight
                self.mamba_rev.in_proj.bias = self.mamba_fwd.in_proj.bias
                self.mamba_rev.out_proj.weight = self.mamba_fwd.out_proj.weight
                self.mamba_rev.out_proj.bias = self.mamba_fwd.out_proj.bias
        else:
            self.mamba_rev = None

    def forward(self, hidden_states, inference_params=None):
        output = self.mamba_fwd(hidden_states, inference_params=inference_params)
        if self.bidirectional:
            reverse_output = self.mamba_rev(
                hidden_states.flip(dims=(1,)),
                inference_params=inference_params,
            ).flip(dims=(1,))
            if self.bidirectional_strategy == "add":
                output = output + reverse_output
            elif self.bidirectional_strategy == "ew_multiply":
                output = output * reverse_output
            else:
                raise NotImplementedError(
                    f"Unsupported bidirectional strategy: {self.bidirectional_strategy}"
                )
        return output


def build_sequence_mixer_block(
    d_model: int,
    d_intermediate: int,
    ssm_cfg=None,
    attn_layer_idx=None,
    attn_cfg=None,
    attention_type: str = "flash_attention_2",
    norm_epsilon: float = 1e-5,
    rms_norm: bool = False,
    residual_in_fp32: bool = False,
    fused_add_norm: bool = False,
    layer_idx: Optional[int] = None,
    bidirectional: bool = False,
    bidirectional_strategy: str = "add",
    bidirectional_weight_tie: bool = True,
    device=None,
    dtype=None,
):
    _require_mamba_ssm_dependencies()
    if rms_norm and RMSNorm is None:
        raise ImportError(
            "OrionGeno is configured with rms_norm=True, but mamba_ssm's RMSNorm "
            "implementation is unavailable in the current environment."
        )
    ssm_cfg = dict(ssm_cfg or {})
    attn_layer_idx = list(attn_layer_idx or [])
    attn_cfg = dict(attn_cfg or {})
    factory_kwargs = {"device": device, "dtype": dtype}

    if layer_idx not in attn_layer_idx:
        ssm_layer_name = ssm_cfg.pop("layer", "Mamba1")
        if bidirectional:
            mixer_cls = partial(
                DirectionalSequenceMixer,
                ssm_layer_type=ssm_layer_name,
                layer_idx=layer_idx,
                bidirectional=bidirectional,
                bidirectional_strategy=bidirectional_strategy,
                bidirectional_weight_tie=bidirectional_weight_tie,
                **ssm_cfg,
                **factory_kwargs,
            )
        else:
            mixer_cls = partial(
                _resolve_state_space_layer(ssm_layer_name),
                layer_idx=layer_idx,
                **ssm_cfg,
                **factory_kwargs,
            )
    else:
        if attention_type != "flash_attention_2":
            raise NotImplementedError(
                "Only flash_attention_2 attention blocks are supported."
            )
        mixer_cls = partial(MHA, layer_idx=layer_idx, **attn_cfg, **factory_kwargs)

    norm_cls = partial(
        nn.LayerNorm if not rms_norm else RMSNorm,
        eps=norm_epsilon,
        **factory_kwargs,
    )
    if d_intermediate == 0:
        mlp_cls = nn.Identity
    else:
        mlp_cls = partial(
            GatedMLP,
            hidden_features=d_intermediate,
            out_features=d_model,
            **factory_kwargs,
        )

    block = Block(
        d_model,
        mixer_cls,
        mlp_cls,
        norm_cls=norm_cls,
        fused_add_norm=fused_add_norm,
        residual_in_fp32=residual_in_fp32,
    )
    block.layer_idx = layer_idx
    return block


class OrionSequenceModel(nn.Module):
    def __init__(self, config: OrionGenoConfig, device=None, dtype=None):
        super().__init__()
        _require_mamba_ssm_dependencies()
        if config.rms_norm and RMSNorm is None:
            raise ImportError(
                "OrionGeno is configured with rms_norm=True, but mamba_ssm's RMSNorm "
                "implementation is unavailable in the current environment."
            )

        factory_kwargs = {"device": device, "dtype": dtype}
        self.fused_add_norm = config.fused_add_norm
        self.residual_in_fp32 = config.residual_in_fp32
        if self.fused_add_norm and (layer_norm_fn is None or rms_norm_fn is None):
            raise ImportError("Failed to import Triton LayerNorm / RMSNorm kernels")

        self.layers = nn.ModuleList(
            [
                build_sequence_mixer_block(
                    config.d_model,
                    d_intermediate=config.d_intermediate,
                    ssm_cfg=config.ssm_cfg,
                    attn_layer_idx=config.attn_layer_idx,
                    attn_cfg=config.attn_cfg,
                    attention_type=getattr(
                        config,
                        "attention_type",
                        "flash_attention_2",
                    ),
                    norm_epsilon=config.norm_epsilon,
                    rms_norm=config.rms_norm,
                    residual_in_fp32=config.residual_in_fp32,
                    fused_add_norm=config.fused_add_norm,
                    layer_idx=layer_index,
                    bidirectional=config.bidirectional,
                    bidirectional_strategy=config.bidirectional_strategy,
                    bidirectional_weight_tie=config.bidirectional_weight_tie,
                    **factory_kwargs,
                )
                for layer_index in range(config.n_layer)
            ]
        )
        self.output_norm = (nn.LayerNorm if not config.rms_norm else RMSNorm)(
            config.d_model,
            eps=config.norm_epsilon,
            **factory_kwargs,
        )

    def forward(
        self,
        input_embeddings: torch.Tensor,
        output_hidden_states: bool = False,
        inference_params=None,
        **mixer_kwargs,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        all_hidden_states = []
        residual, hidden_states = None, input_embeddings
        for layer in self.layers:
            if output_hidden_states:
                all_hidden_states.append(hidden_states)
            hidden_states, residual = layer(
                hidden_states,
                residual,
                inference_params=inference_params,
                **mixer_kwargs,
            )

        if not self.fused_add_norm:
            residual = (hidden_states + residual) if residual is not None else hidden_states
            hidden_states = self.output_norm(
                residual.to(dtype=self.output_norm.weight.dtype)
            )
        else:
            uses_rms_norm = RMSNorm is not None and isinstance(self.output_norm, RMSNorm)
            fused_add_norm_function = (
                rms_norm_fn if uses_rms_norm else layer_norm_fn
            )
            hidden_states = fused_add_norm_function(
                hidden_states,
                self.output_norm.weight,
                getattr(self.output_norm, "bias", None),
                eps=self.output_norm.eps,
                residual=residual,
                prenorm=False,
                residual_in_fp32=self.residual_in_fp32,
            )

        if output_hidden_states:
            all_hidden_states.append(hidden_states)
        return hidden_states, all_hidden_states


class OrionGenoBackbone(nn.Module):
    def __init__(self, config: OrionGenoConfig):
        super().__init__()
        settings = getattr(config, "settings", {})
        self.use_decoder_skip_connection = bool(
            settings.get("use_decoder_skip_connection", False)
        )
        self.encoder = SequencePyramidEncoder(config)
        self.sequence_model = OrionSequenceModel(config)
        self.decoder = SequencePyramidDecoder(config)
        self.gene_tracks = configured_gene_tracks(settings)
        self.decoder2 = None
        for index in range(1, len(self.gene_tracks)):
            setattr(self, track_module_name('decoder', index), SequencePyramidDecoder(config))

    def forward(
        self,
        sequence_features: torch.Tensor,
        species_embedding: Optional[torch.Tensor] = None,
        species_group_ids: Optional[torch.Tensor] = None,
        output_hidden_states: bool = False,
        gene_track=None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        del species_group_ids
        encoded_features, skip_connections = self.encoder(
            sequence_features,
            species_embedding=species_embedding,
        )
        sequence_features, all_hidden_states = self.sequence_model(
            encoded_features,
            output_hidden_states=output_hidden_states,
        )
        def decode(decoder):
            features = decoder(sequence_features, skip_connections, species_embedding=species_embedding)
            if self.use_decoder_skip_connection:
                if features.shape != encoded_features.shape:
                    raise ValueError("Decoder skip connection requires equal feature shapes.")
                features = features + encoded_features
            return features

        selected = select_gene_tracks(gene_track or self.gene_tracks[0], self.gene_tracks)
        features = [decode(getattr(self, track_module_name('decoder', self.gene_tracks.index(track))))
                    for track in selected]
        return features[0], all_hidden_states, *features[1:]


class OrionGenoPreTrainedModel(PreTrainedModel):
    config_class = OrionGenoConfig
    base_model_prefix = "backbone"
    supports_gradient_checkpointing = False

    def __init__(self, config: OrionGenoConfig, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        if config.vocab_size % config.pad_vocab_size_multiple != 0:
            config.vocab_size += config.pad_vocab_size_multiple - (
                config.vocab_size % config.pad_vocab_size_multiple
            )
        config_dtype = getattr(config, "dtype", None)
        self.model_dtype = (
            getattr(torch, config_dtype)
            if isinstance(config_dtype, str)
            else config_dtype
        )
        if self.model_dtype is None:
            self.model_dtype = torch.float32

    def _init_weights(self, module, initializer_range: float = 0.02, **kwargs):
        del kwargs
        initializer_config = (
            self.config.initializer_cfg if self.config.initializer_cfg is not None else {}
        )
        rescale_prenorm_residual = initializer_config.get(
            "rescale_prenorm_residual",
            True,
        )
        initializer_range = initializer_config.get(
            "initializer_range",
            initializer_range,
        )
        n_residuals_per_layer = initializer_config.get("n_residuals_per_layer", 1)

        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.01)
            if module.bias is not None and not getattr(module.bias, "_no_reinit", False):
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=initializer_range)
        elif isinstance(module, (nn.Conv1d, nn.ConvTranspose1d)):
            module.weight.data.normal_(mean=0.0, std=initializer_range)
            if module.bias is not None:
                module.bias.data.zero_()

        if rescale_prenorm_residual:
            for name, parameter in module.named_parameters():
                if name in ("out_proj.weight", "fc2.weight"):
                    nn.init.kaiming_uniform_(parameter, a=math.sqrt(5))
                    with torch.no_grad():
                        parameter /= math.sqrt(
                            n_residuals_per_layer * self.config.n_layer
                        )

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str, *model_args, **kwargs):
        return_tuple = kwargs.pop("output_loading_info", False)
        model, loading_info = super().from_pretrained(
            pretrained_model_name_or_path,
            *model_args,
            output_loading_info=True,
            **kwargs,
        )
        ignored_auxiliary = sorted(
            key for key in loading_info.get("unexpected_keys", ())
            if key.startswith(("boundary_classifier.", "junction_classifier.", "splice_usage_classifier."))
        )
        if ignored_auxiliary:
            logger.info(
                "Ignoring training-only checkpoint classifiers for inference: %s",
                ", ".join(ignored_auxiliary),
            )
        if hasattr(model, "default_output_heads"):
            classifiers = {f"{name}_classifier" for name in model.default_output_heads}
            required = {f"{classifier}.{suffix}" for classifier in classifiers
                        for suffix in ("weight", "bias")}
            if 'gene' in model.default_output_heads:
                required.update(key for key in model.state_dict()
                                if key.startswith(('backbone.decoder', 'gene_classifier')))
            missing = set(loading_info.get("missing_keys", ()))
            mismatched = {
                item if isinstance(item, str) else item[0]
                for item in loading_info.get("mismatched_keys", ())
            }
            unavailable = sorted(required.intersection(missing | mismatched))
            if unavailable:
                raise ValueError(
                    f"Checkpoint cannot supply the requested {model.default_output_heads!r} heads: "
                    f"missing or mismatched weights {unavailable}. "
                    "Inference requires saved weights for the requested classifier; "
                    "randomly initialized heads are not supported."
                )
        model._restore_weight_tying()
        if return_tuple:
            return model, loading_info
        return model

    def _restore_weight_tying(self) -> None:
        backbone = getattr(self, "backbone", None)
        sequence_model = getattr(backbone, "sequence_model", None)
        if sequence_model is None:
            return
        for layer in sequence_model.layers:
            mixer = getattr(layer, "mixer", None)
            if hasattr(mixer, "mamba_rev") and mixer.mamba_rev is not None:
                mixer.mamba_rev.in_proj.weight = mixer.mamba_fwd.in_proj.weight
                mixer.mamba_rev.in_proj.bias = mixer.mamba_fwd.in_proj.bias
                mixer.mamba_rev.out_proj.weight = mixer.mamba_fwd.out_proj.weight
                mixer.mamba_rev.out_proj.bias = mixer.mamba_fwd.out_proj.bias


class OrionGenoForJointLabeling(OrionGenoPreTrainedModel):
    def __init__(self, config: OrionGenoConfig):
        super().__init__(config)
        settings = getattr(config, "settings", {})
        input_channels = settings.get("input_channels", 5)
        decoder_channel_sizes = settings.get(
            "decoder_channel_sizes",
            [768, 768, 640, 512, 384],
        )
        decoder_output_channels = decoder_channel_sizes[-1]

        self.input_channels = input_channels
        self.gene_label_count = int(settings.get("gene_label_count", 20))
        self.repeat_label_count = int(settings.get("repeat_label_count", 2))
        self.hite_repeat_label_count = int(settings.get("hite_repeat_label_count", 13))
        self.active_repeat_head = settings.get("active_repeat_head", "repeat")
        if self.active_repeat_head not in {"repeat", "hite_repeat"}:
            raise ValueError("active_repeat_head must be repeat or hite_repeat.")
        if self.gene_label_count != 20:
            raise ValueError("The gene classifier must have exactly 20 labels.")
        if self.repeat_label_count != 2:
            raise ValueError("The repeat classifier must have exactly 2 binary labels.")
        requested_heads = settings.get("inference_output_heads")
        if requested_heads is None:
            # Direct construction keeps all three current inference classifiers.
            # Omit an unused HiTE classifier when its channel metadata differs.
            requested_heads = ("gene", "repeat", "hite_repeat")
            if self.hite_repeat_label_count != 13 and self.active_repeat_head != "hite_repeat":
                requested_heads = ("gene", "repeat")
        if (not isinstance(requested_heads, (tuple, list)) or not requested_heads
                or any(not isinstance(name, str) for name in requested_heads)
                or len(set(requested_heads)) != len(requested_heads)
                or any(name not in {"gene", "repeat", "hite_repeat"} for name in requested_heads)):
            raise ValueError("inference_output_heads must contain unique gene, repeat, or hite_repeat names.")
        self.inference_output_heads = tuple(requested_heads)
        if "hite_repeat" in requested_heads:
            if self.hite_repeat_label_count != 13:
                raise ValueError("The hite_repeat classifier must have exactly 13 multilabel channels.")
            if self.active_repeat_head == "hite_repeat" or settings.get("inference_output_heads") is not None:
                validate_hite_repeat_settings(settings)
        self.default_output_heads = tuple(
            name for name in ("gene", self.active_repeat_head) if name in requested_heads
        )
        if not self.default_output_heads:
            raise ValueError("inference_output_heads must include gene or the active repeat classifier.")
        self.active_repeat_label_count = (
            self.hite_repeat_label_count if self.active_repeat_head == "hite_repeat"
            else self.repeat_label_count
        )
        self.backbone = OrionGenoBackbone(config)
        self.gene_tracks = configured_gene_tracks(settings)
        self.gene_classifier2 = (
            nn.Linear(decoder_output_channels, self.gene_label_count)
            if len(self.gene_tracks) > 1 and "gene" in requested_heads else None
        )
        if 'gene' in requested_heads:
            for index in range(2, len(self.gene_tracks)):
                setattr(self, track_module_name('gene_classifier', index),
                        nn.Linear(decoder_output_channels, self.gene_label_count))
        for head, width in (("gene", self.gene_label_count), ("repeat", self.repeat_label_count),
                            ("hite_repeat", self.hite_repeat_label_count)):
            if head in requested_heads:
                setattr(self, f"{head}_classifier", nn.Linear(decoder_output_channels, width))
        self.post_init()
        self._restore_weight_tying()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        species_embedding: Optional[torch.Tensor] = None,
        species_group_ids: Optional[torch.Tensor] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        output_heads: Optional[Tuple[str, ...]] = None,
        gene_track: Optional[str] = None,
        gene_tracks=None,
    ) -> Union[Tuple[torch.Tensor, ...], OrionGenoOutput]:
        del attention_mask

        output_heads = self.default_output_heads if output_heads is None else tuple(output_heads)
        if (not output_heads or len(set(output_heads)) != len(output_heads)
                or any(name not in self.inference_output_heads for name in output_heads)):
            raise ValueError("Requested output_heads must be unique, nonempty, and constructed for inference.")
        repeat_heads = [name for name in output_heads if name in {"repeat", "hite_repeat"}]
        if len(repeat_heads) > 1:
            raise ValueError("Select only one repeat output: repeat or hite_repeat.")

        return_dict = (
            self.config.use_return_dict if return_dict is None else return_dict
        )
        output_hidden_states = (
            self.config.output_hidden_states
            if output_hidden_states is None
            else output_hidden_states
        )
        species_embedding = prepare_frozen_species_embedding(species_embedding)
        del species_group_ids

        sequence_features = encode_tokens_as_one_hot(
            input_ids,
            vocab_size=self.config.vocab_size,
            output_size=self.input_channels,
            pad_id=self.config.pad_token_id,
            mask_id=getattr(self.config, "mask_token_id", 10),
            dtype=next(self.parameters()).dtype,
        )

        if gene_track is not None and gene_tracks is not None:
            raise ValueError('Use gene_tracks or the legacy gene_track argument, not both.')
        selected = select_gene_tracks(gene_tracks if gene_tracks is not None else gene_track, self.gene_tracks)
        primary = self.gene_tracks[0]
        decoded_tracks = list(selected) if 'gene' in output_heads else [primary]
        if repeat_heads and primary not in decoded_tracks:
            decoded_tracks.append(primary)
        selection = ('both' if decoded_tracks == ['anno1', 'anno2'] and self.gene_tracks == decoded_tracks
                     else ','.join(decoded_tracks))
        backbone_outputs = self.backbone(
            sequence_features,
            species_embedding=species_embedding,
            output_hidden_states=output_hidden_states,
            **({'gene_track': selection} if decoded_tracks != [primary] else {}),
        )
        decoder_features, all_hidden_states = backbone_outputs[:2]
        features = dict(zip(decoded_tracks, [decoder_features, *backbone_outputs[2:]]))
        track_logits = {track: getattr(self, track_module_name('gene_classifier', self.gene_tracks.index(track)))(features[track])
                        for track in selected} if 'gene' in output_heads else {}
        gene_logits = next(iter(track_logits.values()), None)
        gene_logits2 = list(track_logits.values())[1] if len(track_logits) > 1 else None
        repeat_logits = (getattr(self, f"{repeat_heads[0]}_classifier")(features[primary])
                         if repeat_heads else None)

        if not return_dict:
            return (
                gene_logits,
                repeat_logits,
                decoder_features,
                all_hidden_states,
            ) + tuple(track_logits.values())[1:]

        return OrionGenoOutput(
            logits=(gene_logits, repeat_logits),
            gene_logits=gene_logits,
            gene_logits2=gene_logits2,
            gene_track_logits=track_logits if len(track_logits) > 1 else None,
            repeat_logits=repeat_logits,
            hidden_states=decoder_features,
        )
