#!/usr/bin/env python3
"""
Ruby-Inception-300M — Architecture Configuration
Harboria Labs (Agent Debby)

Canonical 100% Harboria-Native 300M-parameter foundation model for training from scratch:
  - Sequence Mixer : KHL-v3 (within-head wrap) + Laplace-1D + C=64 exact checkpointing
  - Normalization  : RSLN v1 (Rational Smooth L1-RMS Norm: 2 scalars/site, 98 params total!)
  - Nonlinear FFN  : HBC v1 (50% Hadamard Butterfly Coordinator — Dense Main, 299.99M params)
                     OR HBC-Slab v1 (25% Hot HBC + M=8 Top-2 Cold Slabs w/ 2-Bit Router Sieve
                     + Switch Balance — Storage-Native MoE, ~408M stored / ~297M active)
  - Output Head    : Exact LM-Head (training) + Q2-Sieve v1 (2-bit shortlist -> Top-256 exact rerank)
  - Optimizer      : Geo-AdamW v1 (3x LR / 0.0 WD on geometric & RSLN parameters)
"""

from dataclasses import dataclass, asdict
from typing import Dict, Any


@dataclass
class RubyInceptionConfig:
    name: str = "ruby_inception_300m_dense"
    # Core dimensions (D=1024 pure power-of-2 -> exact O(D log D) native FWHT!)
    vocab_size: int = 32768
    d_model: int = 1024
    n_layers: int = 24
    n_heads: int = 32
    d_head: int = 32
    tie_embeddings: bool = False

    # KHL-v3 exact memory & stability settings
    stagger_gamma: bool = True
    within_head_wrap: bool = True
    ckpt_chunk: int = 64

    # Normalization: RSLN v1 (2 scalars per norm site)
    norm_type: str = "rsln"
    norm_eps: float = 1e-6

    # Nonlinear FFN mode: "hbc" (Dense Main, 50% FFN) or "hbc_slab" (Storage-Native MoE)
    ffn_mode: str = "hbc"
    hbc_groups: int = 4
    hbc_r_group: int = 688          # Dense 300M exact: 4,326,400 FFN params/L (50.0% SwiGLU)
    hbc_r_coord: int = 64           # KHL state-conditioned cross-coordinator rank

    # HBC-Slab v1 (MoE) settings (used when ffn_mode == "hbc_slab")
    slab_hot_r_group: int = 344     # 25% always-on Hot HBC RAM core
    slab_n_slabs: int = 8           # M=8 contiguous cold slabs (Kestrel wafer aligned)
    slab_top_k: int = 2             # Top-2 slabs activated per token
    slab_shortlist_m: int = 4       # 2-bit quantized router sieve narrows M=8 -> Top-4
    slab_r_chunk: int = 304         # Rank per cold slab
    slab_aux_loss_coef: float = 0.01

    # Q2-Sieve v1 inference settings
    sieve_top_k: int = 256          # Top-256 exact FP32 rerank (cuts V=32768 BW by -93.0%)

    # Training defaults (from-scratch)
    seq_len: int = 1024
    dropout: float = 0.0
    base_lr: float = 6e-4
    geo_lr_mult: float = 3.0
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    warmup_steps: int = 1000
    max_steps: int = 50000

    def validate(self) -> None:
        assert self.d_model == self.n_heads * self.d_head, (
            f"d_model ({self.d_model}) must equal n_heads*d_head ({self.n_heads}*{self.d_head})"
        )
        assert self.d_model % self.hbc_groups == 0, "d_model must be divisible by hbc_groups"
        assert self.ffn_mode in ("hbc", "hbc_slab"), f"Unknown ffn_mode: {self.ffn_mode}"
        assert self.norm_type in ("rsln", "rmsnorm"), f"Unknown norm_type: {self.norm_type}"
        assert self.slab_top_k <= self.slab_shortlist_m <= self.slab_n_slabs

    def state_bytes_fp32(self) -> int:
        """Exact fixed O(1) persistent FP32 recurrent state per sequence (batch=1)."""
        # Per layer: causal EMA c (D) + Laplace-1D z (D) + KHL S (H*d^2) + KHL P (H*d^2)
        per_layer_floats = 2 * self.d_model + 2 * self.n_heads * (self.d_head ** 2)
        return self.n_layers * per_layer_floats * 4

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "RubyInceptionConfig":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        cfg = cls(**valid)
        cfg.validate()
        return cfg


def get_preset_config(preset: str) -> RubyInceptionConfig:
    """Return a verified architecture preset for Ruby-Inception-300M (or mini CPU test)."""
    p = preset.strip().lower()
    if p in ("300m", "300m_dense", "ruby_300m", "hbc"):
        cfg = RubyInceptionConfig(
            name="ruby_inception_300m_dense",
            vocab_size=32768,
            d_model=1024,
            n_layers=24,
            n_heads=32,
            d_head=32,
            ffn_mode="hbc",
            hbc_groups=4,
            hbc_r_group=688,
            hbc_r_coord=64,
            seq_len=1024,
        )
    elif p in ("300m_slab", "ruby_300m_slab", "hbc_slab", "moe"):
        cfg = RubyInceptionConfig(
            name="ruby_inception_300m_slab",
            vocab_size=32768,
            d_model=1024,
            n_layers=24,
            n_heads=32,
            d_head=32,
            ffn_mode="hbc_slab",
            hbc_groups=4,
            hbc_r_group=688,
            hbc_r_coord=64,
            slab_hot_r_group=344,
            slab_n_slabs=8,
            slab_top_k=2,
            slab_shortlist_m=4,
            slab_r_chunk=304,
            slab_aux_loss_coef=0.01,
            seq_len=1024,
        )
    elif p in ("mini", "mini_test", "smoke"):
        # Tiny 1.2M CPU smoke-test preset exercising every exact Ruby-v1 code path
        cfg = RubyInceptionConfig(
            name="ruby_inception_mini_smoke",
            vocab_size=512,
            d_model=128,
            n_layers=2,
            n_heads=4,
            d_head=32,
            ffn_mode="hbc",
            hbc_groups=4,
            hbc_r_group=80,
            hbc_r_coord=16,
            slab_hot_r_group=40,
            slab_n_slabs=8,
            slab_top_k=2,
            slab_shortlist_m=4,
            slab_r_chunk=36,
            sieve_top_k=32,
            seq_len=64,
            ckpt_chunk=16,
            warmup_steps=2,
            max_steps=4,
        )
    elif p in ("mini_slab", "smoke_slab"):
        cfg = get_preset_config("mini_test")
        cfg.name = "ruby_inception_mini_slab_smoke"
        cfg.ffn_mode = "hbc_slab"
    else:
        raise ValueError(
            f"Unknown preset '{preset}'. Choose from: 300m_dense, 300m_slab, mini_test, mini_slab"
        )
    cfg.validate()
    return cfg
