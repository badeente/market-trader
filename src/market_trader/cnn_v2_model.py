"""Phase-1 CNN_v2 Torch model (contract F4/F5).

Spec-driven architecture derived deterministically from the frozen image
spec via ``market_trader.cnn_v2.derive_architecture``. The numeric EMA input
is a SEPARATE dense head fused with the CNN embedding — never an image
channel. Same (spec, seed) always yields identical parameters: the global
torch RNG is seeded immediately before layer construction.

Purely additive module; the frozen v1 policy (``image_neural``) is untouched.
"""
import torch

from market_trader.cnn_v2 import derive_architecture
from market_trader.image_spec import validate_spec

# Fixed-capacity backbone trunk; the only spec-dependent axes are the input
# channels (volume on/off), the pooled width (window length), and the numeric
# EMA dimension. Pooling to (1, max(1, width // 64)) keeps the flattened
# embedding width a strict function of the spec, so different windows cannot
# silently share an architecture.
_CONV_WIDTH = 16
_EMBED_CHANNELS = 32
_CNN_EMBED_DIM = 32
_NUMERIC_EMBED_DIM = 8


class CnnV2Model(torch.nn.Module):
    """Deterministic CNN_v2 predictor for one frozen image spec."""

    def __init__(self, spec: dict, *, seed: int = 0):
        super().__init__()
        arch = derive_architecture(validate_spec(spec))
        self.channels = int(arch["channels"])
        self.height = int(arch["height"])
        self.width = int(arch["width"])
        self.numeric_input_dim = int(arch["numeric_input_dim"])
        # Deterministic init: seed the global RNG BEFORE constructing any
        # layer, so identical (spec, seed) builds consume the RNG identically.
        torch.manual_seed(int(seed))
        self.backbone = torch.nn.Sequential(
            torch.nn.Conv2d(self.channels, _CONV_WIDTH, kernel_size=3, padding=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(_CONV_WIDTH, _EMBED_CHANNELS, kernel_size=3, padding=1),
            torch.nn.ReLU(),
        )
        # Width-dependent pooled geometry: a different n_candles gives a
        # different embedding width and therefore a different parameter count.
        self.pooled_width = max(1, self.width // 64)
        self.pool = torch.nn.AdaptiveAvgPool2d((1, self.pooled_width))
        self.cnn_head = torch.nn.Linear(_EMBED_CHANNELS * self.pooled_width, _CNN_EMBED_DIM)
        if self.numeric_input_dim > 0:
            # Separate dense EMA head (contract F5): fused with the CNN
            # embedding downstream, never concatenated into the image.
            self.numeric_head = torch.nn.Linear(self.numeric_input_dim, _NUMERIC_EMBED_DIM)
            self.output_head = torch.nn.Linear(_CNN_EMBED_DIM + _NUMERIC_EMBED_DIM, 1)
        else:
            self.numeric_head = None
            self.output_head = torch.nn.Linear(_CNN_EMBED_DIM, 1)

    def forward(self, image: torch.Tensor, numeric: torch.Tensor | None = None) -> torch.Tensor:
        """image: [B, channels, height, width]; numeric: [B, numeric_input_dim]
        (required iff the spec carries EMA periods, rejected otherwise)."""
        embedding = self.pool(self.backbone(image)).flatten(1)
        cnn_embedding = torch.relu(self.cnn_head(embedding))
        if self.numeric_head is not None:
            if numeric is None:
                raise ValueError("numeric EMA input required for this spec")
            numeric_embedding = torch.relu(self.numeric_head(numeric))
            fused = torch.cat((cnn_embedding, numeric_embedding), dim=1)
        else:
            if numeric is not None:
                raise ValueError("spec carries no EMA periods; numeric input rejected")
            fused = cnn_embedding
        return self.output_head(fused).reshape(-1)
