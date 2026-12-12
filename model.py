"""CNN1D model for predicting output features from input windows."""

from torch import nn


class _CausalConv1d(nn.Module):
    def __init__(self, in_features, out_features, kernel_size, dilation=1):
        super().__init__()
        self.left_padding = (kernel_size - 1) * dilation
        self.convolution = nn.Conv1d(
            in_features,
            out_features,
            kernel_size=kernel_size,
            dilation=dilation,
        )

    def forward(self, inputs):
        padded = nn.functional.pad(inputs, (self.left_padding, 0))
        return self.convolution(padded)


class _DilatedResidualBlock(nn.Module):
    def __init__(self, features, dilation, dropout):
        super().__init__()
        self.layers = nn.Sequential(
            _CausalConv1d(
                features,
                features,
                kernel_size=3,
                dilation=dilation,
            ),
            nn.GELU(),
            nn.Dropout(dropout),
            _CausalConv1d(
                features,
                features,
                kernel_size=3,
                dilation=dilation,
            ),
        )
        self.activation = nn.GELU()

    def forward(self, inputs):
        return self.activation(inputs + self.layers(inputs))


class CNN1DSeriesPredictor(nn.Module):
    """Predict output features at each input-window endpoint.

    The encoder uses only the current and past inputs, never future inputs.
    Outputs align to the endpoint of each ``window_steps`` input window.
    Inputs have shape ``(batch, time_steps, input_features)`` and outputs
    have shape ``(batch, time_steps - window_steps + 1, output_features)``.
    """

    def __init__(
        self,
        input_features=8,
        output_features=10,
        hidden_features=128,
        first_head_features=256,
        head_features=128,
        final_head_features=128,
        dropout=0.1,
        window_steps=6,
        temporal_kernel_size=3,
        dense_layer_sizes=None,
    ):
        super().__init__()
        if min(
            input_features,
            output_features,
            hidden_features,
        ) <= 0:
            raise ValueError("Model dimensions must be positive integers.")
        if dense_layer_sizes is None:
            dense_layer_sizes = (
                first_head_features,
                head_features,
                final_head_features,
            )
        if any(size <= 0 for size in dense_layer_sizes):
            raise ValueError("Dense layer widths must be positive integers.")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in the range [0, 1).")
        if window_steps <= 0 or temporal_kernel_size <= 0:
            raise ValueError("Window and temporal kernel sizes must be positive.")
        if temporal_kernel_size > window_steps:
            raise ValueError("Temporal kernel size cannot exceed the target window.")

        self.input_features = input_features
        self.output_features = output_features
        self.window_steps = window_steps
        self.temporal_kernel_size = temporal_kernel_size
        self.dense_layer_sizes = tuple(dense_layer_sizes)
        self.encoder = nn.Sequential(
            nn.Conv1d(
                input_features,
                hidden_features,
                kernel_size=temporal_kernel_size,
                stride=1,
            ),
            nn.GELU(),
            _DilatedResidualBlock(hidden_features, dilation=1, dropout=dropout),
            _DilatedResidualBlock(hidden_features, dilation=2, dropout=dropout),
            _DilatedResidualBlock(hidden_features, dilation=4, dropout=dropout),
            _DilatedResidualBlock(hidden_features, dilation=8, dropout=dropout),
        )
        head_layers = []
        previous_features = hidden_features
        for layer_features in self.dense_layer_sizes:
            head_layers.extend(
                [
                    nn.Linear(previous_features, layer_features),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ]
            )
            previous_features = layer_features
        head_layers.append(nn.Linear(previous_features, output_features))
        self.regression_head = nn.Sequential(*head_layers)

    def forward(self, inputs):
        if inputs.ndim != 3:
            raise ValueError(
                "Expected inputs with shape (batch, time_steps, input_features)."
            )
        if inputs.shape[1] < self.window_steps:
            raise ValueError(
                f"Input series must contain at least {self.window_steps} time steps "
                "for the sliding window."
            )
        if inputs.shape[2] != self.input_features:
            raise ValueError(
                f"Expected {self.input_features} input features, "
                f"received {inputs.shape[2]}."
            )

        encoded = self.encoder(inputs.transpose(1, 2).contiguous())
        crop_steps = self.window_steps - self.temporal_kernel_size
        if crop_steps:
            encoded = encoded[:, :, crop_steps:]
        encoded = encoded.transpose(1, 2).contiguous()
        return self.regression_head(encoded)
