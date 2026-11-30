import numpy as np

import torch
import torch.nn as nn

import pufferlib.emulation
import pufferlib.pytorch
import pufferlib.spaces
from pufferlib.model_config import DEFAULT_SEQUENCE_LENGTH


class Default(nn.Module):
    """Default PyTorch policy. Flattens obs and applies a linear layer.

    PufferLib is not a framework. It does not enforce a base class.
    You can use any PyTorch policy that returns actions and values.
    We structure our forward methods as encode_observations and decode_actions
    to make it easier to wrap policies with LSTMs. You can do that and use
    our LSTM wrapper or implement your own. To port an existing policy
    for use with our LSTM wrapper, simply put everything from forward() before
    the recurrent cell into encode_observations and put everything after
    into decode_actions.
    """

    def __init__(self, env, hidden_size=128):
        super().__init__()
        self.hidden_size = hidden_size
        self.is_multidiscrete = isinstance(env.single_action_space, pufferlib.spaces.MultiDiscrete)
        self.is_continuous = isinstance(env.single_action_space, pufferlib.spaces.Box)
        try:
            self.is_dict_obs = isinstance(env.env.observation_space, pufferlib.spaces.Dict)
        except:
            self.is_dict_obs = isinstance(env.observation_space, pufferlib.spaces.Dict)

        if self.is_dict_obs:
            self.dtype = pufferlib.pytorch.nativize_dtype(env.emulated)
            input_size = int(sum(np.prod(v.shape) for v in env.env.observation_space.values()))
            self.encoder = nn.Linear(input_size, self.hidden_size)
        else:
            num_obs = np.prod(env.single_observation_space.shape)
            self.encoder = torch.nn.Sequential(
                pufferlib.pytorch.layer_init(nn.Linear(num_obs, hidden_size)),
                nn.GELU(),
            )

        if self.is_multidiscrete:
            self.action_nvec = tuple(env.single_action_space.nvec)
            num_atns = sum(self.action_nvec)
            self.decoder = pufferlib.pytorch.layer_init(nn.Linear(hidden_size, num_atns), std=0.01)
        elif not self.is_continuous:
            num_atns = env.single_action_space.n
            self.decoder = pufferlib.pytorch.layer_init(nn.Linear(hidden_size, num_atns), std=0.01)
        else:
            self.decoder_mean = pufferlib.pytorch.layer_init(
                nn.Linear(hidden_size, env.single_action_space.shape[0]), std=0.01
            )
            self.decoder_logstd = nn.Parameter(torch.zeros(1, env.single_action_space.shape[0]))

        self.value = pufferlib.pytorch.layer_init(nn.Linear(hidden_size, 1), std=1)

    def forward_eval(self, observations, state=None):
        hidden = self.encode_observations(observations, state=state)
        logits, values = self.decode_actions(hidden)
        return logits, values

    def forward(self, observations, state=None):
        return self.forward_eval(observations, state)

    def encode_observations(self, observations, state=None):
        """Encodes a batch of observations into hidden states. Assumes
        no time dimension (handled by LSTM wrappers)."""
        batch_size = observations.shape[0]
        if self.is_dict_obs:
            observations = pufferlib.pytorch.nativize_tensor(observations, self.dtype)
            observations = torch.cat([v.view(batch_size, -1) for v in observations.values()], dim=1)
        else:
            observations = observations.view(batch_size, -1)
        return self.encoder(observations.float())

    def decode_actions(self, hidden):
        """Decodes a batch of hidden states into (multi)discrete actions.
        Assumes no time dimension (handled by LSTM wrappers)."""
        if self.is_multidiscrete:
            logits = self.decoder(hidden).split(self.action_nvec, dim=1)
        elif self.is_continuous:
            mean = self.decoder_mean(hidden)
            logstd = self.decoder_logstd.expand_as(mean)
            std = torch.exp(logstd)
            logits = torch.distributions.Normal(mean, std)
        else:
            logits = self.decoder(hidden)

        values = self.value(hidden)
        return logits, values


class LSTMWrapper(nn.Module):
    def __init__(self, env, policy, input_size=128, hidden_size=128):
        """Wraps your policy with an LSTM without letting you shoot yourself in the
        foot with bad transpose and shape operations. This saves much pain.
        Requires that your policy define encode_observations and decode_actions.
        See the Default policy for an example."""
        super().__init__()
        self.obs_shape = env.single_observation_space.shape

        self.policy = policy
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.is_continuous = self.policy.is_continuous

        for name, param in self.named_parameters():
            if "layer_norm" in name:
                continue
            if "bias" in name:
                nn.init.constant_(param, 0)
            elif "weight" in name and param.ndim >= 2:
                nn.init.orthogonal_(param, 1.0)

        self.lstm = nn.LSTM(input_size, hidden_size)

        self.cell = torch.nn.LSTMCell(input_size, hidden_size)
        self.cell.weight_ih = self.lstm.weight_ih_l0
        self.cell.weight_hh = self.lstm.weight_hh_l0
        self.cell.bias_ih = self.lstm.bias_ih_l0
        self.cell.bias_hh = self.lstm.bias_hh_l0

        # self.pre_layernorm = nn.LayerNorm(hidden_size)
        # self.post_layernorm = nn.LayerNorm(hidden_size)

    def forward_eval(self, observations, state):
        """Forward function for inference. 3x faster than using LSTM directly"""
        hidden = self.policy.encode_observations(observations, state=state)
        h = state["lstm_h"]
        c = state["lstm_c"]

        # TODO: Don't break compile
        if h is not None:
            assert h.shape[0] == c.shape[0] == observations.shape[0], "LSTM state must be (h, c)"
            lstm_state = (h, c)
        else:
            lstm_state = None

        # hidden = self.pre_layernorm(hidden)
        hidden, c = self.cell(hidden, lstm_state)
        # hidden = self.post_layernorm(hidden)
        state["hidden"] = hidden
        state["lstm_h"] = hidden
        state["lstm_c"] = c
        logits, values = self.policy.decode_actions(hidden)
        return logits, values

    def forward(self, observations, state):
        """Forward function for training. Uses LSTM for fast time-batching"""
        x = observations
        lstm_h = state["lstm_h"]
        lstm_c = state["lstm_c"]

        x_shape, space_shape = x.shape, self.obs_shape
        x_n, space_n = len(x_shape), len(space_shape)
        if x_shape[-space_n:] != space_shape:
            raise ValueError("Invalid input tensor shape", x.shape)

        if x_n == space_n + 1:
            B, TT = x_shape[0], 1
        elif x_n == space_n + 2:
            B, TT = x_shape[:2]
        else:
            raise ValueError("Invalid input tensor shape", x.shape)

        if lstm_h is not None:
            assert lstm_h.shape[1] == lstm_c.shape[1] == B, "LSTM state must be (h, c)"
            lstm_state = (lstm_h, lstm_c)
        else:
            lstm_state = None

        x = x.reshape(B * TT, *space_shape)
        hidden = self.policy.encode_observations(x, state)
        assert hidden.shape == (B * TT, self.input_size)

        hidden = hidden.reshape(B, TT, self.input_size)

        hidden = hidden.transpose(0, 1)
        # hidden = self.pre_layernorm(hidden)
        hidden, (lstm_h, lstm_c) = self.lstm.forward(hidden, lstm_state)
        hidden = hidden.float()

        # hidden = self.post_layernorm(hidden)
        hidden = hidden.transpose(0, 1)

        flat_hidden = hidden.reshape(B * TT, self.hidden_size)
        logits, values = self.policy.decode_actions(flat_hidden)
        values = values.reshape(B, TT)
        # state.batch_logits = logits.reshape(B, TT, -1)
        state["hidden"] = hidden
        state["lstm_h"] = lstm_h.detach()
        state["lstm_c"] = lstm_c.detach()
        return logits, values


class LSTMSequenceWrapper(LSTMWrapper):
    """A stateless sliding-window LSTM, predicting only the final timestep.

    Inheriting the constructor preserves the original parameter initialization,
    parameter count and weight-only checkpoint layout (including cell aliases).
    The cell is never used here and no hidden state is carried between calls.
    """

    def __init__(self, env, policy, input_size=128, hidden_size=128, sequence_length=DEFAULT_SEQUENCE_LENGTH):
        if isinstance(sequence_length, bool) or not isinstance(sequence_length, int) or sequence_length < 1:
            raise ValueError("sequence_length must be a positive integer")
        super().__init__(env, policy, input_size, hidden_size)
        self.sequence_length = sequence_length

    def forward(self, observations, state=None):
        if (observations.ndim != len(self.obs_shape) + 2
                or observations.shape[1] != self.sequence_length
                or tuple(observations.shape[2:]) != tuple(self.obs_shape)):
            raise ValueError("Expected observations shaped [B, sequence_length, *obs_shape]")
        if state is not None and ("lstm_h" in state or "lstm_c" in state):
            raise ValueError("lstm_seq does not accept a recurrent hidden state")
        batch, length = observations.shape[:2]
        encoded = self.policy.encode_observations(
            observations.reshape(batch * length, *self.obs_shape), state=state)
        encoded = encoded.reshape(batch, length, self.input_size).transpose(0, 1)
        # Omitting (h_0, c_0) initializes both to zero on every call.
        output, _ = self.lstm(encoded)
        return self.policy.decode_actions(output[-1].float())

    def forward_eval(self, observations, state=None):
        return self.forward(observations, state)


class TransformerSequenceWrapper(nn.Module):
    """Bidirectional attention over a past-observation window, without cached state."""

    def __init__(self, env, policy, sequence_length=DEFAULT_SEQUENCE_LENGTH,
                 num_layers=1, num_heads=4, dim_feedforward=512):
        super().__init__()
        from pufferlib.model_config import transformer_settings

        if isinstance(sequence_length, bool) or not isinstance(sequence_length, int) or sequence_length < 1:
            raise ValueError("sequence_length must be a positive integer")
        settings = transformer_settings(policy.hidden_size, dict(
            num_layers=num_layers, num_heads=num_heads, dim_feedforward=dim_feedforward))
        self.policy = policy
        self.hidden_size = policy.hidden_size
        self.obs_shape = env.single_observation_space.shape
        self.is_continuous = policy.is_continuous
        self.sequence_length = sequence_length

        # Match LSTMWrapper's shared-policy initialization, before creating the
        # temporal module, including the RNG order for identical shared weights.
        for name, param in self.named_parameters():
            if "layer_norm" in name:
                continue
            if "bias" in name:
                nn.init.constant_(param, 0)
            elif "weight" in name and param.ndim >= 2:
                nn.init.orthogonal_(param, 1.0)

        layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_size, nhead=settings["num_heads"],
            dim_feedforward=settings["dim_feedforward"], dropout=0., activation="gelu",
            batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=settings["num_layers"], norm=nn.LayerNorm(self.hidden_size),
            enable_nested_tensor=False)
        # TransformerEncoder clones its prototype; initialize each clone
        # independently instead of starting every layer with identical weights.
        for block in self.transformer.layers:
            nn.init.xavier_uniform_(block.self_attn.in_proj_weight)
            nn.init.zeros_(block.self_attn.in_proj_bias)
            for linear in (block.self_attn.out_proj, block.linear1, block.linear2):
                nn.init.xavier_uniform_(linear.weight)
                nn.init.zeros_(linear.bias)
            block.norm1.reset_parameters()
            block.norm2.reset_parameters()
        self.transformer.norm.reset_parameters()

        positions = torch.arange(sequence_length, dtype=torch.float32)[:, None]
        frequencies = torch.exp(torch.arange(0, self.hidden_size, 2, dtype=torch.float32)
                                * (-np.log(10000.0) / self.hidden_size))
        angles = positions * frequencies
        encoding = torch.empty(sequence_length, self.hidden_size)
        encoding[:, 0::2] = angles.sin()
        encoding[:, 1::2] = angles[:, :self.hidden_size // 2].cos()
        # Deterministic context, not learned weights or a cross-call cache.
        self.register_buffer("position_encoding", encoding.unsqueeze(0), persistent=False)

    def forward(self, observations, state=None):
        if (observations.ndim != len(self.obs_shape) + 2
                or observations.shape[1] != self.sequence_length
                or tuple(observations.shape[2:]) != tuple(self.obs_shape)):
            raise ValueError("Expected observations shaped [B, sequence_length, *obs_shape]")
        if state is not None and any(key in state for key in ("lstm_h", "lstm_c", "past_key_values", "kv_cache")):
            raise ValueError("transformer does not accept a recurrent hidden state or KV cache")
        batch, length = observations.shape[:2]
        encoded = self.policy.encode_observations(
            observations.reshape(batch * length, *self.obs_shape), state=state)
        encoded = encoded.reshape(batch, length, self.hidden_size)
        encoded = encoded + self.position_encoding.to(dtype=encoded.dtype)
        # Every token is valid, including repeated first frames. The entire
        # window ends at the current observation, so bidirectional attention
        # within it never exposes future environment observations.
        output = self.transformer(encoded)
        return self.policy.decode_actions(torch.tanh(output[:, -1].float()))

    def forward_eval(self, observations, state=None):
        return self.forward(observations, state)


class Top1MoE(nn.Module):
    """Route each token to one FFN and weight its output by its router probability."""

    def __init__(self, linear1, linear2, num_experts):
        super().__init__()
        width, inner = linear1.in_features, linear1.out_features
        self.router = nn.Linear(width, num_experts, bias=False)
        nn.init.xavier_uniform_(self.router.weight)
        self.experts = nn.ModuleList([nn.Sequential(linear1, nn.GELU(), linear2)])
        for _ in range(1, num_experts):
            first = nn.Linear(width, inner)
            second = nn.Linear(inner, width)
            for linear in (first, second):
                nn.init.xavier_uniform_(linear.weight)
                nn.init.zeros_(linear.bias)
            self.experts.append(nn.Sequential(first, nn.GELU(), second))
        self.register_buffer("token_counts", torch.zeros(num_experts, dtype=torch.long), persistent=False)

    def forward(self, inputs):
        tokens = inputs.reshape(-1, inputs.shape[-1])
        if tokens.shape[0] == 0:
            return inputs
        logits = self.router(tokens)
        if logits.dtype in (torch.float16, torch.bfloat16):
            logits = logits.float()
        gates, chosen = logits.softmax(dim=-1).max(dim=-1)
        counts = torch.zeros_like(self.token_counts)
        counts.scatter_add_(0, chosen, torch.ones_like(chosen))
        if self.training and torch.is_grad_enabled():
            self.token_counts.add_(counts)

        restored = self._dispatch(tokens, chosen, counts)
        return (restored * gates.to(restored.dtype).unsqueeze(-1)).reshape_as(inputs)

    @torch.compiler.disable
    def _dispatch(self, tokens, chosen, counts):
        # Group once into unpadded expert batches. Which experts execute depends
        # on data, so keep dispatch eager when the enclosing policy is compiled.
        order = chosen.argsort()
        batches = tokens.index_select(0, order).split(counts.tolist())
        outputs = [expert(batch) for expert, batch in zip(self.experts, batches) if batch.size(0)]
        grouped = torch.cat(outputs)
        return torch.empty_like(grouped).index_copy_(0, order, grouped)


class _MoETransformerEncoderLayer(nn.Module):
    def __init__(self, layer, num_experts):
        super().__init__()
        self.self_attn = layer.self_attn
        self.norm1 = layer.norm1
        self.norm2 = layer.norm2
        self.moe = Top1MoE(layer.linear1, layer.linear2, num_experts)

    def forward(self, src, src_mask=None, src_key_padding_mask=None, is_causal=False):
        # An explicit pre-norm block also keeps dense TransformerEncoderLayer's
        # fused inference path from bypassing the router.
        normed = self.norm1(src)
        attn, _ = self.self_attn(normed, normed, normed, attn_mask=src_mask,
                                 key_padding_mask=src_key_padding_mask, is_causal=is_causal,
                                 need_weights=False)
        hidden = src + attn
        return hidden + self.moe(self.norm2(hidden))


class MoETransformer(TransformerSequenceWrapper):
    """Window Transformer with independent token-level top-1 experts in each layer."""

    def __init__(self, env, policy, sequence_length=DEFAULT_SEQUENCE_LENGTH,
                 num_layers=1, num_heads=4, dim_feedforward=512, num_experts=4):
        from pufferlib.model_config import validate_num_experts

        validate_num_experts(num_experts)
        super().__init__(env, policy, sequence_length, num_layers, num_heads, dim_feedforward)
        # Retain the initialized attention, norms and first FFN in every layer.
        # With one expert the new architecture starts at the dense model's weights.
        for index, layer in enumerate(self.transformer.layers):
            self.transformer.layers[index] = _MoETransformerEncoderLayer(layer, num_experts)

    def take_routing_counts(self):
        """Return per-layer expert counts since the last call and reset the counters."""
        counts = torch.stack([layer.moe.token_counts for layer in self.transformer.layers])
        for layer in self.transformer.layers:
            layer.moe.token_counts.zero_()
        return counts


class Convolutional(nn.Module):
    def __init__(
        self,
        env,
        *args,
        framestack,
        flat_size,
        input_size=512,
        hidden_size=512,
        output_size=512,
        channels_last=False,
        downsample=1,
        **kwargs,
    ):
        """The CleanRL default NatureCNN policy used for Atari.
        It's just a stack of three convolutions followed by a linear layer

        Takes framestack as a mandatory keyword argument. Suggested default is 1 frame
        with LSTM or 4 frames without."""
        super().__init__()
        self.channels_last = channels_last
        self.downsample = downsample

        # TODO: Remove these from required params
        self.hidden_size = hidden_size
        self.is_continuous = False

        self.network = nn.Sequential(
            pufferlib.pytorch.layer_init(nn.Conv2d(framestack, 32, 8, stride=4)),
            nn.ReLU(),
            pufferlib.pytorch.layer_init(nn.Conv2d(32, 64, 4, stride=2)),
            nn.ReLU(),
            pufferlib.pytorch.layer_init(nn.Conv2d(64, 64, 3, stride=1)),
            nn.ReLU(),
            nn.Flatten(),
            pufferlib.pytorch.layer_init(nn.Linear(flat_size, hidden_size)),
            nn.ReLU(),
        )
        self.actor = pufferlib.pytorch.layer_init(nn.Linear(hidden_size, env.single_action_space.n), std=0.01)
        self.value_fn = pufferlib.pytorch.layer_init(nn.Linear(output_size, 1), std=1)

    def forward(self, observations, state=None):
        hidden = self.encode_observations(observations)
        actions, value = self.decode_actions(hidden)
        return actions, value

    def forward_train(self, observations, state=None):
        return self.forward(observations, state)

    def encode_observations(self, observations, state=None):
        if self.channels_last:
            observations = observations.permute(0, 3, 1, 2)
        if self.downsample > 1:
            observations = observations[:, :, :: self.downsample, :: self.downsample]
        return self.network(observations.float() / 255.0)

    def decode_actions(self, flat_hidden):
        action = self.actor(flat_hidden)
        value = self.value_fn(flat_hidden)
        return action, value


class ProcgenResnet(nn.Module):
    """Procgen baseline from the AICrowd NeurIPS 2020 competition
    Based on the ResNet architecture that was used in the Impala paper."""

    def __init__(self, env, cnn_width=16, mlp_width=256):
        super().__init__()
        h, w, c = env.single_observation_space.shape
        shape = (c, h, w)
        conv_seqs = []
        for out_channels in [cnn_width, 2 * cnn_width, 2 * cnn_width]:
            conv_seq = ConvSequence(shape, out_channels)
            shape = conv_seq.get_output_shape()
            conv_seqs.append(conv_seq)
        conv_seqs += [
            nn.Flatten(),
            nn.ReLU(),
            nn.Linear(in_features=shape[0] * shape[1] * shape[2], out_features=mlp_width),
            nn.ReLU(),
        ]
        self.network = nn.Sequential(*conv_seqs)
        self.actor = pufferlib.pytorch.layer_init(nn.Linear(mlp_width, env.single_action_space.n), std=0.01)
        self.value = pufferlib.pytorch.layer_init(nn.Linear(mlp_width, 1), std=1)

    def forward(self, observations, state=None):
        hidden = self.encode_observations(observations)
        actions, value = self.decode_actions(hidden)
        return actions, value

    def forward_train(self, observations, state=None):
        return self.forward(observations, state)

    def encode_observations(self, x):
        hidden = self.network(x.permute((0, 3, 1, 2)) / 255.0)
        return hidden

    def decode_actions(self, hidden):
        """linear decoder function"""
        action = self.actor(hidden)
        value = self.value(hidden)
        return action, value


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv0 = nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=3, padding=1)
        self.conv1 = nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=3, padding=1)

    def forward(self, x):
        inputs = x
        x = nn.functional.relu(x)
        x = self.conv0(x)
        x = nn.functional.relu(x)
        x = self.conv1(x)
        return x + inputs


class ConvSequence(nn.Module):
    def __init__(self, input_shape, out_channels):
        super().__init__()
        self._input_shape = input_shape
        self._out_channels = out_channels
        self.conv = nn.Conv2d(
            in_channels=self._input_shape[0], out_channels=self._out_channels, kernel_size=3, padding=1
        )
        self.res_block0 = ResidualBlock(self._out_channels)
        self.res_block1 = ResidualBlock(self._out_channels)

    def forward(self, x):
        x = self.conv(x)
        x = nn.functional.max_pool2d(x, kernel_size=3, stride=2, padding=1)
        x = self.res_block0(x)
        x = self.res_block1(x)
        assert x.shape[1:] == self.get_output_shape()
        return x

    def get_output_shape(self):
        _c, h, w = self._input_shape
        return (self._out_channels, (h + 1) // 2, (w + 1) // 2)
