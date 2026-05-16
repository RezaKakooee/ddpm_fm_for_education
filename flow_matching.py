"""
================================================================================
  FLOW MATCHING IN PYTORCH — heavily commented, every "why" answered
================================================================================

Same task as the DDPM code: generate MNIST digits starting from random noise.
This is the flow matching version, which approaches the problem differently.

The three equations that drive everything:

    (1) Linear conditional path — the "training trajectory" between a noise
        point and a data point:
            x_t = (1 - t) * x_0 + t * x_1

    (2) Training loss — predict the velocity along the line:
            L = || v_θ(x_t, t) - (x_1 - x_0) ||²

    (3) Sampling — integrate the ODE from t=0 to t=1:
            dx/dt = v_θ(x, t)

If you've read the DDPM file, the surface-level pseudocode looks suspiciously
similar: sample t, mix data with noise, regress with MSE. But the math behind
it is completely different (no Bayesian variational inference, no probabilistic
posteriors, no noise schedule) and the underlying picture is different (smooth
deterministic flows instead of jagged stochastic walks).

CONVENTION NOTE — flow matching FLIPS the indexing relative to DDPM:
    x_0   = noise sample,  ~ N(0, I)                  (was: clean data in DDPM)
    x_1   = data sample,   drawn from the dataset     (was: pure noise in DDPM)
    t = 0 = pure noise
    t = 1 = clean data
    t     = a continuous FLOAT in [0, 1]              (was: integer step in DDPM)

THE BIG IDEA (in case you skipped the writeup):

We want to push noise into data. The natural way: a VELOCITY FIELD u_t(x) that
tells particles where to go at every position and time. With such a field,
generation is just integrating the ODE dx/dt = u_t(x) from a noise point.

But we don't know u_t. We only have samples from the noise distribution and
samples from the data distribution.

THE TRICK: For any single (noise, data) pair, we can write a trivial velocity
field — just go in a straight line from noise to data. The velocity is the
constant vector "data minus noise". This is the CONDITIONAL velocity.

We train the network to predict this conditional velocity. Each training
example pairs a random noise sample with a random data sample. The network
sees the position on the line at a random time and predicts the velocity.

THE MAGIC: even though every individual training trajectory is a random,
arbitrary straight line, the network — averaging over many examples through
MSE regression — learns the MARGINAL velocity field. That averaged field is
the right one for transporting the noise distribution to the data distribution.

So the line-by-line targets are nonsense pairings, but the AGGREGATED answer
is correct. This is what the "conditional flow matching" theorem guarantees.
"""


import os
import math
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image


# =============================================================================
# 1. NETWORK ARCHITECTURE — identical to DDPM's
# =============================================================================
# Important point: the U-Net itself is the SAME between DDPM and flow matching.
# Same conv layers, same residual blocks, same skip connections, same time
# conditioning. What changes between the two methods is:
#   - the LOSS function (and therefore what the network is trained to output)
#   - the SAMPLING procedure
# The architecture is just a tool — it doesn't know whether it's predicting
# noise or velocity. The loss function gives the output its meaning.


class SinusoidalTimeEmbedding(nn.Module):
    """
    Turn a scalar time into a high-dimensional vector representation.

    Why a vector and not just the scalar t? Because the U-Net's job is very
    different depending on t. Early in the flow (t near 0), the input is
    almost pure noise and the velocity should mostly point toward the bulk
    of the data distribution. Late in the flow (t near 1), the input is
    almost clean data and the velocity should be small, only making fine
    adjustments. The network needs a rich representation of t to behave
    differently in these regimes.

    Why sinusoids specifically? Sines and cosines at geometrically spaced
    frequencies give a continuous, smooth, *spread-out* encoding of t. The
    network can pick up on multiple "scales" of time at once. Same trick as
    Transformer positional encodings.

    Tiny detail: in DDPM, t was an integer in {0, …, 999}. In flow matching,
    t is a float in [0, 1]. We multiply by 1000 so the same set of sinusoidal
    frequencies covers our time range with similar resolution.
    """
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # Rescale [0, 1] → [0, 1000] so standard sinusoidal frequencies apply.
        t = t * 1000.0

        # Build geometrically spaced frequencies: roughly 1, 2, 4, …, 10000.
        # The network sees t modulated by all these wavelengths simultaneously,
        # so it can extract whichever resolution is useful.
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=t.device) / (half - 1)
        )

        # Outer product: each example's t against each frequency.
        args = t.float()[:, None] * freqs[None, :]      # shape (B, half)

        # Concatenate sin and cos → shape (B, dim). This is our time embedding.
        return torch.cat([args.sin(), args.cos()], dim=-1)


class ResidualBlock(nn.Module):
    """
    Two convs + injected time embedding + residual skip.

    Why residual? Because the network sometimes needs to barely modify its
    input (e.g. when the noisy image is already nearly correct) and sometimes
    needs to change it substantially. A residual connection lets the block
    default to "do nothing" and only contribute when its transformation
    actually helps. This makes optimization much easier — gradients flow
    through the skip even when the block hasn't learned anything yet.

    Why GroupNorm and not BatchNorm? Because BatchNorm depends on batch
    statistics that drift during training and don't generalize well across
    batch sizes. GroupNorm normalizes within each example independently,
    which is more stable for generative modeling.

    Why SiLU (sigmoid-weighted linear unit)? Smooth, non-monotonic activation
    that performs noticeably better than ReLU for diffusion-style models in
    practice. Differentiable everywhere, no dead neurons.
    """
    def __init__(self, in_ch: int, out_ch: int, time_dim: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)

        # Projects the time embedding to match this block's channel count, so
        # we can add it directly into the feature map. Each block injects
        # time information separately — important because what "time" means
        # at different abstraction levels of the network is different.
        self.time_mlp = nn.Linear(time_dim, out_ch)

        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)

        # If channel counts differ between input and output, project the
        # residual stream too. Otherwise just pass it through unchanged.
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        # First conv: norm → activate → convolve.
        h = self.conv1(F.silu(self.norm1(x)))

        # Inject time: time_mlp produces a (B, out_ch) vector that becomes a
        # per-channel bias added to every spatial location. This is how the
        # network "knows" what time it is. The same bias is added at every
        # pixel — the time conditioning is spatially uniform, but it can
        # still control which features the rest of the network produces.
        h = h + self.time_mlp(F.silu(t_emb))[:, :, None, None]

        # Second conv: same pattern.
        h = self.conv2(F.silu(self.norm2(h)))

        # Residual connection — the whole reason we have a residual block.
        return h + self.skip(x)


class UNet(nn.Module):
    """
    Standard U-Net architecture: encoder downsamples for context, decoder
    upsamples back up, skip connections preserve detail.

    Why a U-Net for this? Because the output (velocity field) has the same
    spatial shape as the input (image). We need to make a same-shape
    prediction at every pixel, but informed by global structure. The encoder
    captures global structure, the decoder restores pixel detail, and the
    skips bridge the gap.

    For 28x28 MNIST, two down-up stages is plenty:
       28x28 → 14x14 → 7x7 (bottleneck) → 14x14 → 28x28
    Bigger images (e.g. 256x256) typically use four or five stages.
    """
    def __init__(self, in_channels: int = 1, base_ch: int = 64, time_dim: int = 128):
        super().__init__()
        # Time embedding pipeline. Sinusoidal encoding then an MLP, so the
        # network can transform the raw sinusoidal signal into whatever
        # internal representation it finds most useful.
        self.time_embed = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        # Encoder (downsampling path) ----------------------------------------
        self.in_conv = nn.Conv2d(in_channels, base_ch, 3, padding=1)
        self.down1   = ResidualBlock(base_ch,     base_ch,     time_dim)
        # Stride-2 conv = learned downsampling (preferred to max-pool for
        # generative models because pooling discards information).
        self.pool1   = nn.Conv2d(base_ch, base_ch, 4, stride=2, padding=1)
        self.down2   = ResidualBlock(base_ch,     base_ch * 2, time_dim)
        self.pool2   = nn.Conv2d(base_ch * 2, base_ch * 2, 4, stride=2, padding=1)

        # Bottleneck (deepest, most abstract representation) -----------------
        self.mid = ResidualBlock(base_ch * 2, base_ch * 2, time_dim)

        # Decoder (upsampling path) ------------------------------------------
        # Transpose convs upsample by learned interpolation.
        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch * 2, 4, stride=2, padding=1)
        # Note input channels: upsampled (base_ch*2) concatenated with skip B
        # (base_ch*2) gives base_ch*4. Concat (not add) preserves both streams
        # of information for the next block to mix.
        self.up_block1 = ResidualBlock(base_ch * 4, base_ch, time_dim)
        self.up2 = nn.ConvTranspose2d(base_ch, base_ch, 4, stride=2, padding=1)
        self.up_block2 = ResidualBlock(base_ch * 2, base_ch, time_dim)

        # Final 1×1-ish conv to map back to image channel count.
        self.out_conv = nn.Sequential(
            nn.GroupNorm(8, base_ch),
            nn.SiLU(),
            nn.Conv2d(base_ch, in_channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # Time embedding computed once, reused in every block.
        t_emb = self.time_embed(t)

        # Encoder: save outputs of each ResidualBlock as skip connections.
        x0 = self.in_conv(x)
        x1 = self.down1(x0, t_emb)          # skip A (B,  64, 28, 28)
        x2 = self.pool1(x1)
        x3 = self.down2(x2, t_emb)          # skip B (B, 128, 14, 14)
        x4 = self.pool2(x3)

        # Bottleneck.
        m = self.mid(x4, t_emb)

        # Decoder: upsample, concat skip, residual-block.
        u1 = self.up1(m)
        u1 = self.up_block1(torch.cat([u1, x3], dim=1), t_emb)
        u2 = self.up2(u1)
        u2 = self.up_block2(torch.cat([u2, x1], dim=1), t_emb)

        # Final projection to velocity prediction (same shape as input).
        return self.out_conv(u2)


# =============================================================================
# 2. THE TRAINING LOSS — equation (2), the heart of flow matching
# =============================================================================
# This is the entire learning signal. Five lines of code that hide a small
# pile of theory. Let's unpack what's actually going on, because the code is
# trivial but the meaning is rich.
#
# We want to learn the velocity field u_t(x) that transports noise to data.
# But we can't compute u_t directly — we don't even know what shape it has,
# we just have samples from p_0 (noise) and p_1 (data).
#
# The conditional flow matching trick: for each random pairing (x_0, x_1) of
# (noise sample, data sample), the CONDITIONAL velocity along the straight
# line from x_0 to x_1 is just x_1 - x_0. We train the network to match this.
#
# This sounds like it shouldn't work — each pairing is a random, arbitrary
# choice, and the velocity x_1 - x_0 for that pairing has no global meaning.
# But the theorem says: when you fit MSE on these random targets, the
# network's optimal prediction at each (x, t) is the conditional expectation
# of the target given the inputs — i.e. the AVERAGE x_1 - x_0 over all
# training trajectories that happen to pass through (x, t). And that average
# IS the true marginal velocity field. So MSE regression silently aggregates
# random per-example targets into the correct global answer.

def flow_matching_loss(model: nn.Module, x_1: torch.Tensor) -> torch.Tensor:
    """
    L = E_{t, x_0, x_1} || v_θ((1-t)·x_0 + t·x_1,  t) - (x_1 - x_0) ||²

    Args:
        model : the velocity network v_θ
        x_1   : a batch of real data, shape (B, C, H, W), values in [-1, 1]

    Returns the scalar loss value.
    """
    B = x_1.size(0)
    device = x_1.device

    # ------------------------------------------------------------------------
    # Step 1: sample a fresh noise point x_0 for each data point.
    # ------------------------------------------------------------------------
    # Crucially, we pair x_0 and x_1 INDEPENDENTLY — no attempt to match
    # noise to data by any criterion. This independent pairing is what the
    # conditional flow matching theorem assumes. The randomness in the
    # pairings is precisely what gets averaged out during training.
    #
    # Said differently: the network sees (noise X, data Y) and is told the
    # velocity is Y - X. Next batch it sees (noise X', data Y) and is told
    # the velocity is Y - X'. These targets disagree for the same data point.
    # The network learns to predict the AVERAGE, which is the right answer.
    x_0 = torch.randn_like(x_1)

    # ------------------------------------------------------------------------
    # Step 2: sample a random time t ∈ [0, 1] per example.
    # ------------------------------------------------------------------------
    # Continuous time. Compare to DDPM, which used integer steps in
    # {0, …, T-1} with T=1000. We don't need integer steps because there's
    # no schedule to look up — the conditional velocity along a straight
    # line is the SAME at every t. The only reason to sample different t's
    # is so the network learns to predict velocity at every point ALONG
    # the line, which it will need at sampling time.
    #
    # Different t's in one batch teach the model the field at different
    # "stages" of the journey from noise to data.
    t = torch.rand(B, device=device)

    # Reshape to (B, 1, 1, 1) for broadcasting with image tensors.
    t_b = t.view(B, 1, 1, 1)

    # ------------------------------------------------------------------------
    # Step 3: place the particle on the straight line at time t — equation (1).
    # ------------------------------------------------------------------------
    # x_t is a linear interpolation:
    #     t = 0    → x_t = x_0  (the noise endpoint)
    #     t = 0.5  → x_t = halfway between noise and data
    #     t = 1    → x_t = x_1  (the data endpoint)
    # This is the "conditional probability path" the theory talks about,
    # made concrete: each (x_0, x_1) pair has its own path, and the path
    # is just the straight line between them.
    x_t = (1 - t_b) * x_0 + t_b * x_1

    # ------------------------------------------------------------------------
    # Step 4: the target velocity.
    # ------------------------------------------------------------------------
    # Because x_t is a STRAIGHT LINE in t, its derivative dx_t/dt is constant:
    #     dx_t/dt = -x_0 + x_1 = x_1 - x_0
    # The velocity along this line is the same at every t. The network's
    # task: given position x_t and time t, predict this vector.
    #
    # Note: from the network's perspective, this target is "lying" — at any
    # given x_t, many different (x_0, x_1) pairs could have produced it,
    # each with a different x_1 - x_0. The truth is the AVERAGE of those
    # vectors weighted by how likely each pair is to have produced x_t.
    # That average is the marginal velocity we actually want, and MSE
    # regression automatically targets exactly that average. So our "lie"
    # comes out to the truth when integrated over enough random pairings.
    target = x_1 - x_0

    # ------------------------------------------------------------------------
    # Step 5: predict and regress.
    # ------------------------------------------------------------------------
    # The network sees only (x_t, t) — it has no idea what x_0 or x_1 were.
    # It must produce a single best guess for the velocity at this location
    # and time. After training, that best guess will be the marginal
    # velocity averaged over all consistent (x_0, x_1) pairs.
    pred = model(x_t, t)

    # Simple MSE. This is the WHOLE training objective for flow matching.
    # No noise schedule, no variational bound, no auxiliary losses.
    return F.mse_loss(pred, target)


# =============================================================================
# 3. SAMPLING — equation (3), integrate the trained velocity field
# =============================================================================
# After training, v_θ(x, t) approximates the marginal velocity field at every
# (x, t). To generate a sample, we go back to the ODE that motivated the
# whole construction:
#
#       dx/dt = v_θ(x, t)
#
# Start at a fresh noise point x ∼ N(0, I) at t=0. Numerically integrate to
# t=1. Where the integrator ends up is our generated sample.
#
# Why no randomness during sampling? Two ways to see it:
#
#   1) Mathematically: solving an ODE is deterministic. Given the initial
#      condition and the right-hand side, the trajectory is unique.
#
#   2) Intuitively: the randomness of generative modeling has been ABSORBED
#      into the trained velocity field. The field is an average over many
#      training trajectories — that averaging already "smooths out" the
#      diversity of the data. At sampling time, we don't need to add more
#      randomness; the only randomness needed is in picking the starting
#      noise point.
#
# DDPM, by contrast, has to inject fresh noise at each step because each of
# its reverse steps is a SAMPLE from a distribution, not a deterministic
# update. Flow matching's deterministic ODE update is fundamentally simpler.


@torch.no_grad()
def euler_sample(model: nn.Module, shape, device, n_steps: int = 50):
    """
    Euler's method: the simplest possible ODE solver.

        x_{k+1} = x_k + h · v_θ(x_k, t_k)        with  h = 1 / n_steps

    Why does this work with relatively few steps? Because the trained
    velocity field is SMOOTH. We trained on straight-line trajectories,
    so the field's averaged version has no sharp turns or singularities.
    Smooth fields are easy to integrate accurately with simple solvers.

    DDPM needs ~1000 steps. Flow matching is good with 50, often great
    with 25. Sometimes 10 is enough.

    Args:
        shape   : output shape, e.g. (16, 1, 28, 28) for 16 MNIST samples
        n_steps : how many integrator steps. More = more accurate, slower.
    """
    # Step 1: start at a noise sample. This is x at t=0.
    # Same distribution as the x_0 we paired with data during training,
    # so the network sees inputs that match its training distribution.
    x = torch.randn(shape, device=device)

    # Step size: divide the unit interval into n_steps pieces.
    h = 1.0 / n_steps

    # Step 2: integrate. At each iteration, evaluate the velocity at the
    # current position and time, then take a step in that direction.
    for k in range(n_steps):
        # All examples in the batch are at the same time during sampling.
        # (During training they were at independent random times — different
        # purposes.)
        t = torch.full((shape[0],), k * h, device=device)

        # Ask the network: given my current position and the current time,
        # what's the velocity here? Returns a tensor with the same shape
        # as x — a per-pixel velocity field.
        v = model(x, t)

        # Euler step. Compare to the DDPM update:
        #
        #   DDPM step:        x ← (1/√α_t) (x - β_t/√(1-ᾱ_t) ε_θ) + σ_t·z
        #   Flow matching:    x ← x + h · v_θ(x, t)
        #
        # Flow matching's update is literally "go in the predicted direction
        # for a short distance." No coefficient arithmetic. No randomness
        # injection. The cleanest possible update rule.
        x = x + h * v

    # After integrating from t=0 to t=1, x is our generated sample.
    return x


@torch.no_grad()
def heun_sample(model: nn.Module, shape, device, n_steps: int = 25):
    """
    Heun's method (improved Euler) — a 2nd-order Runge-Kutta scheme.

    Why bother? Euler's error per step is O(h²), giving total error O(h).
    Heun's per-step error is O(h³), giving total error O(h²). For the same
    number of model evaluations, Heun typically reaches Euler's quality
    with about half the steps. Critical when you care about sampling speed.

    The idea: Euler uses the velocity at the START of each step. But the
    velocity along the step actually varies — using just the start velocity
    systematically misses where the trajectory curves. Heun's improvement:
    take a tentative Euler step to estimate the END position, evaluate the
    velocity there, then use the AVERAGE of start and end velocities for
    the actual update. This cancels the first-order error term.
    """
    x = torch.randn(shape, device=device)
    h = 1.0 / n_steps

    for k in range(n_steps):
        t      = torch.full((shape[0],), k * h,       device=device)
        t_next = torch.full((shape[0],), (k + 1) * h, device=device)

        # First velocity, at the current position and time.
        v1 = model(x, t)

        # Tentative Euler step to predict where we'd end up.
        x_pred = x + h * v1

        # Second velocity, at the predicted end position and the next time.
        v2 = model(x_pred, t_next)

        # Real step: average the two velocities. This is the magic — the
        # average cancels the O(h²) error term that Euler can't.
        x = x + h * 0.5 * (v1 + v2)

    return x


# =============================================================================
# 4. TRAINING LOOP
# =============================================================================

def train():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # MNIST preprocessing, mapping [0, 1] → [-1, 1].
    # Why [-1, 1]? Because we'll be mixing data with N(0, I) noise via linear
    # interpolation. If the data were in [0, 1] (positive only) and the noise
    # is symmetric around zero, the mixture x_t = (1-t)x_0 + tx_1 would have
    # a systematic offset between "data center" and "noise center" that the
    # network would have to fight. Centering data around zero matches the
    # noise's center and makes interpolated points well-behaved at every t.
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    dataset = datasets.MNIST("./local_storage/data", train=True, download=True, transform=transform)
    loader = DataLoader(dataset, batch_size=128, shuffle=True, num_workers=2, drop_last=True)

    # The model. Note what's NOT here that was in the DDPM version:
    #   - no DiffusionSchedule object
    #   - no precomputed β_t, α_t, ᾱ_t tables
    #   - no extract() helper
    # Flow matching genuinely needs none of these. The state of the world is
    # just: the network's weights. Everything else is computed on the fly
    # from the natural quantities (noise, data, t).
    model = UNet().to(device)

    # Standard Adam. The original flow matching paper used lr=2e-4 for
    # ImageNet-scale work, same as DDPM. Works fine here.
    opt = torch.optim.Adam(model.parameters(), lr=2e-4)

    n_epochs = 50
    for epoch in range(n_epochs):
        model.train()
        for step, (x, _) in enumerate(loader):
            # We ignore the digit labels (`_`). This is unconditional
            # generation — the model learns the distribution of all digits
            # mixed together. To get class-conditional generation, you'd
            # feed the label into the network via another embedding.
            x = x.to(device)

            # The whole training step. Compare to a GAN: no second network,
            # no adversarial loss, no balancing tricks. Compare to a VAE:
            # no encoder, no KL term, no reparameterization. Compare to DDPM:
            # same simplicity but with even fewer moving parts.
            loss = flow_matching_loss(model, x)
            opt.zero_grad()
            loss.backward()
            opt.step()

            if step % 100 == 0:
                print(f"epoch {epoch} step {step:4d}  loss {loss.item():.4f}")

        # End-of-epoch quality check: draw 16 samples and save them as a grid.
        # 50 Euler steps is plenty for MNIST flow matching — compare to 1000
        # for DDPM. The straight-line training paths give us a smooth velocity
        # field that's easy to integrate accurately.
        model.eval()
        samples = euler_sample(model, (16, 1, 28, 28), device, n_steps=50)
        # Network output can drift slightly outside [-1, 1]; clamp before
        # rescaling to [0, 1] for image saving.
        samples = (samples.clamp(-1, 1) + 1) / 2
        output_dir = f"local_storage/fm_outputs_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        os.makedirs(output_dir, exist_ok=True)
        save_image(samples, f"{output_dir}/fm_samples_epoch_{epoch:02d}.png", nrow=4)
        print(f"  saved fm_samples_epoch_{epoch:02d}.png")


if __name__ == "__main__":
    train()
