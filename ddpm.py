"""
================================================================================
  DDPM IN PYTORCH — heavily commented, math-first walkthrough
================================================================================

Read it top to bottom alongside the tutorial.

The three equations that drive everything:

    (1) Forward noising (closed form, any step):
            x_t = √ᾱ_t · x_0 + √(1 - ᾱ_t) · ε,   ε ~ N(0, I)

    (2) Training loss (predict the noise):
            L = || ε - ε_θ(x_t, t) ||²

    (3) One reverse sampling step:
            x_{t-1} = (1/√α_t) · ( x_t - β_t/√(1-ᾱ_t) · ε_θ(x_t, t) )  +  σ_t · z

Notation glossary used throughout:
    β_t   "beta"             — variance of noise added at step t (the schedule)
    α_t   "alpha"            — = 1 - β_t, fraction of signal that survives one step
    ᾱ_t   "alpha-bar"        — = α_1 · α_2 · … · α_t, signal that survives by step t
    ε     "epsilon"          — a sample of pure Gaussian noise, ε ~ N(0, I)
    ε_θ   "epsilon-theta"    — the neural network predicting ε from (x_t, t)
    σ_t   "sigma"            — the standard deviation of fresh noise added at sampling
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
# 1. NOISE SCHEDULE  —  precomputes every β_t, α_t, ᾱ_t we'll ever need
# =============================================================================
# Why a class? Because we need ~6 different derived quantities (square roots,
# cumulative products, etc.) and want them precomputed once on the right device.
# They never change during training, so computing them on the fly would be waste.

class DiffusionSchedule:
    """Precomputes all the constants for the forward/reverse process."""

    def __init__(self, T: int = 1000, device: str = "cpu"):
        # T is the number of noising steps. 1000 is the original DDPM choice.
        # More steps = each step makes a smaller change = easier learning, but
        # slower sampling. Modern variants get away with far fewer (50–200).
        self.T = T

        # ------------------------------------------------------------------
        # β_t — the "noise schedule": how much variance to add at each step.
        # Linearly increasing from a tiny value at t=1 to ~2% at t=T.
        # Early steps barely perturb the image (β ≈ 0.0001), late steps add
        # a lot (β ≈ 0.02). This matches the intuition: the image is mostly
        # signal early on (we can add noise gently) and mostly noise late on
        # (we add noise aggressively because there's little signal left to
        # protect).
        # ------------------------------------------------------------------
        betas = torch.linspace(1e-4, 0.02, T, device=device)

        # α_t = 1 - β_t  ("fraction of signal surviving one step")
        alphas = 1.0 - betas

        # ᾱ_t = α_1 · α_2 · … · α_t  ("fraction of signal surviving by step t")
        # This is what shows up in the closed-form forward equation (eq. 1).
        # torch.cumprod gives us all T values in one shot.
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        # ᾱ_{t-1}, used in the posterior variance below. We pad the front
        # with 1.0 because at t=1 the "previous" cumulative product is empty,
        # which conventionally equals 1.
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        # ------------------------------------------------------------------
        # Constants used in q_sample (forward noising):
        #   x_t = √ᾱ_t · x_0 + √(1-ᾱ_t) · ε
        # We precompute the two coefficients for every t.
        # ------------------------------------------------------------------
        self.sqrt_alphas_cumprod           = torch.sqrt(alphas_cumprod)        # √ᾱ_t
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)  # √(1-ᾱ_t)

        # ------------------------------------------------------------------
        # Constants used in p_sample (one reverse step):
        #   x_{t-1} = (1/√α_t) · ( x_t - β_t/√(1-ᾱ_t) · ε_θ )  +  σ_t · z
        # ------------------------------------------------------------------
        self.sqrt_recip_alphas = torch.sqrt(1.0 / alphas)  # 1/√α_t, the outer scale

        self.betas = betas  # used as β_t inside the inner correction term

        # σ_t² — the variance of the fresh noise we add during sampling.
        # This formula is the "true" posterior variance β̃_t derived from
        # q(x_{t-1} | x_t, x_0):  σ_t² = (1 - ᾱ_{t-1})/(1 - ᾱ_t) · β_t.
        # (Using just β_t directly also works; both are standard.)
        self.posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)


def extract(a: torch.Tensor, t: torch.Tensor, x_shape) -> torch.Tensor:
    """
    Gather a[t] per batch element and reshape for broadcasting over images.

    Why this exists:  `a` is a 1-D tensor of length T (e.g. all √ᾱ values).
    `t` is a batch of timesteps with shape (B,) — each example in the batch
    may be at a different step. We want a tensor of shape (B, 1, 1, 1) so it
    broadcasts cleanly against an image batch of shape (B, C, H, W).

    Example: if a[t] = [0.7, 0.3, 0.9] for a 3-example batch, this returns
             a tensor of shape (3, 1, 1, 1) so multiplying by x of shape
             (3, 1, 28, 28) scales each example by its own scalar.

    Note: Each image in a batch may be at a different timestep 't'. We pull the
    right constant for each image and reshape it so it can multiply against
    images of shape (B,C,H,W) correctly.
    """
    b = t.shape[0]
    out = a.gather(-1, t)                       # shape (B,) — one scalar per example
    return out.reshape(b, *([1] * (len(x_shape) - 1)))  # → (B, 1, 1, 1) for images


# =============================================================================
# 2. FORWARD DIFFUSION  —  the closed-form noising equation
# =============================================================================
# This implements equation (1) exactly. No iteration, no for-loop over t.
# That's the magic of the closed form: training samples are produced in O(1).
# "Closed-form" means jumping straight from x_0 to x_t using a single formula
# (x_t = √ᾱ_t · x_0 + √(1-ᾱ_t) · ε) instead of looping through every step.

def q_sample(sched: DiffusionSchedule, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor):
    """
    Compute  x_t = √ᾱ_t · x_0 + √(1-ᾱ_t) · ε  for each example in the batch.

    Args:
        x0    : clean images, shape (B, C, H, W), values in [-1, 1]
        t     : timesteps,    shape (B,), values in {0, …, T-1}
        noise : ε samples,    shape (B, C, H, W), each ~ N(0, I)
    """
    # Look up the precomputed coefficients for each example's timestep.
    sqrt_ac   = extract(sched.sqrt_alphas_cumprod,           t, x0.shape)  # √ᾱ_t,   shape (B,1,1,1)
    sqrt_omac = extract(sched.sqrt_one_minus_alphas_cumprod, t, x0.shape)  # √(1-ᾱ_t)

    # The whole forward process, in one line. Broadcasting handles per-example t.
    return sqrt_ac * x0 + sqrt_omac * noise


# =============================================================================
# 3. SINUSOIDAL TIME EMBEDDING  —  how the network "knows" which step it's at
# =============================================================================
# The network sees x_t and must predict ε. But the answer depends crucially
# on t — early in the chain the noise is faint, late in the chain it's almost
# everything. So we feed t into every block of the U-Net.
#
# Why sinusoidal instead of a scalar t? Because a single scalar (like t=247)
# gets dominated by the rest of the input. Encoding it as a vector of sines and
# cosines at different frequencies gives the network a "spread" representation
# it can decode in many ways. Same trick as positional encoding in Transformers:
#   PE(t, 2i)   = sin( t / 10000^(2i/dim) )
#   PE(t, 2i+1) = cos( t / 10000^(2i/dim) )
# This maps a single scalar 't' to a high-dimensional vector that
# allows the network to distinguish between different time steps easily.

class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t has shape (B,) with integer step values.
        # We build a (B, dim) embedding: half the dim is sin, half is cos,
        # each at geometrically spaced frequencies from 1 up to ~10000.
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=t.device) / (half - 1)
        )
        # Outer product: for each example and each frequency, t * freq.
        args = t.float()[:, None] * freqs[None, :]               # (B, half)
        # Concatenate sin and cos along the embedding dimension.
        return torch.cat([args.sin(), args.cos()], dim=-1)       # (B, dim)


# =============================================================================
# 4. U-NET FOR ε_θ(x_t, t)  —  the only learned component
# =============================================================================
# The whole "AI" part of a diffusion model is here. ε_θ is a neural network
# that takes a noisy image x_t and a timestep t, and predicts the noise ε.
# Input shape matches output shape — same image dimensions.
#
# We use a U-Net because:
#   - The output is image-shaped (predicting a per-pixel noise map).
#   - We need both local detail (which pixels are noisy?) and global context
#     (which structures are there?). U-Nets handle this by downsampling for
#     context and skip-connecting back up for detail.

class ResidualBlock(nn.Module):
    """
    Two conv layers + injected time embedding + residual skip.

    A standard "ResNet-style" block adapted for diffusion: every block needs
    to see t, so we project the time embedding to the block's channel count
    and add it after the first conv. Residual = "output = transformation(x) + x"
    so the block can easily learn the identity if needed.
    """
    def __init__(self, in_ch: int, out_ch: int, time_dim: int):
        super().__init__()
        # GroupNorm is preferred over BatchNorm for small batches and diffusion
        # work — it doesn't depend on batch statistics that drift during training.
        self.norm1 = nn.GroupNorm(8, in_ch)  # 8 groups is standard; in_ch must be divisible by 8
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)

        # This linear layer turns the time embedding (a vector of size time_dim)
        # into a per-channel bias added to every spatial location.
        self.time_mlp = nn.Linear(time_dim, out_ch)

        self.norm2 = nn.GroupNorm(8, out_ch) # Every channel count in this U-Net is a multiple of 8
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)

        # If the channel count changes (in_ch != out_ch), we need a 1×1 conv to
        # match dimensions on the residual path.
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        # First conv block: normalize → activate → conv.
        h = self.conv1(F.silu(self.norm1(x)))

        # Inject time info. time_mlp produces a vector of shape (B, out_ch),
        # which we broadcast across H and W via [:, :, None, None].
        # Every pixel of the feature map gets the same time-conditioned shift.
        h = h + self.time_mlp(F.silu(t_emb))[:, :, None, None]

        # Second conv block.
        h = self.conv2(F.silu(self.norm2(h)))

        # Residual connection: add original input (matched to out_ch if needed).
        return h + self.skip(x)


class UNet(nn.Module):
    """
    Small U-Net suitable for 28×28 MNIST. Predicts ε of the same shape as input.

    Architecture sketch:

        input (1, 28, 28)
            │ conv → 64 ch
            ▼
        block (64 ch, 28×28) ─────────────────── skip A   ──┐
            │ downsample (stride-2 conv)                    │
            ▼                                               │
        block (128 ch, 14×14) ────────── skip B  ─┐         │
            │ downsample                          │         │
            ▼                                     │         │
        bottleneck (128 ch, 7×7)                  │         │
            │ upsample                            │         │
            ▼                                     │         │
        concat with skip B ───────────────────────┘         │
        block (64 ch, 14×14)                                │
            │ upsample                                      │
            ▼                                               │
        concat with skip A ─────────────────────────────────┘
        block (64 ch, 28×28)
            │ conv → 1 ch
            ▼
        output (1, 28, 28)  ← predicted ε

    Skip connections preserve fine detail that downsampling would otherwise lose.
    """
    def __init__(self, in_channels: int = 1, base_ch: int = 64, time_dim: int = 128):
        super().__init__()

        # Time embedding pipeline: turn integer step into a learned feature vector.
        # We pass the sinusoidal encoding through a small MLP so the network can
        # reshape it into whatever representation is useful.
        self.time_embed = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        # --- Encoder: progressively downsample, increasing channel depth -----
        self.in_conv = nn.Conv2d(in_channels, base_ch, 3, padding=1)         # → (64, 28, 28)
        self.down1   = ResidualBlock(base_ch,     base_ch,     time_dim)
        self.pool1   = nn.Conv2d(base_ch, base_ch, 4, stride=2, padding=1)   # → (64, 14, 14)
        self.down2   = ResidualBlock(base_ch,     base_ch * 2, time_dim)
        self.pool2   = nn.Conv2d(base_ch * 2, base_ch * 2, 4, stride=2, padding=1)  # → (128, 7, 7)

        # --- Bottleneck: most compressed representation ----------------------
        self.mid = ResidualBlock(base_ch * 2, base_ch * 2, time_dim)

        # --- Decoder: upsample back up, concatenating with skip connections --
        self.up1       = nn.ConvTranspose2d(base_ch * 2, base_ch * 2, 4, stride=2, padding=1)  # → (128, 14, 14)
        # Input channels = 128 (from upsample) + 128 (from skip B) = 256 = base_ch * 4
        self.up_block1 = ResidualBlock(base_ch * 4, base_ch, time_dim)
        self.up2       = nn.ConvTranspose2d(base_ch, base_ch, 4, stride=2, padding=1)          # → (64, 28, 28)
        # Input channels = 64 (from upsample) + 64 (from skip A) = 128 = base_ch * 2
        self.up_block2 = ResidualBlock(base_ch * 2, base_ch, time_dim)

        # Final 3×3 conv projects back to image channel count (1 for MNIST).
        self.out_conv = nn.Sequential(
            nn.GroupNorm(8, base_ch),
            nn.SiLU(),
            nn.Conv2d(base_ch, in_channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # Build the time conditioning once and reuse it in every block.
        t_emb = self.time_embed(t)

        # Encoder pass. Save x1 and x3 — they're our skip-connection sources.
        x0 = self.in_conv(x)
        x1 = self.down1(x0, t_emb)        # skip A   (B,  64, 28, 28)
        x2 = self.pool1(x1)
        x3 = self.down2(x2, t_emb)        # skip B   (B, 128, 14, 14)
        x4 = self.pool2(x3)

        # Bottleneck — most "abstract" representation, 7×7 here.
        m = self.mid(x4, t_emb)

        # Decoder pass. Upsample, then CONCAT with the matching skip (not add),
        # then run a residual block to merge them. Concat preserves both
        # streams of information for the conv to choose from.
        u1 = self.up1(m)                                       # (B, 128, 14, 14)
        u1 = self.up_block1(torch.cat([u1, x3], dim=1), t_emb) # cat → (B, 256, 14, 14) → (B, 64, 14, 14)
        u2 = self.up2(u1)                                      # (B, 64, 28, 28)
        u2 = self.up_block2(torch.cat([u2, x1], dim=1), t_emb) # cat → (B, 128, 28, 28) → (B, 64, 28, 28)

        # Final projection to ε prediction of the same shape as input.
        return self.out_conv(u2)


# =============================================================================
# 5. TRAINING LOSS  —  equation (2), in five lines
# =============================================================================
# This is the entire optimization objective for DDPM. Notice how stupidly
# simple it is: MSE between true noise and predicted noise. No GAN, no VAE
# encoder/decoder, no balancing two losses. Just a regression problem.

def diffusion_loss(model: nn.Module, sched: DiffusionSchedule, x0: torch.Tensor) -> torch.Tensor:
    """
    L_simple = E_{t, x_0, ε} || ε - ε_θ(x_t, t) ||²
    """
    B = x0.size(0)

    # Step 1: sample a random timestep for each example in the batch.
    # Different t's in one batch teach the model to handle all noise levels.
    t = torch.randint(0, sched.T, (B,), device=x0.device)

    # Step 2: sample fresh Gaussian noise of the same shape as the image.
    # This ε is BOTH the noise we'll mix in AND the target the model will predict.
    noise = torch.randn_like(x0)

    # Step 3: produce the noisy image x_t via the closed-form forward equation.
    x_t = q_sample(sched, x0, t, noise)

    # Step 4: ask the network for its noise prediction.
    pred_noise = model(x_t, t)

    # Step 5: mean squared error between truth and prediction. That's it.
    return F.mse_loss(pred_noise, noise)


# =============================================================================
# 6. SAMPLING  —  equation (3), applied T times
# =============================================================================
# Once the network is trained, generating an image is iterative denoising.
# We never need x_0 (the training data) again. Starting from pure noise:
#   - Ask: "what noise do you see here?"
#   - Subtract a scaled version of that prediction
#   - Sprinkle in a tiny bit of fresh noise (the σ_t · z term)
#   - Repeat T times
# Out comes an image.

@torch.no_grad()  # No gradient computation needed during sampling — pure inference.
def p_sample_loop(model: nn.Module, sched: DiffusionSchedule, shape, device):
    """DDPM sampling: x_T ~ N(0,I), iterate the reverse process to x_0."""

    # Step 1: start from pure Gaussian noise. This is x_T.
    x = torch.randn(shape, device=device)

    # Step 2: iterate from t = T-1 down to t = 0.
    # At each step, we go from x_t to x_{t-1}, gradually revealing an image.
    for i in reversed(range(sched.T)):
        # Make a (B,) tensor where every entry is the current step.
        t = torch.full((shape[0],), i, device=device, dtype=torch.long)

        # The network predicts the noise currently in x.
        eps = model(x, t)

        # Look up the three scalar coefficients for this step.
        sqrt_recip_alpha = extract(sched.sqrt_recip_alphas,             t, x.shape)  # 1/√α_t
        beta             = extract(sched.betas,                         t, x.shape)  # β_t
        sqrt_omac        = extract(sched.sqrt_one_minus_alphas_cumprod, t, x.shape)  # √(1-ᾱ_t)

        # Compute μ_θ(x_t, t) — the mean of the reverse Gaussian.
        # This is exactly the parameterization we derived in the math:
        #     μ_θ = (1/√α_t) · ( x_t  -  β_t/√(1-ᾱ_t) · ε_θ )
        mean = sqrt_recip_alpha * (x - beta / sqrt_omac * eps)

        if i > 0:
            # For all but the last step, add fresh noise scaled by σ_t.
            # This stochasticity is what makes DDPM a proper sampler rather
            # than a deterministic function.
            var = extract(sched.posterior_variance, t, x.shape)
            x = mean + torch.sqrt(var) * torch.randn_like(x)
        else:
            # At the very last step (t=1 → t=0), we don't add noise — we're
            # producing the clean image, not another noisy sample.
            x = mean

    # After T iterations, x is our generated image (still in [-1, 1] range).
    return x


# =============================================================================
# 7. TRAINING LOOP  —  glue everything together on MNIST
# =============================================================================

def train():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # MNIST preprocessing. Two important points:
    #   (a) ToTensor() puts pixel values in [0, 1].
    #   (b) Normalize((0.5,), (0.5,)) shifts them to [-1, 1].
    # We map to [-1, 1] because the noise we add is N(0, I) — symmetric around
    # zero. If the data were in [0, 1], the model would have to fight a
    # systematic offset between "data center" and "noise center". With [-1, 1],
    # x_T ≈ N(0, I) is a clean modeling assumption.
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    dataset = datasets.MNIST("./local_storage/data", train=True, download=True, transform=transform)
    loader = DataLoader(dataset, batch_size=128, shuffle=True, num_workers=2, drop_last=True)

    # Build the model and schedule.
    model = UNet().to(device)
    sched = DiffusionSchedule(T=1000, device=device)

    # Adam with lr=2e-4 is the standard DDPM choice — gives stable training.
    opt = torch.optim.Adam(model.parameters(), lr=2e-4)

    n_epochs = 50
    for epoch in range(n_epochs):
        model.train()
        for step, (x, _) in enumerate(loader):
            # We don't use the digit labels (`_`). Unconditional generation.
            x = x.to(device)

            # The entire training step: compute the noise-prediction MSE
            # and take a gradient step. Compare this to GAN training where
            # you'd be juggling two networks, two losses, and balance tricks.
            loss = diffusion_loss(model, sched, x)
            opt.zero_grad()
            loss.backward()
            opt.step()

            if step % 100 == 0:
                print(f"epoch {epoch} step {step:4d}  loss {loss.item():.4f}")

        # At the end of each epoch, draw 16 samples and save them as a grid
        # so we can watch quality improve over epochs.
        model.eval()
        samples = p_sample_loop(model, sched, (16, 1, 28, 28), device)
        # Samples are in [-1, 1]; clamp and rescale to [0, 1] for saving.
        samples = (samples.clamp(-1, 1) + 1) / 2
        output_dir = f"local_storage/ddpm_outputs_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        os.makedirs(output_dir, exist_ok=True)
        save_image(samples, f"{output_dir}/samples_epoch_{epoch:02d}.png", nrow=4)
        print(f"  saved samples_epoch_{epoch:02d}.png")


if __name__ == "__main__":
    train()
