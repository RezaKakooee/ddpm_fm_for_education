# Diffusion Models from Scratch

## The Core Idea (intuition first)

Imagine taking a clear photograph and gradually destroying it by sprinkling in a tiny bit of random noise at every step. After enough steps, all that's left is pure static — like an untuned TV screen, indistinguishable from samples drawn from a standard Gaussian.

The clever idea: if we can **learn how to reverse this process** — how to remove a tiny bit of noise at each step — then we can start from pure random static and gradually denoise our way into a brand-new realistic image.

That's the whole game. There are two processes:
- **Forward (noising)**: data → noise. No learning needed; we just add noise on a schedule.
- **Reverse (denoising)**: noise → data. This is what a neural network learns.

---

## 1. The Forward Process

Let $x_0$ be your data (say, an image). We define a Markov chain that adds a tiny bit of Gaussian noise at each of $T$ steps:

$$q(x_t \mid x_{t-1}) = \mathcal{N}\!\left(x_t;\; \sqrt{1-\beta_t}\, x_{t-1},\; \beta_t \mathbf{I}\right)$$

Here $\{\beta_t\}_{t=1}^T$ is a fixed **noise schedule** — small values, typically $\beta_1 \approx 10^{-4}$ growing to $\beta_T \approx 0.02$.

**In words**: at each step, shrink the current image slightly (by $\sqrt{1-\beta_t}$) and add Gaussian noise of variance $\beta_t$. The shrinking is what keeps the overall variance bounded — without it, things would blow up.

### The beautiful closed form

You don't actually have to iterate to get $x_t$. Define:

$$\alpha_t = 1 - \beta_t, \qquad \bar{\alpha}_t = \prod_{s=1}^t \alpha_s$$

Then a quick induction (composing Gaussians; the variances add up just right) gives:

$$q(x_t \mid x_0) = \mathcal{N}\!\left(x_t;\; \sqrt{\bar{\alpha}_t}\, x_0,\; (1-\bar{\alpha}_t)\mathbf{I}\right)$$

Equivalently, with $\epsilon \sim \mathcal{N}(0, \mathbf{I})$:

$$\boxed{\; x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1-\bar{\alpha}_t}\, \epsilon \;}$$

**Why this matters**: as $t \to T$, $\bar{\alpha}_t \to 0$, so $x_T \approx \mathcal{N}(0, \mathbf{I})$. Pure noise, independent of $x_0$. Sampling is trivial — start from a standard Gaussian.

---

## 2. The Reverse Process

We want $q(x_{t-1} \mid x_t)$, but this requires marginalizing over the entire data distribution — intractable.

**Key trick**: when $\beta_t$ is small, $q(x_{t-1} \mid x_t)$ is approximately Gaussian. So we parameterize it with a neural network:

$$p_\theta(x_{t-1} \mid x_t) = \mathcal{N}\!\left(x_{t-1};\; \mu_\theta(x_t, t),\; \Sigma_\theta(x_t, t)\right)$$

In practice $\Sigma_\theta$ is often fixed (e.g. $\sigma_t^2 \mathbf{I}$ with $\sigma_t^2 = \beta_t$), and only $\mu_\theta$ is learned.

The joint reverse model is:
$$p_\theta(x_{0:T}) = p(x_T) \prod_{t=1}^T p_\theta(x_{t-1}\mid x_t), \qquad p(x_T) = \mathcal{N}(0, \mathbf{I})$$

---

## 3. The Loss: Variational Lower Bound

We want to maximize $\log p_\theta(x_0)$. As with a VAE, we use Jensen's inequality to get an ELBO:

$$\log p_\theta(x_0) \geq \mathbb{E}_{q}\!\left[\log \frac{p_\theta(x_{0:T})}{q(x_{1:T}\mid x_0)}\right]$$

Expand using the Markov factorizations and rearrange via Bayes' rule ($q(x_{t-1}\mid x_t, x_0)$ becomes the central object). After algebra, the negative ELBO splits into:

$$\mathcal{L} = \underbrace{D_{KL}\!\left(q(x_T \mid x_0) \,\|\, p(x_T)\right)}_{L_T,\ \text{constant in }\theta} + \sum_{t=2}^T \underbrace{D_{KL}\!\left(q(x_{t-1}\mid x_t, x_0) \,\|\, p_\theta(x_{t-1}\mid x_t)\right)}_{L_{t-1}} \underbrace{- \log p_\theta(x_0 \mid x_1)}_{L_0}$$

The interesting term is $L_{t-1}$. The crucial fact: **conditioned on $x_0$, the reverse posterior is a tractable Gaussian**:

$$q(x_{t-1}\mid x_t, x_0) = \mathcal{N}\!\left(x_{t-1};\; \tilde{\mu}_t(x_t, x_0),\; \tilde{\beta}_t\mathbf{I}\right)$$

with
$$\tilde{\mu}_t(x_t, x_0) = \frac{\sqrt{\bar{\alpha}_{t-1}}\,\beta_t}{1-\bar{\alpha}_t}\, x_0 + \frac{\sqrt{\alpha_t}(1-\bar{\alpha}_{t-1})}{1-\bar{\alpha}_t}\, x_t, \qquad \tilde{\beta}_t = \frac{1-\bar{\alpha}_{t-1}}{1-\bar{\alpha}_t}\beta_t$$

So learning amounts to: make $\mu_\theta(x_t, t)$ match $\tilde{\mu}_t(x_t, x_0)$. Since both distributions are Gaussian with the same (fixed) variance, the KL collapses into a squared error between the means.

---

## 4. The Magical Simplification (Ho et al., DDPM 2020)

Recall $x_t = \sqrt{\bar{\alpha}_t} x_0 + \sqrt{1-\bar{\alpha}_t}\,\epsilon$. Invert to get:

$$x_0 = \frac{1}{\sqrt{\bar{\alpha}_t}}\!\left(x_t - \sqrt{1-\bar{\alpha}_t}\,\epsilon\right)$$

Substitute into $\tilde{\mu}_t$ and simplify (a few lines of algebra):

$$\tilde{\mu}_t(x_t, x_0) = \frac{1}{\sqrt{\alpha_t}}\!\left(x_t - \frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}\,\epsilon\right)$$

So instead of having the network predict $\mu_\theta$ directly, **we let it predict the noise $\epsilon$**. Define a network $\epsilon_\theta(x_t, t)$ and set:

$$\mu_\theta(x_t, t) = \frac{1}{\sqrt{\alpha_t}}\!\left(x_t - \frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}\,\epsilon_\theta(x_t, t)\right)$$

Plug this into the KL and drop the time-dependent weighting coefficients (an empirical choice that helps training). You arrive at the famously simple loss:

$$\boxed{\; \mathcal{L}_{\text{simple}}(\theta) = \mathbb{E}_{t,\, x_0,\, \epsilon}\!\left[\,\bigl\|\,\epsilon - \epsilon_\theta\!\bigl(\sqrt{\bar{\alpha}_t}\,x_0 + \sqrt{1-\bar{\alpha}_t}\,\epsilon,\; t\bigr)\,\bigr\|^2 \,\right] \;}$$

This is just **mean-squared error between predicted and true noise**. No adversarial games, no balancing acts.

---

## 5. Training Algorithm

```
repeat:
  x_0 ~ dataset
  t   ~ Uniform({1, ..., T})
  ε   ~ N(0, I)
  x_t = sqrt(ᾱ_t) * x_0 + sqrt(1 - ᾱ_t) * ε
  take gradient step on  ||ε - ε_θ(x_t, t)||²
```

That's the whole training loop. The architecture for $\epsilon_\theta$ is typically a U-Net with time-step embeddings injected into each block.

---

## 6. Sampling Algorithm (DDPM)

```
x_T ~ N(0, I)
for t = T, T-1, ..., 1:
    z ~ N(0, I)   if t > 1, else z = 0
    x_{t-1} = (1/√α_t) * ( x_t - (β_t / √(1 - ᾱ_t)) * ε_θ(x_t, t) )  +  σ_t * z
return x_0
```

Each step is: predict the noise, subtract a scaled version of it, add a small fresh noise (this stochasticity is essential — it's what makes the chain behave like a proper sampler instead of getting stuck at modes).

---

## 7. Why Does This Actually Work? (Score-Matching View)

Here's a deeper picture that connects everything. The **(Stein) score** of a distribution is $\nabla_x \log p(x)$ — at each point in space, it points in the direction of steepest probability increase. If you knew the score everywhere, you could climb from anywhere up into high-density regions using Langevin dynamics:
$$x \leftarrow x + \tfrac{\eta}{2}\nabla_x \log p(x) + \sqrt{\eta}\, z, \quad z\sim\mathcal{N}(0,\mathbf{I})$$

It turns out diffusion models are secretly learning the score. For the noised distribution $q(x_t \mid x_0)$:
$$\nabla_{x_t} \log q(x_t \mid x_0) = -\frac{x_t - \sqrt{\bar{\alpha}_t}\,x_0}{1-\bar{\alpha}_t} = -\frac{\epsilon}{\sqrt{1-\bar{\alpha}_t}}$$

So predicting $\epsilon$ is equivalent (up to a constant) to predicting the score of the noised data distribution. The reverse sampling procedure is then essentially Langevin dynamics on a sequence of progressively sharper distributions — easy at the noisy end (looks like a Gaussian, easy to score), gradually transitioning toward the true data distribution. Starting from $\mathcal{N}(0,\mathbf{I})$ and annealing down avoids the standard problem of Langevin getting stuck in low-density regions.

This perspective (Song & Ermon, 2019) generalizes diffusion models into a continuous-time framework via stochastic differential equations, but the discrete DDPM story above is the cleanest entry point.

---

## Recap

| Component | What happens |
|---|---|
| **Forward process** | Fixed Gaussian noising schedule. Closed-form sample at any step: $x_t = \sqrt{\bar{\alpha}_t}x_0 + \sqrt{1-\bar{\alpha}_t}\epsilon$ |
| **Reverse process** | Learned Gaussian denoising, parameterized by $\epsilon_\theta(x_t, t)$ |
| **Loss** | MSE between true and predicted noise |
| **Training** | Sample $(x_0, t, \epsilon)$, noise it, fit $\epsilon$ |
| **Sampling** | Start from $\mathcal{N}(0, \mathbf{I})$, iteratively denoise |
| **Why it works** | Equivalent to learning the score of the data and doing annealed Langevin sampling |

---

