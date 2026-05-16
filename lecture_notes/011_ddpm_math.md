## 1. The setup

We're tracking an image $x_0$ as it gets noised over $T$ steps (typically $T=1000$):
$$x_0 \to x_1 \to x_2 \to \cdots \to x_T$$

A **noise schedule** $\{\beta_1, \beta_2, \ldots, \beta_T\}$ controls how much noise gets added at each step. Each $\beta_t \in (0, 1)$ is small (typically $\beta_1 \approx 10^{-4}$, growing linearly to $\beta_T \approx 0.02$).

For convenience we define two derived quantities:
$$\alpha_t = 1 - \beta_t \qquad \bar\alpha_t = \prod_{s=1}^t \alpha_s$$

Intuitively, $\alpha_t$ is "fraction of signal that survives one step" and $\bar\alpha_t$ is "fraction of signal that survives by step $t$." Starts near 1, decreases toward 0.

## 2. One forward step — and why the coefficients look weird

The forward process is defined as:
$$q(x_t \mid x_{t-1}) = \mathcal{N}\!\left(x_t;\; \sqrt{1-\beta_t}\, x_{t-1},\; \beta_t \mathbf{I}\right)$$

Or as a sample with $\epsilon \sim \mathcal{N}(0, \mathbf{I})$:
$$x_t = \sqrt{1-\beta_t}\, x_{t-1} + \sqrt{\beta_t}\, \epsilon$$

**Why $\sqrt{1-\beta_t}$ and $\sqrt{\beta_t}$, specifically?**

Because we want to add noise *without letting the total variance blow up*. Suppose $x_{t-1}$ has unit variance. Then:
$$\mathrm{Var}(x_t) = (1-\beta_t)\,\mathrm{Var}(x_{t-1}) + \beta_t\,\mathrm{Var}(\epsilon) = (1-\beta_t)(1) + \beta_t(1) = 1$$

So $x_t$ also has unit variance. By induction, every $x_t$ has unit variance — even $x_T$. This is called **variance-preserving** diffusion.

If we'd used $x_t = x_{t-1} + \sqrt{\beta_t}\epsilon$ (just adding noise without rescaling), variance would grow by $\beta_t$ each step, becoming enormous by step $T$. The $\sqrt{1-\beta_t}$ factor shrinks $x_{t-1}$ by *just enough* to make room for the new noise.

## 3. Closed form for any step — derivation

Iterating $T$ times to compute $x_t$ would be slow. Let's derive a one-shot formula.

Using $\alpha_t = 1 - \beta_t$:
$$x_t = \sqrt{\alpha_t}\, x_{t-1} + \sqrt{1-\alpha_t}\, \epsilon_t$$

Apply the same recursion to $x_{t-1}$:
$$x_{t-1} = \sqrt{\alpha_{t-1}}\, x_{t-2} + \sqrt{1-\alpha_{t-1}}\, \epsilon_{t-1}$$

Substitute:
$$x_t = \sqrt{\alpha_t \alpha_{t-1}}\, x_{t-2} + \underbrace{\sqrt{\alpha_t (1-\alpha_{t-1})}\, \epsilon_{t-1} + \sqrt{1-\alpha_t}\, \epsilon_t}_{\text{two independent Gaussian terms}}$$

Two independent Gaussians sum to a Gaussian with variance equal to the sum of variances:
$$\alpha_t(1-\alpha_{t-1}) + (1-\alpha_t) = \alpha_t - \alpha_t\alpha_{t-1} + 1 - \alpha_t = 1 - \alpha_t\alpha_{t-1}$$

So we can rewrite both noise terms as a single $\tilde\epsilon \sim \mathcal{N}(0, \mathbf{I})$:
$$x_t = \sqrt{\alpha_t \alpha_{t-1}}\, x_{t-2} + \sqrt{1 - \alpha_t \alpha_{t-1}}\, \tilde\epsilon$$

The pattern is clear. Continuing the recursion all the way back to $x_0$:
$$\boxed{\;x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1-\bar\alpha_t}\, \epsilon\;}$$

Equivalently:
$$q(x_t \mid x_0) = \mathcal{N}\!\left(x_t;\; \sqrt{\bar\alpha_t}\, x_0,\; (1-\bar\alpha_t)\mathbf{I}\right)$$

**Sanity check**: at $t=T$, $\bar\alpha_T \approx 0$, so $x_T \approx \sqrt{0}\, x_0 + \sqrt{1}\,\epsilon = \epsilon$. Pure noise, as desired.

## 4. The tractable reverse posterior

We want $q(x_{t-1} \mid x_t)$, but this requires integrating over the whole data distribution — intractable.

**However**, $q(x_{t-1} \mid x_t, x_0)$ — conditioned also on $x_0$ — is tractable. Bayes' rule:
$$q(x_{t-1} \mid x_t, x_0) = \frac{q(x_t \mid x_{t-1}, x_0)\, q(x_{t-1} \mid x_0)}{q(x_t \mid x_0)}$$

The forward process is Markov, so $q(x_t \mid x_{t-1}, x_0) = q(x_t \mid x_{t-1})$. And $q(x_t \mid x_0)$ doesn't involve $x_{t-1}$, so it's just a normalization constant.

We get:
$$q(x_{t-1} \mid x_t, x_0) \propto q(x_t \mid x_{t-1})\, q(x_{t-1} \mid x_0)$$

Both factors are Gaussian in $x_{t-1}$ — let's write them as exponentials of quadratics:

$$q(x_t \mid x_{t-1}) \propto \exp\!\left(-\frac{(x_t - \sqrt{\alpha_t}\,x_{t-1})^2}{2\beta_t}\right)$$

$$q(x_{t-1} \mid x_0) \propto \exp\!\left(-\frac{(x_{t-1} - \sqrt{\bar\alpha_{t-1}}\,x_0)^2}{2(1-\bar\alpha_{t-1})}\right)$$

Multiplying means adding the exponents. Collect $x_{t-1}^2$ and $x_{t-1}$ terms, complete the square. After algebra:
$$q(x_{t-1} \mid x_t, x_0) = \mathcal{N}\!\left(x_{t-1};\; \tilde\mu_t(x_t, x_0),\; \tilde\beta_t \mathbf{I}\right)$$

with:
$$\tilde\mu_t(x_t, x_0) = \frac{\sqrt{\bar\alpha_{t-1}}\,\beta_t}{1-\bar\alpha_t}\, x_0 + \frac{\sqrt{\alpha_t}\,(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}\, x_t$$

$$\tilde\beta_t = \frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\,\beta_t$$

**Read this carefully**: $\tilde\mu_t$ is a weighted blend of $x_0$ (where we're going) and $x_t$ (where we are). And $\tilde\beta_t < \beta_t$ — knowing $x_0$ reduces uncertainty.

## 5. The ELBO — derivation

We want to maximize $\log p_\theta(x_0)$. Direct optimization is impossible because:
$$p_\theta(x_0) = \int p_\theta(x_{0:T})\, dx_{1:T}$$

Standard VAE trick: introduce $q(x_{1:T} \mid x_0)$ and apply Jensen's inequality.

$$\log p_\theta(x_0) = \log \int p_\theta(x_{0:T})\, dx_{1:T} = \log \int \frac{p_\theta(x_{0:T})}{q(x_{1:T}\mid x_0)}\, q(x_{1:T}\mid x_0)\, dx_{1:T}$$

$$= \log \mathbb{E}_q\!\left[\frac{p_\theta(x_{0:T})}{q(x_{1:T}\mid x_0)}\right] \;\geq\; \mathbb{E}_q\!\left[\log \frac{p_\theta(x_{0:T})}{q(x_{1:T}\mid x_0)}\right] \quad \text{(Jensen)}$$

This lower bound (ELBO) is what we maximize. Equivalently, we minimize:
$$L = -\mathbb{E}_q\!\left[\log \frac{p_\theta(x_{0:T})}{q(x_{1:T}\mid x_0)}\right] = \mathbb{E}_q\!\left[\log \frac{q(x_{1:T}\mid x_0)}{p_\theta(x_{0:T})}\right]$$

Use the Markov factorizations:
$$p_\theta(x_{0:T}) = p(x_T) \prod_{t=1}^T p_\theta(x_{t-1}\mid x_t) \qquad q(x_{1:T}\mid x_0) = \prod_{t=1}^T q(x_t \mid x_{t-1})$$

Substitute:
$$L = \mathbb{E}_q\!\left[-\log p(x_T) + \sum_{t=1}^T \log \frac{q(x_t \mid x_{t-1})}{p_\theta(x_{t-1}\mid x_t)}\right]$$

Now the crucial trick. Use the Markov property and Bayes again:
$$q(x_t \mid x_{t-1}) = q(x_t \mid x_{t-1}, x_0) = \frac{q(x_{t-1}\mid x_t, x_0)\, q(x_t \mid x_0)}{q(x_{t-1}\mid x_0)}$$

When you split the sum and substitute this for $t \geq 2$, the $q(x_t \mid x_0)/q(x_{t-1}\mid x_0)$ terms **telescope** (each numerator cancels the next denominator). After all the cancellation:
$$L = \mathbb{E}_q\!\Bigg[\underbrace{D_{KL}(q(x_T \mid x_0) \,\|\, p(x_T))}_{L_T} + \sum_{t=2}^T \underbrace{D_{KL}(q(x_{t-1}\mid x_t, x_0) \,\|\, p_\theta(x_{t-1}\mid x_t))}_{L_{t-1}} \underbrace{-\log p_\theta(x_0 \mid x_1)}_{L_0}\Bigg]$$

Three pieces:
- $L_T$ — compares the final noisy distribution to $\mathcal{N}(0,\mathbf{I})$. Doesn't involve $\theta$, so it's a constant we ignore.
- $L_{t-1}$ — KL between the *true* reverse step (conditioned on $x_0$) and our *learned* reverse step. This is what we optimize.
- $L_0$ — reconstruction term for the very last step.

## 6. Simplifying the KL term

Both distributions in $L_{t-1}$ are Gaussian. We fix the variance of $p_\theta$ to $\sigma_t^2 \mathbf{I}$ (typically $\sigma_t^2 = \beta_t$ or $\tilde\beta_t$) and only learn the mean $\mu_\theta(x_t, t)$.

The KL between two Gaussians with the same variance reduces to:
$$D_{KL}\!\left(\mathcal{N}(\tilde\mu_t, \tilde\beta_t\mathbf{I}) \;\|\; \mathcal{N}(\mu_\theta, \sigma_t^2\mathbf{I})\right) = \frac{1}{2\sigma_t^2}\|\tilde\mu_t - \mu_\theta\|^2 + \text{const}$$

So our job is to make $\mu_\theta(x_t, t)$ match $\tilde\mu_t(x_t, x_0)$.

**The clever reparameterization.** Instead of predicting $\tilde\mu_t$ directly, we'll predict the noise $\epsilon$ that was used to create $x_t$. From $x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1-\bar\alpha_t}\, \epsilon$, solve for $x_0$:
$$x_0 = \frac{1}{\sqrt{\bar\alpha_t}}\!\left(x_t - \sqrt{1-\bar\alpha_t}\, \epsilon\right)$$

Substitute this into $\tilde\mu_t$:
$$\tilde\mu_t = \frac{\sqrt{\bar\alpha_{t-1}}\,\beta_t}{1-\bar\alpha_t}\cdot\frac{1}{\sqrt{\bar\alpha_t}}\!\left(x_t - \sqrt{1-\bar\alpha_t}\,\epsilon\right) + \frac{\sqrt{\alpha_t}\,(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}\, x_t$$

Use $\bar\alpha_t = \alpha_t \bar\alpha_{t-1}$, which gives $\sqrt{\bar\alpha_{t-1}}/\sqrt{\bar\alpha_t} = 1/\sqrt{\alpha_t}$. After simplifying:
$$\tilde\mu_t = \frac{1}{\sqrt{\alpha_t}}\!\left(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\, \epsilon\right)$$

So the optimal mean has this nice form. We parameterize $\mu_\theta$ exactly the same way, with a network $\epsilon_\theta$ predicting the noise:
$$\mu_\theta(x_t, t) = \frac{1}{\sqrt{\alpha_t}}\!\left(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\, \epsilon_\theta(x_t, t)\right)$$

Now $\|\tilde\mu_t - \mu_\theta\|^2$ becomes (after the constants cancel):
$$\|\tilde\mu_t - \mu_\theta\|^2 = \frac{\beta_t^2}{\alpha_t(1-\bar\alpha_t)}\,\|\epsilon - \epsilon_\theta(x_t, t)\|^2$$

Plug back into $L_{t-1}$:
$$L_{t-1} = \frac{\beta_t^2}{2\sigma_t^2 \alpha_t(1-\bar\alpha_t)}\,\mathbb{E}_{x_0, \epsilon}\!\left[\|\epsilon - \epsilon_\theta(x_t, t)\|^2\right]$$

The DDPM paper observed empirically that **dropping the prefactor** works better than keeping it. So the final training objective is:
$$\boxed{\;L_\text{simple}(\theta) = \mathbb{E}_{t, x_0, \epsilon}\!\left[\|\epsilon - \epsilon_\theta(\underbrace{\sqrt{\bar\alpha_t}\, x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon}_{x_t},\; t)\|^2\right]\;}$$

That's it. Predict the noise. MSE loss.

## 7. Sampling — deriving the update rule

After training, we sample by running the reverse Markov chain:
1. Draw $x_T \sim \mathcal{N}(0, \mathbf{I})$.
2. For $t = T, T-1, \ldots, 1$: draw $x_{t-1} \sim p_\theta(x_{t-1} \mid x_t)$.

Since $p_\theta(x_{t-1} \mid x_t) = \mathcal{N}(\mu_\theta(x_t, t), \sigma_t^2 \mathbf{I})$, this is:
$$x_{t-1} = \mu_\theta(x_t, t) + \sigma_t z, \qquad z \sim \mathcal{N}(0, \mathbf{I})$$

Substituting our parameterization of $\mu_\theta$:
$$\boxed{\;x_{t-1} = \frac{1}{\sqrt{\alpha_t}}\!\left(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\epsilon_\theta(x_t, t)\right) + \sigma_t z\;}$$

For the last step ($t=1$), we set $z=0$ — there's nothing left to denoise into.

**Why the fresh $\sigma_t z$?** Because $p_\theta(x_{t-1}\mid x_t)$ is a *distribution*, not a deterministic function. Without the fresh noise, the sampler would be deterministic and would always map the same $x_T$ to the same $x_0$, drastically reducing diversity. (DDIM later showed you *can* make it deterministic with a different parameterization, but that's a separate story.)

## 8. Score-matching connection

There's a beautiful deeper view. The **score** of a distribution is $\nabla_x \log p(x)$ — at each point, it points "uphill" toward higher density.

For our noised distribution $q(x_t \mid x_0) = \mathcal{N}(\sqrt{\bar\alpha_t} x_0, (1-\bar\alpha_t)\mathbf{I})$:
$$\log q(x_t \mid x_0) = -\frac{\|x_t - \sqrt{\bar\alpha_t}\, x_0\|^2}{2(1-\bar\alpha_t)} + \text{const}$$

Take the gradient with respect to $x_t$:
$$\nabla_{x_t} \log q(x_t \mid x_0) = -\frac{x_t - \sqrt{\bar\alpha_t}\, x_0}{1-\bar\alpha_t}$$

But from $x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon$, we have $x_t - \sqrt{\bar\alpha_t}\, x_0 = \sqrt{1-\bar\alpha_t}\,\epsilon$. So:
$$\nabla_{x_t} \log q(x_t \mid x_0) = -\frac{\sqrt{1-\bar\alpha_t}\,\epsilon}{1-\bar\alpha_t} = -\frac{\epsilon}{\sqrt{1-\bar\alpha_t}}$$

**Predicting noise is predicting the score, up to a sign and scale**:
$$\epsilon_\theta(x_t, t) \approx -\sqrt{1-\bar\alpha_t}\,\nabla_{x_t}\log q(x_t)$$

This connects diffusion to **Langevin dynamics**, which samples from $p$ via:
$$x \leftarrow x + \tfrac{\eta}{2}\nabla_x \log p(x) + \sqrt{\eta}\, z$$

The DDPM sampling update is essentially annealed Langevin sampling, walking up the score field of a sequence of progressively sharper distributions (from pure Gaussian at $t=T$ down to the data distribution at $t=0$). Starting from $\mathcal{N}(0,\mathbf{I})$ and annealing the noise level is exactly what avoids the classic Langevin failure mode of getting stuck in low-density regions.

---

## The whole story, equation by equation

| Equation | Says |
|---|---|
| $x_t = \sqrt{1-\beta_t}\,x_{t-1} + \sqrt{\beta_t}\,\epsilon$ | One step of noising (variance-preserving) |
| $x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon$ | Closed form for any step (via induction) |
| $q(x_{t-1}\mid x_t, x_0) = \mathcal{N}(\tilde\mu_t, \tilde\beta_t\mathbf{I})$ | Tractable reverse posterior (Bayes + Gaussian product) |
| ELBO $\to \sum D_{KL}$ | Maximize log-likelihood via Jensen + telescoping |
| $L_\text{simple} = \|\epsilon - \epsilon_\theta\|^2$ | KL reduces to predicting the noise (after reparameterization) |
| $x_{t-1} = \frac{1}{\sqrt{\alpha_t}}(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon_\theta) + \sigma_t z$ | The sampling update |
| $\nabla_{x_t} \log q = -\epsilon/\sqrt{1-\bar\alpha_t}$ | Noise prediction = score estimation |