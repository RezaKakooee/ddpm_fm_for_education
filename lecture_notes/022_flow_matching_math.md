## 0. Notation heads-up

In flow matching, convention flips relative to diffusion:
- $x_0$ = **noise** sample, drawn from $p_0 = \mathcal{N}(0, \mathbf{I})$
- $x_1$ = **data** sample, drawn from $p_1$ (your dataset)
- $t \in [0, 1]$ (no integer steps, no $T=1000$)

Time runs forward: $t=0$ is noise, $t=1$ is data. The opposite of diffusion's convention. Don't get tripped up.

## 1. Probability paths and velocity fields

We want to morph the noise distribution into the data distribution. Mathematically, we want a **probability path** — a family of distributions $p_t$ for $t \in [0,1]$ such that:
$$p_t\big|_{t=0} = p_0 \quad \text{(noise)}, \qquad p_t\big|_{t=1} = p_1 \quad \text{(data)}$$

How does $p_t$ change continuously? Through a **velocity field** $u_t(x)$ — at every point $x$ and time $t$, this vector says "which way and how fast should mass at this location be moving."

The two are linked by the **continuity equation** (just conservation of probability mass):
$$\frac{\partial p_t}{\partial t} + \nabla \cdot (p_t\, u_t) = 0$$

Intuition: density at a point changes only by mass flowing in or out. You don't need to memorize this; just know it's what ties $p_t$ and $u_t$ together.

If a particle obeys the ODE $\frac{d\psi_t}{dt} = u_t(\psi_t)$ starting from $\psi_0 \sim p_0$, then $\psi_t \sim p_t$ for all $t$. So a velocity field is enough — sample noise, integrate the ODE, end up with data.

**The goal**: train a network $v_\theta(x, t)$ to approximate $u_t(x)$.

## 2. The dream loss (and why it doesn't work)

If we knew $u_t$, we'd just regress:
$$\mathcal{L}_\text{FM}(\theta) = \mathbb{E}_{t \sim U(0,1),\, x \sim p_t}\!\left[\|v_\theta(x, t) - u_t(x)\|^2\right]$$

Problem: we have no idea what $u_t(x)$ is. We don't know the probability path, we don't know the velocity field. We only have samples from $p_0$ and samples from $p_1$.

## 3. The conditional flow matching trick

Here's the move that makes everything work (Lipman et al., 2022).

**Step 1**: Instead of trying to construct a global path/velocity, construct one for each individual data point. Define a **conditional probability path** $p_t(x \mid x_1)$ — a path that goes from the noise distribution to a Dirac delta at the specific data point $x_1$.

The marginal we actually care about is recovered by averaging over the data:
$$p_t(x) = \int p_t(x \mid x_1)\, p_1(x_1)\, dx_1$$

**Step 2**: The same averaging gives us the marginal velocity, weighted properly:
$$u_t(x) = \mathbb{E}_{x_1}\!\left[u_t(x \mid x_1)\;\middle|\; x_t = x\right] = \int u_t(x \mid x_1)\, \frac{p_t(x \mid x_1)\, p_1(x_1)}{p_t(x)}\, dx_1$$

So the marginal velocity at any point is just the (conditional-probability-weighted) average of the conditional velocities passing through that point.

**Step 3**: Define a tractable **conditional flow matching loss**:
$$\mathcal{L}_\text{CFM}(\theta) = \mathbb{E}_{t \sim U(0,1),\, x_1 \sim p_1,\, x \sim p_t(\cdot \mid x_1)}\!\left[\|v_\theta(x, t) - u_t(x \mid x_1)\|^2\right]$$

This is the magic: $u_t(x \mid x_1)$ is something we get to *design*, so we can pick a path where it's a closed-form expression. We can actually compute this loss.

**The theorem**: $\mathcal{L}_\text{FM}$ and $\mathcal{L}_\text{CFM}$ differ only by a term that doesn't depend on $\theta$. So $\nabla_\theta \mathcal{L}_\text{FM} = \nabla_\theta \mathcal{L}_\text{CFM}$. Training on the conditional loss is exactly equivalent to training on the intractable marginal loss.

## 4. The proof of equivalence

Expand both losses (drop $t$ averaging for clarity; the $t$ expectation factors out):
$$\mathcal{L}_\text{FM} = \mathbb{E}_{x \sim p_t}\!\left[\|v_\theta\|^2 - 2\langle v_\theta, u_t(x)\rangle + \|u_t(x)\|^2\right]$$
$$\mathcal{L}_\text{CFM} = \mathbb{E}_{x_1,\, x \sim p_t(\cdot|x_1)}\!\left[\|v_\theta\|^2 - 2\langle v_\theta, u_t(x|x_1)\rangle + \|u_t(x|x_1)\|^2\right]$$

The third term in each depends only on $u_t$, not $\theta$ — drop it from the gradient.

The first terms match by the marginalization $p_t(x) = \int p_t(x \mid x_1) p_1(x_1) dx_1$:
$$\mathbb{E}_{x \sim p_t}\!\left[\|v_\theta(x,t)\|^2\right] = \int \|v_\theta(x,t)\|^2 p_t(x) dx = \int\!\!\int \|v_\theta(x,t)\|^2 p_t(x|x_1) p_1(x_1) dx\, dx_1$$

The second terms match because of how $u_t$ is defined as the conditional expectation:
$$\mathbb{E}_{x \sim p_t}\!\langle v_\theta, u_t(x)\rangle = \int \langle v_\theta, \mathbb{E}[u_t(x|x_1) \mid x_t = x]\rangle\, p_t(x) dx$$
$$= \int\!\!\int \langle v_\theta, u_t(x|x_1)\rangle\, p_t(x|x_1) p_1(x_1) dx\, dx_1 = \mathbb{E}_{x_1, x \sim p_t(\cdot|x_1)}\langle v_\theta, u_t(x|x_1)\rangle$$

Both losses have the same gradient. $\square$

## 5. Choosing the conditional path: linear interpolation

We're free to pick any conditional path between noise and a data point. The simplest choice: a straight line.

For a noise sample $x_0$ and data point $x_1$, define:
$$\boxed{\;x_t = (1-t)\, x_0 + t\, x_1\;}$$

This is the parametric description of the line from $x_0$ at $t=0$ to $x_1$ at $t=1$. The velocity along this line is the time derivative:
$$\frac{dx_t}{dt} = x_1 - x_0$$

**Constant in $t$**. No matter where on the line we are, the velocity is the same vector.

So:
$$u_t(x_t \mid x_0, x_1) = x_1 - x_0$$

(Technically the conditional flow matching theorem conditions on $x_1$ only, but in this construction the conditional path uses a freshly sampled $x_0$ per training pair. The math works out the same.)

## 6. The final training loss

Substituting the linear path into the CFM loss:
$$\boxed{\;\mathcal{L}(\theta) = \mathbb{E}_{t \sim U(0,1),\, x_0 \sim \mathcal{N}(0, \mathbf{I}),\, x_1 \sim p_\text{data}}\!\left[\,\big\|v_\theta\!\left((1-t)x_0 + tx_1,\; t\right) - (x_1 - x_0)\big\|^2\,\right]\;}$$

The whole training procedure:

```
repeat:
  x_1 ~ dataset                    # data point
  x_0 ~ N(0, I)                    # noise point of the same shape
  t   ~ Uniform(0, 1)              # random time
  x_t = (1 - t) * x_0 + t * x_1    # particle's position at time t
  target = x_1 - x_0               # constant velocity along the line
  take gradient step on  || v_θ(x_t, t) - target ||²
```

Compare this to the DDPM training loop. They are nearly identical in structure:
- Diffusion: sample $t$, noise the data, predict the noise.
- Flow matching: sample $t$, interpolate noise and data, predict the velocity (= data − noise).

The change is one line: the target is $x_1 - x_0$ instead of $\epsilon$, and $x_t$ is constructed by linear interpolation instead of by scaled-noise mixing.

## 7. Sampling: integrating the ODE

After training, $v_\theta(x, t)$ approximates the marginal velocity field. To generate a sample, integrate:
$$\frac{dx}{dt} = v_\theta(x, t), \qquad x(0) \sim \mathcal{N}(0, \mathbf{I})$$

from $t=0$ to $t=1$. The result $x(1)$ is a generated sample.

The simplest integrator (Euler's method with $N$ steps of size $h = 1/N$):
$$x_{k+1} = x_k + h \cdot v_\theta(x_k,\, k h)$$

In pseudocode:
```
x ~ N(0, I)
for k = 0, 1, ..., N-1:
    t = k / N
    x = x + (1/N) * v_θ(x, t)
return x
```

No fresh noise during sampling. No $\sigma_t z$ term. The path from your initial $x_0$ to your final $x_1$ is completely determined by the velocity field. Different initial noise → different samples; same initial noise → same sample, every time.

You can use fancier integrators (Heun, RK4, adaptive Dormand-Prince) for better quality at fewer steps. Because the trained velocity field is smooth (the learned average of straight-line velocities tends to be well-behaved), even $N = 10$ or $N = 25$ often gives great results.

## 8. Why this is equivalent to "rectified flow"

What I described above is *flow matching with linear conditional paths*. It's mathematically equivalent to what Liu et al. (2022) called **rectified flow** — same loss, same sampler, different framing. Anywhere you see "rectified flow," "stochastic interpolant," "1-RF," or "OT-CFM with independent coupling," it's this same setup.

The "rectification" name comes from a follow-up trick: after training once, you can train a second model where the noise and data are *paired* not independently but via the trajectories of the first model. This straightens the paths even further and lets you sample in 1–4 steps. Optional extension, not required.

## 9. Connection back to diffusion

Diffusion is a special case of flow matching with a *non-linear* conditional path and a *non-trivial* velocity field that incorporates noise schedules.

Specifically, the conditional path
$$x_t = \alpha_t\, x_1 + \sigma_t\, x_0$$
with $\alpha_t, \sigma_t$ chosen so that $\alpha_0 = \sigma_1 = 0$ and $\alpha_1 = \sigma_0 = 1$ recovers diffusion-style flows. The resulting conditional velocity is:
$$u_t(x_t \mid x_0, x_1) = \dot\alpha_t\, x_1 + \dot\sigma_t\, x_0$$

For linear interpolation: $\alpha_t = t$, $\sigma_t = 1-t$, so $\dot\alpha_t = 1$, $\dot\sigma_t = -1$, giving velocity $x_1 - x_0$. The familiar case.

For diffusion: $\alpha_t$ and $\sigma_t$ are functions of the noise schedule, producing curved conditional paths. The same training framework applies — only the path and the target differ.

So you can think of flow matching as **diffusion with a different choice of probability path**. The straight-line path is the simplest, smoothest one, which is why it tends to need so few integration steps.

---

## The whole story, equation by equation

| Equation | Says |
|---|---|
| $\frac{\partial p_t}{\partial t} + \nabla\cdot(p_t u_t) = 0$ | Continuity: mass is conserved as it flows |
| $p_t(x) = \int p_t(x\mid x_1) p_1(x_1) dx_1$ | Marginal path = average over conditional paths |
| $u_t(x) = \mathbb{E}[u_t(x\mid x_1) \mid x_t = x]$ | Marginal velocity = conditional expectation |
| $\mathcal{L}_\text{CFM} \overset{\nabla_\theta}{=} \mathcal{L}_\text{FM}$ | Conditional loss has same gradient as the dream loss |
| $x_t = (1-t) x_0 + t x_1$ | Linear conditional path |
| $u_t = x_1 - x_0$ | Constant velocity along the line |
| $\mathcal{L} = \|v_\theta(x_t, t) - (x_1 - x_0)\|^2$ | Final training loss |
| $\frac{dx}{dt} = v_\theta(x, t)$ | Sampling ODE |

