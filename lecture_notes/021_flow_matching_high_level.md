## The punchline in one sentence

We learn a velocity field that carries random noise into realistic data along straight lines.

## How to think about it

Imagine dust drifting in a slow river. Each dust particle starts somewhere upstream where the water is chaotic and unstructured — that's our **noise**. It ends up somewhere downstream in a calm, organized pool — that's our **data**. The river is a *velocity field*: at every point in space, at every moment in time, it tells particles which direction to drift and how fast.

A neural network's job: learn that velocity field.## How training works

Pick a random clean image. Pick a random noise point. Draw the **straight line** between them. That's the particle's path. Pick a random moment in time t between 0 and 1. The particle's position at time t is just the linear blend:

- at t=0, the particle is at the noise point
- at t=0.5, it's exactly halfway
- at t=1, it's at the data point

Now, the velocity along this line is dead simple: it's "data point minus noise point." That single vector, the same all along the line, is the answer the network must predict.

So the training loop becomes: show the network the particle's position at time t, and ask "which direction are you moving, and how fast?" Score its guess against the true velocity. Repeat across millions of (noise, data) pairs.

That's the whole training procedure. There's no noise schedule to design. No "what should β_t be at step 437?" No ELBO. No tractable posteriors. Just: pair points, define straight lines, learn velocities.

![Flow Matching Concept](flow_matching_straight_line_transport.svg)

## How generation works

Even simpler than diffusion. Start at a random noise point. Ask the network: "given my position and the current time, what's my velocity?" Take a small step in that direction. Time advances a little. Ask again. Step again. Keep going until t=1.

You're solving an ordinary differential equation by Euler's method. The network is the right-hand side of the ODE; the integrator does the rest. After enough little steps, you've drifted from random noise into a coherent image.

Notice what's missing compared to diffusion: **no fresh randomness during sampling**. The path from your initial noise to your final image is deterministic, fixed entirely by the network's velocity field. Different starting noise gives different images, but the same starting noise always gives the same image.

## Why this is easier than diffusion

The story is shorter on every axis:

- Diffusion paths are jittery random walks; flow matching paths are straight.
- Diffusion needs a noise schedule (β_t, α_t, ᾱ_t); flow matching uses linear time, t ∈ [0,1].
- Diffusion trains a network to predict *noise*; flow matching trains it to predict *velocity*.
- Diffusion sampling is stochastic (needs fresh noise at every step); flow matching sampling is deterministic (just integrate an ODE).
- Diffusion typically needs hundreds of steps for good samples; flow matching often produces great results in 10–50 steps because the paths are straight.
- Diffusion's derivation goes through Bayesian variational inference. Flow matching's derivation is roughly two lines of calculus.

## The intuition for why straight lines work

Here's the part that surprises people. If you pick a random noise point and a random data point and draw a straight line between them, that's not actually the *true* path that probability mass should follow. The true optimal flow between two distributions is generally curved.

But here's the magic: averaged over all possible (noise, data) pairings, the **velocity the network learns at any given point in space** ends up being the correct one for transporting the noise distribution to the data distribution. The individual training trajectories are arbitrary straight lines; the *expected* velocity at each spatial location is what actually matters, and that comes out right.

So the network's learned velocity field doesn't follow any one training line — it represents the average direction that mass should flow at each point, which is exactly what you need to transport noise into data.

