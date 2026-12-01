# 3-Minute Speaking Script — 12-Slide Story Deck

**Pacing:** ~15 seconds per slide (12 slides = 3:00 flat). Keep it conversational — let the visuals do the talking!

---

### Slide 1 — Title (`0:00 – 0:08`)
> "Hi everyone, we're Akshit and Kumaran. Our project is about **Recovery-Aware RL Fine-Tuning of Diffusion Policies**."

### Slide 2 — The Big Picture (`0:08 – 0:23`)
> "In this class we mostly see diffusion models generating images, but **Diffusion Policy** uses the exact same denoising process to generate smooth robot action trajectories from demonstrations. The catch is imitation learning is brittle: the moment an object shifts mid-grasp, the policy enters an out-of-distribution state and fails. Our goal is to use online RL to teach it to **recover from unseen disturbances** without forgetting clean behavior."

### Slide 3 — Environment Setup (`0:23 – 0:38`)
> "We test this in Robomimic **Lift**, where a 7-DoF Franka Panda arm has to grasp and lift this red cube. The policy sees the last two frames of arm and cube pose — 38 dimensions — and denoises a 16-step chunk of 7D end-effector actions, executing 8 steps at a time."

### Slide 4 — Base Policy & Training Region (`0:38 – 0:53`)
> "Our base model is a pretrained 100-step 1D U-Net Diffusion Policy trained by behavior cloning. Critically, its demonstrations only spawn the cube inside this tiny **±3 cm blue square**. Inside that box it gets **99–100%** success, but as the heatmap shows, just a few centimeters outside it hits **100% failure**."

### Slide 5 — Motivation (`0:53 – 1:08`)
> "So if we nudge the cube during approaching or right before grasping, the policy sees an unfamiliar state and stalls or closes on air — dropping to 71% on larger shifts. Instead of collecting endless failure demos or bolting on external error detectors, **online RL** puts reward feedback directly in the failure states."

### Slide 6 — Why DPPO? (`1:08 – 1:23`)
> "Here's the generative modeling bottleneck: standard policy gradient needs $\nabla \log \pi(a^0 \mid s)$, which is **intractable** for a 100-step DDPM because you'd have to marginalize over the whole chain. **DPPO** solves this cleanly by treating the **reverse denoising chain itself** as an MDP — each Gaussian step $a^k \to a^{k-1}$ has an exact, closed-form log-likelihood."

### Slide 7 — RL Formulation: Nested MDP (`1:23 – 1:43`)
> "That gives us a two-level nested MDP. On the outside, the simulator takes an 8-step action chunk under disturbance $\xi$ and returns a sparse binary lift reward — because returns are discounted by $\gamma^{t_{\text{succ}}}$, the policy is naturally rewarded for **fast recovery**. On the inside, each denoising step transitions $k \to k-1$ as a Gaussian policy."

### Slide 8 — PPO Loss & KL Anchor (`1:43 – 2:03`)
> "We optimize three terms together: a **per-step clipped PPO loss** over only the last 10 denoising steps using shared GAE advantages, a **closed-form Gaussian KL anchor** to the frozen pretrained model so we don't forget clean grasps, and a critic MSE loss — plus a 3-iteration critic warm-up and frozen time embeddings."

### Slide 9 — Recovery-Aware Mix & Disjoint Test (`2:03 – 2:18`)
> "During fine-tuning we train on a stratified **40% clean / 60% disturbed** mix inside the blue box. To test real generalization — not memorization — every held-out test perturbation is drawn strictly from the **orange outer shell** outside all training bounds."

### Slide 10 — Results 1/4: Paired Benchmark Cond A vs. B vs. C (`2:05 – 2:20`)
> "Over 200 paired rollouts per regime, **Recovery DPPO** improves every single regime: **Held-Out Pre-Grasp jumps +9.5 points from 89.5% to 99.0%** — cutting failures by 90% with non-overlapping CIs — **Held-Out Approach gains +7.5 points**, and **nominal success hits 100%** (Pareto **94.9**). Meanwhile, **Nominal-Only DPPO** finishes at **89.5**, essentially identical to pretrained **89.4**."

### Slide 11 — Results 2/4: Approaching Spatial Heatmap (`2:20 – 2:30`)
> "Looking spatially at **approaching disturbances** across a ±6 cm grid, mean recovery jumps from **72.0% to 86.7% (+14.7 points)** — turning almost the entire outer held-out perimeter solid green."

### Slide 12 — Results 3/4: Pre-Grasp Spatial Heatmap (`2:30 – 2:40`)
> "Separately for **pre-grasp disturbances**, recovery rises from **86.7% to 96.0% (+9.3 points)**, hitting **100% across the entire ±5 × ±3 cm held-out shell**, including a +67-point jump in the hardest corner."

### Slide 13 — Results 4/4: Causal Control Over 100 Iters (`2:40 – 2:50`)
> "Tracking training across all 100 iterations confirms why: Nominal-Only DPPO actually makes clean grasps faster (45 down to 41 steps), yet stays completely flat on OOD — proving **disturbance-stratified training** is the causal driver."

### Slide 14 — Next Steps (`2:50 – 3:00`)
> "Before the December 13 report, we'll run ablations on denoising chain scope and removing the KL anchor, plus generative probes testing whether RL invents new recovery actions or re-routes states, per-step chain drift, and zero-shot post-grasp slip transfer. Thank you!"
