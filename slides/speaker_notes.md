# 3-Minute Speaking Script (Natural, Story-First)

**Target length:** `2:45 – 2:55` (~390 words — leaves a clean buffer under the 3:00 cap).

---

### Slide 1 — Title (`0:00 – 0:10`)
> "Hi everyone, we're Akshit and Kumaran. Our project looks at **Recovery-Aware RL Fine-Tuning of Diffusion Policies** — getting pretrained diffusion policies to recover from unexpected manipulation disturbances without forgetting how to do the clean task."

### Slide 2 — Problem & Motivation (`0:10 – 0:35`)
> "Diffusion Policies trained by behavior cloning work great on nominal Robosuite Lift — 99 to 100% success. But when we perturb the cube mid-rollout, success drops sharply to **71%** under shifts of 3.5 cm or more, because the cube lands in OOD poses absent from demonstrations. Looking at recovery timing on the right, successes split into two modes around step 60: quick first-pass fixes (~45 steps) versus slow multi-chunk re-grasps (~105 steps). So our core question is: can disturbance-aware RL fine-tuning generalize to **unseen** perturbations while keeping clean performance intact?"

### Slide 3 — Related Work & Gap (`0:35 – 0:55`)
> "Prior work tackles recovery in different ways: Diffusion-QL is offline, so it can't get reward signal in states missing from demonstrations; REACH adds an error detector and negative prompting; MoE-DP adds expert routing. We build on **DPPO** as our RL engine — we aren't claiming a new optimizer, rather a controlled test of whether **disturbance-stratified, KL-anchored fine-tuning** generalizes to a strictly disjoint held-out disturbance set beyond ordinary nominal RL."

### Slide 4 — Background: DPPO (`0:55 – 1:15`)
> "DPPO makes RL tractable for diffusion policies by viewing the reverse denoising chain as a nested two-level MDP. Executing a denoised 8-step action chunk gives a sparse discounted success reward, and each Gaussian denoising step has an exact log-likelihood. We share the chunk's GAE advantage across only the last 10 denoising steps, with a variance floor of 0.1 to keep importance ratios stable."

### Slide 5 — Our Method: Pipeline (`1:15 – 1:40`)
> "Our pipeline has four pieces: a phase-aware **disturbance engine** mixing 40% nominal and 60% disturbed rollouts across approach and pre-grasp; a **100-step DDPM sampler**; a **value critic** with a 3-iteration warm-up so noisy early advantages don't hurt the policy; and an **anchored U-Net update** that freezes the noise-level embedding while adapting conditioning layers. Crucially, our held-out evaluation uses outer-shell sampling so every test perturbation exceeds the training bounds."

### Slide 6 — Losses & Regularization (`1:40 – 2:00`)
> "We optimize three terms: a **per-step clipped PPO loss** that avoids chain-product variance, an **exact closed-form KL anchor** toward the frozen pretrained policy that stays active even when PPO clips to prevent nominal forgetting, and a **critic MSE loss**, paired with KL early stopping and Pareto checkpoint selection."

### Slide 7 — Results (`2:00 – 2:35`)
> "Here's what we see so far. On the left, over 200 paired rollouts per regime, **Recovery DPPO (Condition C)** improves every single regime: **Held-Out Pre-Grasp jumps from 89.5% to 99.0%** — cutting failures by 90% with non-overlapping confidence intervals — **Held-Out Approach gains +7.5 points to 84%**, and **Nominal retention hits 100%**.
> On the right, our live **Nominal-Only DPPO control (Condition B)** tells the causal story: even though it keeps 100% nominal success, its Held-Out Approach **monotonically drops from 80% down to 66.7%** while Condition C climbs to 90%. Generic RL doesn't buy OOD recovery — recovery-targeted training does."

### Slide 8 — Planned Ablations & Analysis (`2:35 – 2:55`)
> "Before the December 13 report, we'll finish Condition B, run two controlled ablations — **denoising chain scope** (Tail-3 vs. Tail-10 vs. Strided-5) and **KL/mixture forgetting controls** ($\beta=0$) — and run three mechanistic probes: action-chunk nearest-neighbor OOD distance, per-step chain drift across $k=1..99$, and zero-shot post-grasp slip transfer. Thank you — happy to take questions!"
