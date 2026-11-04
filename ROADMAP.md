# Roadmap

Ideas for where to take this reproduction next.

- [ ] Port the fixed cross-entropy into GRPO/PPO token losses and check whether high-confidence tokens in LLM RL hit the fp32/bf16 cliff (ties to score-centering and train-inference mismatch work).
- [ ] Measure how often real LLM pretraining or SFT logits cross the bf16 cliff (margin > 5.5) per token, and whether fixed CE changes loss spikes at the 100M-parameter scale.
- [ ] Soft-target fix in LLM self-distillation and on-policy distillation (student initialized from teacher), where z_S is near z_T by construction.
- [ ] Multi-agent setups with shared-weight agents distilling from each other (e.g. a verifier distilled from a solver): does Softmax Cancellation cause drift between near-identical agents?
- [ ] Test the margin equilibrium m* = log(1/eps) on Muon, Lion and Adafactor, which normalize the update differently from Adam.
- [ ] Combine with the explicit-coordination or action-value-factorization repos: check whether Q-value softmax policies (Boltzmann exploration) in MARL hit the same collapse at low temperature.
- [ ] Fused CUDA/Triton kernel for the fixed CE and its speed versus PyTorch's fused cross_entropy at a 128k vocabulary.
- [ ] Explain why PyTorch's fused CUDA kernel moves the bf16 cliff from 5.5 to about 16 and whether that hides the bug in mixed-precision training.
