# Roadmap

- [ ] Port the fixed cross-entropy into GRPO/PPO token losses and check whether high-confidence tokens in LLM RL hit the bf16/fp32 cliff (ties to score-centering and train-inference mismatch work).
- [ ] Multi-agent setups with shared or near-identical agents distilling from each other (e.g. a verifier distilled from a solver): does Softmax Cancellation make them drift apart?
- [ ] Measure how often real LLM training logits cross the bf16 cliff per token, and whether PyTorch's fused CUDA kernel (bf16 cliff about 16, not 5.5) hides the bug in mixed-precision training.
