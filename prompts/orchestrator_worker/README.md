# Orchestrator–worker prompts

- `decider.txt`: the decider's user turn; its system message is the task description. The HiddenBench vote prompt
  (`hiddenbench/vote.txt`) and the fact list of the HiddenBench system prompt, reordered so that everything before
  the messages is public: a worker that computes its span after this prefix learns nothing of the decider's facts.
- `worker_turn.txt`: a worker's message turn, receiver-blind; its system message is the HiddenBench system prompt
  with the worker's facts.
- `latent_messages.txt`: what the LatentMAS decider reads in place of the messages.
