Baseline prompts and where they come from.
- Informing Asymmetry: verbatim from HiddenBench (Li et al., 2026a; arXiv 2505.11556v2, Table A2).
- Share All, secretary: the wording is not published in any version of HiddenBench (the code release lacks its
  configs); these follow the description in Li et al. (2026a, Table 3 and Section 6.3).
- Share-on-request: the Seek-only rules of Peng et al. (2026; Listing 2 and src/prompt/selfplay_llama_ask.py in
  github.com/Roihn/EinsteinPuzzles), with "knowledge", "block" and "partner" adapted to a group discussion. Their
  evaluation also rejects a share that does not answer a request about an involved block; free-text messages cannot
  be checked that way, so here the rule is a prompt only.
- ToM: the explicit belief state of Li et al. (2023b, Section 4.2), a textual state the agent updates every turn and
  keeps in its history, with a template adapted to this task (theirs tracks a search-and-rescue game).
- Consilience: verbatim from Babu et al. (2026, Appendix F): agent belief and message templates, the four action
  instructions, the LLM controller with and without the vote action, and the message scorer. Line breaks inside
  sentences in the paper's listings are layout and are joined here.
- BANDMAS contract: the structured reader contract of Dong and Lin (2026; their spec section 4.2: Claim <= 24 words,
  Evidence <= 50 words with the evidence cited, Uncertainty <= 20 words or none, Request <= 16 words), with "evidence
  id" replaced by quoting the fact, since HiddenBench facts have no ids.
