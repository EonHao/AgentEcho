"""Colors and markers of the methods, shared by every results figure so that a method looks the same in each.
Color carries the category: blue for the back-channel, orange and aqua for prompting/protocol and orchestration,
neutral ink for efficiency, a hollow ring for Default. The marker carries the method."""
INK, MUTED, GRID = "#1f1f1d", "#6b6a64", "#e4e3de"
OURS, PROMPT, ORCH, EFF = "#2a78d6", "#eb6834", "#1baf7a", "#5f5e58"
BAND = "#d9d8d2"
# method: (legend label, color, marker, size, hollow)
STYLE = {
    "reveal_missing": ("Back-channel (ours)", OURS, "D", 30, False),
    "default": ("Default", INK, "o", 20, True),
    "agentprune": ("AgentPrune", EFF, "s", 18, False),
    "bandmas": ("BANDMAS", EFF, "p", 24, False),
    "share_all": ("Share All", PROMPT, "o", 18, False),
    "informing_asymmetry": ("Informing Asymmetry", PROMPT, "s", 16, False),
    "tom": ("Theory of mind", PROMPT, "^", 20, False),
    "reveal_all": ("Reveal-All", PROMPT, "v", 20, False),
    "share_on_request": ("Share-on-request", PROMPT, "P", 22, False),
    "secretary": ("Secretary", ORCH, "h", 22, False),
    "consilience": ("Consilience", ORCH, "*", 48, False),
}
RC = {"font.family": "DejaVu Sans", "font.size": 6.5, "axes.linewidth": 0.6, "axes.edgecolor": MUTED,
      "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
      "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42}


def handle(k):
    """Legend handle of a method."""
    from matplotlib.lines import Line2D
    label, color, marker, size, hollow = STYLE[k]
    return Line2D([], [], linestyle="none", marker=marker, markersize=(size ** 0.5) * 0.85,
                  markerfacecolor="white" if hollow else color, markeredgecolor=color if hollow else "white",
                  markeredgewidth=0.9 if hollow else 0.4, label=label)
