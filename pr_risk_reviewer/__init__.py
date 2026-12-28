"""Agent PR Risk & Eval Hill-Climber.

Mine a repository's own bug-fix history into a regression benchmark, score massive
agent-authored diffs by semantic cluster and blast radius, hill-climb review rule
weights against real historical bugs, and inspect everything in a single-file HTML
workbench. Pure Python standard library.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
