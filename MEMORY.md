# M1 rolling summary

M1 stores a bounded extractive summary per conversation. After each user
turn, it retains declarative statements, deduplicates repeated lines, and
keeps the newest complete statements within its token budget. An explicit
date correction replaces the prior date when the old date occurs once.
The summary is used for retrieval and generation. Search results and model
outputs remain in turn state and are excluded from M1 memory.

Use M0 for the unmodified two-turn baseline. The detailed course report
contains examples and the 256-token storage-cap experiment.
