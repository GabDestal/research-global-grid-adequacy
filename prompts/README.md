# Prompts

Holds the versioned LLM prompts and their raw outputs, in case an LLM step is ever added to the pipeline.

Convention: `NNN_<task>/prompt.md`, `NNN_<task>/output_raw.txt`, `NNN_<task>/meta.json` (model, date, parameters).
Prompts are never edited in place. A change gets a new numbered folder.
