# TruthLens AI manual testing plan

Run the final notebook or `python app.py` first.

| Test | Claim | Mode | Input | What to inspect |
|---|---|---|---|---|
| 1 | The Riverside Museum is open on Mondays. | Paste evidence | Two **fictional** museum notices with conflicting hours | Mixed labels and exact source excerpts, not a true/false claim |
| 2 | The Eiffel Tower is located in Berlin, Germany. | Wikipedia article | Topic `Eiffel Tower` | Direct Paris, France location evidence; old height/visitor text skipped |
| 3 | The school district has finished building its new science lab. | Paste evidence | A **fictional** proposal to build it next year | A warning or human-review decision rather than treating proposed as completed |
| 4 | The Riverside Museum has ten computers. | Paste evidence | A **fictional** excerpt only about operating hours | Insufficient relevant evidence (don't call the claim false) |

**Earlier experiment:** On the 12 *fictional* Stage 2 cases, the NLI model matched 10 of 12 expected labels; the mismatches involved a different subject and proposed-versus-completed work. This is not a real-world accuracy measurement.

**Important:** A Wikipedia page may change; a public Gradio link expires when its runtime disconnects. Screenshots show only what was tested at that time.
