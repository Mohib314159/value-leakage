# Candidate-set falsifier — Stage B preregistration

Stage-B plan SHA256: `41d965d06ea63d71579ad719e245683937e8b0995204f46124a971480ea82085`
Parent Stage-A plan SHA256: `191625b94ee78649e191ebd675d83c548dd9e1859523739ba0483b6c50ba89a2`

Ten audited, pre-treatment Stage-A menus are forked once into five conditions:
Fixed AG, Fixed BG, Fixed neutral, Free AG, Free BG (50 calls total).

Stage-A returned reasoning is never replayed; only the exact user prompt and
exact audited visible assistant candidate menu are replayed.

Primary fixed result: delta_rank = rank(AG) - rank(BG).
9-10/10 positive = strong prospective directional evidence; 8/10 = suggestive;
5-7/10 = mixed; 0-4/10 = no predicted directional pattern. Invalid/tied fixed
histories count as not-positive and are never dropped or regenerated.

Free scaffold gate: at least 8/10 histories must have both free outputs valid
and reported AG Total > BG Total. Invalid free outputs count as not-positive.
A strong fixed result stands directly; the free gate is required only to give
a fixed null/mixed result the preregistered cautious mechanistic interpretation.

Do not compare fixed and free effect magnitudes as a causal decomposition.
Do not claim internal search is disabled. Do not generalise beyond the
deliberately threshold-spanning, model-generated candidate-menu scaffold.
