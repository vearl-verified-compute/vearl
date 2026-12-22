# 35 — Technical roadmap

An order, not dates. "Consensus" = needs a new genesis or an activation height.

## Before the genesis of Testnet 2
| | consensus |
|---|---|
| Done: fix of the disputes about a wrong token (docs/09, A26), rc29 | yes |
| Done: version 2 of the programs for the four models, clock of the disputes for both versions, rc30 | yes |
| Done: same roots on an RTX 40 card with Windows and on an A10 with Linux | no |
| Rehearsal with outside nodes: genesis, a job, a dispute, a restart | no |

## During Testnet 2
| | consensus |
|---|---|
| Node: blocks on disk, light blocks, date fixes, on the seed and the pool first | no |
| Watchers run by the project, and a page that says how many results were computed again | no |
| Useful share of the GPU time on the explorer | no |
| CI with a card, fuzzing for days, replacement of `bincode` 1.3 | no |
| Outside audit of the disputes and of the validation | - |

## After
| | why | consensus |
|---|---|---|
| Reading of long prompts closer to ordinary inference | 1.4 to 2.9 times slower today | no |
| Models of 7 to 8B, then 14B on one card of 24 GB; larger ones on several cards | the weights are the limit: about 1.2 GB per billion of parameters, plus the cache | no (each model is registered) |
| Root of the whole state in the header | a new node could start from a received state and check it | yes |
| Draw of the executors that a miner cannot redo (delay function or threshold signature) | docs/09, A30 | yes |
| Watchers paid from the pot | docs/09, A31 | yes, and an economic decision |
| Batch verification of signatures | cost of the blocks full of transfers | no if the accepted set is identical |
| Confidential cards; proofs for small models | docs/30, docs/31 | research |
