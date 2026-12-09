"""Pure measure functions of the stand-alone TRITON-SWMM verification campaign.

Each module takes the decoded captures that :mod:`hhemt.coupling_diagnostics` and :mod:`hhemt.coupling_exchange` return,
or plain arrays, and returns a result object and :class:`~hhemt.verification.rows.ResultRow` rows. Nothing here reads
a file, compiles a solver or runs a simulation.

- :mod:`~hhemt.verification.rows`: the result row (DR-9) and the M8 event table.
- :mod:`~hhemt.verification.ledger`: M1 domain ledger, M2 SWMM continuity, M3 exchange conservation and path-3 volume.
- :mod:`~hhemt.verification.agreement`: M4 model-to-model agreement, M5 two-hop outfall transfer.
- :mod:`~hhemt.verification.numerics`: M6 step and convergence behaviour, M7 Courant refinement.
- :mod:`~hhemt.verification.neutrality`: M9 neutrality verdict.
- :mod:`~hhemt.verification.known_answer`: M10 known-answer checks K1 to K3.
"""
