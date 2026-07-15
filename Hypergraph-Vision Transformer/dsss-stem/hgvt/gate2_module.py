"""
Gate2Module — Lightning module for Gate 2 (DSSS stem only).

Thin wrapper around HyperGraphImproved — identical training logic to baseline.
Only the network class changes (HgVTNetGate2 with DSSS stem).
"""

from hgvt.hypergraph_improved import HyperGraphImproved


class Gate2Module(HyperGraphImproved):
    """
    Lightning module for Gate 2 (DSSS stem).

    Inherits everything from HyperGraphImproved — the only difference
    is that the config points model_config.target to HgVTNetGate2.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
