"""WANO: window-adaptive neural operator.

The package is imported module by module (``wano.planner``, ``wano.chain``, ...); this file stays free of imports so
that scripts that need only numpy and scipy (``wano.statistics``) never load torch.
"""
__version__ = "1.0.0"
