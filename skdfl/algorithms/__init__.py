"""Collaborative-training algorithms.

Every module exposes a class named ``FedMD`` with the same constructor and a
``collaborative_training()`` method, so an experiment switches algorithm by
changing a single import. They differ only in which clients contribute logits
to the global consensus in each round:

===================  =====================================================  ==================
Module               Client selection rule                                  Name in the paper
===================  =====================================================  ==================
fedmd                all clients (no selection)                             Before SKD / SFD
skd_fixed            accuracy > 0.3                                         SKD Fixed
skd_avg              accuracy > mean accuracy of all clients                SKD Avg
skd_weighted_avg     all clients, logits weighted by normalized accuracy    SKD W Avg
skd_top25            top 25% of clients by accuracy                         SKD Top25
skd_progressive      top 25% growing by 2% per round, capped at 50%         SKD 25 to 50%
===================  =====================================================  ==================
"""
import importlib

STRATEGIES = {
    "fedmd": "skdfl.algorithms.fedmd",
    "skd_fixed": "skdfl.algorithms.skd_fixed",
    "skd_avg": "skdfl.algorithms.skd_avg",
    "skd_weighted_avg": "skdfl.algorithms.skd_weighted_avg",
    "skd_top25": "skdfl.algorithms.skd_top25",
    "skd_progressive": "skdfl.algorithms.skd_progressive",
}


def get_algorithm(name):
    """Return the ``FedMD`` class implementing strategy ``name`` (see ``STRATEGIES``)."""
    return importlib.import_module(STRATEGIES[name]).FedMD
