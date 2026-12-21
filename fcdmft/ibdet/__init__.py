#!/usr/bin/env python
#
# Author: Jiachen Li
#         Tianyu Zhu
#

"""Periodic ibDET for a primitive-cell fragment.

Exports Embedding and build_embedding for use with a fragment solver.
"""

from .embedding import Embedding, build_embedding

__all__ = ["Embedding", "build_embedding"]
