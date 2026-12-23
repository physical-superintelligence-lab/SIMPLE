# Copyright (c) 2025-2026 The SIMPLE Authors
# SPDX-License-Identifier: MIT

"""In-process Python port of the SONIC whole-body controller (gear_sonic_deploy)."""
from .controller import SonicController

__all__ = ["SonicController"]
