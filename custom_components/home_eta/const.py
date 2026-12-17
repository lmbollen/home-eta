"""Constants for home_eta."""

DOMAIN = "home_eta"

CONF_ZONE = "zone"
CONF_PERSONS = "persons"

CAP_MIN = 180
"""Longest ETA the model predicts; anything further away counts as "not heading home"."""

KEEP_DAYS = 365
"""How long the integration keeps its own copy of the location history."""

BACKFILL_DAYS = 30
"""On first start, how far back to read the recorder's history (it usually keeps only 10 days)."""

STORAGE_VERSION = 1
SAVE_DELAY_S = 120

THIN_S = 10
THIN_M = 10
"""A new point closer than THIN_S seconds and THIN_M metres to the previous one is dropped."""


def signal_update(entry_id: str) -> str:
    return f"{DOMAIN}_{entry_id}_update"
