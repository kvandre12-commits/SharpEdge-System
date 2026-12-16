"""Independent WATCH observer.

An observational signal with its own lifecycle, deduplication, freshness checks,
webhook, and research ledger. It reads the cockpit signal read-only and never
writes it. It neither gates nor is gated by the activation spine; the monolith
trade gate is recorded only as context. WATCH is never a GO.
"""
