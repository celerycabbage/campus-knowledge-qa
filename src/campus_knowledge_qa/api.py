"""Stable public ASGI entry point."""

from campus_ai_algorithm.campus_qa.api import app, create_app

__all__ = ["app", "create_app"]
