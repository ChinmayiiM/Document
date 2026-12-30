"""Public demo mode safeguards protecting shared documents and conversations."""

from fastapi import Depends

from app.core.config import Settings, get_settings
from app.core.exceptions import DemoModeRestrictedError


def enforce_demo_document_delete(settings: Settings = Depends(get_settings)) -> None:
    """Prevent public visitors from deleting shared documents in demo mode."""
    if settings.public_demo_mode:
        raise DemoModeRestrictedError(
            "Deleting shared documents is disabled in public demo mode."
        )


def enforce_demo_document_reindex(settings: Settings = Depends(get_settings)) -> None:
    """Prevent public visitors from reindexing shared documents in demo mode."""
    if settings.public_demo_mode:
        raise DemoModeRestrictedError(
            "Reindexing shared documents is disabled in public demo mode."
        )


def enforce_demo_document_upload(settings: Settings = Depends(get_settings)) -> None:
    """Allow or block document uploads in public demo mode based on configuration."""
    if settings.public_demo_mode and not settings.demo_allow_uploads:
        raise DemoModeRestrictedError(
            "Uploading new documents is disabled in public demo mode."
        )


def enforce_demo_conversation_delete(settings: Settings = Depends(get_settings)) -> None:
    """Prevent public visitors from deleting shared conversations in demo mode."""
    if settings.public_demo_mode:
        raise DemoModeRestrictedError(
            "Deleting shared conversations is disabled in public demo mode."
        )


def enforce_demo_conversation_detach(settings: Settings = Depends(get_settings)) -> None:
    """Prevent public visitors from detaching documents from shared conversations in demo mode."""
    if settings.public_demo_mode:
        raise DemoModeRestrictedError(
            "Detaching documents from shared conversations is disabled in public demo mode."
        )
