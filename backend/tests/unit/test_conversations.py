"""Unit tests for Phase 7 conversation history formatting and prompt construction."""

import uuid
from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.models.conversation import Message, MessageRole, MessageStatus
from app.services.conversation_service import format_conversation_history
from app.services.generation.context_assembler import AssembledContext, AssembledSource
from app.services.generation.prompt_builder import build_grounded_prompts


def _make_message(
    role: str,
    content: str,
    seq: int,
    status: str = MessageStatus.COMPLETED.value,
) -> Message:
    return Message(
        id=uuid.uuid4(),
        conversation_id=uuid.uuid4(),
        role=role,
        content=content,
        sequence_number=seq,
        status=status,
        created_at=datetime.now(UTC),
    )


def test_format_conversation_history_preserves_order_and_excludes_errors() -> None:
    messages = [
        _make_message(MessageRole.USER.value, "First question", 1),
        _make_message(MessageRole.ASSISTANT.value, "First answer", 2),
        _make_message(
            MessageRole.ASSISTANT.value,
            "Broken error",
            3,
            status=MessageStatus.ERROR.value,
        ),
        _make_message(MessageRole.USER.value, "Follow-up question", 4),
    ]

    formatted = format_conversation_history(messages, max_messages=6, max_chars=2000)
    assert formatted is not None
    lines = formatted.splitlines()
    assert lines == [
        "User: First question",
        "Assistant: First answer",
        "User: Follow-up question",
    ]


def test_format_conversation_history_enforces_message_and_char_limits() -> None:
    messages = [
        _make_message(MessageRole.USER.value, f"Question {i}", i * 2 - 1) for i in range(1, 6)
    ]
    by_count = format_conversation_history(messages, max_messages=2, max_chars=2000)
    assert by_count == "User: Question 4\nUser: Question 5"

    by_chars = format_conversation_history(messages, max_messages=10, max_chars=25)
    assert by_chars is not None
    assert "Question 5" in by_chars
    assert "Question 1" not in by_chars

    assert format_conversation_history(messages, max_messages=0, max_chars=2000) is None
    assert format_conversation_history(messages, max_messages=6, max_chars=0) is None


def test_build_grounded_prompts_labels_history_as_non_evidence() -> None:
    doc_id = uuid.uuid4()
    chunk_id = uuid.uuid4()
    ctx = AssembledContext(
        sources=[
            AssembledSource(
                source_id="S1",
                chunk_id=chunk_id,
                document_id=doc_id,
                filename="policy.pdf",
                chunk_index=0,
                text="Escalation takes 15 minutes.",
                similarity=0.91,
                source_page_number=2,
                source_locator="page:2",
                section_title="SLA",
                char_start=0,
                char_end=28,
            )
        ],
        formatted_context="<source id=\"S1\">Escalation takes 15 minutes.</source>",
        total_chars=52,
        truncated_chunks_count=0,
    )

    # Without history: no history header appears.
    _, no_hist_prompt = build_grounded_prompts(question="What is the SLA?", assembled_context=ctx)
    assert "PRIOR CONVERSATION HISTORY" not in no_hist_prompt

    # With history: explicitly labeled as context only, NOT authoritative evidence.
    _, with_hist_prompt = build_grounded_prompts(
        question="What about critical ones?",
        assembled_context=ctx,
        conversation_history="User: Tell me about SLAs.\nAssistant: SLAs are listed in section 2.",
    )
    assert "PRIOR CONVERSATION HISTORY" in with_hist_prompt
    assert "NOT AUTHORITATIVE EVIDENCE" in with_hist_prompt
    assert "User: Tell me about SLAs." in with_hist_prompt


def test_settings_conversation_defaults() -> None:
    settings = Settings(_env_file=None)
    assert settings.conversation_history_max_messages == 6
    assert settings.conversation_history_max_chars == 4000
    assert settings.conversation_max_title_length == 255
    with pytest.raises(ValidationError):
        Settings(_env_file=None, conversation_history_max_messages=-1)
