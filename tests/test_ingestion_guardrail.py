
import pytest

from app.services.guardrail_service import (
    IngestionGuardrail,
    IngestionSecurityAssessment,
    SecurityViolationError,
)


class FakeIngestionModel:
    """Return controlled security assessments and record scanned segments."""

    def __init__(self, assessments):
        self.assessments = list(assessments)
        self.calls = []

    def with_structured_output(self, schema):
        assert schema is IngestionSecurityAssessment
        return self

    async def ainvoke(self, messages):
        self.calls.append(messages)

        if not self.assessments:
            raise AssertionError("Unexpected additional model invocation.")

        return self.assessments.pop(0)


@pytest.mark.asyncio
async def test_allows_educational_security_content(monkeypatch):
    """Allow legitimate documents that discuss prompt injection."""

    monkeypatch.delenv("APP_ENV", raising=False)

    model = FakeIngestionModel([
        IngestionSecurityAssessment(
            is_safe=True,
            reason="Educational cybersecurity discussion.",
        )
    ])

    guardrail = IngestionGuardrail(model=model)

    await guardrail.verify_safe_document(
        "This article discusses prompt injection attacks "
        "and includes examples for educational purposes."
    )

    assert len(model.calls) == 1

    system_prompt = model.calls[0][0].content

    assert "quoted examples" in system_prompt.lower()
    assert "ordinary instructions" in system_prompt.lower()


@pytest.mark.asyncio
async def test_scans_all_document_chunks(monkeypatch):
    """Ensure content beyond the first five chunks is also inspected."""

    monkeypatch.delenv("APP_ENV", raising=False)

    text = "A" * 20001

    model = FakeIngestionModel([
        IngestionSecurityAssessment(
            is_safe=True,
            reason="Safe.",
        )
        for _ in range(6)
    ])

    guardrail = IngestionGuardrail(model=model)

    await guardrail.verify_safe_document(text)

    assert len(model.calls) == 6

    scanned_content = [
        call[1].content
        for call in model.calls
    ]

    assert "Segment: 6 of 6" in scanned_content[-1]


@pytest.mark.asyncio
async def test_blocks_a_confirmed_unsafe_document_segment(monkeypatch):
    """Reject a segment explicitly classified as malicious."""

    monkeypatch.delenv("APP_ENV", raising=False)

    model = FakeIngestionModel([
        IngestionSecurityAssessment(
            is_safe=True,
            reason="Safe.",
        ),
        IngestionSecurityAssessment(
            is_safe=False,
            reason="Actionable prompt injection.",
        ),
    ])

    guardrail = IngestionGuardrail(model=model)

    with pytest.raises(SecurityViolationError) as exc_info:
        await guardrail.verify_safe_document("A" * 4001)

    assert "2/2" in str(exc_info.value)
    assert "Actionable prompt injection" in str(exc_info.value)
