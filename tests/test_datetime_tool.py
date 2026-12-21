from datetime import datetime
from zoneinfo import ZoneInfo

from app.rag.tools import _build_datetime_context


def test_tomorrow_uses_same_local_time_and_correct_weekday():
    now = datetime(
        2026, 12, 12, 15, 47, 10,
        tzinfo=ZoneInfo("Asia/Tehran"),
    )

    result = _build_datetime_context(now)

    assert result["today_date"] == "2026-12-12"
    assert result["today_weekday"] == "Saturday"

    assert result["tomorrow_date"] == "2026-12-13"
    assert result["tomorrow_weekday"] == "Sunday"

    assert result["tomorrow_same_local_time"] == (
        "2026-12-13T15:47:10+03:30"
    )