"""Tests for progress tracking boundaries."""

from ryze.core.progress import ProgressTracker


def test_zero_step_tracker_can_report_updates():
    updates = []
    tracker = ProgressTracker(total_steps=0, callback=lambda progress, message: updates.append((progress, message)))

    tracker.update(message="empty")

    assert tracker.current_step == 0
    assert tracker.progress == 0.0
    assert updates == [(0.0, "empty")]


def test_negative_step_update_does_not_report_negative_progress():
    tracker = ProgressTracker(total_steps=10)

    tracker.update(steps=-1)

    assert tracker.current_step == 0
    assert tracker.progress == 0.0
