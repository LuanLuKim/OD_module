"""Unit tests for the Warning State Machine and Cooldown Manager."""
from __future__ import annotations

import time
import pytest

from od_service.warning.state_machine import WarningStateMachine
from od_service.warning.debounce import CooldownManager


class TestWarningStateMachine:
    def test_initial_state_is_safe(self):
        sm = WarningStateMachine()
        assert sm.level == "SAFE"

    def test_transition_fires_on_change(self):
        sm = WarningStateMachine()
        events = []
        sm.on_change(lambda old, new: events.append((old, new)))
        changed = sm.transition("LOW")
        assert changed is True
        assert events == [("SAFE", "LOW")]

    def test_no_event_on_same_level(self):
        sm = WarningStateMachine()
        events = []
        sm.on_change(lambda old, new: events.append((old, new)))
        sm.transition("SAFE")    # same level — should not fire
        assert len(events) == 0

    def test_multi_step_transition(self):
        sm = WarningStateMachine()
        sm.transition("LOW")
        sm.transition("HIGH")
        sm.transition("LOW")
        assert sm.level == "LOW"

    def test_reset(self):
        sm = WarningStateMachine()
        sm.transition("HIGH")
        sm.reset()
        assert sm.level == "SAFE"


class TestCooldownManager:
    def test_level_increase_always_emits(self):
        cm = CooldownManager(cooldown_ms=5000)
        assert cm.should_emit("SAFE", "LOW") is True
        assert cm.should_emit("LOW", "HIGH") is True

    def test_suppresses_within_cooldown(self):
        cm = CooldownManager(cooldown_ms=5000)
        cm.should_emit("SAFE", "HIGH")      # first emit
        result = cm.should_emit("HIGH", "LOW")  # same level decrease, within cooldown
        assert result is False

    def test_emits_after_cooldown(self):
        cm = CooldownManager(cooldown_ms=100)  # 100 ms cooldown
        cm.should_emit("SAFE", "HIGH")
        time.sleep(0.15)
        result = cm.should_emit("HIGH", "LOW")
        assert result is True

    def test_reset(self):
        cm = CooldownManager(cooldown_ms=5000)
        cm.should_emit("SAFE", "HIGH")
        cm.reset()
        # After reset, next emit should be allowed
        assert cm.should_emit("SAFE", "LOW") is True
