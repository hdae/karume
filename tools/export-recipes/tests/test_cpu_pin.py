"""The CPU kernel pin of the recipes whose values depend on torch's CPU kernels (`_shared.cpu_pin`).

The re-execution itself is not run (it would replace the test process); what is checked is its
decision, the environment and arguments it would pass, and the assertion the writing paths run.
"""

from __future__ import annotations

import os
import sys

import pytest
import torch

from _shared import cpu_pin

PINNED = dict(cpu_pin.PIN_ENVIRONMENT)


class TestPinnedEnvironment:
    def test_an_environment_without_the_pin_gets_it_merged_in(self):
        environ = {"PATH": "/usr/bin", "HF_HUB_OFFLINE": "1"}

        assert cpu_pin.pinned_environment(environ) == {**environ, **PINNED}

    def test_an_environment_with_the_pin_is_not_re_executed(self):
        assert cpu_pin.pinned_environment({"PATH": "/usr/bin", **PINNED}) is None

    @pytest.mark.parametrize("name", sorted(PINNED))
    def test_one_differing_variable_is_overridden(self, name):
        environ = {**PINNED, name: "AVX512"}

        assert cpu_pin.pinned_environment(environ) == PINNED

    def test_the_re_executed_environment_does_not_re_execute_again(self):
        """The merged environment passes the check — the re-execution cannot loop."""
        merged = cpu_pin.pinned_environment({"ATEN_CPU_CAPABILITY": "default"})

        assert merged is not None
        assert cpu_pin.pinned_environment(merged) is None


class TestReexec:
    def test_it_re_executes_the_same_command_line_with_the_pin(self, monkeypatch):
        calls: list[tuple[str, list[str], dict[str, str]]] = []
        monkeypatch.setattr(os, "execve", lambda *args: calls.append(args))
        monkeypatch.setattr(sys, "orig_argv", ["python3", "-I", "-m", "wan.text_embeds", "--x"])
        for name in PINNED:
            monkeypatch.delenv(name, raising=False)

        cpu_pin.reexec_with_pin()

        [(executable, argv, environ)] = calls
        assert executable == sys.executable
        assert argv == [sys.executable, "-I", "-m", "wan.text_embeds", "--x"]
        assert {name: environ[name] for name in PINNED} == PINNED
        assert environ["PATH"] == os.environ["PATH"]

    def test_it_does_nothing_when_the_pin_is_already_there(self, monkeypatch):
        calls: list[object] = []
        monkeypatch.setattr(os, "execve", lambda *args: calls.append(args))
        for name, value in PINNED.items():
            monkeypatch.setenv(name, value)

        cpu_pin.reexec_with_pin()

        assert calls == []


@pytest.fixture
def restore_threads():
    threads = torch.get_num_threads()
    yield
    torch.set_num_threads(threads)


class TestAssertPin:
    @pytest.mark.parametrize("name", sorted(PINNED))
    def test_a_missing_variable_fails_loudly_and_names_all_three(self, monkeypatch, name):
        for other, value in PINNED.items():
            monkeypatch.setenv(other, value)
        monkeypatch.delenv(name)

        with pytest.raises(cpu_pin.CpuPinError) as raised:
            cpu_pin.assert_pin("deberta.export")

        message = str(raised.value)
        assert all(variable in message for variable in PINNED)
        assert "python -m deberta.export" in message

    def test_a_cpu_that_does_not_dispatch_to_avx2_is_unsupported(self, monkeypatch):
        for name, value in PINNED.items():
            monkeypatch.setenv(name, value)
        monkeypatch.setattr(torch.backends.cpu, "get_cpu_capability", lambda: "DEFAULT")

        with pytest.raises(cpu_pin.CpuPinError, match="unsupported CPU"):
            cpu_pin.assert_pin("wan.text_embeds")

    def test_the_pin_in_effect_sets_the_thread_count(self, monkeypatch, restore_threads):
        for name, value in PINNED.items():
            monkeypatch.setenv(name, value)
        monkeypatch.setattr(torch.backends.cpu, "get_cpu_capability", lambda: "AVX2")
        torch.set_num_threads(1)

        cpu_pin.assert_pin("wan.text_embeds")

        assert torch.get_num_threads() == cpu_pin.PIN_THREADS


class TestRecord:
    def test_the_record_holds_the_environment_the_capability_and_the_threads(self):
        assert cpu_pin.pin_record() == {
            "environment": PINNED,
            "cpu_capability": "AVX2",
            "threads": 6,
        }
