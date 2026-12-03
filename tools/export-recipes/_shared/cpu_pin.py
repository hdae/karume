"""Pin the CPU kernels torch computes a recipe's values with, so that a rebuild reproduces the
tensor values of the published artifact bit for bit (measured on two machines: the AVX2-only CPU
the artifacts were made on and an AVX-512 CPU; x86-64 with AVX2 only).

Some recipes write values that depend on which CPU kernels torch picks: the GPTQ calibration of
`deberta.export --dtype i4` amplifies last-bit f32 differences of the calibration forward (about a
quarter of the 4-bit codes change between an AVX2 and an AVX-512 CPU, and when the thread count
changes), and `wan.text_embeds` runs umT5 in bf16, whose AVX2 and AVX-512 (avx512_bf16) kernels
give different values. The published artifacts were made on an AVX2-only CPU with 6 threads, so
those recipes always compute on the AVX2 kernels with {@link PIN_THREADS} intra-op threads.

ATen reads its instruction-set limit from the environment at its first operation (measured), and
MKL and oneDNN at their own first use, so setting `os.environ` inside a process that has already
computed with torch has no effect.
A recipe's command-line entry therefore re-executes itself with {@link PIN_ENVIRONMENT} merged into
the environment ({@link reexec_with_pin}), and the path that writes the artifact refuses to run
without the pin ({@link assert_pin}).

NOTE: this rests on torch's implementation behaviour (measured with torch 2.13), not on a
documented guarantee — after a torch upgrade, re-check that a rebuild reproduces the published
values.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from typing import Any

#: The environment that limits ATen, MKL and oneDNN to the AVX2 kernels. MUST be in the process
#: environment before torch computes anything (the module doc).
PIN_ENVIRONMENT: Mapping[str, str] = {
    "ATEN_CPU_CAPABILITY": "avx2",
    "MKL_ENABLE_INSTRUCTIONS": "AVX2",
    "ONEDNN_MAX_CPU_ISA": "AVX2",
}

#: The intra-op thread count the published artifacts were computed with (the split of a reduction
#: across threads changes its summation order, and so the last bits).
PIN_THREADS = 6

#: What `torch.backends.cpu.get_cpu_capability()` reports when ATen dispatches to the AVX2 kernels
#: (torch 2.13 reports `"AVX512"` on an AVX-512 CPU without the pin).
PIN_CPU_CAPABILITY = "AVX2"


class CpuPinError(RuntimeError):
    """The CPU kernel pin is not in effect, or this CPU cannot provide it."""


def pinned_environment(environ: Mapping[str, str]) -> dict[str, str] | None:
    """The environment to re-execute with, or `None` when `environ` already holds the pin.

    The result is `environ` with {@link PIN_ENVIRONMENT} merged over it, so a re-executed process
    sees the pin and this returns `None` there (the re-execution does not loop).
    """
    if all(environ.get(name) == value for name, value in PIN_ENVIRONMENT.items()):
        return None
    return {**environ, **PIN_ENVIRONMENT}


def reexec_with_pin() -> None:
    """Re-execute this `python -m <module>` process with the pin in its environment, unless it is
    already there.

    Called only from a recipe's command-line entry, before `main` — importing a recipe or calling
    its functions (the tests) never re-executes anything. The interpreter flags and arguments are
    kept (`sys.orig_argv`).
    """
    environ = pinned_environment(os.environ)
    if environ is None:
        return
    sys.stdout.flush()
    sys.stderr.flush()
    os.execve(sys.executable, [sys.executable, *sys.orig_argv[1:]], environ)


def assert_pin(module: str) -> None:
    """Fail loudly unless the pin is in effect, then set the intra-op threads to
    {@link PIN_THREADS}.

    In effect = the process environment holds {@link PIN_ENVIRONMENT} and ATen dispatches to the
    AVX2 kernels. `module` is the recipe's module name, for the message.
    """
    differing = {
        name: os.environ.get(name)
        for name, value in PIN_ENVIRONMENT.items()
        if os.environ.get(name) != value
    }
    if differing:
        wanted = ", ".join(f"{name}={value}" for name, value in PIN_ENVIRONMENT.items())
        raise CpuPinError(
            f"the CPU kernel pin is not in effect ({differing!r}; required: {wanted}, set before"
            " torch is imported) — the values this recipe writes depend on the CPU kernels, so"
            f" launch it with `python -m {module}`, which sets them"
        )
    # Imported here so that importing this module never imports torch (the pin must be in the
    # environment before torch's first import).
    import torch

    capability = torch.backends.cpu.get_cpu_capability()
    if capability != PIN_CPU_CAPABILITY:
        raise CpuPinError(
            f"unsupported CPU: with ATEN_CPU_CAPABILITY={PIN_ENVIRONMENT['ATEN_CPU_CAPABILITY']}"
            f" torch dispatches to {capability!r}, not {PIN_CPU_CAPABILITY!r} — this recipe"
            " reproduces its published values only on the AVX2 kernels"
        )
    torch.set_num_threads(PIN_THREADS)


def pin_record() -> dict[str, Any]:
    """The pin as a recipe records it next to its artifact."""
    return {
        "environment": dict(PIN_ENVIRONMENT),
        "cpu_capability": PIN_CPU_CAPABILITY,
        "threads": PIN_THREADS,
    }
