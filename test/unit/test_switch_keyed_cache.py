# SPDX-License-Identifier: Apache-2.0
"""SGLANG_NVIDIA_MEGAKERNEL_SWITCH_KEYED_CACHE: cache directories keyed by the switch set."""

from sgl_nvidia_mega.common import switch_keyed_cache as skc


def _clean(monkeypatch):
    for name in ("SGLANG_CACHE_DIR", "SGLANG_JIT_CACHE_DIR", skc._APPLIED):
        monkeypatch.delenv(name, raising=False)


def test_hash_follows_switches_only():
    base = {"SGLANG_OPT_A": "1", "SGLANG_NVIDIA_MEGA_B": "2", "PATH": "/bin"}
    assert skc.switch_hash(base) == skc.switch_hash({**base, "PATH": "/usr/bin"})
    assert skc.switch_hash(base) == skc.switch_hash({**base, skc.ENV: "1"})
    assert skc.switch_hash(base) == skc.switch_hash(
        {**base, "SGLANG_SIMULATE_ACC_LEN": "3.5"}
    )
    assert skc.switch_hash(base) != skc.switch_hash({**base, "SGLANG_OPT_A": "0"})
    assert skc.switch_hash(base) != skc.switch_hash({**base, "K31DRAFT_C": "1"})


def test_apply_keys_both_roots_once(monkeypatch, tmp_path):
    _clean(monkeypatch)
    monkeypatch.setenv("SGLANG_CACHE_DIR", str(tmp_path))
    tag = skc.apply()
    assert tag.startswith("env-")
    assert skc.os.environ["SGLANG_CACHE_DIR"] == str(tmp_path / tag)
    assert skc.os.environ["SGLANG_JIT_CACHE_DIR"] == str(tmp_path / "jit" / tag)
    # A child process inherits the keyed paths and keys nothing again.
    assert skc.apply() == tag
    assert skc.os.environ["SGLANG_CACHE_DIR"] == str(tmp_path / tag)


def test_off_by_default(monkeypatch):
    monkeypatch.delenv(skc.ENV, raising=False)
    assert not skc.enabled()
    monkeypatch.setenv(skc.ENV, "1")
    assert skc.enabled()
