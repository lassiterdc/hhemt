"""Review check for 1204-0029: the pyvenv version_info pattern accepts a patch or none, and tells versions apart."""

import re


def _matches(version, cfg):
    return re.search(rf"^version_info = {re.escape(version)}(\.\d+)*$", cfg, re.M) is not None


def test_accepts_with_and_without_patch():
    assert _matches("3.11", "home = /x\nversion_info = 3.11.9\n")
    assert _matches("3.11", "home = /x\nversion_info = 3.11\n")


def test_tells_versions_apart():
    assert not _matches("3.11", "version_info = 3.12.1\n")
    assert not _matches("3.11", "version_info = 3.12\n")
    assert not _matches("3.1", "version_info = 3.11.2\n")
    assert not _matches("3.1", "version_info = 3.11\n")
    assert not _matches("3.11", "version_info = 3.110.1\n")
