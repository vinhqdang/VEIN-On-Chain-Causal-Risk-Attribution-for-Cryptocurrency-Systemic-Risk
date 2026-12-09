"""Pinned label sources (P0.5): config pins, the full-checkout path of _clone_pinned, and the
redistribution rule (only LABEL_RESTRICTED sources are kept out of results/labels_open.csv.gz).
The clone test uses a local git repository as the origin, so it runs offline."""
import re
import shutil
import subprocess

import pytest

from vein import config, labels as lb


def test_config_pins_full_sha_for_every_label_repo():
    for name in ("eth-labels", "etherscan-labels", "spellbook"):
        pin = config.LABEL_PINNED[name]
        assert re.fullmatch(r"[0-9a-f]{40}", pin["commit"]), name
    assert config.LABEL_PINNED["eth-labels"]["commit"] == "d9b21aefeded56f7fce7208d6fa173d128526c1b"
    assert config.LABEL_PINNED["etherscan-labels"]["commit"] == "923aba72c7e2d0682f7ae6194b6140bd90668dc9"
    assert config.LABEL_PINNED["eth-labels"]["sparse"] is None
    assert config.LABEL_PINNED["etherscan-labels"]["sparse"] is None
    assert config.LABEL_RESTRICTED == {"spellbook"}


def _git(*args, cwd):
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


@pytest.fixture
def origin(tmp_path):
    src = tmp_path / "origin"
    src.mkdir()
    _git("init", "-q", cwd=src)
    _git("config", "user.email", "t@example.org", cwd=src)
    _git("config", "user.name", "t", cwd=src)
    _git("config", "uploadpack.allowReachableSHA1InWant", "true", cwd=src)
    (src / "data" / "csv").mkdir(parents=True)
    (src / "data" / "csv" / "accounts.csv").write_text("Address,Name Tag\n0x1,Binance 1\n")
    (src / "LICENSE").write_text("MIT License\n")
    (src / "README.md").write_text("not part of the label data\n")
    _git("add", "-A", cwd=src)
    _git("commit", "-q", "-m", "first", cwd=src)
    sha = _git("rev-parse", "HEAD", cwd=src)
    (src / "README.md").write_text("later commit, must not be checked out\n")
    _git("commit", "-qam", "second", cwd=src)
    return src, sha


def test_full_checkout_when_sparse_is_none(origin, tmp_path):
    src, sha = origin
    head = lb._clone_pinned(str(src), tmp_path / "dst", sha, None)
    assert head == sha
    dst = tmp_path / "dst"
    assert (dst / "data" / "csv" / "accounts.csv").exists()
    assert (dst / "LICENSE").exists()
    assert (dst / "README.md").read_text() == "not part of the label data\n"
    assert _git("config", "core.sparseCheckout", cwd=dst) == "false"


def test_sparse_checkout_keeps_only_listed_paths(origin, tmp_path):
    src, sha = origin
    dst = tmp_path / "sparse"
    head = lb._clone_pinned(str(src), dst, sha, ["LICENSE"])
    assert head == sha
    assert (dst / "LICENSE").exists()
    assert not (dst / "data").exists()


def test_clone_fails_for_a_pin_the_origin_does_not_have(origin, tmp_path):
    src, _ = origin
    with pytest.raises(subprocess.CalledProcessError):
        lb._clone_pinned(str(src), tmp_path / "missing", "0" * 40, None)


def test_public_table_keeps_eth_and_etherscan_and_drops_only_restricted(tmp_path):
    eth = tmp_path / "eth-labels"
    eth.mkdir()
    (eth / "accounts.csv").write_text("Address,Name Tag,Label\n"
                                      "0x28c6c06298d514db089934071355e5743bf21d60,Binance 14,exchange\n")
    sb = tmp_path / "spellbook"
    sb.mkdir()
    (sb / "LICENSE").write_text("Business Source License 1.1\n")
    pub, rep = lb.public_table([eth, sb])
    assert "0x28c6c06298d514db089934071355e5743bf21d60" in set(pub.address)
    assert "spellbook" not in rep["sources"]
