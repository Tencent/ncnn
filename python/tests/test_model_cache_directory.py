# SPDX-License-Identifier: BSD-3-Clause

import hashlib
import os
from unittest.mock import Mock

import pytest

from ncnn.model_zoo.model_store import get_model_file
from ncnn.utils import download


@pytest.mark.parametrize("use_model_store", [True, False], ids=["model_store", "download"])
def test_concurrent_cache_directory_creation(tmp_path, monkeypatch, use_model_store):
    monkeypatch.delenv("NCNN_HOME", raising=False)
    root = tmp_path / "models"
    makedirs = os.makedirs

    def create_after_another_caller(path, *args, **kwargs):
        # The other caller wins the race to create this directory.
        makedirs(path, exist_ok=True)
        return makedirs(path, *args, **kwargs)

    monkeypatch.setattr(os, "makedirs", create_after_another_caller)
    response = Mock(status_code=200, headers={})
    response.iter_content.return_value = [b"weights"]
    monkeypatch.setattr("requests.get", lambda *args, **kwargs: response)

    if use_model_store:
        digest = hashlib.sha1(b"weights").hexdigest()
        path = get_model_file("pose.bin", tag=digest, root=str(root))
    else:
        path = download("https://example.invalid/pose.bin", path=str(root / "pose.bin"))

    with open(path, "rb") as model:
        assert model.read() == b"weights"
