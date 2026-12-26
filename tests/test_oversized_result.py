# SPDX-License-Identifier: Apache-2.0
"""Results over protobuf's 2 GiB limit.

Not in a file with "gguf" in its name: conftest.py marks those as quantization
tests, which CI does not run on pull requests. The C library's counterpart is in
test_c_api_runtime_ort.py.
"""

import onnx
import pytest
from _gguf_file import needs_oversized_memory, write_oversized_gguf

import onnxsim


@needs_oversized_memory
def test_oversized_result_is_an_error(tmp_path):
    """protobuf cannot serialize a message over 2 GiB. That used to go unnoticed
    and give an empty model. It has to be a ValueError: simplify() falls back to
    external data on that type."""
    path = tmp_path / "big.gguf"
    write_oversized_gguf(path)
    with pytest.raises(ValueError, match="failed to serialize.*2 GiB"):
        onnxsim.run_pass("gguf_reconstruct", onnx.ModelProto(), gguf_path=str(path))
