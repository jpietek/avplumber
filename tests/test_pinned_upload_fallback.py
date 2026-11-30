"""An alpha clip's upload goes on when the device has no page-locked memory left for its copy."""
import subprocess

import pytest


def test_pinned_upload_fallback(cpp_binary):
    binary = cpp_binary("test_pinned_upload_fallback", libs=("libavutil", "libavcodec", "libavformat", "libavdevice",
                                                             "libavfilter", "libswscale"),
                        sources=("src/util.cpp", "src/cuda.cpp", "deps/cuda_loader/cuda_drvapi_dynlink.c",
                                 *(f"deps/avcpp/src/{name}.cpp" for name in (
                                     "frame", "rational", "timestamp", "pixelformat", "averror", "avutils",
                                     "sampleformat", "channellayout", "avtime", "dictionary", "packet"))),
                        pthread=True)
    result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=30)
    if result.returncode == 77:
        pytest.skip("no CUDA device")
    assert result.returncode == 0, result.stdout + result.stderr
