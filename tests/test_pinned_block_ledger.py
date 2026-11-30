"""A device's page-locked blocks are reused by size, made ahead and freed paced, within a budget."""
import subprocess


def test_pinned_block_ledger(cpp_binary):
    subprocess.run([str(cpp_binary("test_pinned_block_ledger"))], check=True, timeout=10)
