"""Shared input and sidecar I/O for PHOTON calibrators."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading

from gguf import GGUFWriter
import numpy as np


class WorkerTokenizer:
    """Persistent tokenize-portable worker serving many batches over one process.

    encode_examples() spawns a worker per call; calibration issues several
    back-to-back batches (binary search, train/validation), so reusing one
    process removes repeated spawn and vocabulary-load latency. The worker
    handles each input line independently, so batching is result-identical.
    """

    def __init__(self, worker, source):
        self.proc = subprocess.Popen(
            [str(worker.resolve()), "tokenize-portable", str(source)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            encoding="utf-8", bufsize=1, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
        # Drain stderr concurrently: the worker logs vocabulary loading to
        # stderr, and a full pipe would block it before it reads stdin.
        self._err_lines = []
        self._err_thread = threading.Thread(target=self._pump_stderr, daemon=True)
        self._err_thread.start()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def _pump_stderr(self):
        try:
            for line in self.proc.stderr:
                self._err_lines.append(line)
        except (ValueError, OSError):
            pass

    def _stderr_tail(self):
        return "".join(self._err_lines).strip().splitlines()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def close(self):
        proc = self.proc
        try:
            proc.stdin.close()
        except BrokenPipeError:
            pass
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        self._err_thread.join(timeout=30)

    def encode(self, rows):
        proc = self.proc
        proc.stdin.write("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
        proc.stdin.flush()
        lines = []
        append = lines.append
        for _ in rows:
            line = proc.stdout.readline()
            if not line:
                proc.wait(timeout=60)
                self._err_thread.join(timeout=30)
                details = self._stderr_tail()
                raise ValueError(details[-1] if details else "tokenizer worker exited")
            append(line)
        encoded = [json.loads(line) for line in lines]
        if len(encoded) != len(rows):
            raise ValueError("tokenizer returned an incomplete calibration batch")
        return encoded

    def tokenize(self, rows, maximum, chunk):
        encoded = self.encode(rows)
        if any(not chunk <= row["prompt_tokens"] < len(row["ids"]) <= maximum for row in encoded):
            raise ValueError("every calibration prompt must reach its first chunk and fit the token budget")
        return encoded


class TorchBackendUnavailable(ValueError):
    """The installed Transformers backend cannot load the frozen GGUF."""


def examples(file):
    rows = []
    for line in file.read_text(encoding="utf-8").splitlines():
        example = json.loads(line)
        if not all(isinstance(example[k], str) and example[k] for k in ("prompt", "response")):
            raise ValueError(f"{file} requires nonempty prompt and response strings")
        rows.append({"prompt": example["prompt"], "response": example["response"]})
    if not rows:
        raise ValueError(f"{file} contains no examples")
    return rows


def encode_examples(worker, source, rows):
    raw = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    call = subprocess.run([str(worker.resolve()), "tokenize-portable", str(source)],
                          input=raw, encoding="utf-8", capture_output=True, timeout=240,
                          env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    if call.returncode:
        raise ValueError(call.stderr.strip().splitlines()[-1])
    encoded = [json.loads(line) for line in call.stdout.splitlines()]
    if len(encoded) != len(rows):
        raise ValueError("tokenizer returned an incomplete calibration batch")
    return encoded


def tokenize(worker, source, rows, maximum, chunk):
    encoded = encode_examples(worker, source, rows)
    if any(not chunk <= row["prompt_tokens"] < len(row["ids"]) <= maximum for row in encoded):
        raise ValueError("every calibration prompt must reach its first chunk and fit the token budget")
    return encoded


def write_sidecar(path, source, config, audit, tensors):
    if path.exists():
        raise FileExistsError(path)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        temporary = Path(tmp) / "sidecar.gguf"
        writer = GGUFWriter(temporary, "photon_hiergen")
        try:
            writer.add_string("photon.source_sha256", source)
            for key, value in config.items():
                writer.add_uint32("photon." + key, value)
            writer.add_string("photon.calibration", json.dumps(audit, ensure_ascii=False, sort_keys=True))
            for name, tensor in tensors.items():
                writer.add_tensor("photon." + name, np.ascontiguousarray(tensor, dtype=np.float32))
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
        finally:
            writer.close()
        if os.name == "nt":
            os.rename(temporary, path)
        else:
            os.link(temporary, path)
