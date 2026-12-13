"""Write the weight file that `src/weights.ts` reads, and the fixtures for parity tests."""

import json
from pathlib import Path

import numpy as np
import torch


def _levels(bits: int) -> int:
    """Largest magnitude of a symmetric signed quantized weight."""
    return (1 << (bits - 1)) - 1


def feature_scale(weight: torch.Tensor, bits: int = 6) -> torch.Tensor:
    """Step size of the feature table: 4 standard deviations cover the signed range."""
    return (4 * weight.detach().std() / _levels(bits)).clamp_min(1e-8)


def quantize_features(weight: torch.Tensor, bits: int = 6) -> torch.Tensor:
    """Round the feature table to `bits`-bit steps. The gradient passes through unchanged."""
    levels = _levels(bits)
    scale = feature_scale(weight, bits)
    rounded = (weight / scale).round().clamp(-levels, levels) * scale
    return weight + (rounded - weight).detach()


def quantize_words(weight: torch.Tensor, bits: int = 6) -> torch.Tensor:
    """Round each row of the word table to `bits`-bit steps of its largest value."""
    levels = _levels(bits)
    scale = weight.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / levels
    rounded = (weight / scale).round().clamp(-levels, levels) * scale
    return weight + (rounded - weight).detach()


def gate_scale(gate: torch.Tensor) -> torch.Tensor:
    """Step size of the 8-bit log feature gate."""
    return (gate.detach().abs().amax() / 127.0).clamp_min(1e-8)


def quantize_gate(gate: torch.Tensor) -> torch.Tensor:
    """Round the log feature gate to signed 8-bit steps. Gradient passes through unchanged."""
    scale = gate_scale(gate)
    rounded = (gate / scale).round().clamp(-127, 127) * scale
    return gate + (rounded - gate).detach()


def _pack8(values: np.ndarray) -> bytes:
    """Pack integers from -127 to 127 into signed-offset bytes (offset +128)."""
    return (values.astype(np.int64).ravel() + 128).clip(0, 255).astype(np.uint8).tobytes()


def _pack6(values: np.ndarray) -> bytes:
    """Pack integers from -32 to 31 into 6 bits each: four values in three bytes, lowest bits first."""
    unsigned = (values.astype(np.int64).ravel() + 32).astype(np.uint32)
    padded = np.zeros((len(unsigned) + 3) // 4 * 4, dtype=np.uint32)
    padded[: len(unsigned)] = unsigned
    groups = padded.reshape(-1, 4)
    word = groups[:, 0] | (groups[:, 1] << 6) | (groups[:, 2] << 12) | (groups[:, 3] << 18)
    packed = np.stack([word & 0xFF, (word >> 8) & 0xFF, (word >> 16) & 0xFF], axis=1)
    return packed.astype(np.uint8).tobytes()


def _pack5(values: np.ndarray) -> bytes:
    """Pack integers from -16 to 15 into 5 bits each: eight values in five bytes, lowest bits first."""
    unsigned = (values.astype(np.int64).ravel() + 16).astype(np.uint64)
    padded = np.zeros((len(unsigned) + 7) // 8 * 8, dtype=np.uint64)
    padded[: len(unsigned)] = unsigned
    g = padded.reshape(-1, 8)
    bits40 = (
        g[:, 0]
        | (g[:, 1] << 5)
        | (g[:, 2] << 10)
        | (g[:, 3] << 15)
        | (g[:, 4] << 20)
        | (g[:, 5] << 25)
        | (g[:, 6] << 30)
        | (g[:, 7] << 35)
    )
    packed = np.stack(
        [
            bits40 & 0xFF,
            (bits40 >> 8) & 0xFF,
            (bits40 >> 16) & 0xFF,
            (bits40 >> 24) & 0xFF,
            (bits40 >> 32) & 0xFF,
        ],
        axis=1,
    )
    return packed.astype(np.uint8).tobytes()


def _float_tensor(name: str, tensor: torch.Tensor) -> tuple[dict, bytes]:
    values = tensor.detach().cpu().to(torch.float32).numpy()
    return {"name": name, "shape": list(values.shape), "type": "f32"}, values.astype("<f4").tobytes()


def _feature_tensor(weight: torch.Tensor, bits: int) -> tuple[dict, bytes]:
    if bits not in (5, 6):
        return _float_tensor("features", weight)
    levels = _levels(bits)
    scale = feature_scale(weight, bits)
    values = (weight.detach() / scale).round().clamp(-levels, levels).cpu().numpy()
    packer = _pack5 if bits == 5 else _pack6
    return {
        "name": "features",
        "shape": list(values.shape),
        "type": f"q{bits}",
        "scale": float(scale),
    }, packer(values)


def _word_tensor(weight: torch.Tensor, bits: int) -> tuple[dict, bytes]:
    if bits not in (5, 6):
        header, payload = _float_tensor("words", torch.nn.functional.normalize(weight, dim=-1))
        return {**header, "unit": True}, payload
    levels = _levels(bits)
    scale = weight.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / levels
    values = (weight.detach() / scale).round().clamp(-levels, levels).cpu().numpy()
    packer = _pack5 if bits == 5 else _pack6
    return {
        "name": "words",
        "shape": list(values.shape),
        "type": f"q{bits}",
        "scale": 1.0,
        "unit": True,
    }, packer(values)


def _feature_weight_tensor(gate: torch.Tensor, fw_bits: int) -> tuple[dict, bytes]:
    if fw_bits != 8:
        return _float_tensor("featureWeight", gate.exp())
    scale = gate_scale(gate)
    values = (gate.detach() / scale).round().clamp(-127, 127).cpu().numpy()
    return {
        "name": "featureWeight",
        "shape": list(values.shape),
        "type": "q8",
        "scale": float(scale),
        "exp": True,
    }, _pack8(values)


def write_weights(model, vocabulary: list[str], file: Path, bits: int, fw_bits: int = 8) -> None:
    """Write the weight file. Supports 5-bit or 6-bit tables and optional 8-bit log feature weights."""
    parts = [
        _feature_tensor(model.features.weight, bits),
        _word_tensor(model.words, bits),
        _feature_weight_tensor(model.feature_gate, fw_bits),
        _float_tensor("gateWeight", model.gate.weight.flatten()),
        _float_tensor("gateBias", model.gate.bias),
        _float_tensor("fc1Weight", model.fc1.weight),
        _float_tensor("fc1Bias", model.fc1.bias),
        _float_tensor("fc2Weight", model.fc2.weight),
        _float_tensor("fc2Bias", model.fc2.bias),
    ]
    if model.word_proj is not None:
        parts.append(_float_tensor("wordProj", model.word_proj.weight))
    payload = bytearray()
    tensors = []
    for header, data in parts:
        payload += b"\0" * (-len(payload) % 4)
        tensors.append({**header, "offset": len(payload)})
        payload += data
    words = "\n".join(vocabulary).encode()
    use_v3 = bits == 5 or fw_bits == 8 or model.word_proj is not None or model.activation != "relu"
    header: dict = {
        "version": 3 if use_v3 else 2,
        "rows": model.features.num_embeddings,
        "dim": model.features.embedding_dim,
        "hidden": model.fc1.out_features,
        "tensors": tensors,
        "vocabulary": {"offset": len(payload), "length": len(words)},
    }
    if use_v3:
        header["activation"] = model.activation
    payload += words
    encoded = json.dumps(header, separators=(",", ":")).encode()
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("wb") as out:
        out.write(len(encoded).to_bytes(4, "little"))
        out.write(encoded)
        out.write(b"\0" * (-(4 + len(encoded)) % 4))
        out.write(payload)
