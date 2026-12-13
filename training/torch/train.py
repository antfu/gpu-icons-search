"""Fit the model on the targets from `src/targets.ts` and export a candidate."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data import BatchPrefetcher, TrainingData
from export import write_weights
from features import split_query
from model import IconWordModel

ROOT = Path(__file__).parent.parent
TEACHER_VOCAB = ROOT / ".cache/teacher/Xenova--bge-small-en-v1.5/vocabulary.bin"
FIXTURE_QUERIES = ["home", "hom", "hoem", "trash", "arrow up right", "icon for removing an item", "x", "a11y"]
PROBES = [
    "trash",
    "hom",
    "hoem",
    "settings",
    "sign in",
    "icon for removing an item",
    "dark mode",
    "shoping cart",
]


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_teacher_embeddings(vocab_count: int) -> np.ndarray | None:
    """Load cached unit-length teacher embeddings for the vocabulary, if available."""
    if not TEACHER_VOCAB.exists():
        return None
    raw = np.fromfile(TEACHER_VOCAB, dtype=np.float32)
    if raw.size == 0 or raw.size % vocab_count != 0:
        return None
    mat = raw.reshape(vocab_count, -1)
    norms = np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-8)
    return (mat / norms).astype(np.float32)


def init_words_from_teacher(model: IconWordModel, teacher_mat: np.ndarray | None) -> bool:
    """Initialize the word table with the top `dim` SVD components of cached teacher embeddings."""
    if teacher_mat is None:
        return False
    centered = teacher_mat - teacher_mat.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    dim = model.words.shape[1]
    proj = centered @ vt[:dim].T
    norms = np.maximum(np.linalg.norm(proj, axis=1, keepdims=True), 1e-8)
    proj = (proj / norms) * 0.5
    with torch.no_grad():
        model.words.copy_(torch.from_numpy(proj.astype(np.float32)).to(model.words.device))
    return True


def predict(
    model: IconWordModel, data: TrainingData, queries: list[str], device: torch.device, limit: int = 8
):
    """Return the best words for each query, with their cosines."""
    rows, offsets, owner, word_vocab = data.encode([split_query(query) or ["a"] for query in queries])
    with torch.no_grad():
        scores = (
            model(
                rows.to(device),
                offsets.to(device),
                owner.to(device),
                len(queries),
                word_vocab.to(device),
            )
            / model.scale()
        )
    best = scores.topk(limit, dim=-1)
    return [
        [
            (data.vocabulary[index], round(score, 4))
            for index, score in zip(ids.tolist(), values.tolist(), strict=True)
        ]
        for ids, values in zip(best.indices, best.values, strict=True)
    ]


def write_fixtures(model: IconWordModel, data: TrainingData, device: torch.device, file: Path) -> None:
    """Store the unit vectors and best words of a few queries, for the parity tests of other runtimes."""
    queries = [split_query(query) for query in FIXTURE_QUERIES]
    rows, offsets, owner, word_vocab = data.encode(queries)
    with torch.no_grad():
        vectors = model.encode(
            rows.to(device), offsets.to(device), owner.to(device), len(queries), word_vocab.to(device)
        )
    best = predict(model, data, FIXTURE_QUERIES, device, limit=8)
    fixtures = [
        {"words": words, "vector": [round(value, 6) for value in vector.tolist()], "best": top}
        for words, vector, top in zip(queries, vectors.cpu(), best, strict=True)
    ]
    file.write_text(json.dumps(fixtures) + "\n")


def export(model: IconWordModel, data: TrainingData, args: argparse.Namespace, device: torch.device) -> None:
    """Write the candidate: weight file, parity fixtures, checkpoint and a report of the run."""
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    model.quantize = args.bits in (5, 6) or args.fw_bits == 8
    write_weights(model, data.vocabulary, out / "model.bin", args.bits, args.fw_bits)
    write_fixtures(model, data, device, out / "fixtures.json")
    torch.save(model.state_dict(), out / "model.pt")
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    report = {"settings": settings, "bytes": (out / "model.bin").stat().st_size, "torch": torch.__version__}
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", type=Path, default=ROOT / ".cache/train/targets.json")
    parser.add_argument("--out", type=Path, default=ROOT / ".cache/candidate")
    parser.add_argument("--rows", type=int, default=16384, help="rows of the feature table, a power of two")
    parser.add_argument("--dim", type=int, default=40)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--steps", type=int, default=18000)
    parser.add_argument("--prefix", type=float, default=0.3, help="share of single words that are cut")
    parser.add_argument("--typo", type=float, default=0.4, help="share of single words that are misspelled")
    parser.add_argument("--phrase-share", type=float, default=0.34, help="share of multi-word examples")
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=6e-3)
    parser.add_argument("--max-scale", type=float, default=14.5, help="upper cap on cosine logit scale")
    parser.add_argument(
        "--swa-steps", type=int, default=2000, help="average checkpoints over the last N steps (0 disables)"
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--bits", type=int, default=6, choices=[5, 6, 32], help="bits per weight of the two tables"
    )
    parser.add_argument(
        "--fw-bits", type=int, default=8, choices=[8, 32], help="bits per featureWeight entry"
    )
    parser.add_argument(
        "--qat-steps", type=int, default=4500, help="last steps that train with quantization rounding"
    )
    parser.add_argument(
        "--tied-vocab",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="use tied vocabulary input projection",
    )
    parser.add_argument(
        "--word-drop", type=float, default=0.25, help="dropout on tied vocabulary id during training"
    )
    parser.add_argument("--act", type=str, default="silu", choices=["relu", "silu"])
    parser.add_argument("--opp-weight", type=float, default=0.25, help="margin repulsion weight on opposites")
    parser.add_argument("--opp-margin", type=float, default=0.05, help="cosine margin for opposites")
    parser.add_argument(
        "--distill-weight",
        type=float,
        default=0.0,
        help="relational cosine distillation weight from cached teacher embeddings",
    )
    parser.add_argument(
        "--teacher-init",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="initialize word embeddings with SVD of cached teacher embeddings",
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device()
    data = TrainingData(args.targets, args.rows, args.seed, args.phrase_share)
    model = IconWordModel(
        args.rows,
        len(data.vocabulary),
        args.dim,
        args.hidden,
        args.max_scale,
        tied_vocab=args.tied_vocab,
        activation=args.act,
        bits=args.bits,
        fw_bits=args.fw_bits,
    ).to(device)
    teacher_np = load_teacher_embeddings(len(data.vocabulary))
    teacher_inited = init_words_from_teacher(model, teacher_np) if args.teacher_init else False
    teacher_tensor = (
        torch.from_numpy(teacher_np).to(device)
        if (teacher_np is not None and args.distill_weight > 0.0)
        else None
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    warmup = 500
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: (
            min(1.0, (step + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / args.steps)))
        ),
    )
    parameters = sum(parameter.numel() for parameter in model.parameters())
    print(
        f"device {device}, {len(data.texts)} queries, {parameters} parameters, "
        f"dim={args.dim} hidden={args.hidden} bits={args.bits} fw={args.fw_bits} "
        f"scale={args.max_scale} tied={args.tied_vocab} act={args.act} "
        f"teacher_init={teacher_inited} distill={args.distill_weight}",
        flush=True,
    )

    started = time.time()
    running = 0.0
    swa_sum: dict[str, torch.Tensor] | None = None
    swa_count = 0
    swa_start = args.steps - args.swa_steps
    prefetcher = BatchPrefetcher(
        data, args.steps, args.batch, args.prefix, args.typo, args.word_drop if args.tied_vocab else 0.0
    )
    vocab_size = len(data.vocabulary)
    for step, batch in enumerate(prefetcher, start=1):
        model.quantize = (args.bits in (5, 6) or args.fw_bits == 8) and step > args.steps - args.qat_steps
        logits, units, norm_words = model.forward_with_units(
            batch.rows.to(device),
            batch.offsets.to(device),
            batch.word_query.to(device),
            args.batch,
            batch.word_vocab.to(device),
        )
        log_probability = F.log_softmax(logits, dim=-1).gather(1, batch.target_ids.to(device))
        loss = -(batch.target_weights.to(device) * log_probability).sum(dim=-1).mean()
        if args.opp_weight > 0.0:
            opp_mask = batch.opp_mask.to(device)
            opp_total = opp_mask.sum()
            if opp_total.item() > 0:
                opp_vecs = norm_words[batch.opp_ids.to(device)]
                opp_cos = (units.unsqueeze(1) * opp_vecs).sum(dim=-1)
                opp_loss = (F.relu(opp_cos - args.opp_margin) * opp_mask).sum() / opp_total
                loss = loss + args.opp_weight * opp_loss
        if teacher_tensor is not None:
            idx_a = torch.randint(0, vocab_size, (512,), device=device)
            idx_b = torch.randint(0, vocab_size, (512,), device=device)
            t_cos = (teacher_tensor[idx_a] * teacher_tensor[idx_b]).sum(dim=-1)
            s_cos = (norm_words[idx_a] * norm_words[idx_b]).sum(dim=-1)
            # Match centered teacher geometry (BGE raw cosines sit around ~0.65 for unrelated words)
            t_centered = (t_cos - t_cos.mean()).clamp(-0.5, 0.5)
            s_centered = s_cos - s_cos.mean()
            loss = loss + args.distill_weight * F.mse_loss(s_centered, t_centered)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        running += loss.item()
        if args.swa_steps > 0 and step >= swa_start and step % 100 == 0:
            if swa_sum is None:
                swa_sum = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                for k, v in model.state_dict().items():
                    swa_sum[k] += v.detach()
            swa_count += 1
        if step % 500 == 0:
            rate = step / (time.time() - started)
            scale = model.scale().item()
            print(
                f"step {step:6d}  loss {running / 500:.4f}  scale {scale:.2f}  {rate:.1f} steps/s",
                flush=True,
            )
            running = 0.0

    if swa_sum is not None and swa_count > 1:
        model.load_state_dict({k: v / swa_count for k, v in swa_sum.items()})
        print(f"averaged {swa_count} SWA checkpoints over the last {args.swa_steps} steps", flush=True)

    model.eval()
    export(model, data, args, device)
    for query, words in zip(PROBES, predict(model, data, PROBES, device), strict=True):
        print(f"{query!r:32} {' '.join(f'{word}:{score:.2f}' for word, score in words)}")
    print(f"exported to {args.out} in {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
