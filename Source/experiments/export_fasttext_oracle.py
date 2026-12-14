"""Build v0.9.2 and export supervised feature IDs from the upstream dictionary."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import shutil


ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor/fastText"
BUILD = ROOT / "build/fasttext-oracle"
TRAIN = Path("tests/fixtures/fasttext_oracle/train.fasttext.txt")
PROBES = Path("tests/fixtures/fasttext_oracle/probes.jsonl")
OUTPUT = ROOT / "manifests/a_oracle.jsonl"
CONFIG = {"word_ngrams": 2, "bucket": 1000, "min_count": 1, "minn": 0, "maxn": 0}


def run(*args, input_bytes=None, capture=False, cwd=ROOT):
    argv = [str(arg) for arg in args]
    # Prefer build tools installed beside the active interpreter.
    if argv[0] in ("cmake", "ninja"):
        executable = Path(sys.executable).parent / (argv[0] + (".exe" if os.name == "nt" else ""))
        if executable.is_file():
            argv[0] = str(executable)
    return subprocess.run(
        argv, cwd=cwd, input=input_bytes,
        stdout=subprocess.PIPE if capture else None, check=True,
    ).stdout


def build_fasttext(reference):
    commit = run("git", "rev-parse", "HEAD", cwd=VENDOR, capture=True).decode().strip()
    tag = run("git", "rev-parse", f"refs/tags/{reference['tag']}^{{commit}}", cwd=VENDOR, capture=True).decode().strip()
    changes = run("git", "status", "--porcelain", "--untracked-files=no", cwd=VENDOR, capture=True)
    if commit != reference["commit"] or tag != commit or changes.strip():
        raise ValueError("Expected an unmodified fastText checkout at the pinned v0.9.2 tag")

    run("cmake", "-S", VENDOR, "-B", BUILD, "-G", "Ninja",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DCMAKE_MAKE_PROGRAM=" + (str(Path(sys.executable).parent / ("ninja.exe" if os.name == "nt" else "ninja")) if (Path(sys.executable).parent / ("ninja.exe" if os.name == "nt" else "ninja")).exists() else (shutil.which("ninja") or "ninja")), "-DCMAKE_POLICY_VERSION_MINIMUM=3.5",
        "-DCMAKE_CXX_COMPILER=g++", "-DCMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG -include cstdint")
    run("cmake", "--build", BUILD, "--target", "fasttext-bin", "--parallel", "4")
    suffix = ".exe" if os.name == "nt" else ""
    return BUILD / f"fasttext{suffix}"


def build_tools(reference):
    fasttext = build_fasttext(reference)
    suffix = fasttext.suffix
    exporter = BUILD / f"fasttext_oracle{suffix}"
    run("g++", "-std=c++11", "-O2", "-pthread", "-include", "cstdint",
        "-I", VENDOR / "src", ROOT / "experiments/fasttext_oracle.cpp",
        BUILD / "libfasttext.a", "-o", exporter)
    return fasttext, exporter


def load_fixture(path):
    payload = (ROOT / path).read_bytes()
    if b"\r" in payload or not payload.endswith(b"\n"):
        raise ValueError(f"Expected an LF-terminated UTF-8 fixture: {path}")
    return payload


def load_probes(payload):
    records = [json.loads(line) for line in payload.decode("utf-8").splitlines()]
    ids = set()
    for row in records:
        sample_id, text = row["sample_id"], row["text"]
        if not sample_id or sample_id in ids:
            raise ValueError(f"Duplicate or empty probe sample_id: {sample_id!r}")
        if text != " ".join(text.split()) or "\0" in text or any(
            tok.startswith("__label__") or tok == "</s>" for tok in text.split()
        ):
            raise ValueError(f"Probe {sample_id} must contain canonical text only")
        ids.add(sample_id)
    return records


def extract_records(exported, probes, metadata):
    vocab = {}
    results = []
    for line in exported.decode("utf-8").splitlines():
        kind, *fields = line.split("\t")
        if kind == "config":
            if list(map(int, fields)) != list(CONFIG.values()):
                raise ValueError("Loaded model configuration differs from oracle configuration")
        elif kind == "word":
            word_id, word = fields
            if word in vocab or int(word_id) != len(vocab):
                raise ValueError("Unexpected C++ vocabulary mapping")
            vocab[word] = int(word_id)
        elif kind == "probe":
            kept, tokens, hashes, features = fields
            results.append((kept.split(), tokens.split(), list(map(int, hashes.split())),
                            list(map(int, features.split()))))
        else:
            raise ValueError(f"Unexpected exporter record: {kind}")

    if len(results) != len(probes) or "</s>" not in vocab:
        raise ValueError("Incomplete oracle output or missing EOS in the C++ vocabulary")
    rows = []
    nwords = len(vocab)
    for probe, (kept, tokens, hashes, features) in zip(probes, results):
        unigram_ids = [vocab[token] for token in kept]
        bigram_ids = features[len(unigram_ids):]
        if (tokens != probe["text"].split() + ["</s>"]
            or kept != [token for token in tokens if token in vocab]
            or len(hashes) != len(tokens)
            or features[:len(unigram_ids)] != unigram_ids
            or len(bigram_ids) != len(tokens) - 1
            or any(not nwords <= idx < nwords + CONFIG["bucket"] for idx in bigram_ids)):
            raise ValueError(f"Unexpected C++ features for {probe['sample_id']}")
        rows.append({
            **metadata, **probe, "vocab_mapping": vocab, "nwords": nwords,
            "tokens_kept": kept, "tokens_used_for_word_ngrams": tokens,
            "token_hashes_u32": hashes, "feature_ids": features,
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify byte-for-byte reproducibility without rewriting the oracle")
    args = parser.parse_args()
    reference = json.loads((ROOT / "manifests/official_reference.json").read_text(encoding="utf-8"))
    train_bytes, probe_bytes = load_fixture(TRAIN), load_fixture(PROBES)
    probes = load_probes(probe_bytes)
    fasttext, exporter = build_tools(reference)
    prefix = BUILD / "fixture"
    run(fasttext, "supervised", "-input", ROOT / TRAIN, "-output", prefix,
        "-wordNgrams", CONFIG["word_ngrams"], "-bucket", CONFIG["bucket"],
        "-minCount", CONFIG["min_count"], "-minn", CONFIG["minn"], "-maxn", CONFIG["maxn"],
        "-dim", "10", "-loss", "softmax", "-epoch", "1", "-thread", "1", "-seed", "42")
    text_input = "".join(row["text"] + "\n" for row in probes).encode("utf-8")
    exported = run(exporter, prefix.with_suffix(".bin"), input_bytes=text_input, capture=True)
    rows = extract_records(exported, probes, {
        "fasttext_tag": reference["tag"], "fasttext_commit": reference["commit"],
        **CONFIG, "preprocessing_version": "1",
        "train_fixture": TRAIN.as_posix(), "train_sha256": hashlib.sha256(train_bytes).hexdigest(),
        "probe_fixture": PROBES.as_posix(), "probe_sha256": hashlib.sha256(probe_bytes).hexdigest(),
        "cpp_input_sha256": hashlib.sha256(text_input).hexdigest(),
    })
    content = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows).encode("utf-8")
    if args.check:
        if OUTPUT.read_bytes() != content:
            raise ValueError("The generated oracle differs from manifests/a_oracle.jsonl")
        action = "Verified"
    else:
        OUTPUT.write_bytes(content)
        action = "Wrote"
    print(f"{action} {len(rows)} probes in {OUTPUT.relative_to(ROOT)} (SHA-256 {hashlib.sha256(content).hexdigest()})")


if __name__ == "__main__":
    main()
