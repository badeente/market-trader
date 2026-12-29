"""PERF-1C compact array/memmap cache for the Serie-1 v2 warm path.

MEASUREMENT-MOTIVATED, ADDITIVE-ONLY. The completed PERF-1A/B warm-path
measurement showed the per-epoch input cost is dominated by (a) per-row
``torch.tensor(<110k-int tuple>).div_(255.0)`` batch assembly (~84%) and
(b) per-row pickle read + deserialize of the historical render cache (~16%).
This module replaces BOTH per-row costs with:

* a versioned compact binary payload layout (uint8 RGB CHW images,
  little-endian float64 numeric EMA values and raw targets) stored as
  read-only ``numpy.memmap`` files, and
* contiguous batch construction that applies EXACTLY the legacy conversion
  steps (``/255`` scaling + float32), so batches are BIT-IDENTICAL to
  ``cnn_v2_training._batch_tensors`` / ``performance_probe.build_batch``
  on identical inputs (exact equality, no tolerance — see
  ``tests/test_v2_batch_parity.py``).

Contract highlights implemented here:

* ``build_array_cache(source, spec, output_dir, budget)`` builds a NEW
  versioned array cache into a fresh private directory. Payloads are
  REGENERATED from the verified source (deterministic ``v2_row_input`` over
  the source candles/rows) — historical pickle render caches are NEVER
  adopted blindly into this format; the policy is recorded in the manifest.
* ``open_array_cache(path, expected_identity)`` opens READ-ONLY and
  validates: directory/file discipline (regular files, no symlinks,
  permissions), manifest format/status, the resealed identity digest, and
  every payload's size + sha256. Anything unconfirmed fails closed.
* ``read_batch(indices)`` / ``batch_tensors(indices)`` materialize AT MOST
  the requested batch — never a full-cohort tensor, never a Python-tuple
  cohort. Requested order (including duplicates) is honoured exactly.
* Manifest identity binds COMPLETE row identity (per-row decision time,
  raw target bits, per-row payload sha256), order, splits/eligibility,
  shapes, dtypes, the input spec, transformation/code versions, and each
  payload's size/checksum. Length + first/last price alone are NEVER
  sufficient: a changed INNER candle (identifying boundaries, same length)
  yields a different identity and is rejected as wrong-data-at-same-shape.
* Write discipline: payloads are written to temp files, fsync'd, published
  atomically, and re-verified (size + checksum) BEFORE the completion
  manifest is published last. Any abort (budget, disk-full, crash injection)
  leaves NO cache marked readable-as-complete: the directory is cleaned and
  a manifest is never published.
* Zero numeric dimension (EMA-free arm): NO invalid zero-byte/zero-width
  memmap is created; the manifest records ``dim=0``, ``shape=[N, 0]``,
  ``file=null`` explicitly.
* No auto-start on import; importing this module performs no I/O.

Purely additive: the frozen v1 path and ``cnn_v2_training`` /
``performance_probe`` are imported read-only and never modified. A FULL
cohort build is a separate resource/execution step — this module has no
default execution path and no CLI side effects.
"""
import hashlib
import json
import math
import os
import stat

import numpy as np
import torch

from market_trader.cnn_v2 import derive_architecture
from market_trader.cnn_v2_training import (
    NUMERIC_SEMANTIC_VERSION, _causal_history_count, _resolve_device,
    fit_numeric_zscore, v2_row_input,
)
from market_trader.image_spec import input_signature, validate_spec

ARRAY_CACHE_FORMAT = "market-trader.v2-array-cache.v1"

# Numeric SEMANTIC VERSION bound into every built cache manifest (PERF-1F).
# The declared spec ``input_signature`` is IDENTICAL between the raw-EMA era
# and the corrected train-only-zscore era (the spec field always said
# "train-only-zscore" even while nothing applied it), so it can NEVER tell a
# stale raw-EMA payload from a corrected one. A cache therefore carries this
# explicit version PLUS the fitted TRAIN stats record; opening requires the
# CURRENT version, and a manifest without it (an old raw-EMA cache) is
# rejected TECHNICALLY even when its payload checksums reseal perfectly.
NUMERIC_SEMANTICS_KEY = "numeric_semantic_version"

# Resource bound mirroring the v2 recipe's cohort bound (refuse unbounded
# caches; a FULL cohort build is a separately commissioned step anyway).
MAX_ARRAY_CACHE_ROWS = 50_000

IMAGES_FILE = "images.bin"
NUMERIC_FILE = "numeric.bin"
TARGETS_FILE = "targets.bin"
MANIFEST_FILE = "manifest.json"

_PROVENANCE_POLICY = (
    "Historical pickle render caches are NEVER adopted blindly into this "
    "format. Every payload row is REGENERATED deterministically from the "
    "verified source (candles + rows + spec) via "
    "market_trader.cnn_v2_training.v2_row_input, the same function that "
    "produced the legacy render-cache entries, so the pickle cache is a "
    "reference only and correctness never depends on it."
)


class ArrayCacheError(ValueError):
    """Fail-closed validation/IO error for the array cache (never a silent
    fallback, never a partially-published 'complete' cache)."""


# ---------------------------------------------------------------------------
# Canonical serialization + identity
# ---------------------------------------------------------------------------

def _canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      allow_nan=False)


def _identity_digest(manifest_body: dict) -> str:
    """Identity = sha256 over the canonical JSON of the FULL manifest body
    (everything except the identity field itself). Binds spec, architecture,
    splits/eligibility, row order + per-row payload digests, payload
    sizes/checksums, and code/transformation versions."""
    return "sha256:" + hashlib.sha256(
        _canonical_json(manifest_body).encode("utf-8")).hexdigest()


def _module_source_sha256() -> str:
    with open(os.path.abspath(__file__), "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


# ---------------------------------------------------------------------------
# Budget validation (BEFORE any disk write)
# ---------------------------------------------------------------------------

def _validate_budget(budget):
    if budget is None:
        return {"max_rows": None, "max_output_bytes": None}
    if not isinstance(budget, dict):
        raise ArrayCacheError(f"budget: expected a dict or None, got "
                              f"{type(budget).__name__}")
    unknown = set(budget) - {"max_rows", "max_output_bytes"}
    if unknown:
        raise ArrayCacheError(f"budget: unknown keys {sorted(unknown)}")
    out = {}
    for key in ("max_rows", "max_output_bytes"):
        value = budget.get(key)
        if value is None:
            out[key] = None
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ArrayCacheError(f"budget.{key}: expected a positive int "
                                  f"or None, got {value!r}")
        out[key] = int(value)
    return out


# ---------------------------------------------------------------------------
# Source resolution (verified-source regeneration; eligibility parity with
# build_v2_cache so the SAME eligible rows in the SAME order are cached)
# ---------------------------------------------------------------------------

def _resolve_source(source, spec: dict, min_history):
    """Return (rows, candles, train_count, excluded_count) for the cache.

    Accepts EITHER a cohort-like object (``.data.candles`` +
    ``.training.train/.validation``, same shape ``build_v2_cache`` consumes:
    eligibility filtering is mirrored exactly) OR a ``V2Cache`` instance
    (rows already eligible; split boundary from its ``train_count``; its
    spec signature must agree with the requested spec). Nothing here reads
    or trusts historical pickle entries.
    """
    if hasattr(source, "row_count") and hasattr(source, "_rows"):
        # V2Cache-shaped source: already-eligible rows, deterministic
        # regeneration via v2_row_input below.
        source_spec = getattr(source, "_spec", None)
        if source_spec is not None and \
                input_signature(source_spec) != input_signature(spec):
            raise ArrayCacheError(
                "source V2Cache spec disagrees with the requested spec "
                "(wrong recipe)")
        candles = source._candles
        rows = list(source._rows)
        train_count = int(source.train_count)
        if not 0 <= train_count <= len(rows):
            raise ArrayCacheError("source V2Cache train_count out of range")
        return rows, candles, train_count, int(
            getattr(source, "excluded_count", 0))

    candles = getattr(getattr(source, "data", None), "candles", None)
    training = getattr(source, "training", None)
    if candles is None or training is None:
        raise ArrayCacheError(
            "source: expected a cohort-like object (.data.candles + "
            ".training.train/.validation) or a V2Cache instance")
    train_rows = list(training.train)
    validation_rows = list(training.validation)

    def eligible(row):
        return _causal_history_count(candles, row.decision_at) >= min_history

    train_ok = [r for r in train_rows if eligible(r)]
    validation_ok = [r for r in validation_rows if eligible(r)]
    excluded = ((len(train_rows) - len(train_ok))
                + (len(validation_rows) - len(validation_ok)))
    return (train_ok + validation_ok), candles, len(train_ok), excluded


# ---------------------------------------------------------------------------
# Row semantic validation (fail-closed on anything unexpected)
# ---------------------------------------------------------------------------

def _validate_row_payload(image_flat, numeric, target, *, channels, height,
                          width, numeric_dim, row_index):
    flat_size = channels * height * width
    if not isinstance(image_flat, (tuple, list)) or len(image_flat) != flat_size:
        raise ArrayCacheError(
            f"row {row_index}: image_flat must be a sequence of length "
            f"{flat_size}, got {type(image_flat).__name__}"
            + (f" of length {len(image_flat)}"
               if isinstance(image_flat, (tuple, list)) else ""))
    for value in image_flat:
        if isinstance(value, bool) or not isinstance(value, int) \
                or not 0 <= value <= 255:
            raise ArrayCacheError(
                f"row {row_index}: image values must be ints in 0..255, got "
                f"{value!r}")
    if not isinstance(numeric, (tuple, list)) or len(numeric) != numeric_dim:
        raise ArrayCacheError(
            f"row {row_index}: numeric vector length disagrees with the spec "
            f"(expected {numeric_dim})")
    for value in numeric:
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or not math.isfinite(float(value)):
            raise ArrayCacheError(
                f"row {row_index}: numeric values must be finite numbers, "
                f"got {value!r}")
    if isinstance(target, bool) or not isinstance(target, (int, float)) \
            or not math.isfinite(float(target)):
        raise ArrayCacheError(
            f"row {row_index}: target must be a finite number, got "
            f"{target!r}")


# ---------------------------------------------------------------------------
# Atomic publish seam (single choke point; tests inject failures here)
# ---------------------------------------------------------------------------

def _atomic_publish(tmp_path, final_path):
    os.replace(tmp_path, final_path)


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

def build_array_cache(source, spec: dict, output_dir, budget=None, *,
                      min_history=None) -> dict:
    """Build a NEW versioned array/memmap cache. Returns
    ``{"identity", "manifest", "output_dir", "row_count", "train_count"}``.

    Fails closed on every unconfirmed condition and publishes the completion
    manifest ONLY after all payloads are written, fsync'd, atomically
    renamed and re-verified (size + sha256). An abort leaves NO cache marked
    readable-as-complete (temp/partial files are removed; the directory is
    left empty or untouched).
    """
    spec = validate_spec(spec)
    budget = _validate_budget(budget)
    if min_history is None:
        min_history = max((int(p) for p in spec.get("ema_periods", ())),
                          default=0)
    min_history = int(min_history)
    arch = derive_architecture(spec)
    channels, height, width = arch["input_shape"]
    numeric_dim = arch["numeric_input_dim"]

    rows, candles, train_count, excluded = _resolve_source(source, spec,
                                                           min_history)
    row_count = len(rows)
    if row_count < 1:
        raise ArrayCacheError("array cache requires at least one eligible row")
    if row_count > MAX_ARRAY_CACHE_ROWS:
        raise ArrayCacheError(
            f"row count {row_count} exceeds the array-cache bound "
            f"{MAX_ARRAY_CACHE_ROWS}")
    if budget["max_rows"] is not None and row_count > budget["max_rows"]:
        raise ArrayCacheError(
            f"eligible row count {row_count} exceeds budget.max_rows "
            f"{budget['max_rows']} (nothing was written)")

    # Train-only z-score of the numeric EMA input (spec normalization=
    # "train-only-zscore"): fitted ONCE over the ELIGIBLE TRAIN rows here,
    # applied to EVERY regenerated row so the payloads are bit-identical to
    # the legacy ``V2Cache.row`` egress. Fails closed BEFORE any directory
    # is created (degenerate std == 0 / empty train set / unknown mode).
    zscore = None
    if numeric_dim:
        try:
            zscore = fit_numeric_zscore(candles, rows[:train_count],
                                        tuple(int(p) for p in
                                              spec.get("ema_periods", ())),
                                        spec=spec)
        except ValueError as exc:
            raise ArrayCacheError(
                f"numeric z-score fit failed; nothing was written: {exc}"
            ) from exc

    out_dir = str(output_dir)
    if os.path.islink(out_dir):
        raise ArrayCacheError(f"output_dir must not be a symlink: {out_dir}")
    if os.path.exists(out_dir):
        if not os.path.isdir(out_dir):
            raise ArrayCacheError(f"output_dir exists and is not a directory:"
                                  f" {out_dir}")
        if os.listdir(out_dir):
            raise ArrayCacheError(
                f"output_dir must be NEW and empty (private): {out_dir}")
    else:
        os.makedirs(out_dir, exist_ok=False)
    try:
        os.chmod(out_dir, 0o700)
    except OSError:
        pass  # best-effort privacy hardening; never fatal

    created_files = []   # every path this build owns (temps + published)
    pid = os.getpid()

    def _track(path):
        created_files.append(path)
        return path

    def _cleanup():
        for path in created_files:
            try:
                os.unlink(path)
            except OSError:
                pass
        created_files.clear()

    try:
        # -- stream payloads to temp files, tracking sizes/checksums --------
        images_tmp = _track(os.path.join(
            out_dir, f"{IMAGES_FILE}.{pid}.tmp"))
        numeric_tmp = _track(os.path.join(
            out_dir, f"{NUMERIC_FILE}.{pid}.tmp")) if numeric_dim else None
        targets_tmp = _track(os.path.join(
            out_dir, f"{TARGETS_FILE}.{pid}.tmp"))

        images_hash = hashlib.sha256()
        numeric_hash = hashlib.sha256()
        targets_hash = hashlib.sha256()
        images_bytes = numeric_bytes = targets_bytes = 0
        row_payload_digests = []
        row_entries = []
        budget_total = 0

        images_fh = open(images_tmp, "wb")
        numeric_fh = open(numeric_tmp, "wb") if numeric_dim else None
        targets_fh = open(targets_tmp, "wb")
        try:
            for i, row in enumerate(rows):
                image_flat, numeric, target = v2_row_input(row, candles, spec)
                if zscore is not None:
                    # Same TRAIN stats for every row -> bit-parity with the
                    # legacy V2Cache.row egress (train AND validation rows).
                    numeric = zscore.apply(numeric)
                _validate_row_payload(image_flat, numeric, target,
                                      channels=channels, height=height,
                                      width=width, numeric_dim=numeric_dim,
                                      row_index=i)
                img_row = np.asarray(image_flat, dtype=np.uint8).tobytes()
                num_row = (np.asarray(numeric, dtype="<f8").tobytes()
                           if numeric_dim else b"")
                tgt_row = np.asarray(float(target), dtype="<f8").tobytes()

                row_digest = hashlib.sha256()
                row_digest.update(img_row)
                row_digest.update(num_row)
                row_digest.update(tgt_row)

                images_fh.write(img_row)
                images_hash.update(img_row)
                images_bytes += len(img_row)
                if numeric_fh is not None:
                    numeric_fh.write(num_row)
                    numeric_hash.update(num_row)
                    numeric_bytes += len(num_row)
                targets_fh.write(tgt_row)
                targets_hash.update(tgt_row)
                targets_bytes += len(tgt_row)

                budget_total += len(img_row) + len(num_row) + len(tgt_row)
                if budget["max_output_bytes"] is not None \
                        and budget_total > budget["max_output_bytes"]:
                    raise ArrayCacheError(
                        f"payload stream exceeded budget.max_output_bytes "
                        f"{budget['max_output_bytes']} at row {i} (aborting; "
                        "no manifest will be published)")

                row_payload_digests.append(row_digest.hexdigest())
                row_entries.append({
                    "index": i,
                    "split": "train" if i < train_count else "validation",
                    "decision_at": row.decision_at.isoformat(),
                    "target_hex": float(target).hex(),
                    "payload_sha256": row_digest.hexdigest(),
                })
        finally:
            for fh in (images_fh, numeric_fh, targets_fh):
                if fh is not None:
                    try:
                        fh.flush()
                        os.fsync(fh.fileno())
                    except OSError:
                        pass
                    fh.close()

        # -- publish payloads atomically ------------------------------------
        published = {}
        for name, tmp, nbytes, digest in (
                (IMAGES_FILE, images_tmp, images_bytes, images_hash),
                (NUMERIC_FILE, numeric_tmp, numeric_bytes, numeric_hash),
                (TARGETS_FILE, targets_tmp, targets_bytes, targets_hash)):
            if tmp is None:
                continue
            final = _track(os.path.join(out_dir, name))
            _atomic_publish(tmp, final)
            published[name] = {
                "file": name, "bytes": nbytes,
                "sha256": digest.hexdigest(), "final": final,
            }

        # -- FULL validation of published payloads BEFORE the manifest ------
        for name, info in published.items():
            info_st = os.lstat(info["final"])
            if not stat.S_ISREG(info_st.st_mode) or stat.S_ISLNK(info_st.st_mode):
                raise ArrayCacheError(
                    f"published payload {name} is not a regular file")
            if info_st.st_size != info["bytes"]:
                raise ArrayCacheError(
                    f"published payload {name} size mismatch: "
                    f"{info_st.st_size} != {info['bytes']}")
            hasher = hashlib.sha256()
            with open(info["final"], "rb") as fh:
                while True:
                    chunk = fh.read(1024 * 1024)
                    if not chunk:
                        break
                    hasher.update(chunk)
            if hasher.hexdigest() != info["sha256"]:
                raise ArrayCacheError(
                    f"published payload {name} checksum mismatch")

        # -- manifest LAST ---------------------------------------------------
        manifest = {
            "format": ARRAY_CACHE_FORMAT,
            "status": "complete",
            # PERF-1F: explicit numeric SEMANTIC VERSION. The declared spec
            # input_signature is IDENTICAL between the raw-EMA era and the
            # corrected z-score era, so this field (plus the bound TRAIN
            # stats below) is what lets a reader DISTINGUISH a stale raw-EMA
            # payload from a corrected one. Opening requires the CURRENT
            # version; manifests without it are rejected fail-closed.
            NUMERIC_SEMANTICS_KEY: NUMERIC_SEMANTIC_VERSION,
            "spec": spec,
            "spec_signature": input_signature(spec),
            "architecture": {
                "channels": channels, "height": height, "width": width,
                "input_shape": [channels, height, width],
                "flatten_size": channels * height * width,
                "numeric_input_dim": numeric_dim,
            },
            "splits": {
                "train": train_count,
                "validation": row_count - train_count,
                "excluded": excluded,
                "total": row_count,
                "min_history": min_history,
            },
            "row_order": row_entries,
            "payloads": {
                "images": {
                    "file": IMAGES_FILE, "dtype": "uint8",
                    "layout": "CHW-contiguous",
                    "shape": [row_count, channels, height, width],
                    "bytes": images_bytes, "sha256": published[IMAGES_FILE]["sha256"],
                },
                "numeric": ({
                    "file": NUMERIC_FILE, "dtype": "float64-little-endian",
                    "dim": numeric_dim, "shape": [row_count, numeric_dim],
                    "bytes": numeric_bytes,
                    "sha256": published[NUMERIC_FILE]["sha256"],
                } if numeric_dim else {
                    "file": None, "dtype": "float64-little-endian",
                    "dim": 0, "shape": [row_count, 0], "bytes": 0,
                    "sha256": None,
                }),
                "targets": {
                    "file": TARGETS_FILE, "dtype": "float64-little-endian",
                    "shape": [row_count], "bytes": targets_bytes,
                    "sha256": published[TARGETS_FILE]["sha256"],
                },
            },
            "code": {
                "version": ARRAY_CACHE_FORMAT,
                "source_sha256": _module_source_sha256(),
                "conversion": "legacy-exact: uint8 RGB CHW -> float32 -> "
                              "/255.0 (identical to cnn_v2_training."
                              "_batch_tensors)",
            },
            "provenance": {
                "policy": _PROVENANCE_POLICY,
                "regenerated_via": "market_trader.cnn_v2_training."
                                   "v2_row_input",
                "pickle_adopted": False,
                # Train-only z-score of the numeric EMA input (spec field
                # normalization="train-only-zscore", actually APPLIED since
                # the 2026-12 semantic correction): stats fitted on the
                # ELIGIBLE TRAIN rows ONLY, recorded bit-exactly so a cache
                # proves which normalization produced its numeric payload.
                "numeric_normalization": (zscore.to_manifest()
                                          if zscore is not None else None),
            },
            "budget": budget,
        }
        manifest["identity"] = _identity_digest(manifest)

        manifest_tmp = _track(os.path.join(
            out_dir, f"{MANIFEST_FILE}.{pid}.tmp"))
        with open(manifest_tmp, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        _atomic_publish(manifest_tmp, os.path.join(out_dir, MANIFEST_FILE))
    except Exception as exc:
        _cleanup()
        if isinstance(exc, ArrayCacheError):
            raise
        raise ArrayCacheError(
            f"array cache build aborted; nothing published as complete: "
            f"{type(exc).__name__}: {exc}") from exc

    return {
        "identity": manifest["identity"],
        "manifest": manifest,
        "output_dir": out_dir,
        "row_count": row_count,
        "train_count": train_count,
    }


# ---------------------------------------------------------------------------
# Read-only open (fail-closed validation)
# ---------------------------------------------------------------------------

def _require_regular_file(path, what):
    try:
        info = os.lstat(path)
    except OSError as exc:
        raise ArrayCacheError(f"{what} missing/unreadable: {path}") from exc
    if stat.S_ISLNK(info.st_mode):
        raise ArrayCacheError(f"{what} is a symlink (refused): {path}")
    if not stat.S_ISREG(info.st_mode):
        raise ArrayCacheError(f"{what} is not a regular file: {path}")
    return info


def open_array_cache(path, expected_identity) -> "ArrayCache":
    """Open a built array cache STRICTLY read-only. Validates directory and
    file discipline, manifest format/status, the resealed identity digest
    (against BOTH the stored value and ``expected_identity``), and every
    payload's size + sha256. Everything unconfirmed fails closed."""
    if not isinstance(expected_identity, str) or not expected_identity:
        raise ArrayCacheError(
            "expected_identity: a non-empty identity string is required")
    root = str(path)
    try:
        root_info = os.lstat(root)
    except OSError as exc:
        raise ArrayCacheError(f"cache path missing/unreadable: {root}") from exc
    if stat.S_ISLNK(root_info.st_mode):
        raise ArrayCacheError(f"cache path is a symlink (refused): {root}")
    if not stat.S_ISDIR(root_info.st_mode):
        raise ArrayCacheError(f"cache path is not a directory: {root}")

    manifest_path = os.path.join(root, MANIFEST_FILE)
    _require_regular_file(manifest_path, "manifest")
    try:
        with open(manifest_path, "r", encoding="utf-8") as fh:
            manifest = json.load(fh)
    except (OSError, ValueError) as exc:
        raise ArrayCacheError(f"manifest unreadable/corrupt: {manifest_path}"
                              f" ({type(exc).__name__})") from exc
    if not isinstance(manifest, dict):
        raise ArrayCacheError("manifest: expected a JSON object")
    if manifest.get("format") != ARRAY_CACHE_FORMAT:
        raise ArrayCacheError(
            f"manifest format {manifest.get('format')!r} != "
            f"{ARRAY_CACHE_FORMAT!r} (wrong recipe/format)")
    if manifest.get("status") != "complete":
        raise ArrayCacheError(
            "manifest status is not 'complete' (incomplete build)")

    stored_identity = manifest.get("identity")
    if not isinstance(stored_identity, str) or not stored_identity:
        raise ArrayCacheError("manifest identity missing/invalid")
    body = {k: v for k, v in manifest.items() if k != "identity"}
    recomputed = _identity_digest(body)
    if recomputed != stored_identity:
        raise ArrayCacheError(
            "manifest identity does not reseal over its contents (tampered "
            "or inconsistent)")
    if stored_identity != expected_identity:
        raise ArrayCacheError(
            "requested identity disagrees with the cache manifest "
            "(wrong data/recipe/order for this shape)")

    # -- PERF-1F numeric SEMANTIC VERSION gate --------------------------------
    # Checked AFTER the identity reseal ON PURPOSE: an old raw-EMA manifest
    # can reseal perfectly (its payload checksums were self-consistent when
    # built) — checksum consistency says NOTHING about WHICH numeric semantics
    # produced the payload. The declared spec input_signature is identical
    # between the raw-EMA and corrected eras, so only this explicit version
    # field distinguishes them. A manifest without the CURRENT version (i.e.
    # every pre-correction raw-EMA cache) is REJECTED TECHNICALLY here, even
    # though no byte of it is corrupt.
    declared_semver = manifest.get(NUMERIC_SEMANTICS_KEY)
    if declared_semver != NUMERIC_SEMANTIC_VERSION:
        raise ArrayCacheError(
            f"cache numeric semantics are STALE: manifest declares "
            f"{declared_semver!r}, current requirement is "
            f"{NUMERIC_SEMANTIC_VERSION!r} (train-only z-score of the EMA "
            f"numeric applied at packaging). Pre-correction raw-EMA payloads "
            f"are refused even when their checksums reseal consistently — "
            f"rebuild the array cache from the verified source.")

    spec = validate_spec(manifest["spec"])
    arch = derive_architecture(spec)
    channels, height, width = arch["input_shape"]
    numeric_dim = arch["numeric_input_dim"]
    manifest_arch = manifest.get("architecture") or {}
    if manifest_arch.get("input_shape") != [channels, height, width] \
            or manifest_arch.get("numeric_input_dim") != numeric_dim:
        raise ArrayCacheError("manifest architecture disagrees with the spec")

    payloads = manifest.get("payloads") or {}
    row_order = manifest.get("row_order")
    splits = manifest.get("splits") or {}
    if not isinstance(row_order, list) or not row_order:
        raise ArrayCacheError("manifest row_order missing/empty")
    row_count = len(row_order)
    if splits.get("total") != row_count:
        raise ArrayCacheError("manifest splits.total disagrees with row_order")
    for position, entry in enumerate(row_order):
        if entry.get("index") != position:
            raise ArrayCacheError("manifest row_order is not in cache order")

    def _verify_payload(name, declared):
        file_name = declared.get("file")
        if file_name is None:
            return None
        info = _require_regular_file(os.path.join(root, file_name), name)
        if info.st_size != declared.get("bytes"):
            raise ArrayCacheError(
                f"payload {name} size {info.st_size} != manifest "
                f"{declared.get('bytes')}")
        hasher = hashlib.sha256()
        try:
            with open(os.path.join(root, file_name), "rb") as fh:
                while True:
                    chunk = fh.read(1024 * 1024)
                    if not chunk:
                        break
                    hasher.update(chunk)
        except OSError as exc:
            raise ArrayCacheError(f"payload {name} unreadable: {exc}") from exc
        if hasher.hexdigest() != declared.get("sha256"):
            raise ArrayCacheError(
                f"payload {name} checksum mismatch (corrupt)")
        return os.path.join(root, file_name)

    images_declared = payloads.get("images") or {}
    numeric_declared = payloads.get("numeric") or {}
    targets_declared = payloads.get("targets") or {}
    if images_declared.get("shape") != [row_count, channels, height, width]:
        raise ArrayCacheError("manifest images shape disagrees with the spec")
    if numeric_dim == 0:
        if numeric_declared.get("file") is not None \
                or numeric_declared.get("dim") != 0:
            raise ArrayCacheError(
                "EMA-free spec must declare NO numeric payload file")
    else:
        if numeric_declared.get("dim") != numeric_dim \
                or numeric_declared.get("shape") != [row_count, numeric_dim]:
            raise ArrayCacheError("manifest numeric shape disagrees with spec")
    if targets_declared.get("shape") != [row_count]:
        raise ArrayCacheError("manifest targets shape disagrees with rows")

    images_path = _verify_payload(IMAGES_FILE, images_declared)
    numeric_path = _verify_payload(NUMERIC_FILE, numeric_declared)
    targets_path = _verify_payload(TARGETS_FILE, targets_declared)

    try:
        images = np.memmap(images_path, dtype=np.uint8, mode="r",
                           shape=(row_count, channels, height, width))
        numeric = (np.memmap(numeric_path, dtype=np.dtype("<f8"), mode="r",
                             shape=(row_count, numeric_dim))
                   if numeric_dim else None)
        targets = np.memmap(targets_path, dtype=np.dtype("<f8"), mode="r",
                            shape=(row_count,))
    except (OSError, ValueError) as exc:
        raise ArrayCacheError(f"payload mapping failed: {exc}") from exc

    return ArrayCache(root=root, manifest=manifest, spec=spec, arch=arch,
                      images=images, numeric=numeric, targets=targets,
                      identity=stored_identity,
                      train_count=int(splits.get("train", 0)),
                      row_count=row_count)


# ---------------------------------------------------------------------------
# PERF-1F non-circular cache-trust verification (against the CURRENT source)
# ---------------------------------------------------------------------------

def verify_cache_trust(opened, source, spec: dict, *, min_history=None) -> dict:
    """Verify an OPENED array cache against the CURRENT requirement set —
    NON-CIRCULARLY.

    ``open_array_cache`` only proves a cache is INTERNALLY consistent (its
    own identity reseals over its own contents, payload checksums match its
    own declarations). Trust additionally requires that the cache reflects
    TODAY's expectation, derived INDEPENDENTLY from the verified source
    bundle — never echoed back from the manifest under test:

    * the SAME eligible rows in the SAME order (eligibility recomputed here
      from the source candles; every position's decision time AND raw target
      bits compared),
    * the SAME split counts / exclusion count / shared min_history,
    * the SAME spec (input_signature),
    * the CURRENT numeric SEMANTIC VERSION, AND
    * z-score stats RE-FITTED here over the source's ELIGIBLE TRAIN rows and
      compared BIT-EXACTLY (float.hex) against the stats record sealed into
      the manifest — proving the payload's numeric was produced by exactly
      these TRAIN stats (validation rows contribute nothing: the re-fit uses
      ``rows[:train_count]`` ONLY, mirroring the build-time contract).

    Returns a proof dict ``{"verified": True, "checks": {...}}``. Any
    disagreement raises :class:`ArrayCacheError` (fail closed; the caller
    must NOT fall back to another backend silently).
    """
    if not hasattr(opened, "manifest") or not hasattr(opened, "row_count"):
        raise ArrayCacheError("verify_cache_trust: expected an opened "
                              "ArrayCache")
    manifest = opened.manifest
    spec = validate_spec(spec)
    arch = derive_architecture(spec)
    numeric_dim = arch["numeric_input_dim"]
    periods = tuple(int(p) for p in spec.get("ema_periods", ()))

    # -- independent re-derivation from the source --------------------------
    if min_history is None:
        min_history = max((int(p) for p in spec.get("ema_periods", ())),
                          default=0)
    rows, candles, train_count, excluded = _resolve_source(source, spec,
                                                           int(min_history))
    row_count = len(rows)
    checks = {}

    def _refuse(what, got, want):
        raise ArrayCacheError(
            f"cache trust FAILED ({what}): cache says {got!r}, the current "
            f"source requirement is {want!r} — stale/wrong cache, refusing "
            f"(no silent fallback)")

    # semantic version (explicit, not derivable from input_signature)
    if manifest.get(NUMERIC_SEMANTICS_KEY) != NUMERIC_SEMANTIC_VERSION:
        _refuse("numeric_semantic_version",
                manifest.get(NUMERIC_SEMANTICS_KEY), NUMERIC_SEMANTIC_VERSION)
    checks["numeric_semantic_version"] = NUMERIC_SEMANTIC_VERSION

    # spec binding
    if input_signature(manifest.get("spec") or {}) != input_signature(spec):
        _refuse("spec input_signature", manifest.get("spec_signature"),
                input_signature(spec))
    checks["spec_signature"] = input_signature(spec)

    # splits + eligibility (recomputed from the source candles here)
    splits = manifest.get("splits") or {}
    if splits.get("train") != train_count:
        _refuse("splits.train", splits.get("train"), train_count)
    if splits.get("validation") != row_count - train_count:
        _refuse("splits.validation", splits.get("validation"),
                row_count - train_count)
    if splits.get("excluded") != excluded:
        _refuse("splits.excluded", splits.get("excluded"), excluded)
    if splits.get("total") != row_count:
        _refuse("splits.total", splits.get("total"), row_count)
    checks["splits"] = {"train": train_count,
                        "validation": row_count - train_count,
                        "excluded": excluded, "total": row_count}

    # row identity + ORDER, position by position (decision time + target bits)
    row_order = manifest.get("row_order")
    if not isinstance(row_order, list) or len(row_order) != row_count:
        _refuse("row_order length",
                len(row_order) if isinstance(row_order, list) else None,
                row_count)
    for i, (entry, row) in enumerate(zip(row_order, rows)):
        if entry.get("index") != i:
            _refuse(f"row_order[{i}].index", entry.get("index"), i)
        if entry.get("split") != ("train" if i < train_count else "validation"):
            _refuse(f"row_order[{i}].split", entry.get("split"),
                    "train" if i < train_count else "validation")
        if entry.get("decision_at") != row.decision_at.isoformat():
            _refuse(f"row_order[{i}].decision_at", entry.get("decision_at"),
                    row.decision_at.isoformat())
        if entry.get("target_hex") != float(row.target_return).hex():
            _refuse(f"row_order[{i}].target_hex", entry.get("target_hex"),
                    float(row.target_return).hex())
    checks["row_order"] = f"{row_count} positions verified (decision_at + " \
                          f"target bits)"

    # numeric normalization stats: RE-FITTED here over the source's eligible
    # TRAIN rows ONLY and compared bit-exactly with the sealed record.
    prov = manifest.get("provenance") or {}
    sealed = prov.get("numeric_normalization")
    if numeric_dim:
        try:
            refit = fit_numeric_zscore(candles, rows[:train_count], periods,
                                       spec=spec)
        except ValueError as exc:
            raise ArrayCacheError(
                f"cache trust FAILED (numeric z-score re-fit against the "
                f"source refused): {exc}") from exc
        if refit is None:  # unreachable while numeric_dim > 0; fail closed
            raise ArrayCacheError(
                "cache trust FAILED (numeric z-score re-fit returned None "
                "for a numeric-bearing spec)")
        expected_record = refit.to_manifest()
        if sealed != expected_record:
            raise ArrayCacheError(
                "cache trust FAILED (numeric_normalization): the stats sealed "
                "into the manifest do NOT bit-match the stats re-fitted over "
                "the CURRENT source's eligible TRAIN rows — wrong data, wrong "
                "order, or wrong/mismatched stats; refusing (no silent "
                "fallback)")
        checks["numeric_normalization"] = {
            "mode": expected_record["mode"],
            "statistic": expected_record["statistic"],
            "fit_rows": expected_record["fit_rows"],
            "periods": list(expected_record["stats"][j]["period"]
                            for j in range(len(periods))),
            "bit_exact_vs_refit": True,
        }
    else:
        if sealed is not None:
            _refuse("provenance.numeric_normalization (EMA-free arm)",
                    "present", None)
        checks["numeric_normalization"] = None

    return {"verified": True, "checks": checks}


# ---------------------------------------------------------------------------
# Read-only cache view
# ---------------------------------------------------------------------------

class ArrayCache:
    """STRICTLY read-only mapped view over a published array cache.

    ``read_batch`` / ``batch_tensors`` materialize AT MOST the requested
    batch (fancy-index copies); the mappings themselves stay resident as
    read-only memmaps — never a full-cohort tensor, never a Python-tuple
    cohort. Requested order, including duplicates, is honoured exactly.
    """

    def __init__(self, *, root, manifest, spec, arch, images, numeric,
                 targets, identity, train_count, row_count):
        self._root = root
        self._manifest = manifest
        self._spec = spec
        self._arch = arch
        self._images = images      # np.memmap 'r' uint8 [N, C, H, W]
        self._numeric = numeric    # np.memmap 'r' float64-LE [N, D] or None
        self._targets = targets    # np.memmap 'r' float64-LE [N]
        self.identity = identity
        self.train_count = train_count
        self.row_count = row_count

    @property
    def manifest(self) -> dict:
        return self._manifest

    @property
    def spec(self) -> dict:
        return self._spec

    # -- index validation ---------------------------------------------------

    def _validate_indices(self, indices):
        if isinstance(indices, (str, bytes)):
            raise TypeError("indices: expected a sequence of ints, got a "
                            "string/bytes")
        try:
            iterator = iter(indices)
        except TypeError as exc:
            raise TypeError(
                f"indices: expected an iterable of ints, got "
                f"{type(indices).__name__}") from exc
        out = []
        for value in iterator:
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(
                    f"indices: expected ints, got {type(value).__name__} "
                    f"({value!r})")
            if not 0 <= value < self.row_count:
                raise IndexError(
                    f"array cache row {value} out of range "
                    f"(0..{self.row_count - 1})")
            out.append(value)
        return out

    # -- raw payload reads (uint8 images / float64 numerics+targets) --------

    def read_batch(self, indices):
        """Return ``(images, numeric, raw_targets)`` for the REQUESTED
        order: uint8 ``[B, C, H, W]`` tensor, float64 ``[B, D]`` tensor (or
        ``None`` for the EMA-free arm), and the raw Python-float targets."""
        chosen = self._validate_indices(indices)
        position = np.asarray(chosen, dtype=np.intp)
        images = torch.from_numpy(np.asarray(self._images[position]))
        numeric = (torch.from_numpy(np.asarray(self._numeric[position]))
                   if self._numeric is not None else None)
        raw_targets = [float(value)
                       for value in np.asarray(self._targets[position])]
        return images, numeric, raw_targets

    # -- legacy-exact float32 batch construction -----------------------------

    def batch_tensors(self, indices, *, device="cpu", with_raw_targets=False):
        """Materialize ONE mini-batch with EXACTLY the legacy conversion
        steps (per-value ``/255`` on float32 images, float32 numerics and
        targets, raw Python-float labels retained). Identical inputs give
        bit-identical outputs to ``cnn_v2_training._batch_tensors`` /
        ``performance_probe.build_batch`` (contract: exact equality for the
        unchanged CPU conversion, not a loose tolerance).

        PERF-1G-R3 (device-side image conversion ORDER): for NON-CPU devices
        the RAW uint8 payload is transferred FIRST and the float32 cast +
        ``/255`` happen ON THE DEVICE — the order the G-R2 real-GPU diagnosis
        proved BIT-IDENTICAL to the legacy device-side op (mode
        ``array_transfer_then_device_div`` == ``legacy_device_div``, pairwise
        max_abs_error 0.0). The previous order (cast+/255 on CPU, THEN
        transfer) differed from legacy by exactly one float32 ulp
        (5.96e-08) and broke the exact parity gate on GPU. Raw cache bytes,
        the /255 scale value, the float32 dtype, per-batch transfers,
        numerics/targets and all semantics are UNCHANGED."""
        device = _resolve_device(device)
        numeric_dim = self._arch["numeric_input_dim"]
        chosen = self._validate_indices(indices)
        position = np.asarray(chosen, dtype=np.intp)

        # Legacy-exact conversion steps, applied to contiguous array slices:
        # uint8 RGB CHW -> (transfer RAW uint8 first for non-cpu devices) ->
        # float32 -> /255.0 ON the target device (same per-value ops as
        # torch.tensor(image_flat, dtype=torch.float32, device=device)
        # .div_(255.0)); on cpu this is the identical pre-existing order.
        # numerics/targets keep the legacy float64 -> float32 rounding via
        # torch.as_tensor(raw floats, dtype=torch.float32).
        images_u8 = torch.from_numpy(np.asarray(self._images[position]))
        if str(device) != "cpu":
            # RAW uint8 first; cast + /255 happen on the device (G-R2 proof).
            images = images_u8.to(device).to(torch.float32).div_(255.0)
        else:
            images = images_u8.to(torch.float32).div_(255.0)
        if numeric_dim:
            if self._numeric is None:
                raise ArrayCacheError("numeric payload missing for an EMA "
                                      "spec")
            numerics = torch.from_numpy(
                np.asarray(self._numeric[position])).to(torch.float32)
        else:
            numerics = None
        targets_f64 = np.asarray(self._targets[position])
        raw_targets = [float(value) for value in targets_f64]
        targets = torch.as_tensor(raw_targets, dtype=torch.float32)
        if str(device) != "cpu":
            # images already live ON the device (RAW uint8 was transferred
            # first above — PERF-1G-R3); only numerics/targets need moving.
            if numerics is not None:
                numerics = numerics.to(device)
            targets = targets.to(device)
        return (images, numerics, targets,
                list(raw_targets) if with_raw_targets else None)

    def close(self):
        """Drop mapped references (best-effort; memmaps are released by GC)."""
        self._images = self._numeric = self._targets = None