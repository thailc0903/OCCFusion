"""Read-only loader for Pipeline v2 (Phases 1-5) saved reports & visual artifacts.

Strictly read-only, pure stdlib, zero ML imports, strict path containment.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from fastapi import HTTPException

SAFE_NAME = re.compile(r'^[A-Za-z0-9._-]{1,128}\.(png|jpg|jpeg)$')


def _read_json_if_exists(path: Path) -> dict | list | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except Exception:
        return None


def _resolve_repo_root(settings) -> Path:
    repo = getattr(settings, 'repo_root', None)
    if repo is not None:
        return Path(repo).resolve()
    return Path(__file__).resolve().parents[3]


def _verified_anchor_indices(work: Path, temporal: dict) -> dict:
    """Older mining outputs recorded the window ordinal, not the scene frame."""
    path = work / 'forecasting/training_readiness_after_cache_v1/validation_manifest.json'
    try:
        record = temporal['provenance']['validation_manifest']
        data = path.read_bytes()
        if len(data) != record['bytes'] or hashlib.sha256(data).hexdigest() != record['sha256']:
            return {}
        manifest = json.loads(data)
        if manifest['protocol_fingerprint'] != temporal['protocol_fingerprint']:
            return {}
        indices = {}
        for window in manifest['windows']:
            if window['status'] != 'ready':
                continue
            frame = window['history'][-1]
            key = (window['scene'], window['anchor_token'])
            if key != (frame['scene'], frame['sample_token']) or key in indices:
                return {}
            indices[key] = frame['frame_index']
        return indices
    except (OSError, KeyError, IndexError, ValueError, TypeError):
        return {}


def load_pipeline_v2_summary(settings) -> dict:
    """Aggregate saved JSON summaries from Phases 1-5 without touching SQLite or GPU."""
    root = _resolve_repo_root(settings)
    work = root / 'work'

    p1_v2 = _read_json_if_exists(work / 'forecasting/temporal_4d_v2/temporal_4d_report.json')
    p1_v1 = _read_json_if_exists(work / 'forecasting/temporal_4d_v1/temporal_4d_report.json')
    p2_raw = _read_json_if_exists(work / 'forecasting/safety_uq_v1/safety_uq_report.json')
    p3 = _read_json_if_exists(work / 'stress_test/fusion_robustness_v1/robustness_report.json')
    p4 = _read_json_if_exists(work / 'mining/hard_cases_v1/hard_cases_report.json')
    p4_cards = _read_json_if_exists(work / 'mining/hard_cases_v1/regression_scenario_cards.json')
    p5a = _read_json_if_exists(work / 'video_offline/demo_4d_v1/reconstruction_report.json')
    p5b = _read_json_if_exists(work / 'online_stream/fast_init_benchmark_v1/online_benchmark_report.json')

    # Trim Phase 2 per-window arrays so the summary payload stays light & fast.
    p2 = None
    if isinstance(p2_raw, dict):
        plots = []
        for rel in p2_raw.get('rendered_plots', []):
            name = Path(rel).name
            if SAFE_NAME.match(name):
                plots.append({'filename': name, 'url': f'/api/pipeline-v2/image/safety_plot/{name}'})
        p2 = {
            'schema_version': p2_raw.get('schema_version'),
            'window_count': p2_raw.get('window_count'),
            'temperature_scaling': {
                'fitted_temperature': p2_raw.get('temperature_scaling', {}).get('fitted_temperature'),
                'before': {
                    k: p2_raw.get('temperature_scaling', {}).get('before', {}).get(k)
                    for k in ('sample_count', 'ece', 'brier_top1', 'nll_top1', 'mean_confidence', 'mean_accuracy')
                },
                'after': {
                    k: p2_raw.get('temperature_scaling', {}).get('after', {}).get(k)
                    for k in ('sample_count', 'ece', 'brier_top1', 'nll_top1', 'mean_confidence', 'mean_accuracy')
                },
                'ece_reduction': p2_raw.get('temperature_scaling', {}).get('ece_reduction'),
            },
            'conformal_calibration': p2_raw.get('conformal_calibration'),
            'heldout_eval_conformal_coverage': p2_raw.get('heldout_eval_conformal_coverage'),
            'latency_ms_median': p2_raw.get('latency_ms_median'),
            'summary_counts': p2_raw.get('summary_counts'),
            'plots': plots,
        }

    # Montages were selected by sample token. Preserve filenames and saved card IDs.
    if isinstance(p1_v2, dict) and isinstance(p4, dict):
        indices = _verified_anchor_indices(work, p1_v2)
        for rows in (p4.get('top_hard_cases'), p4_cards):
            if not isinstance(rows, list):
                continue
            for row in rows:
                if not isinstance(row, dict):
                    continue
                index = indices.get((row.get('scene_name'), row.get('anchor_sample_token')))
                if index is not None and index != row.get('anchor_frame_index'):
                    row['saved_anchor_frame_index'] = row.get('anchor_frame_index')
                    row['anchor_frame_index'] = index

    # Attach safe image URLs to Phase 4 hard cases
    if isinstance(p4, dict):
        for item in p4.get('top_hard_cases', []):
            mp = item.get('montage_path')
            if mp:
                name = Path(mp).name
                if SAFE_NAME.match(name):
                    item['montage_url'] = f'/api/pipeline-v2/image/montage/{name}'

    return {
        'analysis_only_no_vehicle_control': True,
        'phase1_temporal_4d_v2': p1_v2,
        'phase1_temporal_4d_v1': p1_v1,
        'phase2_safety_uq': p2,
        'phase3_fusion_robustness': p3,
        'phase4_hard_cases': p4,
        'phase4_regression_cards': p4_cards,
        'phase5a_offline_video': p5a,
        'phase5b_online_fast_init': p5b,
    }


def resolve_pipeline_v2_image(settings, category: str, filename: str) -> Path:
    """Strictly validate and resolve a Pipeline v2 PNG/JPG artifact path."""
    if not SAFE_NAME.match(filename):
        raise HTTPException(status_code=400, detail='Invalid artifact filename')

    root = _resolve_repo_root(settings)
    folder_map = {
        'safety_plot': root / 'work/forecasting/safety_uq_v1/plots',
        'montage': root / 'work/mining/hard_cases_v1/montages',
    }
    base = folder_map.get(category)
    if base is None:
        raise HTTPException(status_code=404, detail='Unknown artifact category')

    base_resolved = base.resolve()
    target = (base_resolved / filename).resolve()
    if not target.is_relative_to(base_resolved) or not target.is_file():
        raise HTTPException(status_code=404, detail='Artifact image not found')
    return target
