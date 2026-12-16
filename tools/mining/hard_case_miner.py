"""Phase 4: 5-Axis Deterministic Hard-Case Miner + OpenAI GPT Vision Root-Cause Assistant
+ Closed-Loop ODD Regression Scenario Card Generator.

STRICT GOVERNANCE:
  - Uses OPENAI_API_KEY from environment variable ONLY; never hardcodes or logs keys.
  - Pure stdlib urllib.request (zero extra pip dependencies required).
  - Never modifies quantitative metrics; all VLM outputs carry
    review_status='pending_engineer_review' and analysis_only_no_vehicle_control=True.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def resolve_repo_path(value: str | Path, root: Path = ROOT) -> Path:
    p = Path(value).expanduser()
    return p.resolve() if p.is_absolute() else (root / p).resolve()


CAM_GRID_ORDER = (
    'CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT',
    'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT',
)


def score_hard_case_window(win_rec: dict) -> dict:
    """Alg 6A: 5-Axis Deterministic Hard-Case Score & ODD Failure Taxonomy."""
    phys = win_rec.get('physics_guard', {})
    uq = win_rec.get('uncertainty', {})
    conf = win_rec.get('conformal_uq', {})
    risk = win_rec.get('risk_field', {})
    shadow = win_rec.get('occlusion_shadow', {})

    s_phys = float(phys.get('composite_physics_violation_score', 0.0))
    s_uq = min(1.0, float(uq.get('p95_aleatoric_entropy', 0.0)) * 1.4 + 0.05 * max(0.0, float(conf.get('mean_conformal_set_size', 1.0)) - 1.0))
    s_temp = min(1.0, float(uq.get('temporal_disagreement_rate', 0.0)) * 5.0)
    s_xmod = min(1.0, 0.25 * float(phys.get('alg_3c_cross_modal', {}).get('det_without_occ_count', 0)) + 0.5 * float(phys.get('alg_3c_cross_modal', {}).get('occ_without_det_ratio', 0.0)))
    s_risk = float(risk.get('nominal_risk_score', 0.0))

    total = (
        0.25 * s_phys
        + 0.20 * s_uq
        + 0.15 * s_temp
        + 0.15 * s_xmod
        + 0.25 * s_risk
    )

    tags = []
    if phys.get('alg_3a_ray_casting', {}).get('violation_rate', 0.0) >= 0.015:
        tags.append('RAY_GHOST_CLUTTER')
    if phys.get('alg_3b_ground_floating', {}).get('floating_violation_voxels', 0) > 0:
        tags.append('FLOATING_DYNAMIC_ARTIFACT')
    if phys.get('alg_3c_cross_modal', {}).get('det_without_occ_count', 0) > 0:
        tags.append('DETECTION_WITHOUT_OCCUPANCY')
    if phys.get('alg_3e_extrinsic_drift', {}).get('drift_detected', False):
        tags.append('EXTRINSIC_DRIFT_WARNING')
    if risk.get('nominal_risk_level') == 'HIGH_RISK':
        tags.append('HIGH_COLLISION_CORRIDOR_RISK')
    if shadow.get('max_shadow_risk', 0.0) >= 0.45:
        tags.append('HEAVY_OCCLUSION_SHADOW')
    if uq.get('p95_aleatoric_entropy', 0.0) >= 0.35:
        tags.append('HIGH_ALEATORIC_UNCERTAINTY')
    if not tags:
        tags.append('NOMINAL_URBAN_MONITOR')

    return dict(
        total_hard_case_score=round(float(total), 5),
        axes=dict(
            physics_violation=round(s_phys, 4),
            calibrated_uncertainty=round(s_uq, 4),
            temporal_instability=round(s_temp, 4),
            cross_modal_disagreement=round(s_xmod, 4),
            corridor_and_shadow_risk=round(s_risk, 4),
        ),
        odd_taxonomy_tags=tags,
    )


def build_six_cam_montage(
    sample_token: str,
    dataroot: Path,
    out_jpg: Path,
    tile_size: tuple[int, int] = (480, 270),
) -> Path | None:
    """Assemble a compact 3x2 6-camera montage JPEG for engineer & VLM inspection."""
    try:
        from PIL import Image, ImageDraw
    except Exception:
        return None

    vdir = dataroot / 'v1.0-mini'
    sd_path = vdir / 'sample_data.json'
    if not sd_path.exists():
        return None
    sd_rows = json.loads(sd_path.read_text(encoding='utf-8'))
    cs_by_tok = {r['token']: r for r in json.loads((vdir / 'calibrated_sensor.json').read_text(encoding='utf-8'))}
    sens_by_tok = {r['token']: r for r in json.loads((vdir / 'sensor.json').read_text(encoding='utf-8'))}
    cam_files = {}
    for r in sd_rows:
        if r.get('is_key_frame') and r.get('sample_token') == sample_token:
            ch = sens_by_tok[cs_by_tok[r['calibrated_sensor_token']]['sensor_token']]['channel']
            if ch in CAM_GRID_ORDER:
                cam_files[ch] = dataroot / r['filename']
    if not cam_files:
        return None

    tw, th = tile_size
    canvas = Image.new('RGB', (tw * 3, th * 2), color=(18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    for i, cname in enumerate(CAM_GRID_ORDER):
        r, c = divmod(i, 3)
        x0, y0 = c * tw, r * th
        p = cam_files.get(cname)
        if p and p.exists():
            with Image.open(p) as im:
                tile = im.convert('RGB').resize((tw, th))
                canvas.paste(tile, (x0, y0))
        draw.rectangle([x0 + 4, y0 + 4, x0 + 165, y0 + 24], fill=(0, 0, 0))
        draw.text((x0 + 8, y0 + 8), cname, fill=(255, 255, 255))

    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_jpg, format='JPEG', quality=82)
    return out_jpg


def query_openai_vision_diagnosis(
    hard_case_summary: dict,
    montage_path: Path | None,
    api_key: str,
    model: str = 'gpt-4o-mini',
    base_url: str = 'https://api.openai.com/v1',
    timeout_s: int = 45,
) -> dict:
    """Alg 6B: Query OpenAI GPT Vision API for structured ADAS root-cause diagnosis."""
    system_prompt = (
        'You are an ADAS 3D/4D Occupancy Perception Safety Analyst. '
        'Analyze the provided deterministic physics flags, uncertainty scores, risk metrics, '
        'and 6-camera montage. Respond STRICTLY in valid JSON with keys: '
        '"root_cause_hypothesis", "primary_sensor_failure_mode", '
        '"odd_environment_factors" (list of strings), "recommended_stress_test_scenario", '
        '"engineer_review_checklist" (list of 3 short strings). '
        'Remember: this is offline analysis only, never output vehicle control commands.'
    )

    user_content: list[dict] = [
        {
            'type': 'text',
            'text': (
                'Analyze this mined ADAS corner-case frame:\n'
                + json.dumps(hard_case_summary, ensure_ascii=False, indent=2)
            ),
        }
    ]
    if montage_path is not None and montage_path.exists():
        b64 = base64.b64encode(montage_path.read_bytes()).decode('ascii')
        user_content.append({
            'type': 'image_url',
            'image_url': {'url': f'data:image/jpeg;base64,{b64}', 'detail': 'low'},
        })

    payload = {
        'model': model,
        'temperature': 0.1,
        'max_tokens': 450,
        'response_format': {'type': 'json_object'},
        'messages': [
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': user_content},
        ],
    }

    url = base_url.rstrip('/') + '/chat/completions'
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode('utf-8'),
        headers={
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {api_key}',
        },
        method='POST',
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode('utf-8'))
        content = body['choices'][0]['message']['content']
        parsed = json.loads(content)
        return dict(
            status='vlm_diagnosed',
            model=model,
            usage=body.get('usage', {}),
            diagnosis=parsed,
            review_status='pending_engineer_review',
        )
    except (urllib.error.URLError, urllib.error.HTTPError, KeyError, json.JSONDecodeError, TimeoutError) as exc:
        return dict(
            status='vlm_error_fallback',
            model=model,
            error=str(exc),
            review_status='pending_engineer_review',
        )


def build_regression_scenario_cards(top_cases: list[dict]) -> list[dict]:
    """Alg 6C: Generate closed-loop ODD Regression Scenario Cards from mined hard cases."""
    cards = []
    for rank, item in enumerate(top_cases, 1):
        tags = set(item['hard_case_scoring']['odd_taxonomy_tags'])
        if 'EXTRINSIC_DRIFT_WARNING' in tags:
            stress = 'extrinsic_drift_2deg'
        elif 'RAY_GHOST_CLUTTER' in tags:
            stress = 'rain_s3'
        elif 'HEAVY_OCCLUSION_SHADOW' in tags:
            stress = 'fog_s2'
        else:
            stress = 'rain_s2'

        cards.append(dict(
            card_id=f"ODD_REG_{rank:02d}_{item['scene_name']}_f{item['anchor_frame_index']:03d}",
            scene_name=item['scene_name'],
            anchor_frame_index=item['anchor_frame_index'],
            anchor_sample_token=item['anchor_sample_token'],
            trigger_tags=sorted(tags),
            recommended_phase3_stress_scenario=stress,
            acceptance_gate=dict(
                max_ray_violation_rate=0.02,
                min_conformal_coverage_dynamic=0.88,
                require_engineer_signoff=True,
            ),
        ))
    return cards


def main() -> int:
    ap = argparse.ArgumentParser(description='Phase 4: Hard-Case Miner + OpenAI GPT Vision Assistant')
    ap.add_argument('--safety-report', default='work/forecasting/safety_uq_v1/safety_uq_report.json')
    ap.add_argument('--dataroot', default='data/nuscenes')
    ap.add_argument('--out-dir', default='work/mining/hard_cases_v1')
    ap.add_argument('--top-k', type=int, default=5)
    ap.add_argument('--model', default=os.environ.get('OPENAI_MODEL', 'gpt-4o-mini'))
    ap.add_argument('--base-url', default=os.environ.get('OPENAI_BASE_URL', 'https://api.openai.com/v1'))
    ap.add_argument('--no-vlm', action='store_true', help='Run deterministic CPU mining only without API calls')
    args = ap.parse_args()

    out_dir = resolve_repo_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    montage_dir = out_dir / 'montages'
    montage_dir.mkdir(parents=True, exist_ok=True)

    safety_path = resolve_repo_path(args.safety_report)
    if not safety_path.exists():
        raise FileNotFoundError(f'Missing Phase 2 safety report: {safety_path}. Run Phase 2 first.')
    safety_doc = json.loads(safety_path.read_text(encoding='utf-8'))
    windows = safety_doc.get('windows', [])

    scored = []
    for w in windows:
        sc = score_hard_case_window(w)
        scored.append(dict(
            scene_name=w['scene_name'],
            anchor_frame_index=w['anchor_frame_index'],
            anchor_sample_token=w['anchor_sample_token'],
            hard_case_scoring=sc,
            physics_summary=dict(
                ray_violation_rate=w['physics_guard']['alg_3a_ray_casting'].get('violation_rate'),
                floating_voxels=w['physics_guard']['alg_3b_ground_floating'].get('floating_violation_voxels'),
                det_without_occ=w['physics_guard']['alg_3c_cross_modal'].get('det_without_occ_count'),
                extrinsic_drift=w['physics_guard']['alg_3e_extrinsic_drift'].get('drift_detected'),
            ),
            risk_summary=dict(
                nominal_risk_level=w['risk_field']['nominal_risk_level'],
                nominal_risk_score=w['risk_field']['nominal_risk_score'],
                nominal_min_ttc_s=w['risk_field']['nominal_min_ttc_s'],
                max_shadow_risk=w['occlusion_shadow']['max_shadow_risk'],
            ),
        ))

    scored.sort(key=lambda x: x['hard_case_scoring']['total_hard_case_score'], reverse=True)
    top_cases = scored[:max(1, args.top_k)]

    api_key = '' if args.no_vlm else os.environ.get('OPENAI_API_KEY', '').strip()
    dataroot = resolve_repo_path(args.dataroot)

    for rank, item in enumerate(top_cases, 1):
        montage_path = build_six_cam_montage(
            item['anchor_sample_token'],
            dataroot=dataroot,
            out_jpg=montage_dir / f"rank{rank}_{item['scene_name']}_f{item['anchor_frame_index']:03d}_6cam.jpg",
        )
        item['montage_path'] = str(montage_path.relative_to(ROOT)) if montage_path else None
        if api_key:
            print(f"[Phase 4] Querying OpenAI Vision ({args.model}) for Rank #{rank} ({item['scene_name']}/f{item['anchor_frame_index']:03d})...")
            item['vlm_assistant'] = query_openai_vision_diagnosis(
                item, montage_path=montage_path, api_key=api_key, model=args.model, base_url=args.base_url
            )
        else:
            item['vlm_assistant'] = dict(
                status='skipped_no_api_key_or_dry_run',
                note='Export OPENAI_API_KEY in WSL shell and re-run without --no-vlm to enable GPT Vision diagnosis.',
                review_status='pending_engineer_review',
            )

    cards = build_regression_scenario_cards(top_cases)
    (out_dir / 'regression_scenario_cards.json').write_text(json.dumps(cards, indent=2), encoding='utf-8')

    report = dict(
        schema_version='rav25_hard_case_mining_v1',
        analysis_only_no_vehicle_control=True,
        vlm_enabled=bool(api_key),
        vlm_model=args.model if api_key else None,
        total_windows_scanned=len(scored),
        top_k=len(top_cases),
        top_hard_cases=top_cases,
        regression_scenario_cards_path=str((out_dir / 'regression_scenario_cards.json').relative_to(ROOT)),
    )
    rep_path = out_dir / 'hard_cases_report.json'
    rep_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'[Phase 4] Done! Mined Top-{len(top_cases)} corner cases -> {rep_path}')
    for rank, item in enumerate(top_cases, 1):
        print(
            f"  #{rank} {item['scene_name']}/f{item['anchor_frame_index']:03d} | "
            f"score={item['hard_case_scoring']['total_hard_case_score']:.3f} | "
            f"tags={item['hard_case_scoring']['odd_taxonomy_tags']} | "
            f"vlm={item['vlm_assistant']['status']}"
        )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
