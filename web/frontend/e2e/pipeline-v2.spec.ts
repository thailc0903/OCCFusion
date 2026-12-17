import { test, expect, type Page } from '@playwright/test';

async function dashboard(page: Page, summary: object, status = 200, loggedIn = true) {
  const requests: string[] = [];
  await page.route('**/api/**', async route => {
    const path = new URL(route.request().url()).pathname;
    requests.push(route.request().method() + ' ' + path);
    if (path === '/api/auth/session') {
      return route.fulfill({ json: {
        csrf_token: 'fixture',
        user: loggedIn ? { id: 1, username: 'test_viewer', role: 'reviewer' } : null,
      } });
    }
    if (path === '/api/pipeline-v2/summary') return route.fulfill({ status, json: summary });
    return route.abort();
  });
  await page.goto('/pipeline-v2');
  return requests;
}

test('anonymous visitors never fetch the report', async ({ page }) => {
  const requests = await dashboard(page, {}, 200, false);
  await expect(page.getByRole('button', { name: 'Đăng nhập' })).toBeVisible();
  expect(new Set(requests)).toEqual(new Set(['GET /api/auth/session']));
});

test('report failure displays the API error', async ({ page }) => {
  await dashboard(page, { detail: 'Report unavailable' }, 503);
  await expect(page.getByRole('main').getByRole('alert')).toContainText('Report unavailable');
  await expect(page.locator('main table')).toHaveCount(0);
});

test('missing reports remain distinguishable from zero metrics', async ({ page }) => {
  await dashboard(page, {});
  for (const name of ['01', '02', '03', '04', '05']) {
    await page.getByRole('button', { name: new RegExp('^' + name) }).click();
    await expect(page.locator('main')).toContainText('Chưa có báo cáo');
    await expect(page.locator('main table')).toHaveCount(0);
  }
});

test('temporal report uses summary_table and telemetry directly', async ({ page }) => {
  await dashboard(page, { phase1_temporal_4d_v2: {
    splits: { train_windows: 19, val_windows: 5, train_val_disjoint: true },
    telemetry: { neural_head_forward_latency: { median_ms: 71.82 } },
    summary_table: [{ tier: 'test_full', mean_occupancy_iou_pct: 44.31,
      mean_semantic_miou_pct: 20.4, dynamic_epe_mps: 0.4321, ADE_m: 0, FDE_m: null }],
  } });
  const main = page.locator('main');
  await expect(main).toContainText('71.8 ms');
  await expect(main).toContainText('19 / 5');
  await expect(main.locator('tbody td')).toHaveText(
    ['test_full', '44.31%', '20.40%', '0.432', '0.000 / —', '— / —']);
});

test('legacy fractions are converted to percent once', async ({ page }) => {
  await dashboard(page, { phase1_temporal_4d_v2: { tiers: {
    baseline: { mean_occupancy_iou: .41, mean_semantic_miou: .19 },
  } } });
  await expect(page.locator('tbody td')).toHaveText(['baseline', '41.00%', '19.00%', '—', '— / —', '— / —']);
});

test('warm memory uses all cached frames and excludes cold allocation', async ({ page }) => {
  await dashboard(page, { phase5b_online_fast_init: { fp16: false, frames: [
    { role: 'cold_csr_build', peak_vram_mb: 6500 },
    { role: 'warm_cached_csr', peak_vram_mb: 2100 },
    { role: 'warm_cached_csr', peak_vram_mb: 2510.2 },
  ] } });
  await page.getByRole('button', { name: /^05/ }).click();
  await expect(page.getByRole('main')).toContainText('2510 MiB');
  await expect(page.getByRole('main')).not.toContainText('FP16');
});

test('switching all tabs is read-only and preserves units and review state', async ({ page }) => {
  const requests = await dashboard(page, {
    phase2_safety_uq: { window_count: 9, summary_counts: { high_risk_windows: 2 },
      heldout_eval_conformal_coverage: { mean_dynamic: .9123 },
      latency_ms_median: { physics_guard: 40, conformal_uq: 25, risk_field: 15 } },
    phase3_fusion_robustness: { results: [{ config: 'CLR', scenario: 'fog_s2',
      input_mode: 'simulated_corruption', iou_pct: 35, miou_pct: 17.3, median_latency_ms: 123 }] },
    phase4_hard_cases: { top_hard_cases: [{ scene_name: 'fixture', anchor_frame_index: 8,
      hard_case_scoring: { total_hard_case_score: .643, odd_taxonomy_tags: ['TEST_TAG'] },
      vlm_assistant: { review_status: 'pending_engineer_review' } }] },
    phase5a_offline_video: { elapsed_seconds: .35, frames_processed: 12 },
    phase5b_online_fast_init: { cold_frame_forward_ms: 555, warm_median_forward_ms: 111, csr_cache_speedup_x: 5 },
  });
  await expect(page.getByText('ANALYSIS ONLY · NO VEHICLE CONTROL')).toBeVisible();
  const main = page.locator('main');
  await page.getByRole('button', { name: /^02/ }).click();
  for (const value of ['91.23%', '80.0 ms', '2 / 9']) await expect(main).toContainText(value);
  await page.getByRole('button', { name: /^03/ }).click();
  await expect(main.locator('tbody td')).toHaveText(['CLR', 'fog_s2', 'simulated_corruption', '35.00%', '17.30%', '123 ms']);
  await page.getByRole('button', { name: /^04/ }).click();
  for (const value of ['pending_engineer_review', 'TEST_TAG', '0.643']) await expect(main).toContainText(value);
  await page.getByRole('button', { name: /^05/ }).click();
  for (const value of ['0.350 s', '555 ms', '111 ms', '5.00x']) await expect(main).toContainText(value);
  expect(new Set(requests)).toEqual(new Set(['GET /api/auth/session', 'GET /api/pipeline-v2/summary']));
});
