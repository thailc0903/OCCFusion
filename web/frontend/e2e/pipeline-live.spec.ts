import { expect, test } from '@playwright/test';
import { evidencePath, pageLogin } from './auth-helpers';

test('authenticated Pipeline v2 renders verified mini reports and real images', async ({ page }) => {
  test.setTimeout(150_000);
  const errors: string[] = [];
  page.on('pageerror', e => errors.push(e.message));
  const summary = '/api/pipeline-v2/summary';
  expect((await page.request.get(summary)).status()).toBe(401);
  await pageLogin(page);
  const response = page.waitForResponse(r => r.url().endsWith(summary));
  await page.goto('/pipeline-v2');
  const saved = await (await response).json();
  expect(saved.analysis_only_no_vehicle_control).toBe(true);
  const main = page.getByRole('main');
  const table = main.locator('tbody tr');
  await expect(table).toHaveCount(3);
  const learned = saved.phase1_temporal_4d_v2.summary_table.find(
    (row: { tier: string }) => row.tier === 'temporal_4d_full_v1');
  await expect(table.filter({ hasText: learned.tier })).toContainText(learned.mean_occupancy_iou_pct.toFixed(2) + '%');
  const checkImages = async (count: number) => {
    expect(count).toBeGreaterThan(0);
    await expect(main.locator('img')).toHaveCount(count);
    await expect.poll(() => main.locator('img').evaluateAll(
      nodes => nodes.every(img => img instanceof HTMLImageElement && img.complete && img.naturalWidth > 0)
    )).toBe(true);
  };
  await page.getByRole('button', { name: /^02/ }).click();
  await expect(main).toContainText('8 / 26');
  await checkImages(saved.phase2_safety_uq.plots.length);
  await page.getByRole('button', { name: /^03/ }).click();
  await expect(table).toHaveCount(24);
  await page.getByRole('button', { name: /^04/ }).click();
  await expect(main).toContainText('#1 · scene-0916 / frame 18');
  await checkImages(5);
  await page.getByRole('button', { name: /^05/ }).click();
  const warm = saved.phase5b_online_fast_init.frames.filter(
    (row: { role: string }) => row.role === 'warm_cached_csr');
  const peak = Math.max(...warm.map((row: { peak_vram_mb: number }) => row.peak_vram_mb));
  await expect(main).toContainText(peak.toFixed(0) + ' MiB');
  await page.screenshot({path: evidencePath('pipeline-live.png'), fullPage: true});
  expect(errors).toEqual([]);
});
