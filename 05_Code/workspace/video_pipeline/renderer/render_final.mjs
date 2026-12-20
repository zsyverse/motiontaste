#!/usr/bin/env node
/**
 * 模块 4：时间轴合流渲染器 (Remotion)
 *
 * 将 project/src/Root.tsx 中按序挂载的 <Sequence> 镜头打包并渲染导出最终 MP4。
 *
 * Usage:
 *   node render_final.mjs --project <projectDir> --out <final.mp4>
 *       [--smoke-frames 12,150,300] [--smoke-dir <dir>] [--report <report.json>]
 *       [--probe-out <layout_probe.json>] [--smoke-only]
 *       [--entry preview_Segment_1.tsx --composition Preview]
 *
 * --smoke-frames：正式渲染前，在同一个浏览器里先把这些帧各渲染一张静帧。
 *   只有组件真的抛异常才算失败（不做任何画面判断），失败时不再渲染整片。
 * --probe-out：试渲染时让 src/LayoutProbe.tsx 量出每帧的文字块与内容占用网格，原始数据写到该文件
 *   （判定规则在 pipeline/layout_check.py，不在这里）。
 * --smoke-only：只做试渲染，不渲染整片。
 * --report：把失败阶段与报错写成 JSON，供总控定位到具体章节段并回修。
 *
 * 退出码：0 成功；2 打包失败；3 静帧试渲染失败；4 整片渲染失败。
 */

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { bundle } from '@remotion/bundler';
import { ensureBrowser, openBrowser, renderMedia, renderStill, selectComposition } from '@remotion/renderer';
import { enableTailwind } from '@remotion/tailwind-v4';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const PIPELINE_ROOT = path.resolve(HERE, '..');

const args = Object.fromEntries(
  process.argv.slice(2).reduce((acc, cur, i, arr) => {
    if (cur.startsWith('--')) {
      const next = arr[i + 1];
      acc.push([cur.slice(2), next && !next.startsWith('--') ? next : 'true']);
    }
    return acc;
  }, [])
);

const projectDir = path.resolve(args.project);
const outMp4 = path.resolve(args.out);
const srcDir = path.join(projectDir, 'src');
const publicDir = path.join(projectDir, 'public');
// Renderers running in different PID namespaces may all have the same PID.
const bundleDir = fs.mkdtempSync(path.join(os.tmpdir(), 'gpt-video-final-bundle-'));

const reportPath = args.report ? path.resolve(args.report) : null;
const smokeDir = path.resolve(args['smoke-dir'] || path.join(path.dirname(outMp4), 'smoke'));
const smokeFrames = (args['smoke-frames'] && args['smoke-frames'] !== 'true' ? args['smoke-frames'] : '')
  .split(',')
  .map((x) => Number.parseInt(x, 10))
  .filter((x) => Number.isInteger(x) && x >= 0);

// --entry / --composition：单段预览时换成该段自己的入口文件与合成 id（默认渲染整片）
const entryFile = args.entry && args.entry !== 'true' ? args.entry : 'index.ts';
const compositionId = args.composition && args.composition !== 'true' ? args.composition : 'MainVideo';
const probeOut = args['probe-out'] && args['probe-out'] !== 'true' ? path.resolve(args['probe-out']) : null;
const smokeOnly = args['smoke-only'] === 'true';
const PROBE_TAG = '__LAYOUT_PROBE__';
const probeData = {};

const errText = (err) => String((err && (err.stack || err.message)) || err).slice(0, 4000);
const writeReport = (report) => {
  if (reportPath) fs.writeFileSync(reportPath, JSON.stringify(report, null, 2));
};
if (reportPath) fs.rmSync(reportPath, { force: true });

fs.mkdirSync(path.dirname(outMp4), { recursive: true });
fs.mkdirSync(publicDir, { recursive: true });
fs.writeFileSync(
  path.join(projectDir, 'package.json'),
  JSON.stringify({ name: 'gpt-video-final-project', private: true, type: 'module' })
);

console.log('[Module 4] Bundling Remotion timeline...');
let serveUrl;
try {
  serveUrl = await bundle({
    entryPoint: path.join(srcDir, entryFile),
    rootDir: PIPELINE_ROOT,
    outDir: bundleDir,
    publicDir,
    symlinkPublicDir: false,
    enableCaching: false,
    webpackOverride: (config) => enableTailwind(config),
  });
} catch (err) {
  console.error(`[Module 4] Bundle failed: ${errText(err)}`);
  writeReport({ ok: false, stage: 'bundle', message: errText(err), failures: [] });
  fs.rmSync(bundleDir, { recursive: true, force: true });
  process.exit(2);
}

let browser;
let exitCode = 0;
try {
  await ensureBrowser({ logLevel: 'error' });
  browser = await openBrowser('chrome', { logLevel: 'error' });

  const composition = await selectComposition({
    serveUrl,
    id: compositionId,
    puppeteerInstance: browser,
    logLevel: 'error',
  });

  // 静帧试渲染：每帧约 1 秒，提前暴露 tsc 查不出的运行时异常
  const failures = [];
  if (smokeFrames.length > 0) {
    fs.rmSync(smokeDir, { recursive: true, force: true });
    fs.mkdirSync(smokeDir, { recursive: true });
    const frames = [...new Set(smokeFrames)]
      .filter((f) => f < composition.durationInFrames)
      .sort((x, y) => x - y);
    console.log(`[Module 4] Smoke-rendering ${frames.length} still frames...`);
    for (const frame of frames) {
      try {
        await renderStill({
          composition,
          serveUrl,
          frame,
          output: path.join(smokeDir, `frame_${String(frame).padStart(5, '0')}.jpeg`),
          imageFormat: 'jpeg',
          jpegQuality: 80,
          scale: 0.5,
          puppeteerInstance: browser,
          logLevel: 'error',
          inputProps: probeOut ? { layoutProbe: true } : {},
          onBrowserLog: (log) => {
            const at = log.text.indexOf(PROBE_TAG);
            if (at < 0) return;
            try {
              probeData[frame] = JSON.parse(log.text.slice(at + PROBE_TAG.length));
            } catch {}
          },
        });
      } catch (err) {
        failures.push({ frame, message: errText(err) });
        console.error(`[Module 4] Smoke frame ${frame} FAILED: ${errText(err).split('\n')[0]}`);
      }
    }
  }

  if (probeOut) fs.writeFileSync(probeOut, JSON.stringify(probeData));

  if (failures.length > 0) {
    writeReport({ ok: false, stage: 'smoke', message: `${failures.length} smoke frame(s) threw`, failures });
    exitCode = 3;
  } else if (smokeOnly) {
    writeReport({ ok: true, stage: 'smoke-only', message: '', failures: [], smokeFrames: smokeFrames.length });
  } else {
    console.log(
      `[Module 4] Rendering ${compositionId} (${composition.width}x${composition.height} @ ${composition.fps}fps, ${composition.durationInFrames} frames) -> ${outMp4}`
    );

    let lastPct = -1;
    try {
      await renderMedia({
        composition,
        serveUrl,
        codec: 'h264',
        outputLocation: outMp4,
        puppeteerInstance: browser,
        // 多核共用机器上限制成片渲染开的标签页数（默认是核数的一半）：RENDER_CONCURRENCY=8
        ...(process.env.RENDER_CONCURRENCY ? { concurrency: Number(process.env.RENDER_CONCURRENCY) } : {}),
        logLevel: 'error',
        onProgress: ({ progress }) => {
          const pct = Math.floor(progress * 100);
          if (pct >= lastPct + 10 || pct === 100) {
            lastPct = pct;
            console.log(`[Module 4] Render progress: ${pct}%`);
          }
        },
      });
      const stats = fs.statSync(outMp4);
      console.log(`[Module 4] Done! MP4 size: ${(stats.size / (1024 * 1024)).toFixed(2)} MB`);
      writeReport({ ok: true, stage: 'done', message: '', failures: [], smokeFrames: smokeFrames.length });
    } catch (err) {
      console.error(`[Module 4] Render failed: ${errText(err)}`);
      const m = /frame (\d+)/i.exec(errText(err));
      writeReport({
        ok: false,
        stage: 'render',
        message: errText(err),
        failures: m ? [{ frame: Number.parseInt(m[1], 10), message: errText(err) }] : [],
      });
      exitCode = 4;
    }
  }
} catch (err) {
  console.error(`[Module 4] Failed before rendering: ${errText(err)}`);
  writeReport({ ok: false, stage: 'setup', message: errText(err), failures: [] });
  exitCode = 4;
} finally {
  if (browser) {
    try {
      await browser.close({ silent: true });
    } catch {}
  }
  fs.rmSync(bundleDir, { recursive: true, force: true });
}
process.exit(exitCode);
