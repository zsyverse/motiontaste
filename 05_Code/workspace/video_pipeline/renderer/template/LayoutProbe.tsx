// 画面排版探针（模块 4 试渲染时使用）。
// 只有渲染入参带 layoutProbe: true 时才工作：在当前帧的 DOM 提交后量出各文字块的位置、
// 不透明度、字号、被裁剪比例，以及前景内容在画布上的占用网格，然后用 console.log 交给渲染脚本。
// 正式渲染整片时入参不带该标记，本组件什么也不做、不渲染任何节点。
import React, { useEffect, useState } from 'react';
import { continueRender, delayRender, getInputProps, useCurrentFrame, useVideoConfig } from 'remotion';

export const PROBE_ROOT_ATTR = 'data-layout-probe-root';
const TAG = '__LAYOUT_PROBE__';
const CELL = 80;
const SVG_SHAPES = new Set(['path', 'circle', 'rect', 'line', 'polyline', 'polygon', 'ellipse', 'image']);
const SVG_ONLY = new Set([...SVG_SHAPES, 'g', 'text', 'tspan', 'defs', 'stop', 'clippath', 'lineargradient',
  'radialgradient', 'mask', 'pattern', 'filter', 'use', 'symbol', 'marker', 'foreignobject']);

type Box = { x: number; y: number; w: number; h: number };

const alphaOf = (color: string): number => {
  const m = /rgba?\(([^)]+)\)/.exec(color);
  if (!m) return color === 'transparent' ? 0 : 1;
  const parts = m[1].split(/[,/ ]+/).filter(Boolean);
  return parts.length >= 4 ? Number.parseFloat(parts[3]) : 1;
};

const measure = (root: Element, width: number, height: number) => {
  const opacityCache = new Map<Element, number>();
  const clipCache = new Map<Element, Box>();
  const canvas: Box = { x: 0, y: 0, w: width, h: height };

  const effOpacity = (el: Element): number => {
    const hit = opacityCache.get(el);
    if (hit !== undefined) return hit;
    const cs = getComputedStyle(el);
    let o = cs.display === 'none' || cs.visibility === 'hidden' ? 0 : Number.parseFloat(cs.opacity || '1');
    if (o > 0 && el !== root && el.parentElement) o *= effOpacity(el.parentElement);
    opacityCache.set(el, o);
    return o;
  };

  const intersect = (a: Box, b: Box): Box => {
    const x = Math.max(a.x, b.x);
    const y = Math.max(a.y, b.y);
    return { x, y, w: Math.max(0, Math.min(a.x + a.w, b.x + b.w) - x), h: Math.max(0, Math.min(a.y + a.h, b.y + b.h) - y) };
  };

  // 祖先链上所有 overflow 非 visible 的盒子与画布的交集：元素实际可见的最大范围
  const clipOf = (el: Element): Box => {
    const hit = clipCache.get(el);
    if (hit) return hit;
    let box = el === root || !el.parentElement ? canvas : clipOf(el.parentElement);
    const cs = getComputedStyle(el);
    if (!(el instanceof SVGElement) && (cs.overflowX !== 'visible' || cs.overflowY !== 'visible')) {
      const r = el.getBoundingClientRect();
      box = intersect(box, { x: r.left, y: r.top, w: r.width, h: r.height });
    }
    clipCache.set(el, box);
    return box;
  };

  const cols = Math.ceil(width / CELL);
  const rows = Math.ceil(height / CELL);
  const grid: number[][] = Array.from({ length: rows }, () => new Array<number>(cols).fill(0));
  const mark = (b: Box) => {
    if (b.w < 2 || b.h < 2) return;
    const c0 = Math.max(0, Math.floor(b.x / CELL));
    const c1 = Math.min(cols - 1, Math.floor((b.x + b.w - 1) / CELL));
    const r0 = Math.max(0, Math.floor(b.y / CELL));
    const r1 = Math.min(rows - 1, Math.floor((b.y + b.h - 1) / CELL));
    for (let r = r0; r <= r1; r++) for (let c = c0; c <= c1; c++) grid[r][c] = 1;
  };

  // 1. 文字块
  const texts: Array<Record<string, unknown>> = [];
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  const range = document.createRange();
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    const text = (node.textContent || '').trim();
    const el = node.parentElement;
    if (!text || !el) continue;
    const opacity = effOpacity(el);
    if (opacity < 0.05) continue;
    range.selectNodeContents(node);
    const r = range.getBoundingClientRect();
    if (r.width < 1 || r.height < 1) continue;
    const box: Box = { x: r.left, y: r.top, w: r.width, h: r.height };
    const vis = intersect(box, clipOf(el));
    const cs = getComputedStyle(el);
    texts.push({
      text: text.slice(0, 120),
      x: Math.round(box.x), y: Math.round(box.y), w: Math.round(box.w), h: Math.round(box.h),
      opacity: Math.round(opacity * 100) / 100,
      fontPx: Math.round(Number.parseFloat(cs.fontSize) * 10) / 10,
      visibleRatio: Math.round(((vis.w * vis.h) / (box.w * box.h)) * 100) / 100,
      blur: /blur\(/.test(cs.filter) ? 1 : 0,
    });
    if (opacity >= 0.3) mark(vis);
  }

  // 2. 图形内容占用网格（带底色/边框/背景图的盒子、SVG 图形、图片）
  let shapes = 0;
  const svgBounds = { total: 0, outside: 0, cropped: 0 };
  let maxTransformRatio = 0;
  // HTML elements with SVG tag names can have a bounding box but paint no shapes.
  const invalidSvgTags: Record<string, number> = {};
  root.querySelectorAll('*').forEach((el) => {
    const tag = el.tagName.toLowerCase();
    if (SVG_ONLY.has(tag) && el.namespaceURI !== 'http://www.w3.org/2000/svg') {
      invalidSvgTags[tag] = (invalidSvgTags[tag] ?? 0) + 1;
    }
    let isContent = SVG_SHAPES.has(tag) || tag === 'img' || tag === 'canvas' || tag === 'video';
    if (!isContent && el instanceof HTMLElement) {
      const cs = getComputedStyle(el);
      if (cs.transform !== 'none' && effOpacity(el) >= 0.3) {
        const b = el.getBoundingClientRect();
        maxTransformRatio = Math.max(maxTransformRatio, b.width / width, b.height / height);
      }
      isContent =
        alphaOf(cs.backgroundColor) > 0.05 ||
        cs.backgroundImage !== 'none' ||
        (Number.parseFloat(cs.borderTopWidth) > 0 && alphaOf(cs.borderTopColor) > 0.05);
    }
    if (!isContent || effOpacity(el) < 0.3) return;
    const r = el.getBoundingClientRect();
    const vis = intersect({ x: r.left, y: r.top, w: r.width, h: r.height }, clipOf(el.parentElement || el));
    // Separate persistent off-canvas artwork from deliberate large background layers.
    if (el instanceof SVGElement && SVG_SHAPES.has(tag) && r.width >= 1 && r.height >= 1 &&
        r.width * r.height < width * height * 0.7 && !el.closest('defs,clipPath,mask,marker,pattern,symbol')) {
      svgBounds.total += 1;
      if (vis.w * vis.h === 0) svgBounds.outside += 1;
      else if (Math.min(r.width, r.height) >= 0.15 * Math.min(width, height) &&
          r.width * r.height > width * height * 0.02 && r.width * r.height < width * height * 0.35 &&
          vis.w * vis.h < r.width * r.height * 0.6) {
        svgBounds.cropped += 1;
      }
    }
    // 铺满大半画布的是遮罩/光晕层，不算主体内容
    if (vis.w * vis.h > width * height * 0.7) return;
    shapes += 1;
    mark(vis);
  });

  return { width, height, cell: CELL, texts, shapes, grid: grid.map((row) => row.join('')), invalidSvgTags,
    svgBounds, maxTransformRatio: Math.round(maxTransformRatio * 10) / 10 };
};

export const LayoutProbe: React.FC = () => {
  const frame = useCurrentFrame();
  const { width, height } = useVideoConfig();
  const enabled = Boolean((getInputProps() as { layoutProbe?: boolean }).layoutProbe);
  const [handle] = useState(() => (enabled ? delayRender('layout-probe') : null));

  useEffect(() => {
    if (handle === null) return;
    let cancelled = false;
    const run = () => {
      if (cancelled) return;
      try {
        const root = document.querySelector(`[${PROBE_ROOT_ATTR}]`);
        if (root) console.log(TAG + JSON.stringify({ frame, ...measure(root, width, height) }));
      } catch (err) {
        console.log(TAG + JSON.stringify({ frame, error: String(err) }));
      } finally {
        continueRender(handle);
      }
    };
    document.fonts.ready.then(() => setTimeout(run, 0), run);
    return () => {
      cancelled = true;
    };
  }, [handle, frame, width, height]);

  return null;
};
