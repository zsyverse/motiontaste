// 镜头代码可用的小工具（由流水线提供，不要修改）。
// 目的是把最容易写错的三件事交给固定代码：按规划的位置框摆放、入场弹簧、带夹取的插值。
import React from 'react';
import { interpolate, spring, useCurrentFrame, useVideoConfig } from 'remotion';
import { THEME } from './theme';

export type Box = { x: number; y: number; w: number; h: number };

const SlotOrigin = React.createContext({ x: 0, y: 0 });

/** 把子元素放进画布上的一个位置框（像素，原点在画布左上角）。
 *  Slot 套在另一个 Slot 里时，位置框仍按画布坐标算（减去外层的原点），不会被偏移两次。 */
export const Slot: React.FC<{
  box: Box;
  style?: React.CSSProperties;
  className?: string;
  children?: React.ReactNode;
}> = ({ box, style, className, children }) => {
  const origin = React.useContext(SlotOrigin);
  return (
    <div
      className={className}
      style={{ position: 'absolute', left: box.x - origin.x, top: box.y - origin.y, width: box.w, height: box.h, ...style }}
    >
      <SlotOrigin.Provider value={{ x: box.x, y: box.y }}>{children}</SlotOrigin.Provider>
    </div>
  );
};

/** 入场进度 0→1：从本镜头第 delay 帧开始的弹簧，阻尼取自 THEME.spring。 */
export const useEnter = (delay = 0): number => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  return spring({ frame: frame - delay, fps, config: THEME.spring });
};

/** 两端夹取的线性插值：frame 在 [from, to] 之间时，输出从 a 变到 b。 */
export const ramp = (frame: number, from: number, to: number, a = 0, b = 1): number =>
  interpolate(frame, [from, Math.max(from + 1, to)], [a, b], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  });

/** 在两个位置框之间插值，t 为 0→1；用于让同一元素从上一镜的位置移动到本镜的位置。 */
export const lerpBox = (a: Box, b: Box, t: number): Box => ({
  x: a.x + (b.x - a.x) * t,
  y: a.y + (b.y - a.y) * t,
  w: a.w + (b.w - a.w) * t,
  h: a.h + (b.h - a.h) * t,
});
