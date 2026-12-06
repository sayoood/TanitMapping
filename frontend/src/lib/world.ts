import type { Poses } from '../api'

export const rigToWorld = (P: Poses, i: number, x: number, y: number): [number, number] => {
  const c = Math.cos(P.yaw[i])
  const s = Math.sin(P.yaw[i])
  return [P.x[i] + x * c - y * s, P.y[i] + x * s + y * c]
}
/** Ego-frame 100 m x 60 m window as a world-frame polygon. */
export const windowWorld = (P: Poses, i: number): [number, number][] =>
  [
    [0, -30],
    [100, -30],
    [100, 30],
    [0, 30],
  ].map(([x, y]) => rigToWorld(P, i, x, y))
export const footprintWorld = (P: Poses, i: number): [number, number][] =>
  [
    [-1.0, -0.95],
    [3.2, -0.95],
    [3.9, 0],
    [3.2, 0.95],
    [-1.0, 0.95],
  ].map(([x, y]) => rigToWorld(P, i, x, y))
export function nearestPose(P: Poses, X: number, Y: number): number {
  let bi = 0
  let bd = Infinity
  for (let i = 0; i < P.x.length; i++) {
    const d = (P.x[i] - X) ** 2 + (P.y[i] - Y) ** 2
    if (d < bd) {
      bd = d
      bi = i
    }
  }
  return bi
}
