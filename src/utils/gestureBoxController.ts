import { NormalizedLandmark } from '@mediapipe/tasks-vision';

export type RightHandPose = 'thumb_and_index' | 'index_only' | 'other' | 'none';
export type SizeAxis = 'horizontal' | 'vertical';

export interface GestureBoxOutput {
  x: number;
  y: number;
  width: number;
  height: number;
  centerX: number;
  centerY: number;
  tipX: number;
  tipY: number;
  pose: RightHandPose;
  activeSizeAxis: SizeAxis | null;
  widthLocked: boolean;
  heightLocked: boolean;
  posLocked: boolean;
  statusText: string;
  caliper?: {
    thumbX: number;
    thumbY: number;
    indexX: number;
    indexY: number;
    axis: SizeAxis;
    widthPct: number;
    heightPct: number;
    locked: boolean;
  };
}

function dist2D(a: { x: number; y: number }, b: { x: number; y: number }): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

/**
 * Classify right-hand finger state:
 * - 'thumb_and_index': both index & thumb extended (size adjustment mode)
 * - 'index_only': ONLY index extended, thumb tucked (relative position drag mode)
 * - 'other': hand visible but neither pose (e.g. fist / open palm)
 * - 'none': no right hand detected
 */
export function detectRightHandPose(
  landmarks: NormalizedLandmark[] | null | undefined
): { pose: RightHandPose; indexExtended: boolean; thumbExtended: boolean } {
  if (!landmarks || landmarks.length < 21) {
    return { pose: 'none', indexExtended: false, thumbExtended: false };
  }

  const wrist = landmarks[0];
  const thumbIp = landmarks[3];
  const thumbTip = landmarks[4];
  const indexMcp = landmarks[5];
  const indexPip = landmarks[6];
  const indexTip = landmarks[8];
  const middlePip = landmarks[10];
  const middleTip = landmarks[12];
  const ringPip = landmarks[14];
  const ringTip = landmarks[16];
  const pinkyMcp = landmarks[17];
  const pinkyPip = landmarks[18];
  const pinkyTip = landmarks[20];

  const palmWidth = Math.max(0.03, dist2D(indexMcp, pinkyMcp));
  const indexExtended =
    dist2D(wrist, indexTip) > dist2D(wrist, indexPip) * 1.05 &&
    dist2D(indexMcp, indexTip) > dist2D(indexMcp, indexPip) * 1.22;

  const middleCurled = dist2D(wrist, middleTip) < dist2D(wrist, middlePip) * 1.15;
  const ringCurled = dist2D(wrist, ringTip) < dist2D(wrist, ringPip) * 1.15;
  const pinkyCurled = dist2D(wrist, pinkyTip) < dist2D(wrist, pinkyPip) * 1.15;
  const otherFingersCurledCount =
    (middleCurled ? 1 : 0) + (ringCurled ? 1 : 0) + (pinkyCurled ? 1 : 0);

  // Thumb is extended only when clearly splayed away from index MCP & index PIP (prevents accidental triggers while dragging down/right)
  const thumbToIndexMcp = dist2D(thumbTip, indexMcp);
  const thumbToIndexPip = dist2D(thumbTip, indexPip);
  const thumbToThumbIp = dist2D(thumbTip, thumbIp);
  const thumbExtended =
    thumbToIndexMcp > palmWidth * 0.68 &&
    thumbToIndexPip > palmWidth * 0.62 &&
    thumbToThumbIp > palmWidth * 0.22;

  if (!indexExtended) {
    return { pose: 'other', indexExtended: false, thumbExtended };
  }

  // Require at least 2 of middle/ring/pinky curled so an open 5-finger palm doesn't accidentally trigger
  if (otherFingersCurledCount < 2) {
    return { pose: 'other', indexExtended: true, thumbExtended };
  }

  if (thumbExtended) {
    return { pose: 'thumb_and_index', indexExtended: true, thumbExtended: true };
  }

  return { pose: 'index_only', indexExtended: true, thumbExtended: false };
}

/**
 * Pick which hand controls the target box when 1 or 2 hands are in frame:
 * - If 2 hands are visible and one hand is holding an object / closed ('other') while the
 *   other hand is in a control pose ('thumb_and_index' or 'index_only'), auto-assign the
 *   controlling hand regardless of left/right!
 * - Otherwise prefer the physical right hand (`preferredRightLabel`).
 */
export function selectControlHand(
  allHands: NormalizedLandmark[][],
  allHandedness: Array<Array<{ categoryName?: string }>>,
  preferredRightLabel: 'Left' | 'Right'
): NormalizedLandmark[] | null {
  if (!allHands || allHands.length === 0) return null;
  if (allHands.length === 1) return allHands[0];

  const isControlPose = (lm: NormalizedLandmark[]) => {
    const p = detectRightHandPose(lm).pose;
    return p === 'thumb_and_index' || p === 'index_only';
  };

  const controlHands: Array<{ lm: NormalizedLandmark[]; label: string }> = [];
  for (let i = 0; i < allHands.length; i++) {
    const lm = allHands[i];
    const label = allHandedness[i]?.[0]?.categoryName || '';
    if (isControlPose(lm)) {
      controlHands.push({ lm, label });
    }
  }

  // If exactly one hand is doing a control gesture (the other is holding an object), pick it!
  if (controlHands.length === 1) {
    return controlHands[0].lm;
  }

  // If both or neither are doing control gestures, prefer the physical right hand
  const pool = controlHands.length > 1 ? controlHands : allHands.map((lm, i) => ({
    lm,
    label: allHandedness[i]?.[0]?.categoryName || '',
  }));
  const preferred = pool.find((h) => h.label === preferredRightLabel);
  return preferred ? preferred.lm : pool[0].lm;
}

/**
 * Stateful controller for single right-hand gesture box sizing & relative positioning:
 *
 * 1) Size mode (right thumb + index both extended):
 *    - Adjusts ONLY along the thumb-index axis (horizontal -> width, vertical -> height).
 *    - Holding steady for 1000ms locks that axis.
 *    - Switching thumb-index orientation between horizontal <-> vertical auto-unlocks that direction.
 *
 * 2) Position mode (right index ONLY extended):
 *    - Moves box center relatively following right index fingertip delta.
 *    - Holding steady for 1000ms locks position.
 *    - Unlocks ONLY after right hand transitions from NOT extending index -> extending ONLY index again.
 */
export class GestureBoxController {
  private centerX = 0.5;
  private centerY = 0.5;
  private width = 0.22;
  private height = 0.24;
  private initialized = false;

  // Size lock state (per axis)
  private widthLocked = false;
  private heightLocked = false;
  private activeSizeAxis: SizeAxis | null = null;
  private steadyAxisRefVal: number | null = null;
  private steadyAxisStartMs = 0;

  // Position lock & relative drag state
  private posLocked = false;
  private hadNoIndexSinceLock = false;
  private dragAnchorTip: { x: number; y: number } | null = null;
  private dragAnchorCenter: { x: number; y: number } | null = null;
  private steadyPosRef: { x: number; y: number } | null = null;
  private steadyPosStartMs = 0;

  private lastTipX = 0.5;
  private lastTipY = 0.5;

  public reset(): void {
    this.widthLocked = false;
    this.heightLocked = false;
    this.activeSizeAxis = null;
    this.steadyAxisRefVal = null;
    this.steadyAxisStartMs = 0;
    this.posLocked = false;
    this.hadNoIndexSinceLock = false;
    this.dragAnchorTip = null;
    this.dragAnchorCenter = null;
    this.steadyPosRef = null;
    this.steadyPosStartMs = 0;
  }

  public unlockSize(): void {
    this.widthLocked = false;
    this.heightLocked = false;
    this.steadyAxisRefVal = null;
    this.steadyAxisStartMs = 0;
  }

  public unlockAll(): void {
    this.unlockSize();
    this.posLocked = false;
    this.hadNoIndexSinceLock = false;
    this.dragAnchorTip = null;
    this.dragAnchorCenter = null;
    this.steadyPosRef = null;
    this.steadyPosStartMs = 0;
  }

  public isSizeLocked(): boolean {
    return this.widthLocked || this.heightLocked;
  }

  public update(
    rightHandLm: NormalizedLandmark[] | null | undefined,
    nowMs: number
  ): GestureBoxOutput | null {
    const { pose, indexExtended } = detectRightHandPose(rightHandLm);

    // Track "no index extended" state for position unlock condition
    if (!indexExtended) {
      if (this.posLocked) {
        this.hadNoIndexSinceLock = true;
      }
      this.dragAnchorTip = null;
      this.dragAnchorCenter = null;
      this.steadyPosRef = null;
      this.steadyPosStartMs = 0;
    }

    if (pose !== 'thumb_and_index') {
      this.steadyAxisRefVal = null;
      this.steadyAxisStartMs = 0;
    }

    if (pose !== 'index_only') {
      this.dragAnchorTip = null;
      this.dragAnchorCenter = null;
      this.steadyPosRef = null;
      this.steadyPosStartMs = 0;
    }

    if (rightHandLm && rightHandLm[8]) {
      this.lastTipX = rightHandLm[8].x;
      this.lastTipY = rightHandLm[8].y;
      if (!this.initialized) {
        this.centerX = Math.max(this.width / 2, Math.min(1 - this.width / 2, this.lastTipX));
        this.centerY = Math.max(this.height / 2, Math.min(1 - this.height / 2, this.lastTipY));
        this.initialized = true;
      }
    }

    if (!this.initialized) {
      return null;
    }

    let caliper: GestureBoxOutput['caliper'] | undefined;
    let statusText = '';

    if (pose === 'thumb_and_index' && rightHandLm?.[4] && rightHandLm?.[8]) {
      // === MODE 1: SIZE ADJUSTMENT (Right Thumb + Index Extended) ===
      const thumb = rightHandLm[4];
      const index = rightHandLm[8];
      const dx = Math.abs(thumb.x - index.x);
      const dy = Math.abs(thumb.y - index.y);

      // Determine orientation with hysteresis around 45 degrees
      let axis: SizeAxis;
      if (dx > dy * 1.25) {
        axis = 'horizontal';
      } else if (dy > dx * 1.25) {
        axis = 'vertical';
      } else {
        axis = this.activeSizeAxis ?? (dx >= dy ? 'horizontal' : 'vertical');
      }

      // Auto-unlock when switching between horizontal <-> vertical!
      if (this.activeSizeAxis !== null && axis !== this.activeSizeAxis) {
        if (axis === 'horizontal') {
          this.widthLocked = false;
        } else {
          this.heightLocked = false;
        }
        this.steadyAxisRefVal = null;
        this.steadyAxisStartMs = 0;
      }
      this.activeSizeAxis = axis;

      const isCurrentAxisLocked = axis === 'horizontal' ? this.widthLocked : this.heightLocked;

      if (!isCurrentAxisLocked) {
        const span = axis === 'horizontal' ? dx : dy;
        const targetDim = Math.max(0.06, Math.min(0.78, span * 2.3));
        const currDim = axis === 'horizontal' ? this.width : this.height;
        const smoothDim = currDim * 0.65 + targetDim * 0.35;

        if (axis === 'horizontal') {
          this.width = smoothDim;
        } else {
          this.height = smoothDim;
        }

        // Keep center inside viewport after resize
        this.centerX = Math.max(this.width / 2, Math.min(1 - this.width / 2, this.centerX));
        this.centerY = Math.max(this.height / 2, Math.min(1 - this.height / 2, this.centerY));

        // 1-second steady check on target span -> locks crisply after holding steady for 1.0s
        if (this.steadyAxisRefVal !== null && Math.abs(targetDim - this.steadyAxisRefVal) < 0.018) {
          if (this.steadyAxisStartMs === 0) {
            this.steadyAxisStartMs = nowMs;
          } else if (nowMs - this.steadyAxisStartMs >= 1000) {
            if (axis === 'horizontal') {
              this.widthLocked = true;
            } else {
              this.heightLocked = true;
            }
          }
        } else {
          this.steadyAxisRefVal = targetDim;
          this.steadyAxisStartMs = nowMs;
        }
      }

      const lockedNow = axis === 'horizontal' ? this.widthLocked : this.heightLocked;
      caliper = {
        thumbX: thumb.x,
        thumbY: thumb.y,
        indexX: index.x,
        indexY: index.y,
        axis,
        widthPct: Math.round(this.width * 100),
        heightPct: Math.round(this.height * 100),
        locked: lockedNow,
      };

      statusText = lockedNow
        ? axis === 'horizontal'
          ? `🔒 水平宽度已锁(${caliper.widthPct}%) · 切垂直方向自动解锁调高`
          : `🔒 垂直高度已锁(${caliper.heightPct}%) · 切水平方向自动解锁调宽`
        : axis === 'horizontal'
        ? `↔️ 调宽中 ${caliper.widthPct}% · 保持1秒锁定`
        : `↕️ 调高中 ${caliper.heightPct}% · 保持1秒锁定`;
    } else if (pose === 'index_only' && rightHandLm?.[8]) {
      // === MODE 2: RELATIVE POSITION MOVE (Right Index ONLY Extended) ===
      const tip = rightHandLm[8];

      // Unlock position ONLY if right hand transitioned from no-index -> index_only
      if (this.posLocked && this.hadNoIndexSinceLock) {
        this.posLocked = false;
        this.hadNoIndexSinceLock = false;
        this.dragAnchorTip = { x: tip.x, y: tip.y };
        this.dragAnchorCenter = { x: this.centerX, y: this.centerY };
        this.steadyPosRef = { x: this.centerX, y: this.centerY };
        this.steadyPosStartMs = nowMs;
      }

      if (!this.posLocked) {
        if (!this.dragAnchorTip || !this.dragAnchorCenter) {
          this.dragAnchorTip = { x: tip.x, y: tip.y };
          this.dragAnchorCenter = { x: this.centerX, y: this.centerY };
          this.steadyPosRef = { x: this.centerX, y: this.centerY };
          this.steadyPosStartMs = nowMs;
        } else {
          const deltaX = tip.x - this.dragAnchorTip.x;
          const deltaY = tip.y - this.dragAnchorTip.y;
          // Strict 1:1 relative displacement in all 4 directions (up/down/left/right)
          this.centerX = Math.max(
            this.width / 2,
            Math.min(1 - this.width / 2, this.dragAnchorCenter.x + deltaX)
          );
          this.centerY = Math.max(
            this.height / 2,
            Math.min(1 - this.height / 2, this.dragAnchorCenter.y + deltaY)
          );

          // 1-second steady check -> lock position
          if (
            this.steadyPosRef &&
            Math.hypot(this.centerX - this.steadyPosRef.x, this.centerY - this.steadyPosRef.y) < 0.012
          ) {
            if (this.steadyPosStartMs === 0) {
              this.steadyPosStartMs = nowMs;
            } else if (nowMs - this.steadyPosStartMs >= 1000) {
              this.posLocked = true;
              this.hadNoIndexSinceLock = false;
              this.dragAnchorTip = null;
              this.dragAnchorCenter = null;
            }
          } else {
            this.steadyPosRef = { x: this.centerX, y: this.centerY };
            this.steadyPosStartMs = nowMs;
          }
        }
      }

      statusText = this.posLocked
        ? '🔒 位置已锁定 · 收回食指再伸出解锁移动'
        : '👆 相对移动目标框 · 保持1秒自动锁定';
    } else {
      // Idle / hand lowered: keep box steady for voice naming or burst capture
      statusText = this.posLocked
        ? '🔒 已锁定 · 伸右手食指移动 / 拇指+食指调尺寸 / 说「这是XX」'
        : '🎯 伸右手食指移动框 · 拇指+食指调宽高 · 说「这是XX」';
    }

    const fx = Math.max(0, Math.min(1 - this.width, this.centerX - this.width / 2));
    const fy = Math.max(0, Math.min(1 - this.height, this.centerY - this.height / 2));

    return {
      x: fx,
      y: fy,
      width: this.width,
      height: this.height,
      centerX: this.centerX,
      centerY: this.centerY,
      tipX: this.lastTipX,
      tipY: this.lastTipY,
      pose,
      activeSizeAxis: this.activeSizeAxis,
      widthLocked: this.widthLocked,
      heightLocked: this.heightLocked,
      posLocked: this.posLocked,
      statusText,
      caliper,
    };
  }
}
