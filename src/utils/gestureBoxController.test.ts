import { describe, it, expect } from 'vitest';
import { NormalizedLandmark } from '@mediapipe/tasks-vision';
import { GestureBoxController, detectRightHandPose, selectControlHand } from './gestureBoxController';

function makeHand(opts: {
  indexExtended: boolean;
  thumbExtended: boolean;
  indexTip?: { x: number; y: number };
  thumbTip?: { x: number; y: number };
  offset?: { x: number; y: number };
}): NormalizedLandmark[] {
  const lm: NormalizedLandmark[] = Array.from({ length: 21 }, () => ({
    x: 0.5,
    y: 0.5,
    z: 0,
    visibility: 1,
  }));
  // Wrist at (0.5, 0.7)
  lm[0] = { x: 0.5, y: 0.7, z: 0, visibility: 1 };
  // Palm knuckles: index MCP (5) at (0.45, 0.55), pinky MCP (17) at (0.55, 0.55) -> palmWidth = 0.10
  lm[5] = { x: 0.45, y: 0.55, z: 0, visibility: 1 };
  lm[17] = { x: 0.55, y: 0.55, z: 0, visibility: 1 };

  // Middle, ring, pinky curled
  lm[10] = { x: 0.49, y: 0.50, z: 0, visibility: 1 };
  lm[12] = { x: 0.49, y: 0.56, z: 0, visibility: 1 };
  lm[14] = { x: 0.52, y: 0.50, z: 0, visibility: 1 };
  lm[16] = { x: 0.52, y: 0.56, z: 0, visibility: 1 };
  lm[18] = { x: 0.55, y: 0.51, z: 0, visibility: 1 };
  lm[20] = { x: 0.55, y: 0.57, z: 0, visibility: 1 };

  // Index finger
  lm[6] = { x: 0.45, y: 0.47, z: 0, visibility: 1 };
  lm[8] = opts.indexExtended
    ? { x: opts.indexTip?.x ?? 0.45, y: opts.indexTip?.y ?? 0.32, z: 0, visibility: 1 }
    : { x: 0.45, y: 0.54, z: 0, visibility: 1 };

  // Thumb
  lm[3] = { x: 0.42, y: 0.58, z: 0, visibility: 1 };
  lm[4] = opts.thumbExtended
    ? { x: opts.thumbTip?.x ?? 0.30, y: opts.thumbTip?.y ?? 0.52, z: 0, visibility: 1 }
    : { x: 0.46, y: 0.56, z: 0, visibility: 1 };

  if (opts.offset) {
    for (const p of lm) {
      p.x += opts.offset.x;
      p.y += opts.offset.y;
    }
  }
  return lm;
}

describe('GestureBoxController', () => {
  it('classifies thumb_and_index vs index_only vs fist cleanly', () => {
    expect(detectRightHandPose(makeHand({ indexExtended: true, thumbExtended: true })).pose).toBe(
      'thumb_and_index'
    );
    expect(detectRightHandPose(makeHand({ indexExtended: true, thumbExtended: false })).pose).toBe(
      'index_only'
    );
    expect(detectRightHandPose(makeHand({ indexExtended: false, thumbExtended: false })).pose).toBe(
      'other'
    );
  });

  it('adjusts ONLY horizontal width, locks after 1s steady, and auto-unlocks when switching to vertical height', () => {
    const ctrl = new GestureBoxController();
    // Initial horizontal thumb-index span (dx = 0.20, dy = 0.02)
    const hHand = makeHand({
      indexExtended: true,
      thumbExtended: true,
      indexTip: { x: 0.55, y: 0.32 },
      thumbTip: { x: 0.35, y: 0.34 },
    });

    const r0 = ctrl.update(hHand, 0)!;
    const initialH = r0.height;
    // Pump steady frames to settle and exceed 1000ms
    let r = r0;
    for (let t = 100; t <= 1600; t += 100) {
      r = ctrl.update(hHand, t)!;
    }
    expect(r.widthLocked).toBe(true);
    expect(r.height).toBeCloseTo(initialH, 5); // Height NEVER changed while adjusting horizontal!

    const lockedW = r.width;
    // Switch to vertical thumb-index span (dx = 0.02, dy = 0.25) -> auto-unlocks vertical & adjusts ONLY height
    const vHand = makeHand({
      indexExtended: true,
      thumbExtended: true,
      indexTip: { x: 0.45, y: 0.28 },
      thumbTip: { x: 0.37, y: 0.56 },
    });
    const rv = ctrl.update(vHand, 1700)!;
    expect(rv.heightLocked).toBe(false);
    expect(rv.width).toBeCloseTo(lockedW, 5); // Width stays locked!
    expect(rv.height).not.toBeCloseTo(initialH, 3);
  });

  it('tracks strict 1:1 relative displacement in all 4 directions (up, down, left, right)', () => {
    const ctrl = new GestureBoxController();
    const start = makeHand({ indexExtended: true, thumbExtended: false });
    const r0 = ctrl.update(start, 0)!;

    // Move whole hand RIGHT (+0.12) & DOWN (+0.10)
    const rDownRight = ctrl.update(
      makeHand({ indexExtended: true, thumbExtended: false, offset: { x: 0.12, y: 0.10 } }),
      100
    )!;
    expect(rDownRight.centerX).toBeCloseTo(r0.centerX + 0.12, 4);
    expect(rDownRight.centerY).toBeCloseTo(r0.centerY + 0.10, 4);

    // Move whole hand LEFT (-0.15) & UP (-0.12) from start
    const rUpLeft = ctrl.update(
      makeHand({ indexExtended: true, thumbExtended: false, offset: { x: -0.15, y: -0.12 } }),
      200
    )!;
    expect(rUpLeft.centerX).toBeCloseTo(r0.centerX - 0.15, 4);
    expect(rUpLeft.centerY).toBeCloseTo(r0.centerY - 0.12, 4);
  });

  it('auto-selects the free controlling hand when the other hand is holding an object', () => {
    const holdingHand = makeHand({ indexExtended: false, thumbExtended: false });
    const controlHand = makeHand({ indexExtended: true, thumbExtended: true });
    const chosen = selectControlHand(
      [holdingHand, controlHand],
      [[{ categoryName: 'Right' }], [{ categoryName: 'Left' }]],
      'Right'
    );
    expect(chosen).toBe(controlHand);
  });

  it('moves relatively on index_only, locks after 1s steady, and unlocks ONLY after index retracted then re-extended', () => {
    const ctrl = new GestureBoxController();
    const p1 = makeHand({
      indexExtended: true,
      thumbExtended: false,
      indexTip: { x: 0.45, y: 0.35 },
    });
    const r1 = ctrl.update(p1, 0)!;
    const startCX = r1.centerX;

    // Move right by +0.10
    const p2 = makeHand({
      indexExtended: true,
      thumbExtended: false,
      indexTip: { x: 0.55, y: 0.35 },
    });
    const r2 = ctrl.update(p2, 200)!;
    expect(r2.centerX).toBeGreaterThan(startCX + 0.04);

    // Hold steady for >1000ms -> locks position
    let rLock = r2;
    for (let t = 300; t <= 1600; t += 100) {
      rLock = ctrl.update(p2, t)!;
    }
    expect(rLock.posLocked).toBe(true);
    const lockedCX = rLock.centerX;

    // Moving index while STILL extended must NOT unlock or move the box
    const p3 = makeHand({
      indexExtended: true,
      thumbExtended: false,
      indexTip: { x: 0.75, y: 0.35 },
    });
    const rStillLocked = ctrl.update(p3, 1800)!;
    expect(rStillLocked.posLocked).toBe(true);
    expect(rStillLocked.centerX).toBeCloseTo(lockedCX, 5);

    // Retract index finger (fist), then re-extend ONLY index -> unlocks!
    ctrl.update(makeHand({ indexExtended: false, thumbExtended: false }), 1900);
    const rUnlocked = ctrl.update(p3, 2000)!;
    expect(rUnlocked.posLocked).toBe(false);
  });
});
