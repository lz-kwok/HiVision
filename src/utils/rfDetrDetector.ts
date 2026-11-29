import * as ort from 'onnxruntime-web/all';
import { DetectionResultItem } from './drawing';

// Sparse COCO-91 id2label mapping from official onnx-community/rfdetr_nano-ONNX config.json
export const RFDETR_ID2LABEL: Record<number, string> = {
  1: 'person', 2: 'bicycle', 3: 'car', 4: 'motorcycle', 5: 'airplane',
  6: 'bus', 7: 'train', 8: 'truck', 9: 'boat', 10: 'traffic light',
  11: 'fire hydrant', 13: 'stop sign', 14: 'parking meter', 15: 'bench',
  16: 'bird', 17: 'cat', 18: 'dog', 19: 'horse', 20: 'sheep',
  21: 'cow', 22: 'elephant', 23: 'bear', 24: 'zebra', 25: 'giraffe',
  27: 'backpack', 28: 'umbrella', 31: 'handbag', 32: 'tie', 33: 'suitcase',
  34: 'frisbee', 35: 'skis', 36: 'snowboard', 37: 'sports ball', 38: 'kite',
  39: 'baseball bat', 40: 'baseball glove', 41: 'skateboard', 42: 'surfboard',
  43: 'tennis racket', 44: 'bottle', 46: 'wine glass', 47: 'cup', 48: 'fork',
  49: 'knife', 50: 'spoon', 51: 'bowl', 52: 'banana', 53: 'apple',
  54: 'sandwich', 55: 'orange', 56: 'broccoli', 57: 'carrot', 58: 'hot dog',
  59: 'pizza', 60: 'donut', 61: 'cake', 62: 'chair', 63: 'couch',
  64: 'potted plant', 65: 'bed', 67: 'dining table', 70: 'toilet', 72: 'tv',
  73: 'laptop', 74: 'mouse', 75: 'remote', 76: 'keyboard', 77: 'cell phone',
  78: 'microwave', 79: 'oven', 80: 'toaster', 81: 'sink', 82: 'refrigerator',
  84: 'book', 85: 'clock', 86: 'vase', 87: 'scissors', 88: 'teddy bear',
  89: 'hair drier', 90: 'toothbrush',
};

const VALID_CLASS_IDS = Object.keys(RFDETR_ID2LABEL).map(Number);

export class RfDetrDetector {
  private session: ort.InferenceSession | null = null;
  private offscreenCanvas: HTMLCanvasElement;
  private offscreenCtx: CanvasRenderingContext2D;
  private inputWidth = 384;
  private inputHeight = 384;
  private inputBuffer: Float32Array;
  private isInitializing = false;
  private activeBackend: 'webgpu' | 'wasm' | null = null;
  private lastLatency = 0;
  private initError: string | null = null;

  constructor() {
    this.offscreenCanvas = document.createElement('canvas');
    this.offscreenCanvas.width = this.inputWidth;
    this.offscreenCanvas.height = this.inputHeight;
    this.offscreenCtx = this.offscreenCanvas.getContext('2d', { willReadFrequently: true })!;
    this.inputBuffer = new Float32Array(3 * this.inputWidth * this.inputHeight);
  }

  public isReady(): boolean {
    return this.session !== null;
  }

  public getActiveBackend(): 'webgpu' | 'wasm' | null {
    return this.activeBackend;
  }

  public getModelName(): string {
    return 'RF-DETR';
  }

  public getLastLatency(): number {
    return this.lastLatency;
  }

  public getInitError(): string | null {
    return this.initError;
  }

  public async init(modelPath: string = '/models/rfdetr_nano.onnx'): Promise<void> {
    if (this.session || this.isInitializing) return;
    this.isInitializing = true;
    this.initError = null;

    try {
      console.log(`[RF-DETR] 正在加载模型文件: ${modelPath}`);
      const resp = await fetch(modelPath);
      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status} 无法获取模型: ${modelPath}`);
      }
      const modelBuffer = await resp.arrayBuffer();

      // Quantized uint8 RF-DETR runs natively and reliably on Wasm SIMD without WebGPU shader stalls
      this.session = await ort.InferenceSession.create(modelBuffer, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      });
      this.activeBackend = 'wasm';
      console.log('[RF-DETR] ONNX Wasm SIMD 会话初始化成功');
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.initError = msg;
      console.error('[RF-DETR] 模型加载失败:', err);
      throw err;
    } finally {
      this.isInitializing = false;
    }
  }

  public async detect(
    imageSource: HTMLVideoElement | HTMLCanvasElement,
    scoreThreshold: number = 0.28
  ): Promise<DetectionResultItem[]> {
    if (!this.session) return [];

    const startTime = performance.now();
    const srcWidth = 'videoWidth' in imageSource ? imageSource.videoWidth : imageSource.width;
    const srcHeight = 'videoHeight' in imageSource ? imageSource.videoHeight : imageSource.height;
    if (srcWidth === 0 || srcHeight === 0) return [];

    // 1. Direct resize to 384x384 (matches RTDetrImageProcessor: do_resize=true, do_rescale=true, do_normalize=false)
    this.offscreenCtx.drawImage(imageSource, 0, 0, this.inputWidth, this.inputHeight);
    const imgData = this.offscreenCtx.getImageData(0, 0, this.inputWidth, this.inputHeight);
    const { data } = imgData;

    const numPixels = this.inputWidth * this.inputHeight;
    if (this.inputBuffer.byteLength === 0) {
      this.inputBuffer = new Float32Array(3 * numPixels);
    }
    const float32Array = this.inputBuffer;
    const rOffset = 0;
    const gOffset = numPixels;
    const bOffset = 2 * numPixels;

    for (let i = 0; i < numPixels; i++) {
      const srcIdx = i * 4;
      float32Array[rOffset + i] = data[srcIdx] / 255.0;
      float32Array[gOffset + i] = data[srcIdx + 1] / 255.0;
      float32Array[bOffset + i] = data[srcIdx + 2] / 255.0;
    }

    const inputName = this.session.inputNames[0] || 'pixel_values';
    const inputTensor = new ort.Tensor('float32', float32Array, [1, 3, this.inputWidth, this.inputHeight]);

    // 2. Run Inference
    const outputMap = await this.session.run({ [inputName]: inputTensor });
    this.lastLatency = Math.round(performance.now() - startTime);

    // Match outputs strictly by name (never by shape)
    const boxesTensor = outputMap['pred_boxes'] || outputMap['dets'];
    const logitsTensor = outputMap['logits'] || outputMap['labels'];
    if (!boxesTensor || !logitsTensor) return [];

    const boxesData = boxesTensor.data as Float32Array;
    const logitsData = logitsTensor.data as Float32Array;

    const numQueries = logitsTensor.dims[1] || 300;
    const numLogits = logitsTensor.dims[2] || 91;

    // Precompute logit threshold from scoreThreshold via inverse sigmoid: log(p / (1 - p))
    const clampedThr = Math.min(0.999, Math.max(0.001, scoreThreshold));
    const logitThreshold = Math.log(clampedThr / (1 - clampedThr));

    const results: Array<{
      x: number;
      y: number;
      w: number;
      h: number;
      score: number;
      className: string;
    }> = [];

    // 3. Parse end-to-end DETR queries (NMS-free)
    for (let q = 0; q < numQueries; q++) {
      const logitBase = q * numLogits;
      let maxLogit = -Infinity;
      let maxClassId = -1;

      for (let i = 0; i < VALID_CLASS_IDS.length; i++) {
        const cid = VALID_CLASS_IDS[i];
        if (cid < numLogits) {
          const val = logitsData[logitBase + cid];
          if (val > maxLogit) {
            maxLogit = val;
            maxClassId = cid;
          }
        }
      }

      if (maxLogit >= logitThreshold && maxClassId >= 0) {
        const score = 1.0 / (1.0 + Math.exp(-maxLogit));
        const boxBase = q * 4;
        const cx = boxesData[boxBase] * srcWidth;
        const cy = boxesData[boxBase + 1] * srcHeight;
        const bw = boxesData[boxBase + 2] * srcWidth;
        const bh = boxesData[boxBase + 3] * srcHeight;

        const x1 = Math.max(0, cx - bw / 2);
        const y1 = Math.max(0, cy - bh / 2);
        const x2 = Math.min(srcWidth, cx + bw / 2);
        const y2 = Math.min(srcHeight, cy + bh / 2);

        if (x2 > x1 && y2 > y1) {
          results.push({
            x: x1,
            y: y1,
            w: x2 - x1,
            h: y2 - y1,
            score,
            className: RFDETR_ID2LABEL[maxClassId] || `class_${maxClassId}`,
          });
        }
      }
    }

    // Sort by confidence descending and apply class-agnostic overlap deduplication (IoU > 0.55)
    // so the same physical object never gets two overlapping different-class boxes
    results.sort((a, b) => b.score - a.score);
    const deduped: typeof results = [];
    for (const cand of results) {
      let overlap = false;
      for (const sel of deduped) {
        const x1 = Math.max(cand.x, sel.x);
        const y1 = Math.max(cand.y, sel.y);
        const x2 = Math.min(cand.x + cand.w, sel.x + sel.w);
        const y2 = Math.min(cand.y + cand.h, sel.y + sel.h);
        const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
        const union = cand.w * cand.h + sel.w * sel.h - inter;
        if (union > 0 && inter / union > 0.55) {
          overlap = true;
          break;
        }
      }
      if (!overlap) {
        deduped.push(cand);
        if (deduped.length >= 25) break;
      }
    }

    return deduped.map((b) => ({
      boundingBox: {
        originX: b.x,
        originY: b.y,
        width: b.w,
        height: b.h,
      },
      categories: [
        {
          categoryName: b.className,
          score: b.score,
        },
      ],
    }));
  }

  public close(): void {
    if (this.session) {
      try {
        this.session.release();
      } catch {}
      this.session = null;
    }
  }
}
