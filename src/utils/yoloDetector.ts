import * as ort from 'onnxruntime-web/all';
import { DetectionResultItem } from './drawing';
import { WORLD_CLASSES } from './worldClasses';

// Configure ONNX Runtime to load wasm files locally from /ort-wasm/
ort.env.wasm.wasmPaths = '/ort-wasm/';
// Offload Wasm inference to a background Web Worker so the 60fps UI/Canvas thread NEVER blocks!
ort.env.wasm.proxy = true;

// Check if multi-threading SharedArrayBuffer is supported in current environment
const isSharedArrayBufferSupported =
  typeof crossOriginIsolated !== 'undefined' &&
  crossOriginIsolated &&
  typeof SharedArrayBuffer !== 'undefined';
ort.env.wasm.numThreads = isSharedArrayBufferSupported
  ? Math.min(4, Math.max(2, Math.floor((navigator.hardwareConcurrency || 4) / 2)))
  : 1;

export const COCO_CLASSES: string[] = [
  'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light',
  'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
  'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
  'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
  'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
  'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
  'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone',
  'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear',
  'hair drier', 'toothbrush'
];

export interface YoloBox {
  x: number;
  y: number;
  width: number;
  height: number;
  score: number;
  classId: number;
  className: string;
}

export class YoloDetector {
  private session: ort.InferenceSession | null = null;
  private offscreenCanvas: HTMLCanvasElement;
  private offscreenCtx: CanvasRenderingContext2D;
  private inputWidth = 640;
  private inputHeight = 640;
  private inputBuffer: Float32Array;
  private isInitializing = false;
  private activeBackend: 'webgpu' | 'wasm' | null = null;
  private activeModelName: string = 'YOLO26';
  private customClasses: string[] | null = null;
  private lastLatency: number = 0;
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
    return this.activeModelName;
  }

  public getLastLatency(): number {
    return this.lastLatency;
  }

  public getInitError(): string | null {
    return this.initError;
  }

  public getCustomClasses(): string[] | null {
    return this.customClasses;
  }

  public async reload(modelPath: string, customClasses?: string[] | null): Promise<void> {
    this.close();
    this.isInitializing = false;
    this.customClasses = customClasses && customClasses.length > 0 ? customClasses : null;
    await this.init(modelPath);
  }

  public async init(modelPath: string = '/models/yolo26s.onnx'): Promise<void> {
    if (this.session || this.isInitializing) return;
    this.isInitializing = true;
    this.initError = null;

    try {
      console.log(`[YOLO] 正在加载模型文件: ${modelPath}`);
      let modelBuffer: ArrayBuffer;
      let loadedPath = modelPath;

      try {
        const resp = await fetch(modelPath);
        if (!resp.ok) {
          throw new Error(`HTTP ${resp.status} 无法获取模型: ${modelPath}`);
        }
        modelBuffer = await resp.arrayBuffer();
      } catch (fetchErr) {
        const fallbackPath = modelPath.includes('yolo26s') ? '/models/yolo26n.onnx' : '/models/yolo11s.onnx';
        console.warn(`[YOLO] 加载 ${modelPath} 失败，尝试回退加载 ${fallbackPath}:`, fetchErr);
        loadedPath = fallbackPath;
        const respFallback = await fetch(fallbackPath);
        if (!respFallback.ok) {
          throw new Error(`HTTP ${respFallback.status} 无法获取 ${fallbackPath}`);
        }
        modelBuffer = await respFallback.arrayBuffer();
      }

      if (loadedPath.includes('custom')) {
        this.activeModelName = 'YOLO26-Custom';
      } else if (loadedPath.includes('yolo26')) {
        this.activeModelName = 'YOLO26';
      } else if (loadedPath.includes('world')) {
        this.activeModelName = 'YOLO-World';
      } else {
        this.activeModelName = 'YOLO11';
      }

      // Attempt WebGPU first for hardware acceleration, fallback to Wasm
      try {
        this.session = await ort.InferenceSession.create(modelBuffer, {
          executionProviders: ['webgpu', 'wasm'],
          graphOptimizationLevel: 'all',
        });
        this.activeBackend = 'webgpu';
        console.log(`[${this.activeModelName}] ONNX WebGPU 会话初始化成功`);
      } catch (gpuErr) {
        console.warn(`[${this.activeModelName}] WebGPU 启动失败，自动切换为 CPU Wasm 引擎:`, gpuErr);
        this.session = await ort.InferenceSession.create(modelBuffer, {
          executionProviders: ['wasm'],
          graphOptimizationLevel: 'all',
        });
        this.activeBackend = 'wasm';
        console.log(`[${this.activeModelName}] ONNX Wasm 会话初始化成功`);
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.initError = msg;
      console.error(`[${this.activeModelName}] 模型加载失败:`, err);
      throw err;
    } finally {
      this.isInitializing = false;
    }
  }

  public async detect(
    imageSource: HTMLVideoElement | HTMLCanvasElement,
    scoreThreshold: number = 0.25,
    iouThreshold: number = 0.45
  ): Promise<DetectionResultItem[]> {
    if (!this.session) return [];

    const startTime = performance.now();
    const srcWidth = 'videoWidth' in imageSource ? imageSource.videoWidth : imageSource.width;
    const srcHeight = 'videoHeight' in imageSource ? imageSource.videoHeight : imageSource.height;

    if (srcWidth === 0 || srcHeight === 0) return [];

    // 1. Letterbox transformation to 640x640 keeping aspect ratio
    const scale = Math.min(this.inputWidth / srcWidth, this.inputHeight / srcHeight);
    const scaledWidth = Math.round(srcWidth * scale);
    const scaledHeight = Math.round(srcHeight * scale);
    const padX = Math.floor((this.inputWidth - scaledWidth) / 2);
    const padY = Math.floor((this.inputHeight - scaledHeight) / 2);

    this.offscreenCtx.fillStyle = '#727272'; // 114 standard gray padding
    this.offscreenCtx.fillRect(0, 0, this.inputWidth, this.inputHeight);
    this.offscreenCtx.drawImage(imageSource, padX, padY, scaledWidth, scaledHeight);

    const imgData = this.offscreenCtx.getImageData(0, 0, this.inputWidth, this.inputHeight);
    const { data } = imgData;

    // 2. Prepare CHW Float32Array tensor [1, 3, 640, 640] (reallocate only if Worker transferred/detached buffer)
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

    const inputTensor = new ort.Tensor('float32', float32Array, [1, 3, this.inputWidth, this.inputHeight]);

    // 3. Run Inference
    const outputMap = await this.session.run({ images: inputTensor });
    const outputTensor = outputMap.output0 || Object.values(outputMap)[0];
    const outputData = outputTensor.data as Float32Array;

    this.lastLatency = Math.round(performance.now() - startTime);

    // Dynamic Output shape detection: [1, numChannels, numAnchors]
    // where numChannels = 4 (bbox) + numClasses
    const dims = outputTensor.dims || [1, 64, 8400];
    const numChannels = dims[1];
    const numClasses = numChannels - 4;
    const numAnchors = dims[2] || 8400;

    // Determine class vocabulary based on customClasses or channel count
    const classList =
      this.customClasses && this.customClasses.length === numClasses
        ? this.customClasses
        : numClasses === WORLD_CLASSES.length
        ? WORLD_CLASSES
        : numClasses === COCO_CLASSES.length
        ? COCO_CLASSES
        : this.customClasses || WORLD_CLASSES;

    const candidates: YoloBox[] = [];

    // 4. Parse candidates
    for (let col = 0; col < numAnchors; col++) {
      // Find top class score for this anchor
      let maxScore = -1;
      let maxClassId = -1;

      for (let c = 0; c < numClasses; c++) {
        const score = outputData[(4 + c) * numAnchors + col];
        if (score > maxScore) {
          maxScore = score;
          maxClassId = c;
        }
      }

      if (maxScore >= scoreThreshold) {
        const cx = outputData[0 * numAnchors + col];
        const cy = outputData[1 * numAnchors + col];
        const w = outputData[2 * numAnchors + col];
        const h = outputData[3 * numAnchors + col];

        // Map from 640x640 letterbox coordinates back to original image space
        const origX = (cx - w / 2 - padX) / scale;
        const origY = (cy - h / 2 - padY) / scale;
        const origW = w / scale;
        const origH = h / scale;

        candidates.push({
          x: Math.max(0, origX),
          y: Math.max(0, origY),
          width: Math.min(srcWidth, origW),
          height: Math.min(srcHeight, origH),
          score: maxScore,
          classId: maxClassId,
          className: classList[maxClassId] || `class_${maxClassId}`,
        });
      }
    }

    // 5. Hybrid NMS: strict IoU for same class + class-agnostic suppression (IoU > 0.55)
    // Prevents drawing two different-class boxes on the exact same physical object
    candidates.sort((a, b) => b.score - a.score);
    const selectedBoxes: YoloBox[] = [];

    for (const cand of candidates) {
      let keep = true;
      for (const sel of selectedBoxes) {
        const iou = this.computeIoU(cand, sel);
        if (cand.classId === sel.classId) {
          if (iou > iouThreshold) {
            keep = false;
            break;
          }
        } else if (iou > 0.55) {
          keep = false;
          break;
        }
      }
      if (keep) {
        selectedBoxes.push(cand);
        if (selectedBoxes.length >= 25) break;
      }
    }

    // 6. Map to DetectionResultItem format
    return selectedBoxes.map((b) => ({
      boundingBox: {
        originX: b.x,
        originY: b.y,
        width: b.width,
        height: b.height,
      },
      categories: [
        {
          categoryName: b.className,
          score: b.score,
        },
      ],
    }));
  }

  private computeIoU(a: YoloBox, b: YoloBox): number {
    const x1 = Math.max(a.x, b.x);
    const y1 = Math.max(a.y, b.y);
    const x2 = Math.min(a.x + a.width, b.x + b.width);
    const y2 = Math.min(a.y + a.height, b.y + b.height);

    const interArea = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
    const aArea = a.width * a.height;
    const bArea = b.width * b.height;
    const unionArea = aArea + bArea - interArea;

    return unionArea > 0 ? interArea / unionArea : 0;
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
