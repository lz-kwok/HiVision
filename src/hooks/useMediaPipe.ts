import { useState, useEffect, useRef, useCallback } from 'react';
import {
  FilesetResolver,
  HandLandmarker,
  FaceLandmarker,
  ObjectDetector,
  GestureRecognizer,
  DrawingUtils,
  HandLandmarkerResult,
  FaceLandmarkerResult,
  ObjectDetectorResult,
} from '@mediapipe/tasks-vision';
import {
  drawHand,
  drawFace,
  drawOrganLabels,
  drawDetectedObjects,
  drawPointingReticle,
  updateTrackedObjects,
  translateObjectName,
  TrackedObject,
  PointedTarget,
  FaceRenderMode,
} from '../utils/drawing';
import { YoloDetector } from '../utils/yoloDetector';
import { RfDetrDetector } from '../utils/rfDetrDetector';
import { GestureBoxController, selectControlHand } from '../utils/gestureBoxController';

export interface DetectedGesture {
  categoryName: string;
  score: number;
  handedness: string;
  timestamp: string;
  rawTimestamp: number;
}

export type DetectorEngine = 'yolo26' | 'rf-detr' | 'yolo-world' | 'mediapipe';

export interface DetectorInfo {
  engine: DetectorEngine;
  backend: 'webgpu' | 'wasm' | 'mediapipe' | 'loading' | 'error';
  latency: number;
  p50Latency?: number;
  p95Latency?: number;
  boxJitter?: number; // percentage 0~100 (mean 1 - IoU between consecutive frames)
  detectedCount: number;
  detectedLabels: string[];
}

export interface CompareDetectorInfo {
  left: DetectorInfo;
  right: DetectorInfo;
}

export interface LiveOverlayBox {
  id: string;
  category: string;
  labelCn: string;
  score: number;
  /** Normalized [0, 1] in unmirrored raw video coordinates */
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface LiveOverlayBoxes {
  left: LiveOverlayBox[];
  right: LiveOverlayBox[];
}

export interface UseMediaPipeOptions {
  enableHands: boolean;
  enableFace: boolean;
  faceMode: FaceRenderMode;
  showOrganLabels?: boolean;
  enableObjectDetection?: boolean;
  objectConfidenceThreshold?: number;
  detectorEngine?: DetectorEngine;
  splitCompareMode?: boolean;
  enableVoicePointCapture?: boolean;
  enableGestureRecognizer?: boolean;
  mirrored?: boolean;
}

export interface AutoCaptureState {
  active: boolean;
  className: string;
  displayLabel: string;
  isNegative: boolean;
  collected: number;
  targetCount: number;
}

export interface UseMediaPipeResult {
  isModelLoading: boolean;
  fps: number;
  latency: number;
  error: string | null;
  detectorInfo: DetectorInfo;
  compareInfo: CompareDetectorInfo;
  liveBoxes: LiveOverlayBoxes;
  currentGesture: DetectedGesture | null;
  gestureHistory: DetectedGesture[];
  isUsingCustomYolo26: boolean;
  isBoxSizeLocked: boolean;
  autoCaptureState: AutoCaptureState;
  unlockBoxSize: () => void;
  captureSnapshot: () => {
    imageBase64: string;
    width: number;
    height: number;
    boxes: Array<{ id: string; className: string; x: number; y: number; width: number; height: number }>;
  } | null;
  quickSaveBoxSample: (box: LiveOverlayBox, isNegative: boolean) => Promise<{ ok: boolean; message: string }>;
  capturePointedSample: (
    className: string,
    displayLabel: string,
    isNegative: boolean
  ) => Promise<{ ok: boolean; message: string }>;
  startAutoTrackCapture: (
    className: string,
    displayLabel: string,
    isNegative: boolean,
    targetCount?: number
  ) => void;
  stopAutoTrackCapture: () => void;
  hotReloadCustomYolo26: (modelUrl: string, classes: string[]) => Promise<void>;
  restoreOfficialYolo26: () => Promise<void>;
  retryInit: () => void;
}

export function useMediaPipe(
  videoRef: React.RefObject<HTMLVideoElement>,
  canvasRef: React.RefObject<HTMLCanvasElement>,
  options: UseMediaPipeOptions,
  compareCanvasRef?: React.RefObject<HTMLCanvasElement>
): UseMediaPipeResult {
  const [isModelLoading, setIsModelLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [fps, setFps] = useState(0);
  const [latency, setLatency] = useState(0);
  const [currentGesture, setCurrentGesture] = useState<DetectedGesture | null>(null);
  const [gestureHistory, setGestureHistory] = useState<DetectedGesture[]>([]);
  const [isUsingCustomYolo26, setIsUsingCustomYolo26] = useState(false);
  const [isBoxSizeLocked, setIsBoxSizeLocked] = useState(false);
  const [liveBoxes, setLiveBoxes] = useState<LiveOverlayBoxes>({ left: [], right: [] });
  const [autoCaptureState, setAutoCaptureState] = useState<AutoCaptureState>({
    active: false,
    className: '',
    displayLabel: '',
    isNegative: false,
    collected: 0,
    targetCount: 15,
  });
  const [detectorInfo, setDetectorInfo] = useState<DetectorInfo>({
    engine: options.detectorEngine || 'yolo26',
    backend: 'loading',
    latency: 0,
    detectedCount: 0,
    detectedLabels: [],
  });
  const [compareInfo, setCompareInfo] = useState<CompareDetectorInfo>({
    left: {
      engine: 'yolo26',
      backend: 'loading',
      latency: 0,
      detectedCount: 0,
      detectedLabels: [],
    },
    right: {
      engine: 'rf-detr',
      backend: 'loading',
      latency: 0,
      detectedCount: 0,
      detectedLabels: [],
    },
  });

  const handLandmarkerRef = useRef<HandLandmarker | null>(null);
  const faceLandmarkerRef = useRef<FaceLandmarker | null>(null);
  const objectDetectorRef = useRef<ObjectDetector | null>(null);
  const yolo26DetectorRef = useRef<YoloDetector | null>(null);
  const rfDetrDetectorRef = useRef<RfDetrDetector | null>(null);
  const yoloWorldDetectorRef = useRef<YoloDetector | null>(null);

  const isYolo26InferencingRef = useRef(false);
  const isRfDetrInferencingRef = useRef(false);
  const isYoloWorldInferencingRef = useRef(false);
  const lastOnnxInferTimeRef = useRef(0);

  const gestureRecognizerRef = useRef<GestureRecognizer | null>(null);
  const drawingUtilsRef = useRef<DrawingUtils | null>(null);
  const compareDrawingUtilsRef = useRef<DrawingUtils | null>(null);
  const requestAnimationIdRef = useRef<number | null>(null);

  const currentGestureRef = useRef<DetectedGesture | null>(null);
  const lastGestureEmitTimeRef = useRef(0);
  const lastGestureDetectTimeRef = useRef(0);

  // Cached detection results to eliminate 30Hz frame-rate mismatch strobing
  const lastHandResultsRef = useRef<HandLandmarkerResult | null>(null);
  const lastFaceResultsRef = useRef<FaceLandmarkerResult | null>(null);
  const lastObjectResultsRef = useRef<ObjectDetectorResult | null>(null);
  const trackedObjectsRef = useRef<TrackedObject[]>([]);
  const trackedCompareObjectsRef = useRef<TrackedObject[]>([]);
  const pointedTargetRef = useRef<PointedTarget | null>(null);
  const gestureBoxCtrlRef = useRef<GestureBoxController>(new GestureBoxController());
  const isBoxSizeLockedRef = useRef<boolean>(false);
  const autoCaptureSessionRef = useRef<{
    active: boolean;
    className: string;
    displayLabel: string;
    isNegative: boolean;
    collected: number;
    targetCount: number;
    lastCaptureTime: number;
    lastCenterX: number;
    lastCenterY: number;
    inFlight: boolean;
  }>({
    active: false,
    className: '',
    displayLabel: '',
    isNegative: false,
    collected: 0,
    targetCount: 15,
    lastCaptureTime: 0,
    lastCenterX: -1,
    lastCenterY: -1,
    inFlight: false,
  });

  // Rolling Arena telemetry buffers (P50/P95 latency & frame-to-frame Box Jitter)
  const leftLatenciesRef = useRef<number[]>([]);
  const rightLatenciesRef = useRef<number[]>([]);
  const leftJittersRef = useRef<number[]>([]);
  const rightJittersRef = useRef<number[]>([]);
  const prevLeftRawBoxesRef = useRef<Array<{ category: string; x: number; y: number; w: number; h: number }>>([]);
  const prevRightRawBoxesRef = useRef<Array<{ category: string; x: number; y: number; w: number; h: number }>>([]);

  // Performance tracking
  const frameCountRef = useRef(0);
  const lastFpsUpdateRef = useRef(performance.now());
  const latencyHistoryRef = useRef<number[]>([]);
  const lastVideoTimeRef = useRef(-1);

  // Options ref to allow instant switching in the animation loop without restarting
  const optionsRef = useRef(options);
  optionsRef.current = options;

  // Helper: push latency & raw detections into rolling P50/P95 + Box Jitter telemetry
  const recordArenaTelemetry = useCallback(
    (
      side: 'left' | 'right',
      latMs: number,
      rawDets: Array<{
        boundingBox?: { originX: number; originY: number; width: number; height: number };
        categories?: Array<{ categoryName?: string }>;
      }>
    ) => {
      const latBuf = side === 'left' ? leftLatenciesRef.current : rightLatenciesRef.current;
      latBuf.push(latMs);
      if (latBuf.length > 60) latBuf.shift();
      const sorted = [...latBuf].sort((a, b) => a - b);
      const p50 = sorted[Math.floor(sorted.length * 0.5)] || 0;
      const p95 = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95))] || 0;

      const currBoxes = rawDets
        .filter((d) => d.boundingBox && d.boundingBox.width > 0 && d.boundingBox.height > 0)
        .map((d) => ({
          category: (d.categories?.[0]?.categoryName || '').toLowerCase(),
          x: d.boundingBox!.originX,
          y: d.boundingBox!.originY,
          w: d.boundingBox!.width,
          h: d.boundingBox!.height,
        }));

      const prevRef = side === 'left' ? prevLeftRawBoxesRef : prevRightRawBoxesRef;
      const jitterBuf = side === 'left' ? leftJittersRef.current : rightJittersRef.current;

      if (prevRef.current.length > 0 && currBoxes.length > 0) {
        for (const cb of currBoxes) {
          let bestIoU = 0;
          for (const pb of prevRef.current) {
            if (pb.category !== cb.category) continue;
            const x1 = Math.max(cb.x, pb.x);
            const y1 = Math.max(cb.y, pb.y);
            const x2 = Math.min(cb.x + cb.w, pb.x + pb.w);
            const y2 = Math.min(cb.y + cb.h, pb.y + pb.h);
            const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
            const union = cb.w * cb.h + pb.w * pb.h - inter;
            const iou = union > 0 ? inter / union : 0;
            if (iou > bestIoU) bestIoU = iou;
          }
          if (bestIoU > 0.25) {
            jitterBuf.push((1 - bestIoU) * 100);
            if (jitterBuf.length > 40) jitterBuf.shift();
          }
        }
      }
      prevRef.current = currBoxes;

      const avgJitter =
        jitterBuf.length > 0
          ? Math.round((jitterBuf.reduce((a, b) => a + b, 0) / jitterBuf.length) * 10) / 10
          : 0;

      return { p50Latency: Math.round(p50), p95Latency: Math.round(p95), boxJitter: avgJitter };
    },
    []
  );

  // Lazy-load YOLO-World only if user selects it in single-screen mode
  useEffect(() => {
    if (
      options.detectorEngine === 'yolo-world' &&
      !options.splitCompareMode &&
      !yoloWorldDetectorRef.current
    ) {
      const world = new YoloDetector();
      yoloWorldDetectorRef.current = world;
      setDetectorInfo((prev) => ({ ...prev, engine: 'yolo-world', backend: 'loading' }));
      world
        .init('/models/yolo_world_s.onnx')
        .then(() => {
          setDetectorInfo((prev) => ({
            ...prev,
            engine: 'yolo-world',
            backend: world.getActiveBackend() || 'wasm',
          }));
        })
        .catch((err) => {
          console.warn('[Detector] YOLO-World 按需加载失败:', err);
          setDetectorInfo((prev) => ({ ...prev, engine: 'yolo-world', backend: 'error' }));
        });
    }
  }, [options.detectorEngine, options.splitCompareMode]);

  // Initialize MediaPipe + YOLO26 + RF-DETR in parallel
  const initVision = useCallback(async () => {
    setIsModelLoading(true);
    setError(null);

    try {
      const vision = await FilesetResolver.forVisionTasks('/models/wasm');

      async function createWithFallback<T>(
        loader: (delegate: 'GPU' | 'CPU') => Promise<T>,
        name: string
      ): Promise<T> {
        try {
          return await loader('GPU');
        } catch (gpuErr) {
          console.warn(`[MediaPipe] ${name} GPU 硬件加速不可用，自动降级为 CPU 运算:`, gpuErr);
          return await loader('CPU');
        }
      }

      // 1. Load Hand Landmarker
      const handLandmarker = await createWithFallback(
        (delegate) =>
          HandLandmarker.createFromOptions(vision, {
            baseOptions: {
              modelAssetPath: '/models/hand_landmarker.task',
              delegate,
            },
            runningMode: 'VIDEO',
            numHands: 2,
            minHandDetectionConfidence: 0.5,
            minHandPresenceConfidence: 0.5,
            minTrackingConfidence: 0.5,
          }),
        'HandLandmarker'
      );
      handLandmarkerRef.current = handLandmarker;

      // 2. Load Face Landmarker
      const faceLandmarker = await createWithFallback(
        (delegate) =>
          FaceLandmarker.createFromOptions(vision, {
            baseOptions: {
              modelAssetPath: '/models/face_landmarker.task',
              delegate,
            },
            runningMode: 'VIDEO',
            numFaces: 1,
            minFaceDetectionConfidence: 0.5,
            minFacePresenceConfidence: 0.5,
            minTrackingConfidence: 0.5,
            outputFaceBlendshapes: false,
            outputFacialTransformationMatrixes: false,
          }),
        'FaceLandmarker'
      );
      faceLandmarkerRef.current = faceLandmarker;

      // 3. Load MediaPipe Object Detector (lightweight fallback)
      const objectDetector = await createWithFallback(
        (delegate) =>
          ObjectDetector.createFromOptions(vision, {
            baseOptions: {
              modelAssetPath: '/models/efficientdet_lite0.tflite',
              delegate,
            },
            runningMode: 'VIDEO',
            scoreThreshold: 0.25,
            maxResults: 16,
          }),
        'ObjectDetector'
      );
      objectDetectorRef.current = objectDetector;

      // 4. Load Gesture Recognizer
      const gestureRecognizer = await createWithFallback(
        (delegate) =>
          GestureRecognizer.createFromOptions(vision, {
            baseOptions: {
              modelAssetPath: '/models/gesture_recognizer.task',
              delegate,
            },
            runningMode: 'VIDEO',
            numHands: 2,
            minHandDetectionConfidence: 0.5,
            minHandPresenceConfidence: 0.5,
            minTrackingConfidence: 0.5,
          }),
        'GestureRecognizer'
      );
      gestureRecognizerRef.current = gestureRecognizer;

      // Unblock camera & MediaPipe rendering immediately before loading heavy ONNX models
      setIsModelLoading(false);

      // 5. Load YOLO26n (auto-detect persisted custom fine-tuned model first!) & RF-DETR Nano SEQUENTIALLY
      const PREFER_OFFICIAL_KEY = 'mediapipe_prefer_official_yolo26';
      const preferOfficial = (() => {
        try {
          return window.localStorage.getItem(PREFER_OFFICIAL_KEY) === '1';
        } catch {
          return false;
        }
      })();

      const tryFetchCustomModelSpec = async (): Promise<{ url: string; classes: string[] } | null> => {
        if (preferOfficial) return null;
        // Priority A: live local trainer server (works in both dev & packaged Tauri app)
        try {
          const ctrl = new AbortController();
          const tid = window.setTimeout(() => ctrl.abort(), 1800);
          const resp = await fetch('http://127.0.0.1:8765/api/health', { signal: ctrl.signal });
          window.clearTimeout(tid);
          if (resp.ok) {
            const health = await resp.json();
            if (health?.hasCustomModel && Array.isArray(health.customClasses) && health.customClasses.length > 0) {
              return {
                url: `http://127.0.0.1:8765/api/custom-model?t=${Date.now()}`,
                classes: health.customClasses,
              };
            }
          }
        } catch {}

        // Priority B: static public/models/yolo26n_custom.onnx + classes.json (instant load even before trainer finishes cold boot)
        try {
          const clsResp = await fetch(`/models/yolo26n_custom_classes.json?t=${Date.now()}`);
          if (clsResp.ok) {
            const cls = await clsResp.json();
            if (Array.isArray(cls) && cls.length > 0) {
              return {
                url: `/models/yolo26n_custom.onnx?t=${Date.now()}`,
                classes: cls,
              };
            }
          }
        } catch {}

        return null;
      };

      (async () => {
        let loadedCustom = false;
        try {
          const yolo26 = new YoloDetector();
          const customSpec = await tryFetchCustomModelSpec();
          if (customSpec) {
            try {
              await yolo26.reload(customSpec.url, customSpec.classes);
              loadedCustom = true;
              setIsUsingCustomYolo26(true);
              console.log(
                `[Detector] 已自动恢复本地微调 YOLO26n 模型 (${customSpec.classes.length} 类)`
              );
            } catch (customErr) {
              console.warn('[Detector] 自动加载微调模型失败，回退官方版:', customErr);
              await yolo26.reload('/models/yolo26n.onnx', null);
              setIsUsingCustomYolo26(false);
            }
          } else {
            await yolo26.init('/models/yolo26n.onnx');
            setIsUsingCustomYolo26(false);
          }

          yolo26DetectorRef.current = yolo26;
          const activeBk = yolo26.getActiveBackend() || 'wasm';
          console.log(
            `[Detector] YOLO26n 目标检测器已就绪 (${activeBk}, ${loadedCustom ? '微调版' : '官方版'})`
          );
          setCompareInfo((prev) => ({
            ...prev,
            left: { ...prev.left, engine: 'yolo26', backend: activeBk },
          }));
          setDetectorInfo((prev) =>
            prev.engine === 'yolo26' ? { ...prev, backend: activeBk } : prev
          );

          // Delayed check in case Tauri auto-spawned trainer took a few seconds to finish booting
          if (!loadedCustom && !preferOfficial) {
            window.setTimeout(async () => {
              try {
                if (window.localStorage.getItem(PREFER_OFFICIAL_KEY) === '1') return;
                const resp = await fetch('http://127.0.0.1:8765/api/health');
                if (!resp.ok) return;
                const health = await resp.json();
                if (
                  health?.hasCustomModel &&
                  Array.isArray(health.customClasses) &&
                  health.customClasses.length > 0 &&
                  yolo26DetectorRef.current === yolo26
                ) {
                  await yolo26.reload(
                    `http://127.0.0.1:8765/api/custom-model?t=${Date.now()}`,
                    health.customClasses
                  );
                  const bk2 = yolo26.getActiveBackend() || 'wasm';
                  trackedObjectsRef.current = [];
                  setIsUsingCustomYolo26(true);
                  setCompareInfo((prev) => ({
                    ...prev,
                    left: { ...prev.left, engine: 'yolo26', backend: bk2 },
                  }));
                  setDetectorInfo((prev) =>
                    prev.engine === 'yolo26' ? { ...prev, backend: bk2 } : prev
                  );
                  console.log(
                    `[Detector] 本地服务就绪，已自动热切回微调 YOLO26n 模型 (${health.customClasses.length} 类)`
                  );
                }
              } catch {}
            }, 3500);
          }
        } catch (err) {
          console.warn('[Detector] YOLO26n 加载失败:', err);
          setCompareInfo((prev) => ({
            ...prev,
            left: { ...prev.left, engine: 'yolo26', backend: 'error' },
          }));
        }

        try {
          const rfdetr = new RfDetrDetector();
          await rfdetr.init('/models/rfdetr_nano.onnx');
          rfDetrDetectorRef.current = rfdetr;
          const activeBk = rfdetr.getActiveBackend() || 'wasm';
          console.log(`[Detector] RF-DETR Nano 目标检测器已就绪 (${activeBk})`);
          setCompareInfo((prev) => ({
            ...prev,
            right: { ...prev.right, engine: 'rf-detr', backend: activeBk },
          }));
          setDetectorInfo((prev) =>
            prev.engine === 'rf-detr' ? { ...prev, backend: activeBk } : prev
          );
        } catch (err) {
          console.warn('[Detector] RF-DETR Nano 加载失败:', err);
          setCompareInfo((prev) => ({
            ...prev,
            right: { ...prev.right, engine: 'rf-detr', backend: 'error' },
          }));
        }
      })();
    } catch (err: unknown) {
      console.error('MediaPipe 初始化异常:', err);
      const e = err as Error;
      setError(`模型加载失败: ${e.message || '请检查模型文件完整性'}`);
      setIsModelLoading(false);
    }
  }, []);

  useEffect(() => {
    initVision();

    return () => {
      if (handLandmarkerRef.current) {
        handLandmarkerRef.current.close();
        handLandmarkerRef.current = null;
      }
      if (faceLandmarkerRef.current) {
        faceLandmarkerRef.current.close();
        faceLandmarkerRef.current = null;
      }
      if (objectDetectorRef.current) {
        objectDetectorRef.current.close();
        objectDetectorRef.current = null;
      }
      if (gestureRecognizerRef.current) {
        gestureRecognizerRef.current.close();
        gestureRecognizerRef.current = null;
      }
      if (yolo26DetectorRef.current) {
        yolo26DetectorRef.current.close();
        yolo26DetectorRef.current = null;
      }
      if (rfDetrDetectorRef.current) {
        rfDetrDetectorRef.current.close();
        rfDetrDetectorRef.current = null;
      }
      if (yoloWorldDetectorRef.current) {
        yoloWorldDetectorRef.current.close();
        yoloWorldDetectorRef.current = null;
      }
    };
  }, [initVision]);

  // Main Detection and Render Loop
  const renderLoop = useCallback(() => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    const compareCanvas = compareCanvasRef?.current || null;

    if (
      video &&
      canvas &&
      video.readyState >= 2 &&
      video.videoWidth > 0 &&
      video.videoHeight > 0
    ) {
      // Sync primary canvas dimensions
      if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
        drawingUtilsRef.current = null;
      }

      const currentOptions = optionsRef.current;
      const isSplit = Boolean(currentOptions.splitCompareMode && currentOptions.enableObjectDetection);

      // Sync compare canvas dimensions when split-screen is active
      if (isSplit && compareCanvas) {
        if (compareCanvas.width !== video.videoWidth || compareCanvas.height !== video.videoHeight) {
          compareCanvas.width = video.videoWidth;
          compareCanvas.height = video.videoHeight;
          compareDrawingUtilsRef.current = null;
        }
      }

      const ctx = canvas.getContext('2d');
      const compareCtx = isSplit && compareCanvas ? compareCanvas.getContext('2d') : null;

      if (ctx) {
        if (!drawingUtilsRef.current) {
          drawingUtilsRef.current = new DrawingUtils(ctx);
        }
        const drawingUtils = drawingUtilsRef.current;

        if (compareCtx && !compareDrawingUtilsRef.current) {
          compareDrawingUtilsRef.current = new DrawingUtils(compareCtx);
        }

        // 1. Draw camera video frame to canvas(es)
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
        if (compareCtx && compareCanvas) {
          compareCtx.drawImage(video, 0, 0, compareCanvas.width, compareCanvas.height);
        }

        const now = performance.now();

        // 2. Perform ML Inference when video advances to a new frame
        if (video.currentTime !== lastVideoTimeRef.current) {
          lastVideoTimeRef.current = video.currentTime;
          const startInferTime = performance.now();

          // Hand Inference (also active automatically when Voice+Pointing Capture is enabled)
          if ((currentOptions.enableHands || currentOptions.enableVoicePointCapture) && handLandmarkerRef.current) {
            try {
              lastHandResultsRef.current = handLandmarkerRef.current.detectForVideo(video, now);
            } catch (inferErr) {
              console.warn('手部追踪帧推理异常:', inferErr);
            }
          } else {
            lastHandResultsRef.current = null;
          }

          // Face Inference
          if (currentOptions.enableFace && faceLandmarkerRef.current) {
            try {
              lastFaceResultsRef.current = faceLandmarkerRef.current.detectForVideo(video, now);
            } catch (inferErr) {
              console.warn('面部追踪帧推理异常:', inferErr);
            }
          } else {
            lastFaceResultsRef.current = null;
          }

          // Object Detection Inference
          if (currentOptions.enableObjectDetection) {
            const minScore = currentOptions.objectConfidenceThreshold ?? 0.28;

            if (isSplit) {
              // Split-Screen Mode: Run YOLO26n (Left) then RF-DETR Nano (Right) SEQUENTIALLY
              // Throttle ONNX cycle to ~18Hz (55ms interval) for snappy tracking while keeping UI at 60fps
              if (
                !isYolo26InferencingRef.current &&
                !isRfDetrInferencingRef.current &&
                now - lastOnnxInferTimeRef.current >= 55
              ) {
                lastOnnxInferTimeRef.current = now;
                const runSplit = async () => {
                  isYolo26InferencingRef.current = true;
                  isRfDetrInferencingRef.current = true;
                  try {
                    if (yolo26DetectorRef.current?.isReady()) {
                      try {
                        const detections = await yolo26DetectorRef.current.detect(video, minScore, 0.45);
                        const updated = updateTrackedObjects(
                          trackedObjectsRef.current,
                          detections,
                          canvas.width,
                          canvas.height,
                          performance.now(),
                          minScore
                        );
                        trackedObjectsRef.current = updated;
                        const lat = yolo26DetectorRef.current.getLastLatency() || 0;
                        const stats = recordArenaTelemetry('left', lat, detections);
                        const info: DetectorInfo = {
                          engine: 'yolo26',
                          backend: yolo26DetectorRef.current.getActiveBackend() || 'wasm',
                          latency: lat,
                          ...stats,
                          detectedCount: updated.length,
                          detectedLabels: updated.map((o) => translateObjectName(o.category)),
                        };
                        setCompareInfo((prev) => ({ ...prev, left: info }));
                        setDetectorInfo(info);
                        setLiveBoxes((prev) => ({
                          ...prev,
                          left: updated
                            .filter((o) => o.score >= 0.38 || (o.hitCount || 1) >= 2)
                            .map((o) => ({
                              id: o.id,
                              category: o.category,
                              labelCn: translateObjectName(o.category),
                              score: o.score,
                              x: o.box.x / canvas.width,
                              y: o.box.y / canvas.height,
                              width: o.box.width / canvas.width,
                              height: o.box.height / canvas.height,
                            })),
                        }));
                      } catch (err) {
                        console.warn('YOLO26 推理异常:', err);
                      }
                    }

                    if (rfDetrDetectorRef.current?.isReady()) {
                      try {
                        const detections = await rfDetrDetectorRef.current.detect(video, minScore);
                        const updated = updateTrackedObjects(
                          trackedCompareObjectsRef.current,
                          detections,
                          canvas.width,
                          canvas.height,
                          performance.now(),
                          minScore
                        );
                        trackedCompareObjectsRef.current = updated;
                        const lat = rfDetrDetectorRef.current.getLastLatency() || 0;
                        const stats = recordArenaTelemetry('right', lat, detections);
                        const info: DetectorInfo = {
                          engine: 'rf-detr',
                          backend: rfDetrDetectorRef.current.getActiveBackend() || 'wasm',
                          latency: lat,
                          ...stats,
                          detectedCount: updated.length,
                          detectedLabels: updated.map((o) => translateObjectName(o.category)),
                        };
                        setCompareInfo((prev) => ({ ...prev, right: info }));
                        setLiveBoxes((prev) => ({
                          ...prev,
                          right: updated
                            .filter((o) => o.score >= 0.38 || (o.hitCount || 1) >= 2)
                            .map((o) => ({
                              id: o.id,
                              category: o.category,
                              labelCn: translateObjectName(o.category),
                              score: o.score,
                              x: o.box.x / canvas.width,
                              y: o.box.y / canvas.height,
                              width: o.box.width / canvas.width,
                              height: o.box.height / canvas.height,
                            })),
                        }));
                      } catch (err) {
                        console.warn('RF-DETR 推理异常:', err);
                      }
                    }
                  } finally {
                    isYolo26InferencingRef.current = false;
                    isRfDetrInferencingRef.current = false;
                  }
                };
                void runSplit();
              }
            } else {
              // Single-Screen Mode: Run chosen detectorEngine
              const engine = currentOptions.detectorEngine || 'yolo26';
              const objInferTime = performance.now();

              if (engine === 'yolo26' && yolo26DetectorRef.current?.isReady()) {
                if (!isYolo26InferencingRef.current) {
                  isYolo26InferencingRef.current = true;
                  yolo26DetectorRef.current
                    .detect(video, minScore, 0.45)
                    .then((detections) => {
                      const updated = updateTrackedObjects(
                        trackedObjectsRef.current,
                        detections,
                        canvas.width,
                        canvas.height,
                        performance.now(),
                        minScore
                      );
                      trackedObjectsRef.current = updated;
                      setLiveBoxes({
                        left: updated
                          .filter((o) => o.score >= 0.38 || (o.hitCount || 1) >= 2)
                          .map((o) => ({
                            id: o.id,
                            category: o.category,
                            labelCn: translateObjectName(o.category),
                            score: o.score,
                            x: o.box.x / canvas.width,
                            y: o.box.y / canvas.height,
                            width: o.box.width / canvas.width,
                            height: o.box.height / canvas.height,
                          })),
                        right: [],
                      });
                      const lat = yolo26DetectorRef.current?.getLastLatency() || 0;
                      const stats = recordArenaTelemetry('left', lat, detections);
                      setDetectorInfo({
                        engine: 'yolo26',
                        backend: yolo26DetectorRef.current?.getActiveBackend() || 'wasm',
                        latency: lat,
                        ...stats,
                        detectedCount: updated.length,
                        detectedLabels: updated.map((o) => translateObjectName(o.category)),
                      });
                    })
                    .catch((err) => console.warn('YOLO26 推理异常:', err))
                    .finally(() => {
                      isYolo26InferencingRef.current = false;
                    });
                }
              } else if (engine === 'rf-detr' && rfDetrDetectorRef.current?.isReady()) {
                if (!isRfDetrInferencingRef.current) {
                  isRfDetrInferencingRef.current = true;
                  rfDetrDetectorRef.current
                    .detect(video, minScore)
                    .then((detections) => {
                      const updated = updateTrackedObjects(
                        trackedObjectsRef.current,
                        detections,
                        canvas.width,
                        canvas.height,
                        performance.now(),
                        minScore
                      );
                      trackedObjectsRef.current = updated;
                      setLiveBoxes({
                        left: updated
                          .filter((o) => o.score >= 0.38 || (o.hitCount || 1) >= 2)
                          .map((o) => ({
                            id: o.id,
                            category: o.category,
                            labelCn: translateObjectName(o.category),
                            score: o.score,
                            x: o.box.x / canvas.width,
                            y: o.box.y / canvas.height,
                            width: o.box.width / canvas.width,
                            height: o.box.height / canvas.height,
                          })),
                        right: [],
                      });
                      const lat = rfDetrDetectorRef.current?.getLastLatency() || 0;
                      const stats = recordArenaTelemetry('left', lat, detections);
                      setDetectorInfo({
                        engine: 'rf-detr',
                        backend: rfDetrDetectorRef.current?.getActiveBackend() || 'wasm',
                        latency: lat,
                        ...stats,
                        detectedCount: updated.length,
                        detectedLabels: updated.map((o) => translateObjectName(o.category)),
                      });
                    })
                    .catch((err) => console.warn('RF-DETR 推理异常:', err))
                    .finally(() => {
                      isRfDetrInferencingRef.current = false;
                    });
                }
              } else if (engine === 'yolo-world' && yoloWorldDetectorRef.current?.isReady()) {
                if (!isYoloWorldInferencingRef.current) {
                  isYoloWorldInferencingRef.current = true;
                  yoloWorldDetectorRef.current
                    .detect(video, minScore, 0.45)
                    .then((detections) => {
                      const updated = updateTrackedObjects(
                        trackedObjectsRef.current,
                        detections,
                        canvas.width,
                        canvas.height,
                        performance.now(),
                        minScore
                      );
                      trackedObjectsRef.current = updated;
                      const lat = yoloWorldDetectorRef.current?.getLastLatency() || 0;
                      const stats = recordArenaTelemetry('left', lat, detections);
                      setLiveBoxes({
                        left: updated
                          .filter((o) => o.score >= 0.38 || (o.hitCount || 1) >= 2)
                          .map((o) => ({
                            id: o.id,
                            category: o.category,
                            labelCn: translateObjectName(o.category),
                            score: o.score,
                            x: o.box.x / canvas.width,
                            y: o.box.y / canvas.height,
                            width: o.box.width / canvas.width,
                            height: o.box.height / canvas.height,
                          })),
                        right: [],
                      });
                      setDetectorInfo({
                        engine: 'yolo-world',
                        backend: yoloWorldDetectorRef.current?.getActiveBackend() || 'wasm',
                        latency: lat,
                        ...stats,
                        detectedCount: updated.length,
                        detectedLabels: updated.map((o) => translateObjectName(o.category)),
                      });
                    })
                    .catch((err) => console.warn('YOLO-World 推理异常:', err))
                    .finally(() => {
                      isYoloWorldInferencingRef.current = false;
                    });
                }
              } else if (engine === 'mediapipe' && objectDetectorRef.current) {
                try {
                  const res = objectDetectorRef.current.detectForVideo(video, objInferTime);
                  lastObjectResultsRef.current = res;
                  if (res && res.detections) {
                    const updated = updateTrackedObjects(
                      trackedObjectsRef.current,
                      res.detections,
                      canvas.width,
                      canvas.height,
                      objInferTime,
                      minScore
                    );
                    trackedObjectsRef.current = updated;
                    const lat = Math.round(performance.now() - objInferTime);
                    const stats = recordArenaTelemetry('left', lat, res.detections);
                    setLiveBoxes({
                      left: updated
                        .filter((o) => o.score >= 0.38 || (o.hitCount || 1) >= 2)
                        .map((o) => ({
                          id: o.id,
                          category: o.category,
                          labelCn: translateObjectName(o.category),
                          score: o.score,
                          x: o.box.x / canvas.width,
                          y: o.box.y / canvas.height,
                          width: o.box.width / canvas.width,
                          height: o.box.height / canvas.height,
                        })),
                      right: [],
                    });
                    setDetectorInfo({
                      engine: 'mediapipe',
                      backend: 'mediapipe',
                      latency: lat,
                      ...stats,
                      detectedCount: updated.length,
                      detectedLabels: updated.map((o) => translateObjectName(o.category)),
                    });
                  }
                } catch (inferErr) {
                  console.warn('MediaPipe 物体检测帧推理异常:', inferErr);
                }
              }
            }
          } else {
            lastObjectResultsRef.current = null;
            trackedObjectsRef.current = [];
            trackedCompareObjectsRef.current = [];
            setLiveBoxes({ left: [], right: [] });
          }

          // Gesture Recognition Inference
          if (currentOptions.enableGestureRecognizer && gestureRecognizerRef.current) {
            try {
              const gestureInferTime = performance.now();
              const gestureRes = gestureRecognizerRef.current.recognizeForVideo(video, gestureInferTime);

              if (gestureRes && gestureRes.gestures && gestureRes.gestures.length > 0) {
                let recognized: DetectedGesture | null = null;
                for (let i = 0; i < gestureRes.gestures.length; i++) {
                  const handGestures = gestureRes.gestures[i];
                  if (handGestures && handGestures.length > 0) {
                    const top = handGestures[0];
                    if (top.categoryName && top.categoryName !== 'None' && top.score >= 0.5) {
                      const handednessStr = gestureRes.handedness?.[i]?.[0]?.categoryName || 'Unknown';
                      const nowTime = new Date();
                      const timeStr = `${String(nowTime.getHours()).padStart(2, '0')}:${String(nowTime.getMinutes()).padStart(2, '0')}:${String(nowTime.getSeconds()).padStart(2, '0')}.${String(nowTime.getMilliseconds()).padStart(3, '0')}`;
                      recognized = {
                        categoryName: top.categoryName,
                        score: top.score,
                        handedness: handednessStr,
                        timestamp: timeStr,
                        rawTimestamp: Date.now(),
                      };
                      break;
                    }
                  }
                }

                if (recognized) {
                  lastGestureDetectTimeRef.current = performance.now();
                  const prev = currentGestureRef.current;
                  if (
                    !prev ||
                    prev.categoryName !== recognized.categoryName ||
                    performance.now() - lastGestureEmitTimeRef.current > 350
                  ) {
                    lastGestureEmitTimeRef.current = performance.now();
                    currentGestureRef.current = recognized;
                    setCurrentGesture(recognized);
                    setGestureHistory((hist) => [recognized!, ...hist.slice(0, 3)]);
                  }
                } else {
                  if (performance.now() - lastGestureDetectTimeRef.current > 1200) {
                    if (currentGestureRef.current !== null) {
                      currentGestureRef.current = null;
                      setCurrentGesture(null);
                    }
                  }
                }
              }
            } catch (gErr) {
              console.warn('手势识别帧推理异常:', gErr);
            }
          }

          // Track Latency
          const inferDuration = performance.now() - startInferTime;
          latencyHistoryRef.current.push(inferDuration);
          if (latencyHistoryRef.current.length > 30) {
            latencyHistoryRef.current.shift();
          }
        }

        // 3. Render Landmark Layers from cached results
        const renderLandmarksOn = (
          targetCtx: CanvasRenderingContext2D,
          targetUtils: DrawingUtils,
          w: number,
          h: number
        ) => {
          if (currentOptions.enableHands && lastHandResultsRef.current?.landmarks) {
            for (const landmarks of lastHandResultsRef.current.landmarks) {
              drawHand(targetCtx, targetUtils, landmarks, w, h);
            }
          }
          if (currentOptions.enableFace && lastFaceResultsRef.current?.faceLandmarks) {
            for (const landmarks of lastFaceResultsRef.current.faceLandmarks) {
              drawFace(targetCtx, targetUtils, landmarks, currentOptions.faceMode);
              if (currentOptions.showOrganLabels) {
                drawOrganLabels(targetCtx, landmarks, w, h, currentOptions.mirrored);
              }
            }
          }
        };

        renderLandmarksOn(ctx, drawingUtils, canvas.width, canvas.height);
        if (compareCtx && compareDrawingUtilsRef.current && compareCanvas) {
          renderLandmarksOn(compareCtx, compareDrawingUtilsRef.current, compareCanvas.width, compareCanvas.height);
        }

        // 4. Render Object Detection Bounding Boxes & Speech Bubbles
        if (currentOptions.enableObjectDetection) {
          const nowMs = performance.now();
          if (trackedObjectsRef.current.length > 0) {
            const liveObjects = trackedObjectsRef.current.filter((o) => nowMs - o.lastSeen < 450);
            const leftColor = isSplit
              ? '#10B981' // Emerald for YOLO26
              : currentOptions.detectorEngine === 'rf-detr'
              ? '#A855F7' // Violet for RF-DETR
              : '#F59E0B';
            drawDetectedObjects(ctx, liveObjects, canvas.width, canvas.height, currentOptions.mirrored, leftColor, nowMs);
          }

          if (isSplit && compareCtx && compareCanvas && trackedCompareObjectsRef.current.length > 0) {
            const liveCompareObjects = trackedCompareObjectsRef.current.filter((o) => nowMs - o.lastSeen < 450);
            drawDetectedObjects(
              compareCtx,
              liveCompareObjects,
              compareCanvas.width,
              compareCanvas.height,
              currentOptions.mirrored,
              '#A855F7', // Violet for RF-DETR
              nowMs
            );
          }
        }

        // 4.5 Right-Hand Dual-Mode Gesture Box Controller:
        //  1) Thumb + Index both extended -> Axis-exclusive size adjustment (H/V), 1s steady locks axis, H<->V switch auto-unlocks
        //  2) Index ONLY extended -> Relative position move, 1s steady locks pos, retract index -> re-extend unlocks pos
        if (currentOptions.enableVoicePointCapture) {
          const allHands = lastHandResultsRef.current?.landmarks || [];
          const allHandedness = lastHandResultsRef.current?.handedness || [];
          // Fixed handedness mapping + auto-role when one hand holds an object and the other controls the box
          const preferredRightLabel: 'Left' | 'Right' = currentOptions.mirrored ? 'Right' : 'Left';
          const controlHandLm = selectControlHand(allHands, allHandedness, preferredRightLabel);

          const nowMs = performance.now();
          const boxOut = gestureBoxCtrlRef.current.update(controlHandLm, nowMs);
          if (boxOut) {
            const anySizeLocked = boxOut.widthLocked || boxOut.heightLocked;
            if (anySizeLocked !== isBoxSizeLockedRef.current) {
              isBoxSizeLockedRef.current = anySizeLocked;
              setIsBoxSizeLocked(anySizeLocked);
            }

            const cx = boxOut.centerX;
            const cy = boxOut.centerY;
            const ac = autoCaptureSessionRef.current;
            const target: PointedTarget = {
              x: boxOut.x,
              y: boxOut.y,
              width: boxOut.width,
              height: boxOut.height,
              tipX: boxOut.tipX,
              tipY: boxOut.tipY,
              source: boxOut.pose === 'thumb_and_index' ? 'handheld' : 'projected',
              pinchCaliper: boxOut.caliper,
              sizeLocked: anySizeLocked,
              statusText: boxOut.statusText,
              autoCapture: ac.active
                ? {
                    label: ac.displayLabel || ac.className,
                    collected: ac.collected,
                    targetCount: ac.targetCount,
                    isNegative: ac.isNegative,
                  }
                : undefined,
            };

            pointedTargetRef.current = target;
            drawPointingReticle(ctx, target, canvas.width, canvas.height, currentOptions.mirrored);
            if (isSplit && compareCtx && compareCanvas) {
              drawPointingReticle(compareCtx, target, compareCanvas.width, compareCanvas.height, currentOptions.mirrored);
            }

            // Automatic motion-gated burst frame capture when auto-tracking session is active!
            if (ac.active && !ac.inFlight && ac.collected < ac.targetCount) {
              const elapsed = nowMs - ac.lastCaptureTime;
              const moved = ac.lastCenterX < 0 ? 1 : Math.hypot(cx - ac.lastCenterX, cy - ac.lastCenterY);
              if (elapsed >= 480 && (moved >= 0.022 || elapsed >= 950)) {
                ac.inFlight = true;
                ac.lastCaptureTime = nowMs;
                ac.lastCenterX = cx;
                ac.lastCenterY = cy;

                const tmpCanvas = document.createElement('canvas');
                tmpCanvas.width = video.videoWidth;
                tmpCanvas.height = video.videoHeight;
                const tctx = tmpCanvas.getContext('2d');
                if (tctx) {
                  tctx.drawImage(video, 0, 0, tmpCanvas.width, tmpCanvas.height);
                  const imageBase64 = tmpCanvas.toDataURL('image/jpeg', 0.9);
                  fetch('http://127.0.0.1:8765/api/samples', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                      imageBase64,
                      isNegativeSample: ac.isNegative,
                      boxes: [
                        {
                          className: ac.className,
                          x: target.x,
                          y: target.y,
                          width: target.width,
                          height: target.height,
                          isNegative: ac.isNegative,
                        },
                      ],
                    }),
                  })
                    .then((r) => {
                      if (r.ok) {
                        ac.collected += 1;
                        const finished = ac.collected >= ac.targetCount;
                        if (finished) {
                          ac.active = false;
                        }
                        setAutoCaptureState({
                          active: ac.active,
                          className: ac.className,
                          displayLabel: ac.displayLabel,
                          isNegative: ac.isNegative,
                          collected: ac.collected,
                          targetCount: ac.targetCount,
                        });
                      }
                    })
                    .catch(() => {})
                    .finally(() => {
                      ac.inFlight = false;
                    });
                } else {
                  ac.inFlight = false;
                }
              }
            }
          }
        } else {
          pointedTargetRef.current = null;
          gestureBoxCtrlRef.current.reset();
        }

        // 5. Calculate FPS & Latency every 500ms
        frameCountRef.current += 1;
        if (now - lastFpsUpdateRef.current >= 500) {
          const deltaSec = (now - lastFpsUpdateRef.current) / 1000;
          setFps(Math.round(frameCountRef.current / deltaSec));
          frameCountRef.current = 0;
          lastFpsUpdateRef.current = now;

          if (latencyHistoryRef.current.length > 0) {
            const avgLatency =
              latencyHistoryRef.current.reduce((a, b) => a + b, 0) /
              latencyHistoryRef.current.length;
            setLatency(Math.round(avgLatency));
          }
        }
      }
    }

    requestAnimationIdRef.current = requestAnimationFrame(renderLoop);
  }, [videoRef, canvasRef, compareCanvasRef]);

  // Start animation loop immediately so camera video renders from frame 1 even while models load
  useEffect(() => {
    if (!error) {
      requestAnimationIdRef.current = requestAnimationFrame(renderLoop);
    }

    return () => {
      if (requestAnimationIdRef.current !== null) {
        cancelAnimationFrame(requestAnimationIdRef.current);
        requestAnimationIdRef.current = null;
      }
    };
  }, [error, renderLoop]);

  // Capture raw unmirrored video frame + current YOLO26 detections as pre-annotations
  const captureSnapshot = useCallback(() => {
    const video = videoRef.current;
    if (!video || video.videoWidth === 0 || video.videoHeight === 0) return null;
    const w = video.videoWidth;
    const h = video.videoHeight;
    const tmpCanvas = document.createElement('canvas');
    tmpCanvas.width = w;
    tmpCanvas.height = h;
    const tctx = tmpCanvas.getContext('2d');
    if (!tctx) return null;
    tctx.drawImage(video, 0, 0, w, h);
    const imageBase64 = tmpCanvas.toDataURL('image/jpeg', 0.92);

    const nowMs = performance.now();
    const live = trackedObjectsRef.current.filter((o) => nowMs - o.lastSeen < 800);
    const boxes = live.map((o, idx) => ({
      id: `pre_${Date.now()}_${idx}`,
      className: o.category,
      x: Math.max(0, Math.min(1, o.box.x / w)),
      y: Math.max(0, Math.min(1, o.box.y / h)),
      width: Math.max(0.01, Math.min(1, o.box.width / w)),
      height: Math.max(0.01, Math.min(1, o.box.height / h)),
    }));
    return { imageBase64, width: w, height: h, boxes };
  }, [videoRef]);

  // Instant 1-click positive/negative sample save directly from live bounding box overlay
  const quickSaveBoxSample = useCallback(
    async (box: LiveOverlayBox, isNegative: boolean): Promise<{ ok: boolean; message: string }> => {
      const video = videoRef.current;
      if (!video || video.videoWidth === 0 || video.videoHeight === 0) {
        return { ok: false, message: '摄像头未就绪' };
      }
      const tmpCanvas = document.createElement('canvas');
      tmpCanvas.width = video.videoWidth;
      tmpCanvas.height = video.videoHeight;
      const tctx = tmpCanvas.getContext('2d');
      if (!tctx) return { ok: false, message: '画布初始化失败' };
      tctx.drawImage(video, 0, 0, tmpCanvas.width, tmpCanvas.height);
      const imageBase64 = tmpCanvas.toDataURL('image/jpeg', 0.92);

      try {
        const resp = await fetch('http://127.0.0.1:8765/api/samples', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            imageBase64,
            isNegativeSample: isNegative,
            boxes: [
              {
                className: box.category,
                x: box.x,
                y: box.y,
                width: box.width,
                height: box.height,
                isNegative,
              },
            ],
          }),
        });
        const data = await resp.json();
        if (!resp.ok) {
          return { ok: false, message: data.error || '保存样本失败' };
        }
        return {
          ok: true,
          message: isNegative
            ? `🚫 已存负样本 [非 ${box.labelCn}]（共 ${data.sampleCount} 张）`
            : `✅ 已存正样本 [${box.labelCn}]（共 ${data.sampleCount} 张）`,
        };
      } catch {
        return { ok: false, message: '本地微调服务未启动，请先在终端运行 npm run trainer' };
      }
    },
    [videoRef]
  );

  // Multimodal capture: save the currently finger-pointed target with voice-spoken class label
  const capturePointedSample = useCallback(
    async (
      className: string,
      displayLabel: string,
      isNegative: boolean
    ): Promise<{ ok: boolean; message: string }> => {
      const target = pointedTargetRef.current;
      if (!target) {
        return { ok: false, message: '未检测到食指指点目标，请举手指向物体后再说出名称' };
      }
      const box: LiveOverlayBox = {
        id: `voice_${Date.now()}`,
        category: className,
        labelCn: displayLabel,
        score: 1.0,
        x: target.x,
        y: target.y,
        width: target.width,
        height: target.height,
      };
      const res = await quickSaveBoxSample(box, isNegative);
      if (res.ok) {
        return {
          ok: true,
          message: isNegative
            ? `🎙️👆 语音排除入库：[非 ${displayLabel} (${className})]`
            : `🎙️👆 语音指点入库：[${displayLabel} (${className})]`,
        };
      }
      return res;
    },
    [quickSaveBoxSample]
  );

  const startAutoTrackCapture = useCallback(
    (className: string, displayLabel: string, isNegative: boolean, targetCount: number = 15) => {
      autoCaptureSessionRef.current = {
        active: true,
        className,
        displayLabel,
        isNegative,
        collected: 0,
        targetCount,
        lastCaptureTime: 0,
        lastCenterX: -1,
        lastCenterY: -1,
        inFlight: false,
      };
      setAutoCaptureState({
        active: true,
        className,
        displayLabel,
        isNegative,
        collected: 0,
        targetCount,
      });
    },
    []
  );

  const stopAutoTrackCapture = useCallback(() => {
    autoCaptureSessionRef.current.active = false;
    setAutoCaptureState((prev) => ({ ...prev, active: false }));
  }, []);

  const unlockBoxSize = useCallback(() => {
    gestureBoxCtrlRef.current.unlockAll();
    isBoxSizeLockedRef.current = false;
    setIsBoxSizeLocked(false);
  }, []);

  // Hot-reload fine-tuned YOLO26n custom ONNX model without restarting the app
  const hotReloadCustomYolo26 = useCallback(async (modelUrl: string, classes: string[]) => {
    try {
      window.localStorage.removeItem('mediapipe_prefer_official_yolo26');
    } catch {}
    setCompareInfo((prev) => ({ ...prev, left: { ...prev.left, backend: 'loading' } }));
    const detector = yolo26DetectorRef.current || new YoloDetector();
    yolo26DetectorRef.current = detector;
    await detector.reload(modelUrl, classes);
    const bk = detector.getActiveBackend() || 'wasm';
    trackedObjectsRef.current = [];
    setIsUsingCustomYolo26(true);
    setCompareInfo((prev) => ({ ...prev, left: { ...prev.left, engine: 'yolo26', backend: bk } }));
    setDetectorInfo((prev) => (prev.engine === 'yolo26' ? { ...prev, backend: bk } : prev));
  }, []);

  // Restore official pretrained YOLO26n ONNX model
  const restoreOfficialYolo26 = useCallback(async () => {
    try {
      window.localStorage.setItem('mediapipe_prefer_official_yolo26', '1');
    } catch {}
    setCompareInfo((prev) => ({ ...prev, left: { ...prev.left, backend: 'loading' } }));
    const detector = yolo26DetectorRef.current || new YoloDetector();
    yolo26DetectorRef.current = detector;
    await detector.reload('/models/yolo26n.onnx', null);
    const bk = detector.getActiveBackend() || 'wasm';
    trackedObjectsRef.current = [];
    setIsUsingCustomYolo26(false);
    setCompareInfo((prev) => ({ ...prev, left: { ...prev.left, engine: 'yolo26', backend: bk } }));
    setDetectorInfo((prev) => (prev.engine === 'yolo26' ? { ...prev, backend: bk } : prev));
  }, []);

  return {
    isModelLoading,
    fps,
    latency,
    error,
    detectorInfo,
    compareInfo,
    liveBoxes,
    currentGesture,
    gestureHistory,
    isUsingCustomYolo26,
    isBoxSizeLocked,
    autoCaptureState,
    unlockBoxSize,
    captureSnapshot,
    quickSaveBoxSample,
    capturePointedSample,
    startAutoTrackCapture,
    stopAutoTrackCapture,
    hotReloadCustomYolo26,
    restoreOfficialYolo26,
    retryInit: initVision,
  };
}
