import React, { useEffect, useRef, useState } from 'react';
import { CameraOff, RefreshCw, Cpu, Check, X, RotateCcw } from 'lucide-react';
import { CompareDetectorInfo, DetectorInfo, LiveOverlayBox, LiveOverlayBoxes } from '../hooks/useMediaPipe';

export interface ArenaSideScore {
  tp: number;
  fp: number;
}

export interface ArenaStats {
  left: ArenaSideScore;
  right: ArenaSideScore;
}

interface CameraViewProps {
  videoRef: React.RefObject<HTMLVideoElement>;
  canvasRef: React.RefObject<HTMLCanvasElement>;
  compareCanvasRef?: React.RefObject<HTMLCanvasElement>;
  splitCompareMode?: boolean;
  enableObjectDetection?: boolean;
  detectorInfo?: DetectorInfo;
  compareInfo?: CompareDetectorInfo;
  liveBoxes?: LiveOverlayBoxes;
  arenaStats?: ArenaStats;
  onResetArenaStats?: () => void;
  onQuickSaveSample?: (
    box: LiveOverlayBox,
    isNegative: boolean,
    side: 'left' | 'right'
  ) => Promise<{ ok: boolean; message: string }>;
  isUsingCustomYolo26?: boolean;
  isStreaming: boolean;
  error: string | null;
  mirrored: boolean;
  onRetry: () => void;
}

/**
 * Interactive overlay positioned accurately over an object-contain <canvas>,
 * rendering instant [✓ 正] and [✕ 负] quick-labeling buttons on every live detection box.
 */
const BoxActionOverlay: React.FC<{
  containerRef: React.RefObject<HTMLDivElement>;
  videoRef: React.RefObject<HTMLVideoElement>;
  boxes: LiveOverlayBox[];
  mirrored: boolean;
  onAction: (box: LiveOverlayBox, isNegative: boolean) => void;
}> = ({ containerRef, videoRef, boxes, mirrored, onAction }) => {
  const [size, setSize] = useState({ w: 0, h: 0 });

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const update = () => setSize({ w: el.clientWidth, h: el.clientHeight });
    update();
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, [containerRef]);

  const vw = videoRef.current?.videoWidth || 0;
  const vh = videoRef.current?.videoHeight || 0;
  if (!size.w || !size.h || !vw || !vh || boxes.length === 0) return null;

  const scale = Math.min(size.w / vw, size.h / vh);
  const renderW = vw * scale;
  const renderH = vh * scale;
  const offsetX = (size.w - renderW) / 2;
  const offsetY = (size.h - renderH) / 2;

  return (
    <div className="absolute inset-0 z-20 pointer-events-none overflow-hidden">
      {boxes.map((box) => {
        const displayX = mirrored
          ? offsetX + (1 - (box.x + box.width)) * renderW
          : offsetX + box.x * renderW;
        const displayY = offsetY + box.y * renderH;
        const displayW = box.width * renderW;
        const displayH = box.height * renderH;

        const centerX = Math.max(58, Math.min(size.w - 58, displayX + displayW / 2));
        const bottomY = Math.max(28, Math.min(size.h - 28, displayY + displayH + 4));

        return (
          <div
            key={box.id}
            style={{
              left: `${centerX}px`,
              top: `${bottomY}px`,
              transform: 'translateX(-50%)',
            }}
            className="absolute pointer-events-auto flex items-center gap-1 px-1.5 py-0.5 rounded-full bg-slate-950/85 backdrop-blur-md border border-white/15 shadow-lg opacity-85 hover:opacity-100 transition-opacity"
          >
            <button
              onClick={(e) => {
                e.stopPropagation();
                onAction(box, false);
              }}
              title={`确认 [${box.labelCn}] 为正样本并入库`}
              className="flex items-center gap-0.5 px-1.5 py-0.5 rounded-full bg-emerald-500/20 hover:bg-emerald-500 text-emerald-300 hover:text-slate-950 text-[10px] font-semibold transition-colors"
            >
              <Check className="w-3 h-3" />
              <span>正样本</span>
            </button>
            <button
              onClick={(e) => {
                e.stopPropagation();
                onAction(box, true);
              }}
              title={`标定此目标不是 [${box.labelCn}]（存入负样本以抑制误报）`}
              className="flex items-center gap-0.5 px-1.5 py-0.5 rounded-full bg-rose-500/20 hover:bg-rose-500 text-rose-300 hover:text-white text-[10px] font-semibold transition-colors"
            >
              <X className="w-3 h-3" />
              <span>负样本</span>
            </button>
          </div>
        );
      })}
    </div>
  );
};

export const CameraView: React.FC<CameraViewProps> = ({
  videoRef,
  canvasRef,
  compareCanvasRef,
  splitCompareMode = false,
  enableObjectDetection = true,
  detectorInfo,
  compareInfo,
  liveBoxes,
  arenaStats,
  onResetArenaStats,
  onQuickSaveSample,
  isUsingCustomYolo26 = false,
  isStreaming,
  error,
  mirrored,
  onRetry,
}) => {
  const leftPaneRef = useRef<HTMLDivElement>(null);
  const rightPaneRef = useRef<HTMLDivElement>(null);
  const [quickToast, setQuickToast] = useState<{ ok: boolean; text: string } | null>(null);
  const toastTimerRef = useRef<number | null>(null);

  const handleQuickAction = async (box: LiveOverlayBox, isNegative: boolean, side: 'left' | 'right') => {
    if (!onQuickSaveSample) return;
    const res = await onQuickSaveSample(box, isNegative, side);
    setQuickToast({ ok: res.ok, text: res.message });
    if (toastTimerRef.current !== null) {
      window.clearTimeout(toastTimerRef.current);
    }
    toastTimerRef.current = window.setTimeout(() => setQuickToast(null), 2600);
  };

  const leftInfo = compareInfo?.left;
  const rightInfo = compareInfo?.right;
  const leftVotes = (arenaStats?.left.tp || 0) + (arenaStats?.left.fp || 0);
  const leftPrec = leftVotes > 0 ? Math.round(((arenaStats?.left.tp || 0) / leftVotes) * 100) : null;

  return (
    <div className="relative w-full h-full flex items-center justify-center bg-slate-950 overflow-hidden select-none">
      {/* Hidden Video Feed for MediaPipe & ONNX processing */}
      <video
        ref={videoRef}
        playsInline
        muted
        autoPlay
        className="absolute opacity-0 pointer-events-none -z-10"
      />

      {/* Top Center Quick Sample Feedback Toast */}
      {quickToast && (
        <div
          className={`fixed top-4 left-1/2 -translate-x-1/2 z-40 px-4 py-1.5 rounded-full backdrop-blur-xl border text-xs font-semibold shadow-2xl transition-all ${
            quickToast.ok
              ? 'bg-slate-900/85 border-emerald-500/40 text-emerald-300'
              : 'bg-slate-900/85 border-rose-500/40 text-rose-300'
          }`}
        >
          {quickToast.text}
        </div>
      )}

      {/* Split-Screen Comparison Layout (YOLO26n vs RF-DETR Nano) or Single Full-Screen Canvas */}
      <div
        className={
          splitCompareMode
            ? 'grid grid-cols-2 gap-2 w-full h-full px-2 pt-14 pb-2 bg-slate-950'
            : 'relative w-full h-full flex items-center justify-center'
        }
      >
        {/* Primary / Left Pane (YOLO26n in split mode) */}
        <div
          ref={leftPaneRef}
          className={
            splitCompareMode
              ? 'relative w-full h-full rounded-2xl overflow-hidden bg-slate-900/60 border border-emerald-500/35 shadow-[0_0_24px_rgba(16,185,129,0.12)] flex items-center justify-center'
              : 'relative w-full h-full flex items-center justify-center'
          }
        >
          {splitCompareMode && (
            <div className="absolute top-3 left-3 z-20 flex flex-wrap items-center gap-2 px-3 py-1.5 rounded-xl bg-slate-950/75 backdrop-blur-xl border border-emerald-500/35 shadow-lg pointer-events-none">
              <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
              <span className="text-xs font-bold tracking-wide text-emerald-300">
                {isUsingCustomYolo26 ? 'YOLO26n (本地微调版)' : 'Ultralytics YOLO26n'}
              </span>
              <span className="text-[11px] font-mono px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-300 border border-emerald-500/25">
                {leftInfo?.backend === 'loading'
                  ? '加载中...'
                  : leftInfo?.backend === 'error'
                  ? '加载失败'
                  : `${(leftInfo?.backend || 'wasm').toUpperCase()} · ${leftInfo?.latency || 0}ms`}
              </span>
              <span className="text-[11px] text-slate-300 font-medium">
                目标: <strong className="text-white">{leftInfo?.detectedCount ?? 0}</strong>
              </span>
            </div>
          )}

          <canvas
            ref={canvasRef}
            className={`w-full h-full object-contain transition-transform duration-200 ${
              mirrored ? 'scale-x-[-1]' : ''
            }`}
          />

          {isStreaming && onQuickSaveSample && liveBoxes && liveBoxes.left.length > 0 && (
            <BoxActionOverlay
              containerRef={leftPaneRef}
              videoRef={videoRef}
              boxes={liveBoxes.left}
              mirrored={mirrored}
              onAction={(box, isNeg) => handleQuickAction(box, isNeg, 'left')}
            />
          )}
        </div>

        {/* Right Pane (RF-DETR Nano in split mode) */}
        <div
          ref={rightPaneRef}
          className={
            splitCompareMode
              ? 'relative w-full h-full rounded-2xl overflow-hidden bg-slate-900/60 border border-purple-500/35 shadow-[0_0_24px_rgba(168,85,247,0.12)] flex items-center justify-center'
              : 'hidden'
          }
        >
          {splitCompareMode && (
            <div className="absolute top-3 left-3 z-20 flex flex-wrap items-center gap-2 px-3 py-1.5 rounded-xl bg-slate-950/75 backdrop-blur-xl border border-purple-500/35 shadow-lg pointer-events-none">
              <span className="w-2 h-2 rounded-full bg-purple-400 animate-pulse" />
              <span className="text-xs font-bold tracking-wide text-purple-300">
                Roboflow RF-DETR Nano
              </span>
              <span className="text-[11px] font-mono px-1.5 py-0.5 rounded bg-purple-500/15 text-purple-300 border border-purple-500/25">
                {rightInfo?.backend === 'loading'
                  ? '加载中...'
                  : rightInfo?.backend === 'error'
                  ? '加载失败'
                  : `${(rightInfo?.backend || 'wasm').toUpperCase()} · ${rightInfo?.latency || 0}ms`}
              </span>
              <span className="text-[11px] text-slate-300 font-medium">
                目标: <strong className="text-white">{rightInfo?.detectedCount ?? 0}</strong>
              </span>
            </div>
          )}

          <canvas
            ref={compareCanvasRef}
            className={`w-full h-full object-contain transition-transform duration-200 ${
              mirrored ? 'scale-x-[-1]' : ''
            }`}
          />

          {splitCompareMode && isStreaming && onQuickSaveSample && liveBoxes && liveBoxes.right.length > 0 && (
            <BoxActionOverlay
              containerRef={rightPaneRef}
              videoRef={videoRef}
              boxes={liveBoxes.right}
              mirrored={mirrored}
              onAction={(box, isNeg) => handleQuickAction(box, isNeg, 'right')}
            />
          )}
        </div>
      </div>

      {/* Single-Screen Mode Floating Model Arena Telemetry Bar (Split-Screen renders its bar in bottom dock) */}
      {!splitCompareMode && enableObjectDetection && isStreaming && !error && (
        <div className="fixed bottom-4 left-1/2 -translate-x-1/2 z-30 flex items-center gap-2.5 px-4 py-1.5 rounded-2xl bg-slate-900/25 backdrop-blur-2xl backdrop-saturate-150 border border-white/20 shadow-[inset_0_1px_0_rgba(255,255,255,0.2),0_8px_32px_rgba(0,0,0,0.35)] [text-shadow:0_1px_2px_rgba(0,0,0,0.45)] text-[11px] font-mono pointer-events-auto">
          <span className="text-[10px] font-black tracking-widest text-amber-300/90 px-1.5 py-0.5 rounded bg-amber-500/10 border border-amber-500/25 shrink-0">
            ARENA
          </span>
          <Cpu className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
          <span className="font-bold text-emerald-300 whitespace-nowrap">
            {detectorInfo?.engine === 'yolo26'
              ? isUsingCustomYolo26
                ? 'YOLO26n-微调'
                : 'YOLO26n'
              : detectorInfo?.engine === 'rf-detr'
              ? 'RF-DETR'
              : detectorInfo?.engine === 'yolo-world'
              ? 'YOLO-World'
              : 'MediaPipe'}
          </span>
          <span className="px-1.5 py-0.5 rounded bg-emerald-500/15 border border-emerald-500/25 text-emerald-300 whitespace-nowrap">
            {leftPrec !== null
              ? `精准 ${leftPrec}% (${arenaStats?.left.tp}✓/${arenaStats?.left.fp}✕)`
              : '精准 --'}
          </span>
          <span className="text-slate-300 whitespace-nowrap" title="延迟中位数 P50 / 95分位 P95">
            P50 <strong className="text-white">{detectorInfo?.p50Latency ?? detectorInfo?.latency ?? 0}</strong>ms
            <span className="text-slate-500 mx-1">/</span>
            P95 <strong className="text-white">{detectorInfo?.p95Latency ?? detectorInfo?.latency ?? 0}</strong>ms
          </span>
          <span
            className={`px-1.5 py-0.5 rounded border whitespace-nowrap ${
              (detectorInfo?.boxJitter ?? 0) <= 6
                ? 'bg-emerald-500/10 border-emerald-500/25 text-emerald-300'
                : 'bg-amber-500/10 border-amber-500/25 text-amber-300'
            }`}
            title="相邻帧检测框抖动率 (1 - IoU)，越低越稳"
          >
            抖动 {(detectorInfo?.boxJitter ?? 0).toFixed(1)}%
          </span>
          {onResetArenaStats && leftVotes > 0 && (
            <button
              onClick={onResetArenaStats}
              title="清零 Model Arena 记分板"
              className="p-1 rounded-full hover:bg-white/10 text-slate-400 hover:text-white transition-colors shrink-0"
            >
              <RotateCcw className="w-3.5 h-3.5" />
            </button>
          )}
        </div>
      )}

      {/* Error State */}
      {error && (
        <div className="absolute inset-0 z-30 flex flex-col items-center justify-center bg-slate-950/90 text-center px-6">
          <div className="w-16 h-16 rounded-full bg-red-500/10 border border-red-500/30 flex items-center justify-center mb-4 text-red-400">
            <CameraOff className="w-8 h-8" />
          </div>
          <h2 className="text-xl font-semibold text-white mb-2">摄像头启动异常</h2>
          <p className="text-sm text-slate-400 max-w-md mb-6">{error}</p>
          <button
            onClick={onRetry}
            className="flex items-center gap-2 px-5 py-2.5 rounded-full bg-sky-500 hover:bg-sky-400 text-white font-medium text-sm transition-colors shadow-lg shadow-sky-500/20 active:scale-95"
          >
            <RefreshCw className="w-4 h-4" />
            重试连接
          </button>
        </div>
      )}

      {/* Initializing State */}
      {!isStreaming && !error && (
        <div className="absolute inset-0 z-20 flex flex-col items-center justify-center bg-slate-950 text-center">
          <div className="w-12 h-12 border-4 border-sky-400/20 border-t-sky-400 rounded-full animate-spin mb-4" />
          <p className="text-sm text-slate-300 font-medium">正在加载 YOLO26n + RF-DETR 双模型与硬件加速...</p>
        </div>
      )}
    </div>
  );
};
