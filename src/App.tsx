import { useState, useRef, useCallback, useEffect } from 'react';
import { useCamera } from './hooks/useCamera';
import { useMediaPipe, DetectorEngine, LiveOverlayBox } from './hooks/useMediaPipe';
import { useAudioTranscriber } from './hooks/useAudioTranscriber';
import { CameraView, ArenaStats } from './components/CameraView';
import { RightControlPanel } from './components/RightControlPanel';
import { GestureHUD } from './components/GestureHUD';
import { TranscriberPanel } from './components/TranscriberPanel';
import { AnnotationModal, CapturedFrameData } from './components/AnnotationModal';
import { StaticCounterModal } from './components/StaticCounterModal';
import { FaceRenderMode } from './utils/drawing';
import { parseVoiceLabelCommand } from './utils/voiceCommandParser';
import { Sparkles, Cpu, Trophy, RotateCcw } from 'lucide-react';

export type ObjectSensitivity = 'high' | 'medium' | 'low';

const SENSITIVITY_THRESHOLDS: Record<ObjectSensitivity, number> = {
  high: 0.22,
  medium: 0.28,
  low: 0.38,
};

export default function App() {
  const compareCanvasRef = useRef<HTMLCanvasElement>(null);

  const [mirrored, setMirrored] = useState(true);
  const [enableHands, setEnableHands] = useState(false);
  const [enableGestureRecognizer, setEnableGestureRecognizer] = useState(false);
  const [enableFace, setEnableFace] = useState(false);
  const [faceMode, setFaceMode] = useState<FaceRenderMode>('contour');
  const [showOrganLabels, setShowOrganLabels] = useState(true);
  const [enableObjectDetection, setEnableObjectDetection] = useState(true);
  const [detectorEngine, setDetectorEngine] = useState<DetectorEngine>('yolo26');
  const [splitCompareMode, setSplitCompareMode] = useState(true);
  const [objectSensitivity, setObjectSensitivity] = useState<ObjectSensitivity>('medium');
  const [enableTranscriber, setEnableTranscriber] = useState(false);
  const [enableVoicePointCapture, setEnableVoicePointCapture] = useState(false);
  const [quickLabelInput, setQuickLabelInput] = useState('pen');
  const [voiceToast, setVoiceToast] = useState<{ ok: boolean; text: string } | null>(null);
  const voiceToastTimerRef = useRef<number | null>(null);
  const lastHandledTranscriptIdRef = useRef<string>('');

  // Built-in Annotation & YOLO26n Fine-tuning Studio state
  const [annotationOpen, setAnnotationOpen] = useState(false);
  const [staticCounterOpen, setStaticCounterOpen] = useState(false);
  const [capturedFrame, setCapturedFrame] = useState<CapturedFrameData | null>(null);

  // Live Model Arena Scoreboard (persisted in localStorage)
  const [arenaStats, setArenaStats] = useState<ArenaStats>(() => {
    try {
      const saved = localStorage.getItem('mediapipe_arena_stats_v1');
      if (saved) return JSON.parse(saved);
    } catch {}
    return { left: { tp: 0, fp: 0 }, right: { tp: 0, fp: 0 } };
  });

  const {
    isListening: isAudioListening,
    liveText: audioLiveText,
    history: audioHistory,
    volume: audioVolume,
    error: audioError,
    startListening: startAudioListening,
    toggleListening: toggleAudioListening,
    clearHistory: clearAudioHistory,
  } = useAudioTranscriber(false);

  const {
    videoRef,
    canvasRef,
    devices,
    activeDeviceId,
    isStreaming,
    error: cameraError,
    switchCamera,
    restartCamera,
  } = useCamera();

  const {
    isModelLoading,
    fps,
    latency,
    error: modelError,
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
    startAutoTrackCapture,
    stopAutoTrackCapture,
    hotReloadCustomYolo26,
    restoreOfficialYolo26,
    retryInit,
  } = useMediaPipe(
    videoRef,
    canvasRef,
    {
      enableHands,
      enableFace,
      faceMode,
      showOrganLabels,
      enableObjectDetection,
      detectorEngine,
      splitCompareMode,
      enableVoicePointCapture,
      objectConfidenceThreshold: SENSITIVITY_THRESHOLDS[objectSensitivity],
      enableGestureRecognizer,
      mirrored,
    },
    compareCanvasRef
  );

  const showVoiceToast = useCallback((ok: boolean, text: string) => {
    setVoiceToast({ ok, text });
    if (voiceToastTimerRef.current !== null) {
      window.clearTimeout(voiceToastTimerRef.current);
    }
    voiceToastTimerRef.current = window.setTimeout(() => setVoiceToast(null), 3200);
  }, []);

  const handleToggleVoicePointCapture = useCallback(() => {
    const next = !enableVoicePointCapture;
    setEnableVoicePointCapture(next);
    if (next) {
      setEnableHands(true);
      setEnableTranscriber(true);
      if (!isAudioListening) {
        void startAudioListening();
      }
      showVoiceToast(true, '👆🎙️ 已开启指点+语音采集：右手指物体、左手调框并说「这是XX / 不是XX」');
    }
  }, [enableVoicePointCapture, isAudioListening, startAudioListening, showVoiceToast]);

  // Listen to finalized speech utterances when Handheld/Pointing Multimodal Capture is active
  useEffect(() => {
    if (!enableVoicePointCapture || audioHistory.length === 0) return;
    const latest = audioHistory[0];
    if (!latest || latest.id === lastHandledTranscriptIdRef.current) return;
    lastHandledTranscriptIdRef.current = latest.id;

    const cmd = parseVoiceLabelCommand(latest.text);
    if (!cmd) return;

    if (cmd.isStopCommand) {
      stopAutoTrackCapture();
      showVoiceToast(true, '⏹ 已停止自动跟踪采集');
      return;
    }

    startAutoTrackCapture(cmd.className, cmd.displayLabel, cmd.isNegative, 15);
    showVoiceToast(
      true,
      cmd.isNegative
        ? `🔴 已启动自动跟踪负样本采集 [非 ${cmd.displayLabel}] (15张)，请缓慢转动干扰物`
        : `🔴 已启动自动跟踪正样本采集 [${cmd.displayLabel} (${cmd.className})] (15张)，请缓慢旋转物体`
    );
  }, [enableVoicePointCapture, audioHistory, startAutoTrackCapture, stopAutoTrackCapture, showVoiceToast]);

  const handleOpenAnnotationStudio = useCallback(() => {
    const snap = captureSnapshot();
    setCapturedFrame(snap);
    setAnnotationOpen(true);
  }, [captureSnapshot]);

  const handleCaptureStaticFrame = useCallback(() => {
    return captureSnapshot()?.imageBase64 ?? null;
  }, [captureSnapshot]);

  const handleQuickSaveWithArena = useCallback(
    async (box: LiveOverlayBox, isNegative: boolean, side: 'left' | 'right') => {
      // Immediately record live Model Arena online precision vote
      setArenaStats((prev) => {
        const next: ArenaStats = {
          ...prev,
          [side]: {
            tp: prev[side].tp + (isNegative ? 0 : 1),
            fp: prev[side].fp + (isNegative ? 1 : 0),
          },
        };
        try {
          localStorage.setItem('mediapipe_arena_stats_v1', JSON.stringify(next));
        } catch {}
        return next;
      });
      return quickSaveBoxSample(box, isNegative);
    },
    [quickSaveBoxSample]
  );

  const handleResetArenaStats = useCallback(() => {
    const fresh: ArenaStats = { left: { tp: 0, fp: 0 }, right: { tp: 0, fp: 0 } };
    setArenaStats(fresh);
    try {
      localStorage.setItem('mediapipe_arena_stats_v1', JSON.stringify(fresh));
    } catch {}
  }, []);

  const handleGlobalRetry = () => {
    if (cameraError) {
      restartCamera();
    }
    if (modelError) {
      retryInit();
    }
  };

  const isSplitActive = splitCompareMode && enableObjectDetection;
  const leftVotes = arenaStats.left.tp + arenaStats.left.fp;
  const rightVotes = arenaStats.right.tp + arenaStats.right.fp;
  const leftPrec = leftVotes > 0 ? Math.round((arenaStats.left.tp / leftVotes) * 100) : null;
  const rightPrec = rightVotes > 0 ? Math.round((arenaStats.right.tp / rightVotes) * 100) : null;
  const leftLeads = leftPrec !== null && rightPrec !== null && leftPrec > rightPrec;
  const rightLeads = leftPrec !== null && rightPrec !== null && rightPrec > leftPrec;

  return (
    <div className="relative w-screen h-screen overflow-hidden bg-slate-950 font-sans flex flex-col">
      {/* Top Left Title Bar Badge */}
      <div className="absolute top-3.5 left-5 z-30 flex items-center gap-2.5 px-3.5 py-1.5 rounded-full bg-slate-900/75 backdrop-blur-xl border border-white/10 text-xs text-slate-300 pointer-events-none select-none shadow-lg">
        <div className="relative flex items-center justify-center w-2.5 h-2.5">
          <span className="absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75 animate-ping" />
          <span className="relative inline-flex rounded-full h-2 w-2 bg-emerald-500" />
        </div>
        <span className="font-semibold text-white tracking-wide">EasyVision</span>
        <span className="text-slate-500">|</span>
        <span className="text-slate-300 flex items-center gap-1">
          <Sparkles className="w-3 h-3 text-cyan-400" />
          {isUsingCustomYolo26 ? 'YOLO26n-Custom vs RF-DETR' : 'YOLO26n vs RF-DETR'}
        </span>
      </div>

      {/* Top Center Multimodal Voice+Pointing Feedback Toast */}
      {voiceToast && (
        <div
          className={`fixed top-14 left-1/2 -translate-x-1/2 z-50 px-4 py-1.5 rounded-full backdrop-blur-xl border text-xs font-semibold shadow-2xl transition-all ${
            voiceToast.ok
              ? 'bg-slate-900/90 border-cyan-400/50 text-cyan-200'
              : 'bg-slate-900/90 border-amber-400/50 text-amber-200'
          }`}
        >
          {voiceToast.text}
        </div>
      )}

      {/* Top Center Handheld Auto-Track Burst Capture HUD Bar */}
      {enableVoicePointCapture && isStreaming && (
        <div className="fixed top-3.5 left-1/2 -translate-x-1/2 z-40 flex items-center gap-2 px-3 py-1.5 rounded-full bg-slate-900/88 backdrop-blur-2xl border border-cyan-400/35 shadow-[0_8px_28px_rgba(0,0,0,0.6)] text-xs pointer-events-auto">
          {autoCaptureState.active ? (
            <>
              <span className="w-2.5 h-2.5 rounded-full bg-rose-500 animate-ping shrink-0" />
              <span className="text-white font-semibold">
                自动跟踪采集 [{autoCaptureState.isNegative ? '非 ' : ''}{autoCaptureState.displayLabel}]
              </span>
              <span className="font-mono text-emerald-300 font-bold">
                {autoCaptureState.collected} / {autoCaptureState.targetCount}
              </span>
              <div className="w-20 h-1.5 rounded-full bg-slate-800 overflow-hidden">
                <div
                  className="h-full bg-emerald-400 transition-all duration-200"
                  style={{
                    width: `${Math.round((autoCaptureState.collected / Math.max(1, autoCaptureState.targetCount)) * 100)}%`,
                  }}
                />
              </div>
              <button
                onClick={stopAutoTrackCapture}
                className="px-2.5 py-0.5 rounded-full bg-rose-500/25 hover:bg-rose-500/40 border border-rose-500/50 text-rose-200 text-[11px] font-semibold"
              >
                停止
              </button>
            </>
          ) : (
            <>
              <span className="text-cyan-300 font-medium whitespace-nowrap">手持动态标定:</span>
              <input
                type="text"
                value={quickLabelInput}
                onChange={(e) => setQuickLabelInput(e.target.value)}
                placeholder="类别名 (如 pen)"
                className="w-24 px-2 py-0.5 rounded-lg bg-slate-950/90 border border-white/15 text-xs text-white outline-none focus:border-cyan-400"
              />
              <button
                onClick={() => {
                  const lbl = quickLabelInput.trim();
                  if (!lbl) return;
                  startAutoTrackCapture(lbl, lbl, false, 15);
                  showVoiceToast(true, `🔴 已启动自动跟踪采集 [${lbl}] (15张)，请手持物体缓慢转动`);
                }}
                className="px-2.5 py-0.5 rounded-full bg-emerald-500/25 hover:bg-emerald-500/40 border border-emerald-500/50 text-emerald-200 text-[11px] font-semibold whitespace-nowrap"
              >
                ▶ 连拍正样本(15)
              </button>
              <button
                onClick={() => {
                  const lbl = quickLabelInput.trim() || 'object';
                  startAutoTrackCapture(lbl, lbl, true, 10);
                  showVoiceToast(true, `🔴 已启动自动跟踪负样本采集 [非 ${lbl}] (10张)`);
                }}
                className="px-2.5 py-0.5 rounded-full bg-rose-500/20 hover:bg-rose-500/35 border border-rose-500/45 text-rose-200 text-[11px] font-semibold whitespace-nowrap"
              >
                🚫 连拍负样本(10)
              </button>
              {isBoxSizeLocked && (
                <button
                  onClick={() => {
                    unlockBoxSize();
                    showVoiceToast(true, '🔓 尺寸已解锁，抬左手张合拇指食指重新设定宽高');
                  }}
                  className="px-2.5 py-0.5 rounded-full bg-amber-500/20 hover:bg-amber-500/35 border border-amber-500/45 text-amber-200 text-[11px] font-semibold whitespace-nowrap"
                >
                  🔓 重调尺寸
                </button>
              )}
            </>
          )}
        </div>
      )}

      {/* Main Camera Viewport (fills remaining vertical space cleanly with zero overlap in Split Mode) */}
      <div className="flex-1 min-h-0 relative">
        <CameraView
          videoRef={videoRef}
          canvasRef={canvasRef}
          compareCanvasRef={compareCanvasRef}
          splitCompareMode={isSplitActive}
          enableObjectDetection={enableObjectDetection}
          detectorInfo={detectorInfo}
          compareInfo={compareInfo}
          liveBoxes={liveBoxes}
          arenaStats={arenaStats}
          onResetArenaStats={handleResetArenaStats}
          onQuickSaveSample={handleQuickSaveWithArena}
          isUsingCustomYolo26={isUsingCustomYolo26}
          isStreaming={isStreaming}
          error={cameraError || modelError}
          mirrored={mirrored}
          onRetry={handleGlobalRetry}
        />
      </div>

      {/* Left Screen Audio Transcriber HUD Panel */}
      <TranscriberPanel
        isListening={isAudioListening}
        liveText={audioLiveText}
        history={audioHistory}
        volume={audioVolume}
        error={audioError}
        enabled={enableTranscriber}
        onToggleListening={toggleAudioListening}
        onClearHistory={clearAudioHistory}
      />

      {/* Split-Screen Mode: Floating Transparent Frosted-Glass Bottom Dock (Model Arena Bar + Horizontal Control Console) */}
      {isSplitActive && isStreaming && (
        <div className="fixed bottom-2.5 left-3 right-3 z-30 flex flex-col gap-1.5 pointer-events-none">
          {/* Row 1: Dual Model Arena Live Scoreboard */}
          <div className="pointer-events-auto flex items-center justify-center gap-3 px-4 py-1.5 rounded-xl bg-slate-900/25 backdrop-blur-2xl backdrop-saturate-150 border border-white/20 shadow-[inset_0_1px_0_rgba(255,255,255,0.2),0_8px_28px_rgba(0,0,0,0.35)] [text-shadow:0_1px_2px_rgba(0,0,0,0.45)] text-[11px] font-mono">
            {/* Left: YOLO26n */}
            <div className="flex items-center gap-2 text-emerald-300">
              {leftLeads && <Trophy className="w-3.5 h-3.5 text-amber-400 shrink-0" />}
              <Cpu className="w-3.5 h-3.5 shrink-0" />
              <span className="font-bold whitespace-nowrap">
                {isUsingCustomYolo26 ? 'YOLO26n-微调' : 'YOLO26n'}
              </span>
              <span className="px-1.5 py-0.5 rounded bg-emerald-500/15 border border-emerald-500/25 whitespace-nowrap">
                {leftPrec !== null
                  ? `精准 ${leftPrec}% (${arenaStats.left.tp}✓/${arenaStats.left.fp}✕)`
                  : '精准 --'}
              </span>
              <span className="text-slate-300 whitespace-nowrap">
                P50 <strong className="text-white">{compareInfo.left.p50Latency ?? compareInfo.left.latency}</strong>ms
                <span className="text-slate-500 mx-1">/</span>
                P95 <strong className="text-white">{compareInfo.left.p95Latency ?? compareInfo.left.latency}</strong>ms
              </span>
              <span
                className={`px-1.5 py-0.5 rounded border whitespace-nowrap ${
                  (compareInfo.left.boxJitter ?? 0) <= 6
                    ? 'bg-emerald-500/10 border-emerald-500/25 text-emerald-300'
                    : 'bg-amber-500/10 border-amber-500/25 text-amber-300'
                }`}
              >
                抖动 {(compareInfo.left.boxJitter ?? 0).toFixed(1)}%
              </span>
            </div>

            <span className="text-[10px] font-black tracking-widest text-amber-300/90 px-1.5 py-0.5 rounded bg-amber-500/10 border border-amber-500/25 shrink-0">
              ARENA
            </span>

            {/* Right: RF-DETR */}
            <div className="flex items-center gap-2 text-purple-300">
              {rightLeads && <Trophy className="w-3.5 h-3.5 text-amber-400 shrink-0" />}
              <Cpu className="w-3.5 h-3.5 shrink-0" />
              <span className="font-bold whitespace-nowrap">RF-DETR</span>
              <span className="px-1.5 py-0.5 rounded bg-purple-500/15 border border-purple-500/25 whitespace-nowrap">
                {rightPrec !== null
                  ? `精准 ${rightPrec}% (${arenaStats.right.tp}✓/${arenaStats.right.fp}✕)`
                  : '精准 --'}
              </span>
              <span className="text-slate-300 whitespace-nowrap">
                P50 <strong className="text-white">{compareInfo.right.p50Latency ?? compareInfo.right.latency}</strong>ms
                <span className="text-slate-500 mx-1">/</span>
                P95 <strong className="text-white">{compareInfo.right.p95Latency ?? compareInfo.right.latency}</strong>ms
              </span>
              <span
                className={`px-1.5 py-0.5 rounded border whitespace-nowrap ${
                  (compareInfo.right.boxJitter ?? 0) <= 6
                    ? 'bg-purple-500/10 border-purple-500/25 text-purple-300'
                    : 'bg-amber-500/10 border-amber-500/25 text-amber-300'
                }`}
              >
                抖动 {(compareInfo.right.boxJitter ?? 0).toFixed(1)}%
              </span>
            </div>

            {(leftVotes > 0 || rightVotes > 0) && (
              <button
                onClick={handleResetArenaStats}
                title="清零 Model Arena 记分板"
                className="p-1 rounded-full hover:bg-white/10 text-slate-400 hover:text-white transition-colors shrink-0"
              >
                <RotateCcw className="w-3.5 h-3.5" />
              </button>
            )}
          </div>

          {/* Row 2: Horizontal Frosted-Glass Control Console */}
          <RightControlPanel
            layout="bottom"
            devices={devices}
            activeDeviceId={activeDeviceId}
            onSelectDevice={switchCamera}
            mirrored={mirrored}
            onToggleMirror={() => setMirrored((prev) => !prev)}
            enableHands={enableHands}
            onToggleHands={() => setEnableHands((prev) => !prev)}
            enableGestureRecognizer={enableGestureRecognizer}
            onToggleGestureRecognizer={() => setEnableGestureRecognizer((prev) => !prev)}
            enableFace={enableFace}
            onToggleFace={() => setEnableFace((prev) => !prev)}
            faceMode={faceMode}
            onToggleFaceMode={(mode) => setFaceMode(mode)}
            showOrganLabels={showOrganLabels}
            onToggleOrganLabels={() => setShowOrganLabels((prev) => !prev)}
            enableObjectDetection={enableObjectDetection}
            onToggleObjectDetection={() => setEnableObjectDetection((prev) => !prev)}
            detectorEngine={detectorEngine}
            onSelectDetectorEngine={(eng) => setDetectorEngine(eng)}
            splitCompareMode={splitCompareMode}
            onToggleSplitCompareMode={() => setSplitCompareMode((prev) => !prev)}
            detectorInfo={detectorInfo}
            compareInfo={compareInfo}
            objectSensitivity={objectSensitivity}
            onChangeObjectSensitivity={(mode) => setObjectSensitivity(mode)}
            onOpenAnnotationStudio={handleOpenAnnotationStudio}
            onOpenStaticCounter={() => setStaticCounterOpen(true)}
            isUsingCustomYolo26={isUsingCustomYolo26}
            enableVoicePointCapture={enableVoicePointCapture}
            onToggleVoicePointCapture={handleToggleVoicePointCapture}
            enableTranscriber={enableTranscriber}
            onToggleTranscriber={() => setEnableTranscriber((prev) => !prev)}
            fps={fps}
            latency={latency}
          />
        </div>
      )}

      {/* Right Screen Column: Gesture HUD always at top-right; Vertical Control Dock only in Single-Screen Mode */}
      <div className="fixed top-5 right-6 z-30 flex flex-col gap-3 pointer-events-none select-none max-h-[calc(100vh-2.5rem)]">
        <GestureHUD
          currentGesture={currentGesture}
          gestureHistory={gestureHistory}
          enabled={enableGestureRecognizer && isStreaming && !isModelLoading}
        />

        {!isSplitActive && isStreaming && (
          <RightControlPanel
            layout="vertical"
            devices={devices}
            activeDeviceId={activeDeviceId}
            onSelectDevice={switchCamera}
            mirrored={mirrored}
            onToggleMirror={() => setMirrored((prev) => !prev)}
            enableHands={enableHands}
            onToggleHands={() => setEnableHands((prev) => !prev)}
            enableGestureRecognizer={enableGestureRecognizer}
            onToggleGestureRecognizer={() => setEnableGestureRecognizer((prev) => !prev)}
            enableFace={enableFace}
            onToggleFace={() => setEnableFace((prev) => !prev)}
            faceMode={faceMode}
            onToggleFaceMode={(mode) => setFaceMode(mode)}
            showOrganLabels={showOrganLabels}
            onToggleOrganLabels={() => setShowOrganLabels((prev) => !prev)}
            enableObjectDetection={enableObjectDetection}
            onToggleObjectDetection={() => setEnableObjectDetection((prev) => !prev)}
            detectorEngine={detectorEngine}
            onSelectDetectorEngine={(eng) => setDetectorEngine(eng)}
            splitCompareMode={splitCompareMode}
            onToggleSplitCompareMode={() => setSplitCompareMode((prev) => !prev)}
            detectorInfo={detectorInfo}
            compareInfo={compareInfo}
            objectSensitivity={objectSensitivity}
            onChangeObjectSensitivity={(mode) => setObjectSensitivity(mode)}
            onOpenAnnotationStudio={handleOpenAnnotationStudio}
            onOpenStaticCounter={() => setStaticCounterOpen(true)}
            isUsingCustomYolo26={isUsingCustomYolo26}
            enableVoicePointCapture={enableVoicePointCapture}
            onToggleVoicePointCapture={handleToggleVoicePointCapture}
            enableTranscriber={enableTranscriber}
            onToggleTranscriber={() => setEnableTranscriber((prev) => !prev)}
            fps={fps}
            latency={latency}
          />
        )}
      </div>

      {/* Built-in Annotation & Local YOLO26n Fine-Tuning Studio Modal */}
      <AnnotationModal
        isOpen={annotationOpen}
        onClose={() => setAnnotationOpen(false)}
        initialSnapshot={capturedFrame}
        videoRef={videoRef}
        mirrored={mirrored}
        onCaptureLive={captureSnapshot}
        onModelHotReload={hotReloadCustomYolo26}
        onRestoreOfficial={restoreOfficialYolo26}
        isUsingCustomModel={isUsingCustomYolo26}
      />

      {/* Static Image One-Shot Visual Matching & Counting Modal */}
      <StaticCounterModal
        open={staticCounterOpen}
        onClose={() => setStaticCounterOpen(false)}
        onCaptureCameraFrame={handleCaptureStaticFrame}
        onModelHotReload={hotReloadCustomYolo26}
        onImportedToDataset={(cname, count) =>
          showVoiceToast(true, `✅ 已将 ${count} 个「${cname}」样本导入微调样本集`)
        }
      />
    </div>
  );
}
