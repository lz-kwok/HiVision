import React, { useState, useEffect, useRef, useCallback } from 'react';
import {
  X,
  Camera,
  Save,
  Trash2,
  Play,
  RefreshCw,
  CheckCircle2,
  AlertTriangle,
  Sparkles,
  Layers,
  RotateCcw,
  Ban,
  Download,
  ZoomIn,
  ZoomOut,
  Terminal,
  Activity,
  Video,
  Crosshair,
  Square,
} from 'lucide-react';
import { getTargetColor } from '../utils/drawing';

export interface AnnotationBox {
  id: string;
  className: string;
  /** Normalized coordinates [0, 1] */
  x: number;
  y: number;
  width: number;
  height: number;
  /** true = hard negative ("NOT this class" / background distractor) */
  isNegative?: boolean;
}

export interface CapturedFrameData {
  imageBase64: string;
  width: number;
  height: number;
  boxes: AnnotationBox[];
}

interface SavedSample {
  id: string;
  imageUrl: string;
  boxes: Array<{ className: string; x: number; y: number; width: number; height: number; isNegative?: boolean }>;
  positiveCount?: number;
  negativeCount?: number;
  isNegativeSample?: boolean;
  timestamp: number;
}

interface TrainingStatus {
  status: 'idle' | 'training' | 'exporting' | 'done' | 'error';
  epoch: number;
  totalEpochs: number;
  progress: number;
  message: string;
  error: string | null;
  modelVersion: number;
  classes: string[];
}

interface ServerLogEntry {
  id: number;
  ts: string;
  level: 'INFO' | 'OK' | 'WARN' | 'ERR' | 'TRAIN' | 'ASR' | string;
  tag: string;
  message: string;
}

interface AnnotationModalProps {
  isOpen: boolean;
  onClose: () => void;
  initialSnapshot: CapturedFrameData | null;
  videoRef?: React.RefObject<HTMLVideoElement>;
  mirrored?: boolean;
  onCaptureLive: () => CapturedFrameData | null;
  onModelHotReload: (modelUrl: string, classes: string[]) => Promise<void>;
  onRestoreOfficial: () => Promise<void>;
  isUsingCustomModel: boolean;
}

const TRAINER_API = 'http://127.0.0.1:8765';

const PRESET_LABELS: Array<{ en: string; cn: string }> = [
  { en: 'pen', cn: '中性笔' },
  { en: 'glasses', cn: '眼镜' },
  { en: 'watch', cn: '手表' },
  { en: 'cup', cn: '水杯' },
  { en: 'cell phone', cn: '手机' },
  { en: 'earphone', cn: '耳机' },
  { en: 'charger', cn: '充电器' },
  { en: 'keys', cn: '钥匙' },
  { en: 'mouse', cn: '鼠标' },
];

export const AnnotationModal: React.FC<AnnotationModalProps> = ({
  isOpen,
  onClose,
  initialSnapshot,
  videoRef,
  mirrored = true,
  onCaptureLive,
  onModelHotReload,
  onRestoreOfficial,
  isUsingCustomModel,
}) => {
  const [snapshot, setSnapshot] = useState<CapturedFrameData | null>(initialSnapshot);
  const [boxes, setBoxes] = useState<AnnotationBox[]>(initialSnapshot?.boxes || []);
  const [selectedBoxId, setSelectedBoxId] = useState<string | null>(
    initialSnapshot?.boxes?.[0]?.id || null
  );
  const [activeClass, setActiveClass] = useState<string>('pen');
  const [drawAsNegative, setDrawAsNegative] = useState<boolean>(false);
  const [customClassInput, setCustomClassInput] = useState<string>('');

  // Drawing state
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const imageObjRef = useRef<HTMLImageElement | null>(null);
  const [isDrawing, setIsDrawing] = useState(false);
  const drawStartRef = useRef<{ x: number; y: number } | null>(null);
  const [draftBox, setDraftBox] = useState<{ x: number; y: number; width: number; height: number } | null>(null);

  // Trainer backend state
  const [serverOnline, setServerOnline] = useState(false);
  const [samples, setSamples] = useState<SavedSample[]>([]);
  const [datasetClasses, setDatasetClasses] = useState<string[]>([]);
  const [hasCustomModel, setHasCustomModel] = useState(false);
  const [customModelClasses, setCustomModelClasses] = useState<string[]>([]);
  const [epochs, setEpochs] = useState<number>(8);
  const [freezeBackbone, setFreezeBackbone] = useState<boolean>(true);
  const [antiForgetting, setAntiForgetting] = useState<boolean>(true);
  const [trainMode, setTrainMode] = useState<'incremental' | 'full'>('incremental');
  const [newSampleCount, setNewSampleCount] = useState<number>(0);
  const [trainedSampleCount, setTrainedSampleCount] = useState<number>(0);
  const [canIncremental, setCanIncremental] = useState<boolean>(false);
  const [saving, setSaving] = useState(false);
  const [reloading, setReloading] = useState(false);
  const [toast, setToast] = useState<{ type: 'ok' | 'err'; text: string } | null>(null);
  const [selectedFilterClass, setSelectedFilterClass] = useState<string | null>(null);
  const [pendingDeleteClass, setPendingDeleteClass] = useState<string | null>(null);
  const [previewSample, setPreviewSample] = useState<SavedSample | null>(null);
  const [previewZoomed, setPreviewZoomed] = useState<boolean>(false);
  const [serverLogs, setServerLogs] = useState<ServerLogEntry[]>([]);
  const [serverUptimeSec, setServerUptimeSec] = useState<number>(0);
  const logEndRef = useRef<HTMLDivElement>(null);

  // Live Auto-Tracking & Auto-Labeling mode:
  //  - 'sot': BGR+HSV-CoreTracker (any brand-new unseen object via 1 seed box)
  //  - 'ocsort': Ultralytics YOLO26 + OC-SORT (best for nonlinear hand motion)
  //  - 'bytetrack': Ultralytics YOLO26 + ByteTrack (best for low-conf newly fine-tuned objects)
  const [liveTrackMode, setLiveTrackMode] = useState<boolean>(false);
  const [trackEngine, setTrackEngine] = useState<'ocsort' | 'bytetrack' | 'sot'>('ocsort');
  const [isTrackingActive, setIsTrackingActive] = useState<boolean>(false);
  const [useYoloSnap, setUseYoloSnap] = useState<boolean>(true);
  const [trackTargetCount, setTrackTargetCount] = useState<number>(20);
  const [trackCollected, setTrackCollected] = useState<number>(0);
  const [trackStatusText, setTrackStatusText] = useState<string>('');
  const [trackSnapped, setTrackSnapped] = useState<boolean>(false);
  const [lockedMotId, setLockedMotId] = useState<number | null>(null);

  const liveCanvasRef = useRef<HTMLCanvasElement>(null);
  const liveTrackBoxRef = useRef<{ x: number; y: number; width: number; height: number } | null>(null);
  const liveDraftRef = useRef<{ x: number; y: number; width: number; height: number } | null>(null);
  const liveDrawStartRef = useRef<{ x: number; y: number } | null>(null);
  const isTrackingActiveRef = useRef<boolean>(false);
  const motTracksRef = useRef<
    Array<{ trackId: number; className: string; score: number; x: number; y: number; width: number; height: number }>
  >([]);
  const lockedMotIdRef = useRef<number | null>(null);
  const motResetPendingRef = useRef<boolean>(true);
  const trackMetaRef = useRef<{
    inFlight: boolean;
    saveInFlight: boolean;
    collected: number;
    targetCount: number;
    lastSaveTime: number;
    lastCenterX: number;
    lastCenterY: number;
    className: string;
    isNegative: boolean;
    snapped: boolean;
  }>({
    inFlight: false,
    saveInFlight: false,
    collected: 0,
    targetCount: 20,
    lastSaveTime: 0,
    lastCenterX: -1,
    lastCenterY: -1,
    className: 'pen',
    isNegative: false,
    snapped: false,
  });

  const [trainStatus, setTrainStatus] = useState<TrainingStatus>({
    status: 'idle',
    epoch: 0,
    totalEpochs: 0,
    progress: 0,
    message: '等待连接本地微调服务...',
    error: null,
    modelVersion: 0,
    classes: [],
  });
  const lastAutoReloadVersionRef = useRef<number>(0);

  const showToast = useCallback((type: 'ok' | 'err', text: string) => {
    setToast({ type, text });
    window.setTimeout(() => setToast(null), 3200);
  }, []);

  // Sync incoming snapshot when modal opens
  useEffect(() => {
    if (isOpen && initialSnapshot) {
      setSnapshot(initialSnapshot);
      setBoxes(initialSnapshot.boxes || []);
      setSelectedBoxId(initialSnapshot.boxes?.[0]?.id || null);
    }
  }, [isOpen, initialSnapshot]);

  // Fetch trainer health & dataset
  const refreshBackend = useCallback(async () => {
    try {
      const [healthResp, dsResp] = await Promise.all([
        fetch(`${TRAINER_API}/api/health`),
        fetch(`${TRAINER_API}/api/dataset`),
      ]);
      if (!healthResp.ok) throw new Error('offline');
      const health = await healthResp.json();
      setServerOnline(true);
      setHasCustomModel(Boolean(health.hasCustomModel));
      setCustomModelClasses(health.customClasses || []);
      setNewSampleCount(Number(health.newSampleCount ?? health.sampleCount ?? 0));
      setTrainedSampleCount(Number(health.trainedSampleCount ?? 0));
      setCanIncremental(Boolean(health.canIncremental));
      if (health.training) {
        setTrainStatus(health.training);
      }
      if (dsResp.ok) {
        const ds = await dsResp.json();
        setSamples(ds.samples || []);
        setDatasetClasses(ds.classes || []);
      }
    } catch {
      setServerOnline(false);
    }
  }, []);

  useEffect(() => {
    if (!isOpen) return;
    refreshBackend();
  }, [isOpen, refreshBackend]);

  // Poll microservice real-time logs while modal is open
  useEffect(() => {
    if (!isOpen) return;
    let cancelled = false;
    const fetchLogs = async () => {
      try {
        const resp = await fetch(`${TRAINER_API}/api/logs`);
        if (!resp.ok || cancelled) return;
        const data = await resp.json();
        if (!cancelled) {
          setServerLogs(Array.isArray(data.logs) ? data.logs : []);
          setServerUptimeSec(Number(data.uptimeSec || 0));
        }
      } catch {}
    };
    fetchLogs();
    const timer = window.setInterval(fetchLogs, 1200);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [isOpen]);

  // Auto-scroll log terminal to newest entry
  useEffect(() => {
    logEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }, [serverLogs.length]);

  const stopLiveTracking = useCallback(async () => {
    isTrackingActiveRef.current = false;
    setIsTrackingActive(false);
    setTrackSnapped(false);
    lockedMotIdRef.current = null;
    setLockedMotId(null);
    liveTrackBoxRef.current = null;
    liveDraftRef.current = null;
    liveDrawStartRef.current = null;
    try {
      await fetch(`${TRAINER_API}/api/tracker/stop`, { method: 'POST' });
    } catch {}
  }, []);

  // Stop live tracking cleanly if modal closes or user switches back to snapshot mode
  useEffect(() => {
    if (!isOpen || !liveTrackMode) {
      if (isTrackingActiveRef.current) {
        void stopLiveTracking();
      }
    }
  }, [isOpen, liveTrackMode, stopLiveTracking]);

  // Capture raw unmirrored JPEG dataURL from live videoRef
  const captureRawVideoBase64 = useCallback(
    (maxWidth: number = 0, quality: number = 0.85): string | null => {
      const video = videoRef?.current;
      if (!video || video.readyState < 2 || video.videoWidth === 0) return null;
      const vw = video.videoWidth;
      const vh = video.videoHeight;
      const scale = maxWidth > 0 && vw > maxWidth ? maxWidth / vw : 1;
      const tmp = document.createElement('canvas');
      tmp.width = Math.max(1, Math.round(vw * scale));
      tmp.height = Math.max(1, Math.round(vh * scale));
      const tctx = tmp.getContext('2d');
      if (!tctx) return null;
      tctx.drawImage(video, 0, 0, tmp.width, tmp.height);
      return tmp.toDataURL('image/jpeg', quality);
    },
    [videoRef]
  );

  // Reusable offscreen canvas for zero-base64 binary JPEG Blob capture (3x faster SOT loop)
  const sotCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const captureRawVideoBlob = useCallback(
    (targetWidth: number = 320, quality: number = 0.72): Promise<Blob | null> => {
      return new Promise((resolve) => {
        const video = videoRef?.current;
        if (!video || video.readyState < 2 || video.videoWidth === 0) {
          resolve(null);
          return;
        }
        const vw = video.videoWidth;
        const vh = video.videoHeight;
        const scale = targetWidth > 0 && vw > targetWidth ? targetWidth / vw : 1;
        const tw = Math.max(1, Math.round(vw * scale));
        const th = Math.max(1, Math.round(vh * scale));
        if (!sotCanvasRef.current) {
          sotCanvasRef.current = document.createElement('canvas');
        }
        const c = sotCanvasRef.current;
        if (c.width !== tw || c.height !== th) {
          c.width = tw;
          c.height = th;
        }
        const tctx = c.getContext('2d');
        if (!tctx) {
          resolve(null);
          return;
        }
        tctx.drawImage(video, 0, 0, tw, th);
        c.toBlob((blob) => resolve(blob), 'image/jpeg', quality);
      });
    },
    [videoRef]
  );

  // Start OpenCV MIL/CSRT + YOLO26 Snap auto-tracking & auto-labeling session from seed box
  const startLiveTrackingWithBox = useCallback(
    async (seedBox: { x: number; y: number; width: number; height: number }) => {
      if (!serverOnline) {
        showToast('err', '本地微调服务未连接，无法启动自动跟踪');
        return;
      }
      const frameB64 = captureRawVideoBase64(640, 0.82);
      if (!frameB64) {
        showToast('err', '未获取到实时摄像头画面');
        return;
      }
      try {
        const resp = await fetch(`${TRAINER_API}/api/tracker/init`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            imageBase64: frameB64,
            box: seedBox,
            className: activeClass,
            useYoloSnap,
          }),
        });
        const data = await resp.json();
        if (!resp.ok || !data.ok) throw new Error(data.error || '跟踪器初始化失败');

        liveTrackBoxRef.current = data.box || seedBox;
        trackMetaRef.current = {
          inFlight: false,
          saveInFlight: false,
          collected: 0,
          targetCount: trackTargetCount,
          lastSaveTime: 0,
          lastCenterX: -1,
          lastCenterY: -1,
          className: activeClass,
          isNegative: drawAsNegative,
          snapped: false,
        };
        isTrackingActiveRef.current = true;
        setIsTrackingActive(true);
        setTrackCollected(0);
        setTrackStatusText(
          `🎯 ${data.tracker} + ${useYoloSnap ? 'YOLO26吸附' : '视觉跟踪'} 已锁定 [${activeClass}]，请缓慢移动/旋转物体`
        );
        showToast('ok', `已锁定 [${activeClass}]，开始自动跟踪并标注 ${trackTargetCount} 张样本`);
      } catch (err) {
        showToast('err', err instanceof Error ? err.message : String(err));
      }
    },
    [serverOnline, captureRawVideoBase64, activeClass, useYoloSnap, trackTargetCount, drawAsNegative, showToast]
  );

  // Live 30fps canvas rendering + backend tracker update + motion-gated auto-sample saving
  useEffect(() => {
    if (!isOpen || !liveTrackMode) return;
    let rafId = 0;

    const renderLoop = () => {
      const canvas = liveCanvasRef.current;
      const video = videoRef?.current;
      if (canvas && video && video.readyState >= 2 && video.videoWidth > 0) {
        if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
          canvas.width = video.videoWidth;
          canvas.height = video.videoHeight;
        }
        const ctx = canvas.getContext('2d');
        if (ctx) {
          const w = canvas.width;
          const h = canvas.height;
          ctx.save();
          if (mirrored) {
            ctx.translate(w, 0);
            ctx.scale(-1, 1);
          }
          ctx.drawImage(video, 0, 0, w, h);
          ctx.restore();

          // Draw live YOLO26 MOT candidate tracks (distinct color per trackId!)
          if (trackEngine !== 'sot' && motTracksRef.current.length > 0) {
            for (const tr of motTracksRef.current) {
              const isLocked = lockedMotIdRef.current === tr.trackId;
              const dispX = mirrored ? (1 - tr.x - tr.width) * w : tr.x * w;
              const dispY = tr.y * h;
              const dispW = tr.width * w;
              const dispH = tr.height * h;
              const trackColor = getTargetColor(tr.trackId);
              const color = isLocked && trackMetaRef.current.isNegative ? '#F43F5E' : trackColor;

              ctx.save();
              ctx.fillStyle = `${color}${isLocked ? '28' : '12'}`;
              ctx.fillRect(dispX, dispY, dispW, dispH);
              ctx.strokeStyle = color;
              ctx.lineWidth = isLocked ? 3 : 1.8;
              ctx.setLineDash(isLocked ? [] : [5, 4]);
              ctx.strokeRect(dispX, dispY, dispW, dispH);
              ctx.setLineDash([]);

              if (isLocked) {
                const c = Math.max(12, Math.min(24, Math.min(dispW, dispH) * 0.25));
                ctx.lineWidth = 3.8;
                ctx.beginPath();
                ctx.moveTo(dispX, dispY + c); ctx.lineTo(dispX, dispY); ctx.lineTo(dispX + c, dispY);
                ctx.moveTo(dispX + dispW - c, dispY); ctx.lineTo(dispX + dispW, dispY); ctx.lineTo(dispX + dispW, dispY + c);
                ctx.moveTo(dispX, dispY + dispH - c); ctx.lineTo(dispX, dispY + dispH); ctx.lineTo(dispX + c, dispY + dispH);
                ctx.moveTo(dispX + dispW - c, dispY + dispH); ctx.lineTo(dispX + dispW, dispY + dispH); ctx.lineTo(dispX + dispW, dispY + dispH - c);
                ctx.stroke();
              }

              const meta = trackMetaRef.current;
              const lbl = isLocked
                ? `🔒 #${tr.trackId} ${meta.className} (${meta.collected}/${meta.targetCount})`
                : `#${tr.trackId} ${tr.className} ${Math.round(tr.score * 100)}% · 点击锁定`;
              ctx.font = '600 12px system-ui, sans-serif';
              const tw = ctx.measureText(lbl).width + 14;
              const ly = Math.max(4, dispY - 24);
              ctx.fillStyle = isLocked ? 'rgba(6, 78, 59, 0.92)' : 'rgba(2, 6, 23, 0.85)';
              ctx.fillRect(dispX, ly, tw, 20);
              ctx.strokeStyle = color;
              ctx.lineWidth = 1.2;
              ctx.strokeRect(dispX, ly, tw, 20);
              ctx.fillStyle = '#FFFFFF';
              ctx.textBaseline = 'middle';
              ctx.fillText(lbl, dispX + 7, ly + 10);
              ctx.restore();
            }
          }

          // Draw active SOT tracked box ONLY when actively tracking (never show stale seed box before/after)
          const tb = trackEngine === 'sot' && isTrackingActiveRef.current ? liveTrackBoxRef.current : null;
          if (tb) {
            const dispX = mirrored ? (1 - tb.x - tb.width) * w : tb.x * w;
            const dispY = tb.y * h;
            const dispW = tb.width * w;
            const dispH = tb.height * h;
            const meta = trackMetaRef.current;
            const accent = meta.isNegative
              ? '#F43F5E'
              : meta.snapped
              ? '#22D3EE'
              : '#10B981';

            ctx.save();
            ctx.fillStyle = meta.isNegative ? 'rgba(244,63,94,0.14)' : 'rgba(16,185,129,0.12)';
            ctx.fillRect(dispX, dispY, dispW, dispH);
            ctx.strokeStyle = accent;
            ctx.lineWidth = 2.5;
            ctx.setLineDash(isTrackingActiveRef.current ? [] : [6, 4]);
            ctx.strokeRect(dispX, dispY, dispW, dispH);
            ctx.setLineDash([]);

            // Corner brackets
            const c = Math.max(12, Math.min(24, Math.min(dispW, dispH) * 0.25));
            ctx.lineWidth = 3.5;
            ctx.beginPath();
            ctx.moveTo(dispX, dispY + c); ctx.lineTo(dispX, dispY); ctx.lineTo(dispX + c, dispY);
            ctx.moveTo(dispX + dispW - c, dispY); ctx.lineTo(dispX + dispW, dispY); ctx.lineTo(dispX + dispW, dispY + c);
            ctx.moveTo(dispX, dispY + dispH - c); ctx.lineTo(dispX, dispY + dispH); ctx.lineTo(dispX + c, dispY + dispH);
            ctx.moveTo(dispX + dispW - c, dispY + dispH); ctx.lineTo(dispX + dispW, dispY + dispH); ctx.lineTo(dispX + dispW, dispY + dispH - c);
            ctx.stroke();

            // Pill badge
            const badgeText = `${meta.snapped ? '⚡ YOLO26吸附' : '🎯 自动跟踪'} · ${meta.className} (${meta.collected}/${meta.targetCount})`;
            ctx.font = '600 13px system-ui, sans-serif';
            const tw = ctx.measureText(badgeText).width + 16;
            const ly = Math.max(4, dispY - 26);
            ctx.fillStyle = 'rgba(2, 6, 23, 0.88)';
            ctx.fillRect(dispX, ly, tw, 22);
            ctx.strokeStyle = accent;
            ctx.lineWidth = 1.2;
            ctx.strokeRect(dispX, ly, tw, 22);
            ctx.fillStyle = '#FFFFFF';
            ctx.textBaseline = 'middle';
            ctx.fillText(badgeText, dispX + 8, ly + 11);
            ctx.restore();
          }

          // Draw draft seed box while user drags mouse
          const db = liveDraftRef.current;
          if (db) {
            const dispX = mirrored ? (1 - db.x - db.width) * w : db.x * w;
            const dispY = db.y * h;
            const dispW = db.width * w;
            const dispH = db.height * h;
            ctx.save();
            ctx.strokeStyle = '#F59E0B';
            ctx.lineWidth = 2.5;
            ctx.setLineDash([6, 4]);
            ctx.fillStyle = 'rgba(245, 158, 11, 0.16)';
            ctx.fillRect(dispX, dispY, dispW, dispH);
            ctx.strokeRect(dispX, dispY, dispW, dispH);
            ctx.restore();
          }
        }

        // Pump async tracker update:
        //  - MOT mode ('ocsort' / 'bytetrack'): continuously track all YOLO26 objects; auto-save locked trackId
        //  - SOT mode ('sot'): run BGR+HSV-CoreTracker when user has drawn a seed box
        const meta = trackMetaRef.current;
        if (trackEngine !== 'sot' && serverOnline && !meta.inFlight) {
          const motFrame = captureRawVideoBase64(448, 0.72);
          if (motFrame) {
            meta.inFlight = true;
            const trackerFile = trackEngine === 'bytetrack' ? 'bytetrack.yaml' : 'ocsort.yaml';
            const needReset = motResetPendingRef.current;
            motResetPendingRef.current = false;
            fetch(`${TRAINER_API}/api/mot/track`, {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({
                imageBase64: motFrame,
                tracker: trackerFile,
                reset: needReset,
                conf: trackEngine === 'bytetrack' ? 0.16 : 0.22,
              }),
            })
              .then((r) => r.json())
              .then((res) => {
                if (!res?.ok) return;
                const list = Array.isArray(res.tracks) ? res.tracks : [];
                motTracksRef.current = list;

                // If a trackId is locked & active, auto-save motion-gated full-res frames!
                const lockId = lockedMotIdRef.current;
                if (isTrackingActiveRef.current && lockId !== null) {
                  const locked = list.find((t: any) => t.trackId === lockId);
                  if (!locked) {
                    setTrackStatusText(`⚠️ #${lockId} 暂时被遮挡，移回画面将自动续接 (${trackEngine.toUpperCase()})`);
                    return;
                  }
                  const nowMs = performance.now();
                  const cx = locked.x + locked.width / 2;
                  const cy = locked.y + locked.height / 2;
                  const moved =
                    meta.lastCenterX < 0 ? 1 : Math.hypot(cx - meta.lastCenterX, cy - meta.lastCenterY);
                  const elapsed = nowMs - meta.lastSaveTime;

                  if (
                    !meta.saveInFlight &&
                    meta.collected < meta.targetCount &&
                    elapsed >= 420 &&
                    (moved >= 0.02 || elapsed >= 900)
                  ) {
                    const fullImg = captureRawVideoBase64(0, 0.9);
                    if (fullImg) {
                      meta.saveInFlight = true;
                      meta.lastSaveTime = nowMs;
                      meta.lastCenterX = cx;
                      meta.lastCenterY = cy;
                      fetch(`${TRAINER_API}/api/samples`, {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({
                          imageBase64: fullImg,
                          isNegativeSample: meta.isNegative,
                          boxes: [
                            {
                              className: meta.className,
                              x: locked.x,
                              y: locked.y,
                              width: locked.width,
                              height: locked.height,
                              isNegative: meta.isNegative,
                            },
                          ],
                        }),
                      })
                        .then((sr) => {
                          if (sr.ok) {
                            meta.collected += 1;
                            setTrackCollected(meta.collected);
                            if (meta.collected >= meta.targetCount) {
                              void stopLiveTracking();
                              setTrackStatusText(
                                `✅ YOLO26 ${trackEngine.toUpperCase()} 自动标注完成！已入库 ${meta.collected} 张 [${meta.className}]`
                              );
                              showToast(
                                'ok',
                                `🎉 ${trackEngine.toUpperCase()} 锁ID标注完成 (${meta.collected} 张 [${meta.className}])！`
                              );
                              void refreshBackend();
                            } else if (meta.collected % 4 === 0) {
                              void refreshBackend();
                            }
                          }
                        })
                        .catch(() => {})
                        .finally(() => {
                          meta.saveInFlight = false;
                        });
                    }
                  }
                }
              })
              .catch(() => {})
              .finally(() => {
                meta.inFlight = false;
              });
          }
        } else if (trackEngine === 'sot' && isTrackingActiveRef.current && !meta.inFlight) {
          meta.inFlight = true;
          captureRawVideoBlob(320, 0.72)
            .then((blob) => {
              if (!blob || !isTrackingActiveRef.current) {
                meta.inFlight = false;
                return;
              }
              return fetch(`${TRAINER_API}/api/tracker/update`, {
                method: 'POST',
                headers: { 'Content-Type': 'image/jpeg' },
                body: blob,
              })
                .then((r) => r.json())
                .then((res) => {
                  if (!isTrackingActiveRef.current) return;
                  if (res?.lost || !res?.box) {
                    setTrackStatusText('⚠️ 目标暂时丢失，请移回镜头内或重新拖拽框选锁定');
                    return;
                  }
                  liveTrackBoxRef.current = res.box;
                  meta.snapped = Boolean(res.snappedByYolo);
                  setTrackSnapped(Boolean(res.snappedByYolo));

                  // Motion-gated auto-save full-resolution sample!
                  const nowMs = performance.now();
                  const cx = res.box.x + res.box.width / 2;
                  const cy = res.box.y + res.box.height / 2;
                  const moved =
                    meta.lastCenterX < 0 ? 1 : Math.hypot(cx - meta.lastCenterX, cy - meta.lastCenterY);
                  const elapsed = nowMs - meta.lastSaveTime;

                  if (
                    !meta.saveInFlight &&
                    meta.collected < meta.targetCount &&
                    elapsed >= 450 &&
                    (moved >= 0.022 || elapsed >= 950)
                  ) {
                    const fullImg = captureRawVideoBase64(0, 0.9);
                    if (fullImg) {
                      meta.saveInFlight = true;
                      meta.lastSaveTime = nowMs;
                      meta.lastCenterX = cx;
                      meta.lastCenterY = cy;
                      fetch(`${TRAINER_API}/api/samples`, {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({
                          imageBase64: fullImg,
                          isNegativeSample: meta.isNegative,
                          boxes: [
                            {
                              className: meta.className,
                              x: res.box.x,
                              y: res.box.y,
                              width: res.box.width,
                              height: res.box.height,
                              isNegative: meta.isNegative,
                            },
                          ],
                        }),
                      })
                        .then((sr) => {
                          if (sr.ok) {
                            meta.collected += 1;
                            setTrackCollected(meta.collected);
                            if (meta.collected >= meta.targetCount) {
                              void stopLiveTracking();
                              setTrackStatusText(
                                `✅ 自动跟踪标注完成！已入库 ${meta.collected} 张 [${meta.className}]，可直接点击右侧「增量微调」`
                              );
                              showToast(
                                'ok',
                                `🎉 自动跟踪标注完成 (${meta.collected} 张 [${meta.className}])！`
                              );
                              void refreshBackend();
                            } else if (meta.collected % 4 === 0) {
                              void refreshBackend();
                            }
                          }
                        })
                        .catch(() => {})
                        .finally(() => {
                          meta.saveInFlight = false;
                        });
                    }
                  }
                });
            })
            .catch(() => {})
            .finally(() => {
              meta.inFlight = false;
            });
        }
      }

      rafId = requestAnimationFrame(renderLoop);
    };

    rafId = requestAnimationFrame(renderLoop);
    return () => cancelAnimationFrame(rafId);
  }, [isOpen, liveTrackMode, trackEngine, serverOnline, videoRef, mirrored, activeClass, captureRawVideoBase64, captureRawVideoBlob, stopLiveTracking, showToast, refreshBackend]);

  // Poll training status while training/exporting
  useEffect(() => {
    if (!isOpen || !serverOnline) return;
    if (trainStatus.status !== 'training' && trainStatus.status !== 'exporting') return;

    const timer = window.setInterval(async () => {
      try {
        const resp = await fetch(`${TRAINER_API}/api/train/status`);
        if (!resp.ok) return;
        const st: TrainingStatus = await resp.json();
        setTrainStatus(st);

        if (st.status === 'done' && st.modelVersion > lastAutoReloadVersionRef.current) {
          lastAutoReloadVersionRef.current = st.modelVersion;
          setHasCustomModel(true);
          setCustomModelClasses(st.classes || []);
          // Auto hot-reload into live detector!
          setReloading(true);
          try {
            await onModelHotReload(`${TRAINER_API}/api/custom-model?t=${Date.now()}`, st.classes || []);
            showToast('ok', `微调完成并已自动热更新！新增识别: ${(st.classes || []).join(', ')}`);
          } catch (err) {
            showToast('err', `模型热更新失败: ${err instanceof Error ? err.message : String(err)}`);
          } finally {
            setReloading(false);
          }
        }
      } catch {}
    }, 1500);

    return () => window.clearInterval(timer);
  }, [isOpen, serverOnline, trainStatus.status, onModelHotReload, showToast]);

  // Load snapshot image into HTMLImageElement & draw canvas
  const redrawCanvas = useCallback(() => {
    const canvas = canvasRef.current;
    const img = imageObjRef.current;
    if (!canvas || !img) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    ctx.drawImage(img, 0, 0, w, h);

    // Draw existing boxes (Emerald = positive, Rose dashed = hard negative "NOT class")
    ctx.font = '600 13px system-ui, sans-serif';
    for (const box of boxes) {
      const isSel = box.id === selectedBoxId;
      const isNeg = Boolean(box.isNegative);
      const bx = box.x * w;
      const by = box.y * h;
      const bw = box.width * w;
      const bh = box.height * h;

      if (isNeg) {
        ctx.strokeStyle = isSel ? '#FB7185' : '#F43F5E';
        ctx.lineWidth = isSel ? 3 : 2;
        ctx.setLineDash([6, 4]);
        ctx.fillStyle = isSel ? 'rgba(244, 63, 94, 0.22)' : 'rgba(244, 63, 94, 0.12)';
      } else {
        ctx.strokeStyle = isSel ? '#38BDF8' : '#10B981';
        ctx.lineWidth = isSel ? 3 : 2;
        ctx.setLineDash([]);
        ctx.fillStyle = isSel ? 'rgba(56, 189, 248, 0.16)' : 'rgba(16, 185, 129, 0.10)';
      }
      ctx.fillRect(bx, by, bw, bh);
      ctx.strokeRect(bx, by, bw, bh);
      ctx.setLineDash([]);

      // Label pill
      const label = isNeg ? `🚫 非 ${box.className}` : box.className;
      const tw = ctx.measureText(label).width + 14;
      const th = 22;
      const ly = Math.max(2, by - th - 2);
      ctx.fillStyle = isNeg ? '#E11D48' : isSel ? '#0284C7' : '#059669';
      ctx.fillRect(bx, ly, tw, th);
      ctx.fillStyle = '#FFFFFF';
      ctx.textBaseline = 'middle';
      ctx.fillText(label, bx + 7, ly + th / 2);
    }

    // Draw active draft box
    if (draftBox) {
      ctx.strokeStyle = '#F59E0B';
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 4]);
      ctx.fillStyle = 'rgba(245, 158, 11, 0.14)';
      ctx.fillRect(draftBox.x * w, draftBox.y * h, draftBox.width * w, draftBox.height * h);
      ctx.strokeRect(draftBox.x * w, draftBox.y * h, draftBox.width * w, draftBox.height * h);
      ctx.setLineDash([]);
    }
  }, [boxes, selectedBoxId, draftBox]);

  useEffect(() => {
    if (!snapshot?.imageBase64) return;
    const img = new Image();
    img.onload = () => {
      imageObjRef.current = img;
      if (canvasRef.current) {
        canvasRef.current.width = img.naturalWidth || 960;
        canvasRef.current.height = img.naturalHeight || 540;
      }
      redrawCanvas();
    };
    img.src = snapshot.imageBase64;
  }, [snapshot, redrawCanvas]);

  useEffect(() => {
    redrawCanvas();
  }, [redrawCanvas]);

  // Keyboard shortcut: Delete selected box
  useEffect(() => {
    if (!isOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
      if ((e.key === 'Delete' || e.key === 'Backspace') && selectedBoxId) {
        setBoxes((prev) => prev.filter((b) => b.id !== selectedBoxId));
        setSelectedBoxId(null);
      } else if (e.key === 'Escape') {
        if (previewSample) {
          setPreviewSample(null);
          setPreviewZoomed(false);
        } else {
          onClose();
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [isOpen, selectedBoxId, previewSample, onClose]);

  if (!isOpen) return null;

  const getNormalizedCoords = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current!;
    const rect = canvas.getBoundingClientRect();
    const x = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const y = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    return { x, y };
  };

  const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const pt = getNormalizedCoords(e);
    // Check if clicking inside an existing box (only if not holding Shift)
    if (!e.shiftKey) {
      const hit = [...boxes].reverse().find(
        (b) => pt.x >= b.x && pt.x <= b.x + b.width && pt.y >= b.y && pt.y <= b.y + b.height
      );
      if (hit) {
        setSelectedBoxId(hit.id);
        setActiveClass(hit.className);
        return;
      }
    }
    setIsDrawing(true);
    drawStartRef.current = pt;
    setDraftBox({ x: pt.x, y: pt.y, width: 0, height: 0 });
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!isDrawing || !drawStartRef.current) return;
    const pt = getNormalizedCoords(e);
    const start = drawStartRef.current;
    const x = Math.min(start.x, pt.x);
    const y = Math.min(start.y, pt.y);
    const width = Math.abs(pt.x - start.x);
    const height = Math.abs(pt.y - start.y);
    setDraftBox({ x, y, width, height });
  };

  const handleMouseUp = () => {
    if (!isDrawing) return;
    setIsDrawing(false);
    if (draftBox && draftBox.width > 0.015 && draftBox.height > 0.015) {
      const newBox: AnnotationBox = {
        id: `box_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
        className: activeClass,
        isNegative: drawAsNegative,
        ...draftBox,
      };
      setBoxes((prev) => [...prev, newBox]);
      setSelectedBoxId(newBox.id);
    }
    drawStartRef.current = null;
    setDraftBox(null);
  };

  const toggleSelectedBoxNegative = () => {
    if (!selectedBoxId) {
      setDrawAsNegative((prev) => !prev);
      return;
    }
    setBoxes((prev) =>
      prev.map((b) => (b.id === selectedBoxId ? { ...b, isNegative: !b.isNegative } : b))
    );
  };

  const applyClassToSelected = (cls: string) => {
    const trimmed = cls.trim();
    if (!trimmed) return;
    setActiveClass(trimmed);
    if (selectedBoxId) {
      setBoxes((prev) =>
        prev.map((b) => (b.id === selectedBoxId ? { ...b, className: trimmed } : b))
      );
    }
  };

  const getLiveRawCoords = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = liveCanvasRef.current!;
    const rect = canvas.getBoundingClientRect();
    const dispX = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const y = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    const x = mirrored ? 1 - dispX : dispX;
    return { x, y };
  };

  const handleLiveMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const pt = getLiveRawCoords(e);
    // In YOLO26 MOT mode ('ocsort' / 'bytetrack'), clicking ANY detected box locks that track_id!
    if (trackEngine !== 'sot') {
      const hit = [...motTracksRef.current].reverse().find(
        (t) => pt.x >= t.x && pt.x <= t.x + t.width && pt.y >= t.y && pt.y <= t.y + t.height
      );
      if (hit) {
        lockedMotIdRef.current = hit.trackId;
        setLockedMotId(hit.trackId);
        const labelToSave = activeClass.trim() || hit.className;
        trackMetaRef.current = {
          inFlight: trackMetaRef.current.inFlight,
          saveInFlight: false,
          collected: 0,
          targetCount: trackTargetCount,
          lastSaveTime: 0,
          lastCenterX: -1,
          lastCenterY: -1,
          className: labelToSave,
          isNegative: drawAsNegative,
          snapped: true,
        };
        isTrackingActiveRef.current = true;
        setIsTrackingActive(true);
        setTrackCollected(0);
        setTrackStatusText(
          `🔒 已锁定 #${hit.trackId} (${trackEngine.toUpperCase()}) → 自动标注为 [${labelToSave}]，请缓慢转动目标`
        );
        showToast('ok', `已锁定 #${hit.trackId}，开始 ${trackEngine.toUpperCase()} 零漂移自动标注`);
      } else {
        showToast('err', '请直接点击画面中蓝色检测框以锁定 track_id（全新物体请切到「视觉框选」）');
      }
      return;
    }

    liveDrawStartRef.current = pt;
    liveDraftRef.current = { x: pt.x, y: pt.y, width: 0, height: 0 };
  };

  const handleLiveMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!liveDrawStartRef.current) return;
    const pt = getLiveRawCoords(e);
    const start = liveDrawStartRef.current;
    liveDraftRef.current = {
      x: Math.min(start.x, pt.x),
      y: Math.min(start.y, pt.y),
      width: Math.abs(pt.x - start.x),
      height: Math.abs(pt.y - start.y),
    };
  };

  const handleLiveMouseUp = () => {
    if (!liveDrawStartRef.current) return;
    const draft = liveDraftRef.current;
    liveDrawStartRef.current = null;
    liveDraftRef.current = null;
    if (draft && draft.width > 0.025 && draft.height > 0.025) {
      liveTrackBoxRef.current = draft;
      // Immediately initialize tracker & start auto-labeling on mouse release!
      void startLiveTrackingWithBox(draft);
    }
  };

  const handleRecapture = () => {
    const fresh = onCaptureLive();
    if (fresh) {
      setSnapshot(fresh);
      setBoxes(fresh.boxes || []);
      setSelectedBoxId(fresh.boxes?.[0]?.id || null);
      showToast('ok', '已抓拍最新实时画面');
    } else {
      showToast('err', '未能获取当前摄像头画面');
    }
  };

  const handleSaveSample = async (asPureNegative: boolean = false) => {
    if (!snapshot?.imageBase64) return;
    if (!asPureNegative && boxes.length === 0) {
      showToast('err', '请先在画面上拖拽画框，或点击「存为背景负样本」');
      return;
    }
    if (!serverOnline) {
      showToast('err', '本地微调服务未启动，请先在终端运行 npm run trainer');
      return;
    }
    setSaving(true);
    try {
      const payloadBoxes = asPureNegative
        ? []
        : boxes.map(({ className, x, y, width, height, isNegative }) => ({
            className,
            x,
            y,
            width,
            height,
            isNegative: Boolean(isNegative),
          }));

      const resp = await fetch(`${TRAINER_API}/api/samples`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          imageBase64: snapshot.imageBase64,
          isNegativeSample: asPureNegative,
          boxes: payloadBoxes,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || '保存失败');
      showToast(
        'ok',
        data.isNegativeSample
          ? `已保存为负样本（排除误检）！共 ${data.sampleCount} 张`
          : `已保存正样本！当前训练集共 ${data.sampleCount} 张`
      );
      await refreshBackend();
    } catch (err) {
      showToast('err', err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  };

  const handleDeleteSample = async (sid: string) => {
    try {
      await fetch(`${TRAINER_API}/api/samples/${sid}`, { method: 'DELETE' });
      if (previewSample?.id === sid) {
        setPreviewSample(null);
        setPreviewZoomed(false);
      }
      await refreshBackend();
    } catch {}
  };

  const handleDeleteClass = async (className: string) => {
    if (pendingDeleteClass !== className) {
      setPendingDeleteClass(className);
      window.setTimeout(() => {
        setPendingDeleteClass((prev) => (prev === className ? null : prev));
      }, 3000);
      return;
    }
    setPendingDeleteClass(null);
    try {
      const resp = await fetch(`${TRAINER_API}/api/classes/${encodeURIComponent(className)}`, {
        method: 'DELETE',
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || '删除类别失败');
      if (selectedFilterClass === className) {
        setSelectedFilterClass(null);
      }
      if (activeClass === className) {
        const remaining: string[] = Array.isArray(data.classes) ? data.classes : [];
        if (remaining.length > 0) {
          setActiveClass(remaining[0]);
        }
      }
      showToast('ok', `已删除类别「${className}」`);
      await refreshBackend();
    } catch (err) {
      showToast('err', err instanceof Error ? err.message : String(err));
    }
  };

  const filteredSamples = samples.filter((s) => {
    if (!selectedFilterClass) return true;
    if (selectedFilterClass === '__negative__') return Boolean(s.isNegativeSample);
    return s.boxes.some((b) => b.className === selectedFilterClass);
  });

  const handleStartTraining = async () => {
    if (!serverOnline) {
      showToast('err', '请先运行 npm run trainer 启动本地微调服务');
      return;
    }
    try {
      const resp = await fetch(`${TRAINER_API}/api/train`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          epochs,
          freeze: freezeBackbone ? 10 : 0,
          imgsz: 640,
          antiForgetting,
          trainMode,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || '启动微调失败');
      setTrainStatus((prev) => ({
        ...prev,
        status: 'training',
        progress: 5,
        message: '已启动后台 YOLO26n 微调任务...',
      }));
      showToast('ok', '后台 YOLO26n 微调已启动，完成后将自动热更新');
    } catch (err) {
      showToast('err', err instanceof Error ? err.message : String(err));
    }
  };

  const handleManualHotReload = async () => {
    setReloading(true);
    try {
      await onModelHotReload(`${TRAINER_API}/api/custom-model?t=${Date.now()}`, customModelClasses);
      showToast('ok', '已热加载最新微调 YOLO26n 模型！');
    } catch (err) {
      showToast('err', `热加载失败: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setReloading(false);
    }
  };

  const isTrainingBusy = trainStatus.status === 'training' || trainStatus.status === 'exporting';

  const formatUptime = (sec: number) => {
    const h = Math.floor(sec / 3600);
    const m = Math.floor((sec % 3600) / 60);
    const s = sec % 60;
    return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
  };

  const handleClearLogs = async () => {
    try {
      await fetch(`${TRAINER_API}/api/logs/clear`, { method: 'POST' });
      setServerLogs([]);
    } catch {}
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 backdrop-blur-md p-3 select-none">
      <div className="w-full max-w-[94vw] xl:max-w-[1460px] h-[89vh] rounded-2xl bg-slate-900/90 backdrop-blur-2xl border border-white/10 shadow-[0_24px_80px_rgba(0,0,0,0.8)] flex flex-col overflow-hidden text-slate-200">
        {/* Top Bar */}
        <div className="flex items-center justify-between px-5 py-3 border-b border-white/10 bg-white/[0.02]">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-xl bg-emerald-500/15 border border-emerald-500/35 flex items-center justify-center text-emerald-400">
              <Sparkles className="w-4 h-4" />
            </div>
            <div>
              <h2 className="text-sm font-bold text-white tracking-wide">
                客户端标定与 YOLO26n 本地微调工作台
              </h2>
              <p className="text-[11px] text-slate-400">
                拖拽画框或点击已有框改标签 · 兼容 CVAT/YOLO 标准数据集格式 · 所有数据存于 J:\Cache
              </p>
            </div>
          </div>

          <div className="flex items-center gap-3">
            {toast && (
              <div
                className={`px-3 py-1 rounded-full text-xs font-medium border ${
                  toast.type === 'ok'
                    ? 'bg-emerald-500/15 border-emerald-500/35 text-emerald-300'
                    : 'bg-rose-500/15 border-rose-500/35 text-rose-300'
                }`}
              >
                {toast.text}
              </div>
            )}
            <button
              onClick={onClose}
              className="p-1.5 rounded-lg hover:bg-white/10 text-slate-400 hover:text-white transition-colors"
            >
              <X className="w-5 h-5" />
            </button>
          </div>
        </div>

        {/* Main Body: Left Microservice Log Console + Center Canvas Workspace + Right Dataset & Training Sidebar */}
        <div className="flex-1 flex min-h-0">
          {/* Left Column: High-Style Microservice Telemetry & Log Console */}
          <div className="w-[295px] shrink-0 border-r border-white/10 bg-[#050914]/95 flex flex-col min-h-0 relative overflow-hidden">
            {/* Subtle cyber glow accent */}
            <div className="pointer-events-none absolute -top-16 -left-16 w-48 h-48 rounded-full bg-cyan-500/10 blur-3xl" />
            <div className="pointer-events-none absolute -bottom-20 -right-16 w-48 h-48 rounded-full bg-emerald-500/10 blur-3xl" />

            {/* Terminal Title Bar */}
            <div className="px-3.5 py-2.5 border-b border-white/10 bg-white/[0.03] flex items-center justify-between relative z-10">
              <div className="flex items-center gap-2">
                <div className="flex items-center gap-1">
                  <span className="w-2 h-2 rounded-full bg-rose-500/80" />
                  <span className="w-2 h-2 rounded-full bg-amber-400/80" />
                  <span className="w-2 h-2 rounded-full bg-emerald-400/90" />
                </div>
                <Terminal className="w-3.5 h-3.5 text-cyan-400 ml-0.5" />
                <span className="text-[11px] font-mono font-bold tracking-wider text-slate-100">
                  TRAINER TELEMETRY
                </span>
              </div>
              <button
                onClick={handleClearLogs}
                title="清空日志终端"
                className="px-1.5 py-0.5 rounded bg-white/[0.06] hover:bg-white/15 border border-white/10 text-[10px] font-mono text-slate-300 hover:text-white transition-colors"
              >
                CLEAR
              </button>
            </div>

            {/* Live Status Strip */}
            <div className="px-3.5 py-2 border-b border-white/[0.07] bg-slate-950/60 flex items-center justify-between text-[10px] font-mono relative z-10">
              <div className="flex items-center gap-1.5">
                <Activity
                  className={`w-3 h-3 ${serverOnline ? 'text-emerald-400 animate-pulse' : 'text-rose-400'}`}
                />
                <span className={serverOnline ? 'text-emerald-300 font-semibold' : 'text-rose-300'}>
                  {serverOnline ? 'LIVE · :8765' : 'OFFLINE'}
                </span>
              </div>
              <span className="text-slate-400">
                UP <strong className="text-slate-200">{formatUptime(serverUptimeSec)}</strong>
              </span>
            </div>

            {/* Scrolling Log Stream */}
            <div className="flex-1 overflow-y-auto px-3 py-2.5 space-y-1.5 font-mono text-[10.5px] leading-relaxed select-text no-scrollbar relative z-10">
              {serverLogs.length === 0 ? (
                <div className="h-full flex flex-col items-center justify-center text-slate-500 gap-1.5 py-8">
                  <Terminal className="w-5 h-5 text-slate-600" />
                  <span>等待微服务日志流...</span>
                </div>
              ) : (
                serverLogs.map((entry) => {
                  const badgeStyle =
                    entry.level === 'OK'
                      ? 'bg-emerald-500/20 text-emerald-300 border-emerald-500/35'
                      : entry.level === 'TRAIN'
                      ? 'bg-amber-500/20 text-amber-300 border-amber-500/35'
                      : entry.level === 'ASR'
                      ? 'bg-cyan-500/20 text-cyan-300 border-cyan-500/35'
                      : entry.level === 'WARN'
                      ? 'bg-orange-500/20 text-orange-300 border-orange-500/35'
                      : entry.level === 'ERR'
                      ? 'bg-rose-500/20 text-rose-300 border-rose-500/35'
                      : 'bg-sky-500/20 text-sky-300 border-sky-500/35';

                  return (
                    <div
                      key={entry.id}
                      className="p-1.5 rounded-lg bg-white/[0.025] hover:bg-white/[0.05] border border-white/[0.05] transition-colors"
                    >
                      <div className="flex items-center justify-between gap-1 mb-0.5">
                        <span
                          className={`px-1.5 py-0.2 rounded border text-[9px] font-bold tracking-wider ${badgeStyle}`}
                        >
                          {entry.tag}
                        </span>
                        <span className="text-[9px] text-slate-500">{entry.ts}</span>
                      </div>
                      <div className="text-slate-200 break-words leading-snug">{entry.message}</div>
                    </div>
                  );
                })
              )}
              <div ref={logEndRef} />
            </div>

            {/* Bottom Hardware / Engine Footer */}
            <div className="px-3.5 py-2 border-t border-white/10 bg-slate-950/80 text-[9.5px] font-mono text-slate-400 flex items-center justify-between relative z-10">
              <span className="truncate">YOLO26n · Whisper-Base</span>
              <span className="text-cyan-400/90 shrink-0">{serverLogs.length} events</span>
            </div>
          </div>

          {/* Center Workspace */}
          <div className="flex-1 flex flex-col p-4 gap-3 min-w-0">
            {/* Toolbar */}
            <div className="flex items-center justify-between gap-2 flex-wrap">
              <div className="flex items-center gap-2 flex-wrap">
                {/* Mode Switcher: Static Snapshot vs Live OpenCV+YOLO26 Auto-Tracking */}
                <div className="flex items-center p-0.5 rounded-xl bg-slate-950/90 border border-white/10 text-xs">
                  <button
                    onClick={() => setLiveTrackMode(false)}
                    className={`flex items-center gap-1 px-2.5 py-1 rounded-lg transition-all ${
                      !liveTrackMode
                        ? 'bg-sky-500/25 text-sky-200 font-semibold border border-sky-400/40'
                        : 'text-slate-400 hover:text-white'
                    }`}
                  >
                    <Camera className="w-3.5 h-3.5" />
                    <span>静态抓拍</span>
                  </button>
                  <button
                    onClick={() => setLiveTrackMode(true)}
                    disabled={!videoRef?.current}
                    title="在实时视频流中框选 1 次目标，自动跟踪并连续标注入库"
                    className={`flex items-center gap-1 px-2.5 py-1 rounded-lg transition-all disabled:opacity-40 ${
                      liveTrackMode
                        ? 'bg-emerald-500/25 text-emerald-200 font-semibold border border-emerald-400/50 shadow-sm shadow-emerald-500/20'
                        : 'text-slate-400 hover:text-white'
                    }`}
                  >
                    <Video className="w-3.5 h-3.5" />
                    <span>自动跟踪标注</span>
                  </button>
                </div>

                {!liveTrackMode ? (
                  <>
                    <button
                      onClick={handleRecapture}
                      className="flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-sky-500/15 hover:bg-sky-500/25 border border-sky-500/35 text-sky-300 text-xs font-medium transition-all"
                    >
                      <Camera className="w-3.5 h-3.5" />
                      <span>重新抓拍</span>
                    </button>
                    <button
                      onClick={() => {
                        setBoxes([]);
                        setSelectedBoxId(null);
                      }}
                      className="flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-slate-800 hover:bg-slate-700 border border-white/5 text-slate-300 text-xs transition-all"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                      <span>清空框 ({boxes.length})</span>
                    </button>
                  </>
                ) : (
                  <>
                    {/* Tracking Engine Selector: OC-SORT (Recommended) / ByteTrack / SOT Visual Box */}
                    <div className="flex items-center p-0.5 rounded-xl bg-slate-950/80 border border-white/10 text-[11px]">
                      {(
                        [
                          { id: 'ocsort', label: 'OC-SORT', tip: 'YOLO26 + OC-SORT：最适合手持翻转/非线性运动（点击框锁ID）' },
                          { id: 'bytetrack', label: 'ByteTrack', tip: 'YOLO26 + ByteTrack：对刚微调的低分新物体最友好（点击框锁ID）' },
                          { id: 'sot', label: '视觉框选', tip: 'BGR+HSV核心视觉跟踪：适合YOLO26从未见过的全新物体（拖拽框选）' },
                        ] as const
                      ).map((eng) => (
                        <button
                          key={eng.id}
                          title={eng.tip}
                          onClick={() => {
                            if (isTrackingActive) void stopLiveTracking();
                            setTrackEngine(eng.id);
                            motResetPendingRef.current = true;
                            motTracksRef.current = [];
                            setTrackStatusText('');
                          }}
                          className={`px-2 py-1 rounded-lg font-medium transition-all ${
                            trackEngine === eng.id
                              ? 'bg-cyan-500/25 border border-cyan-400/50 text-cyan-100 font-semibold'
                              : 'text-slate-400 hover:text-white'
                          }`}
                        >
                          {eng.label}
                        </button>
                      ))}
                    </div>

                    <div className="flex items-center gap-1 px-2 py-1 rounded-xl bg-slate-950/70 border border-white/10 text-[11px]">
                      <span className="text-slate-400">采集</span>
                      {[15, 20, 30].map((n) => (
                        <button
                          key={n}
                          disabled={isTrackingActive}
                          onClick={() => setTrackTargetCount(n)}
                          className={`px-1.5 py-0.5 rounded font-mono transition-colors ${
                            trackTargetCount === n
                              ? 'bg-emerald-500/30 text-emerald-200 font-bold'
                              : 'text-slate-400 hover:text-white'
                          }`}
                        >
                          {n}张
                        </button>
                      ))}
                    </div>

                    {trackEngine === 'sot' && (
                      <button
                        onClick={() => setUseYoloSnap((v) => !v)}
                        disabled={isTrackingActive}
                        title="每 6 帧用 YOLO26 自动吸附校准跟踪框，防止长时间移动漂移"
                        className={`px-2.5 py-1.5 rounded-xl text-[11px] font-medium border transition-all ${
                          useYoloSnap
                            ? 'bg-cyan-500/20 border-cyan-400/45 text-cyan-200'
                            : 'bg-slate-900 border-white/10 text-slate-400'
                        }`}
                      >
                        ⚡ YOLO吸附: {useYoloSnap ? '开' : '关'}
                      </button>
                    )}
                  </>
                )}
              </div>

              <div className="flex items-center gap-2">
                {!liveTrackMode ? (
                  <>
                    <button
                      onClick={() => handleSaveSample(true)}
                      disabled={saving || !snapshot}
                      title="画面不含目标物体或存在易误报干扰物时，存为纯背景负样本（空标签）"
                      className="flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-rose-500/15 hover:bg-rose-500/25 disabled:opacity-40 border border-rose-500/35 text-rose-300 font-medium text-xs transition-all"
                    >
                      <Ban className="w-3.5 h-3.5" />
                      <span>存为背景负样本</span>
                    </button>
                    <button
                      onClick={() => handleSaveSample(false)}
                      disabled={saving || boxes.length === 0}
                      className="flex items-center gap-1.5 px-4 py-1.5 rounded-xl bg-emerald-500 hover:bg-emerald-400 disabled:opacity-40 text-slate-950 font-semibold text-xs shadow-lg shadow-emerald-500/20 transition-all"
                    >
                      <Save className="w-3.5 h-3.5" />
                      <span>{saving ? '保存中...' : '保存样本到训练集'}</span>
                    </button>
                  </>
                ) : isTrackingActive ? (
                  <button
                    onClick={() => void stopLiveTracking()}
                    className="flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl bg-rose-500/25 hover:bg-rose-500/40 border border-rose-400/60 text-rose-100 font-semibold text-xs transition-all"
                  >
                    <Square className="w-3.5 h-3.5 fill-current" />
                    <span>停止跟踪 ({trackCollected}/{trackTargetCount})</span>
                  </button>
                ) : (
                  <button
                    onClick={() => {
                      if (liveTrackBoxRef.current) {
                        void startLiveTrackingWithBox(liveTrackBoxRef.current);
                      } else {
                        showToast('err', '请先在实时画面中拖拽框选 1 次目标物体');
                      }
                    }}
                    className="flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-semibold text-xs shadow-lg shadow-emerald-500/20 transition-all"
                  >
                    <Crosshair className="w-3.5 h-3.5" />
                    <span>框选即启动自动跟踪</span>
                  </button>
                )}
              </div>
            </div>

            {/* Interactive Annotation Canvas (Static Snapshot OR Live Auto-Tracking Canvas) */}
            <div className="flex-1 relative rounded-xl overflow-hidden bg-slate-950 border border-white/10 flex items-center justify-center min-h-0">
              {liveTrackMode ? (
                <>
                  <canvas
                    ref={liveCanvasRef}
                    onMouseDown={handleLiveMouseDown}
                    onMouseMove={handleLiveMouseMove}
                    onMouseUp={handleLiveMouseUp}
                    onMouseLeave={handleLiveMouseUp}
                    className="max-w-full max-h-full object-contain cursor-crosshair"
                  />
                  {isTrackingActive && (
                    <div className="absolute top-3 left-3 flex items-center gap-2 px-3 py-1 rounded-full bg-slate-950/85 backdrop-blur-md border border-emerald-400/50 text-xs font-mono text-emerald-200 pointer-events-none">
                      <span className="w-2 h-2 rounded-full bg-emerald-400 animate-ping" />
                      <span>
                        {trackEngine === 'sot'
                          ? `SOT ${trackCollected}/${trackTargetCount}${trackSnapped ? ' · ⚡YOLO吸附' : ''}`
                          : `${trackEngine.toUpperCase()} #${lockedMotId} · ${trackCollected}/${trackTargetCount}`}
                      </span>
                    </div>
                  )}
                  <div className="absolute bottom-2.5 left-3 px-2.5 py-1 rounded-lg bg-slate-950/80 backdrop-blur-md border border-white/10 text-[11px] text-slate-200 pointer-events-none">
                    {trackStatusText ||
                      (trackEngine === 'sot'
                        ? '先在下方选好类别，再用鼠标拖拽框住全新目标 1 次，松手即启动 BGR+HSV 视觉跟踪自动标注'
                        : `先在下方选好目标类别，然后直接点击画面中的蓝色检测框即可锁定 #ID（${trackEngine.toUpperCase()} 零漂移自动标注）`)}
                  </div>
                </>
              ) : snapshot ? (
                <>
                  <canvas
                    ref={canvasRef}
                    onMouseDown={handleMouseDown}
                    onMouseMove={handleMouseMove}
                    onMouseUp={handleMouseUp}
                    onMouseLeave={handleMouseUp}
                    className="max-w-full max-h-full object-contain cursor-crosshair"
                  />
                  <div className="absolute bottom-2.5 left-3 px-2.5 py-1 rounded-lg bg-slate-950/75 backdrop-blur-md border border-white/10 text-[11px] text-slate-300 pointer-events-none">
                    左键拖拽画框 · 点击已有框修改类别 · 按 Delete 删除选中框
                  </div>
                </>
              ) : (
                <div className="text-xs text-slate-500">点击上方「重新抓拍」或切换「自动跟踪标注」开始标定</div>
              )}
            </div>

            {/* Quick Class Label Bar */}
            <div className="p-2.5 rounded-xl bg-slate-950/60 border border-white/5 space-y-2">
              <div className="flex items-center justify-between gap-2 flex-wrap">
                <div className="flex items-center gap-2">
                  <span className="text-[11px] text-slate-400">
                    当前类别：
                    <strong className="text-emerald-400 ml-1">{activeClass}</strong>
                  </span>
                  <button
                    onClick={toggleSelectedBoxNegative}
                    title="将选中框标为「非此类别」难负样本（红虚线框），训练时强力抑制该物体被误判"
                    className={`flex items-center gap-1 px-2.5 py-1 rounded-lg text-[11px] font-semibold border transition-all ${
                      (selectedBoxId
                        ? boxes.find((b) => b.id === selectedBoxId)?.isNegative
                        : drawAsNegative)
                        ? 'bg-rose-500/25 border-rose-500/60 text-rose-200 shadow-sm shadow-rose-500/20'
                        : 'bg-slate-900 border-rose-500/30 text-rose-300 hover:bg-rose-500/15'
                    }`}
                  >
                    <Ban className="w-3 h-3" />
                    <span>
                      {selectedBoxId
                        ? boxes.find((b) => b.id === selectedBoxId)?.isNegative
                          ? '已标为负样本 (点击恢复正样本)'
                          : '标为负样本 (非此类)'
                        : drawAsNegative
                        ? '画框模式: 负样本 (非此类)'
                        : '切换画负样本框'}
                    </span>
                  </button>
                </div>
                <div className="flex items-center gap-1.5">
                  <input
                    type="text"
                    value={customClassInput}
                    onChange={(e) => setCustomClassInput(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' && customClassInput.trim()) {
                        applyClassToSelected(customClassInput);
                        setCustomClassInput('');
                      }
                    }}
                    placeholder="输入自定义类别 (如 耳机 / pen)"
                    className="px-2.5 py-1 rounded-lg bg-slate-900 border border-slate-700 text-xs text-white placeholder:text-slate-500 outline-none focus:border-emerald-500 w-48"
                  />
                  <button
                    onClick={() => {
                      if (customClassInput.trim()) {
                        applyClassToSelected(customClassInput);
                        setCustomClassInput('');
                      }
                    }}
                    className="px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs text-white transition-colors"
                  >
                    应用
                  </button>
                </div>
              </div>

              <div className="flex flex-wrap gap-1.5">
                {(datasetClasses.length > 0 ? datasetClasses : PRESET_LABELS.map((p) => p.en)).map(
                  (cls) => {
                    const preset = PRESET_LABELS.find((p) => p.en === cls);
                    const active = activeClass === cls;
                    return (
                      <button
                        key={cls}
                        onClick={() => applyClassToSelected(cls)}
                        className={`px-2.5 py-1 rounded-lg text-[11px] border transition-all ${
                          active
                            ? 'bg-emerald-500/20 border-emerald-500/50 text-emerald-300 font-semibold'
                            : 'bg-slate-900/80 border-white/10 text-slate-200 hover:border-white/25'
                        }`}
                      >
                        {preset ? (
                          <>
                            {preset.cn} <span className="text-slate-400 font-mono">({preset.en})</span>
                          </>
                        ) : (
                          <span className="font-mono">{cls}</span>
                        )}
                      </button>
                    );
                  }
                )}
              </div>
            </div>
          </div>

          {/* Right Sidebar: Backend Status, Samples & Fine-tuning */}
          <div className="w-[330px] border-l border-white/10 bg-slate-950/40 p-4 flex flex-col gap-3.5 overflow-y-auto no-scrollbar">
            {/* Server Health Card */}
            <div className="p-3 rounded-xl bg-slate-900/80 border border-white/5 space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-white flex items-center gap-1.5">
                  <span
                    className={`w-2 h-2 rounded-full ${
                      serverOnline ? 'bg-emerald-400 animate-pulse' : 'bg-rose-400'
                    }`}
                  />
                  本地微调服务 (127.0.0.1:8765)
                </span>
                <button
                  onClick={refreshBackend}
                  title="刷新连接状态"
                  className="p-1 rounded hover:bg-white/10 text-slate-400 hover:text-white"
                >
                  <RefreshCw className="w-3.5 h-3.5" />
                </button>
              </div>
              {!serverOnline ? (
                <div className="text-[11px] text-amber-300/90 bg-amber-500/10 border border-amber-500/25 rounded-lg p-2 space-y-1">
                  <div className="flex items-center gap-1 font-semibold">
                    <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
                    服务未连接
                  </div>
                  <div className="text-slate-300">请在项目目录另开终端运行：</div>
                  <code className="block px-2 py-1 rounded bg-slate-950 text-emerald-300 font-mono text-[11px] select-all">
                    npm run trainer
                  </code>
                </div>
              ) : (
                <div className="text-[11px] text-slate-400">
                  正样本 <strong className="text-emerald-400">{samples.filter((s) => !s.isNegativeSample).length}</strong> ·{' '}
                  负样本 <strong className="text-rose-400">{samples.filter((s) => s.isNegativeSample).length}</strong> ·{' '}
                  <strong className="text-white">{datasetClasses.length}</strong> 类
                </div>
              )}
            </div>

            {/* Dataset Gallery */}
            <div className="p-3 rounded-xl bg-slate-900/80 border border-white/5 space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-white flex items-center gap-1.5">
                  <Layers className="w-3.5 h-3.5 text-sky-400" />
                  本地标注样本库
                </span>
                <span className="text-[10px] text-slate-400">
                  {selectedFilterClass
                    ? `筛选 ${filteredSamples.length}/${samples.length} 张`
                    : '点击类别筛选 · 点击图片放大'}
                </span>
              </div>

              {(datasetClasses.length > 0 || samples.some((s) => s.isNegativeSample)) && (
                <div className="flex flex-wrap gap-1">
                  <button
                    onClick={() => setSelectedFilterClass(null)}
                    className={`px-1.5 py-0.5 rounded text-[10px] border transition-all ${
                      selectedFilterClass === null
                        ? 'bg-emerald-500/25 border-emerald-400/60 text-emerald-200 font-semibold'
                        : 'bg-slate-800/80 border-white/10 text-slate-300 hover:border-white/25'
                    }`}
                  >
                    全部 ({samples.length})
                  </button>

                  {samples.some((s) => s.isNegativeSample) && (
                    <button
                      onClick={() =>
                        setSelectedFilterClass((prev) =>
                          prev === '__negative__' ? null : '__negative__'
                        )
                      }
                      className={`px-1.5 py-0.5 rounded text-[10px] border transition-all ${
                        selectedFilterClass === '__negative__'
                          ? 'bg-rose-500/25 border-rose-400/60 text-rose-200 font-semibold'
                          : 'bg-rose-500/10 border-rose-500/25 text-rose-300 hover:border-rose-400/50'
                      }`}
                    >
                      负样本 ({samples.filter((s) => s.isNegativeSample).length})
                    </button>
                  )}

                  {datasetClasses.map((c) => {
                    const cnt = samples.filter((s) => s.boxes.some((b) => b.className === c)).length;
                    const active = selectedFilterClass === c;
                    return (
                      <div
                        key={c}
                        className={`inline-flex items-center rounded border text-[10px] font-mono transition-all ${
                          active
                            ? 'bg-sky-500/30 border-sky-400/70 text-white font-semibold'
                            : 'bg-sky-500/15 border-sky-500/30 text-sky-300 hover:border-sky-400/60'
                        }`}
                      >
                        <button
                          onClick={() => setSelectedFilterClass((prev) => (prev === c ? null : c))}
                          title={`点击筛选「${c}」样本`}
                          className="px-1.5 py-0.5 cursor-pointer"
                        >
                          {c} ({cnt})
                        </button>
                        <button
                          onClick={(e) => {
                            e.stopPropagation();
                            handleDeleteClass(c);
                          }}
                          title={pendingDeleteClass === c ? `再次点击确认删除「${c}」` : `删除类别「${c}」`}
                          className={`pr-1 pl-0.5 py-0.5 transition-colors ${
                            pendingDeleteClass === c
                              ? 'bg-rose-600 text-white font-semibold rounded-r px-1'
                              : 'text-sky-300/70 hover:text-rose-300'
                          }`}
                        >
                          {pendingDeleteClass === c ? '删?' : <X className="w-2.5 h-2.5" />}
                        </button>
                      </div>
                    );
                  })}
                </div>
              )}

              {filteredSamples.length === 0 ? (
                <div className="text-[11px] text-slate-500 py-4 text-center">
                  {samples.length === 0
                    ? '暂无样本，在左侧框选物体后点击「保存样本」'
                    : '该类别下暂无样本图片'}
                </div>
              ) : (
                <div className="grid grid-cols-3 gap-1.5 max-h-44 overflow-y-auto no-scrollbar">
                  {filteredSamples.map((s) => (
                    <div
                      key={s.id}
                      onClick={() => {
                        setPreviewSample(s);
                        setPreviewZoomed(false);
                      }}
                      title="点击放大查看样本与标注框"
                      className="relative group rounded-lg overflow-hidden border border-white/10 hover:border-sky-400/60 aspect-video bg-slate-950 cursor-zoom-in transition-colors"
                    >
                      <img
                        src={s.imageUrl}
                        alt={s.id}
                        className="w-full h-full object-cover"
                      />
                      <div className="absolute inset-0 bg-black/0 group-hover:bg-black/25 transition-colors flex items-center justify-center pointer-events-none">
                        <ZoomIn className="w-4 h-4 text-white opacity-0 group-hover:opacity-90 drop-shadow transition-opacity" />
                      </div>
                      <span
                        className={`absolute bottom-0.5 left-0.5 px-1 rounded bg-slate-950/85 text-[9px] font-mono ${
                          s.isNegativeSample ? 'text-rose-400' : 'text-emerald-300'
                        }`}
                      >
                        {s.isNegativeSample ? '负样本' : `${s.positiveCount ?? s.boxes.length}正`}
                      </span>
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          handleDeleteSample(s.id);
                        }}
                        title="删除样本"
                        className="absolute top-0.5 right-0.5 p-0.5 rounded bg-rose-600/90 text-white opacity-0 group-hover:opacity-100 transition-opacity"
                      >
                        <X className="w-3 h-3" />
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </div>

            {/* Fine-Tuning Controls */}
            <div className="p-3 rounded-xl bg-slate-900/80 border border-white/5 space-y-3">
              <div className="flex items-center justify-between">
                <div className="text-xs font-semibold text-white">YOLO26n 本地微调</div>
                <span className="text-[10px] font-mono text-slate-400">
                  新增 <strong className="text-emerald-400">{newSampleCount}</strong> · 已训{' '}
                  <strong className="text-slate-200">{trainedSampleCount}</strong>
                </span>
              </div>

              {/* Incremental vs Full Training Mode Selector */}
              <div className="grid grid-cols-2 gap-1.5 text-[11px]">
                <button
                  onClick={() => {
                    setTrainMode('incremental');
                    setEpochs(8);
                  }}
                  disabled={isTrainingBusy}
                  title="仅训练新增样本 + 少量旧样本回放，从上次权重继续增量微调，耗时恒定且极快"
                  className={`py-1.5 px-2 rounded-lg border font-semibold transition-all ${
                    trainMode === 'incremental'
                      ? 'bg-emerald-500/20 border-emerald-500/50 text-emerald-300'
                      : 'bg-slate-950 border-white/5 text-slate-400 hover:text-white'
                  }`}
                >
                  ⚡ 增量微调{canIncremental ? ' (极速)' : ''}
                </button>
                <button
                  onClick={() => {
                    setTrainMode('full');
                    setEpochs(20);
                  }}
                  disabled={isTrainingBusy}
                  title="使用样本库中全部图片从官方基座模型重新全量微调"
                  className={`py-1.5 px-2 rounded-lg border font-semibold transition-all ${
                    trainMode === 'full'
                      ? 'bg-sky-500/20 border-sky-500/50 text-sky-300'
                      : 'bg-slate-950 border-white/5 text-slate-400 hover:text-white'
                  }`}
                >
                  🔄 全量微调
                </button>
              </div>

              <div className="flex items-center justify-between text-xs">
                <span className="text-slate-400">训练轮数 (Epochs)</span>
                <div className="flex items-center gap-1 p-0.5 rounded-lg bg-slate-950 border border-slate-800">
                  {(trainMode === 'incremental' ? [5, 8, 12] : [15, 25, 40]).map((ep) => (
                    <button
                      key={ep}
                      onClick={() => setEpochs(ep)}
                      disabled={isTrainingBusy}
                      className={`px-2 py-0.5 rounded text-[11px] transition-all ${
                        epochs === ep
                          ? 'bg-emerald-600 text-white font-semibold'
                          : 'text-slate-400 hover:text-white'
                      }`}
                    >
                      {ep}
                    </button>
                  ))}
                </div>
              </div>

              <label className="flex items-center justify-between text-xs cursor-pointer">
                <span className="text-slate-400">冻结骨干层 (freeze=10 提速)</span>
                <input
                  type="checkbox"
                  checked={freezeBackbone}
                  onChange={(e) => setFreezeBackbone(e.target.checked)}
                  disabled={isTrainingBusy}
                  className="accent-emerald-500"
                />
              </label>

              <label
                className="flex items-center justify-between text-xs cursor-pointer"
                title="训练前用官方 YOLO26 教师模型自动补全背景已有物体伪标签，防止微调新类后遗忘原有常见物体"
              >
                <span className="text-slate-300">伪标签防遗忘回放 (保留旧类)</span>
                <input
                  type="checkbox"
                  checked={antiForgetting}
                  onChange={(e) => setAntiForgetting(e.target.checked)}
                  disabled={isTrainingBusy}
                  className="accent-emerald-500"
                />
              </label>

              <button
                onClick={handleStartTraining}
                disabled={!serverOnline || samples.length < 2 || isTrainingBusy}
                className="w-full flex items-center justify-center gap-1.5 py-2 rounded-xl bg-gradient-to-r from-emerald-500 to-teal-500 hover:from-emerald-400 hover:to-teal-400 disabled:opacity-40 text-slate-950 font-bold text-xs shadow-lg shadow-emerald-500/20 transition-all"
              >
                <Play className="w-3.5 h-3.5 fill-current" />
                <span>
                  {isTrainingBusy
                    ? `微调进行中 (${trainStatus.progress}%)`
                    : '开始微调 YOLO26n 并导出 ONNX'}
                </span>
              </button>

              {/* Progress Bar */}
              {(isTrainingBusy || trainStatus.status === 'done' || trainStatus.status === 'error') && (
                <div className="space-y-1.5">
                  <div className="w-full h-1.5 rounded-full bg-slate-800 overflow-hidden">
                    <div
                      className={`h-full transition-all duration-300 ${
                        trainStatus.status === 'error' ? 'bg-rose-500' : 'bg-emerald-400'
                      }`}
                      style={{ width: `${trainStatus.progress}%` }}
                    />
                  </div>
                  <div className="text-[11px] text-slate-300 flex items-start gap-1">
                    {trainStatus.status === 'done' && (
                      <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0 mt-0.5" />
                    )}
                    <span>{trainStatus.message}</span>
                  </div>
                </div>
              )}

              {/* Hot Reload / Restore Buttons */}
              {hasCustomModel && (
                <div className="pt-2 border-t border-white/5 flex flex-col gap-1.5">
                  <button
                    onClick={handleManualHotReload}
                    disabled={reloading}
                    className="w-full py-1.5 rounded-lg bg-sky-500/20 hover:bg-sky-500/30 border border-sky-500/40 text-sky-300 text-xs font-semibold transition-all"
                  >
                    {reloading ? '正在热加载 ONNX...' : '⚡ 立即热加载微调版 YOLO26n'}
                  </button>
                  {isUsingCustomModel && (
                    <button
                      onClick={async () => {
                        await onRestoreOfficial();
                        showToast('ok', '已恢复官方预训练 YOLO26n');
                      }}
                      className="w-full py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 text-xs flex items-center justify-center gap-1 transition-all"
                    >
                      <RotateCcw className="w-3 h-3" />
                      <span>恢复官方 YOLO26n</span>
                    </button>
                  )}
                </div>
              )}
            </div>

            {/* 1-Click Standard Dataset Export Card (YOLO / COCO / CVAT XML) */}
            <div className="p-3 rounded-xl bg-slate-900/80 border border-white/5 space-y-2">
              <div className="text-xs font-semibold text-white flex items-center gap-1.5">
                <Download className="w-3.5 h-3.5 text-sky-400" />
                <span>一键导出标准数据集 (ZIP)</span>
              </div>
              <div className="grid grid-cols-3 gap-1.5">
                {(['yolo', 'coco', 'cvat'] as const).map((fmt) => (
                  <button
                    key={fmt}
                    disabled={!serverOnline || samples.length === 0}
                    onClick={() => {
                      const url = `${TRAINER_API}/api/export?format=${fmt}&t=${Date.now()}`;
                      const a = document.createElement('a');
                      a.href = url;
                      a.download = `mediapipe_dataset_${fmt}.zip`;
                      document.body.appendChild(a);
                      a.click();
                      document.body.removeChild(a);
                      showToast('ok', `正在导出 ${fmt.toUpperCase()} 标准数据集压缩包...`);
                    }}
                    className="py-1.5 rounded-lg bg-slate-950 hover:bg-sky-500/20 disabled:opacity-40 border border-white/10 hover:border-sky-500/40 text-[11px] font-mono font-semibold text-slate-200 hover:text-sky-300 transition-all"
                  >
                    {fmt === 'cvat' ? 'CVAT XML' : fmt.toUpperCase()}
                  </button>
                ))}
              </div>
              <div className="text-[10px] text-slate-500">
                可直接导入 CVAT、Roboflow、Ultralytics 与 RF-DETR 训练
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Enlarged Sample Image Lightbox with Annotated Bounding Boxes Overlay */}
      {previewSample && (
        <div
          onClick={() => {
            setPreviewSample(null);
            setPreviewZoomed(false);
          }}
          className="fixed inset-0 z-[60] flex items-center justify-center bg-slate-950/88 backdrop-blur-lg p-6"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="w-full max-w-4xl max-h-[90vh] rounded-2xl bg-slate-900/95 border border-white/15 shadow-[0_24px_80px_rgba(0,0,0,0.85)] flex flex-col overflow-hidden"
          >
            {/* Lightbox Header */}
            <div className="flex items-center justify-between px-4 py-2.5 border-b border-white/10 bg-white/[0.03]">
              <div className="flex items-center gap-2 flex-wrap">
                <span className="text-xs font-mono font-semibold text-white">{previewSample.id}</span>
                {previewSample.isNegativeSample ? (
                  <span className="px-2 py-0.5 rounded bg-rose-500/20 border border-rose-500/40 text-rose-300 text-[10px] font-semibold">
                    纯背景负样本
                  </span>
                ) : (
                  previewSample.boxes.map((b, idx) => (
                    <span
                      key={`${b.className}_${idx}`}
                      className={`px-2 py-0.5 rounded text-[10px] font-mono border ${
                        b.isNegative
                          ? 'bg-rose-500/20 border-rose-500/40 text-rose-300'
                          : 'bg-emerald-500/20 border-emerald-500/40 text-emerald-300'
                      }`}
                    >
                      {b.isNegative ? `🚫 非 ${b.className}` : b.className}
                    </span>
                  ))
                )}
              </div>

              <div className="flex items-center gap-1.5">
                <button
                  onClick={() => setPreviewZoomed((z) => !z)}
                  className="flex items-center gap-1 px-2.5 py-1 rounded-lg bg-white/10 hover:bg-white/20 text-xs text-slate-100 transition-colors"
                >
                  {previewZoomed ? <ZoomOut className="w-3.5 h-3.5" /> : <ZoomIn className="w-3.5 h-3.5" />}
                  <span>{previewZoomed ? '还原适配' : '放大细节'}</span>
                </button>
                <button
                  onClick={() => handleDeleteSample(previewSample.id)}
                  className="flex items-center gap-1 px-2.5 py-1 rounded-lg bg-rose-500/20 hover:bg-rose-500/35 border border-rose-500/40 text-xs text-rose-200 transition-colors"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                  <span>删除样本</span>
                </button>
                <button
                  onClick={() => {
                    setPreviewSample(null);
                    setPreviewZoomed(false);
                  }}
                  className="p-1.5 rounded-lg hover:bg-white/10 text-slate-300 hover:text-white transition-colors"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>
            </div>

            {/* Lightbox Image + Bounding Boxes */}
            <div className="flex-1 overflow-auto p-4 flex items-center justify-center bg-slate-950/90 min-h-0">
              <div
                onClick={() => setPreviewZoomed((z) => !z)}
                className={`relative inline-block transition-all duration-200 ${
                  previewZoomed ? 'w-[160%] max-w-none cursor-zoom-out' : 'max-w-full cursor-zoom-in'
                }`}
              >
                <img
                  src={previewSample.imageUrl}
                  alt={previewSample.id}
                  className={`block rounded-lg border border-white/10 ${
                    previewZoomed ? 'w-full h-auto' : 'max-h-[72vh] w-auto object-contain'
                  }`}
                />
                {previewSample.boxes.map((b, idx) => (
                  <div
                    key={`ov_${idx}`}
                    style={{
                      left: `${b.x * 100}%`,
                      top: `${b.y * 100}%`,
                      width: `${b.width * 100}%`,
                      height: `${b.height * 100}%`,
                    }}
                    className={`absolute pointer-events-none ${
                      b.isNegative
                        ? 'border-2 border-dashed border-rose-400 bg-rose-500/15'
                        : 'border-2 border-emerald-400 bg-emerald-500/10'
                    }`}
                  >
                    <span
                      className={`absolute -top-5 left-0 px-1.5 py-0.5 rounded text-[10px] font-mono font-semibold text-white whitespace-nowrap ${
                        b.isNegative ? 'bg-rose-600' : 'bg-emerald-600'
                      }`}
                    >
                      {b.isNegative ? `🚫 非 ${b.className}` : b.className}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
