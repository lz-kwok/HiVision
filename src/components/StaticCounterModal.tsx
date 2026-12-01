import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Camera,
  CheckCircle2,
  Clipboard,
  Crosshair,
  Download,
  FileJson,
  ImagePlus,
  Loader2,
  MinusSquare,
  PlusSquare,
  RotateCcw,
  Sparkles,
  Trash2,
  Upload,
  X,
  Zap,
} from 'lucide-react';

export interface NormBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface StaticMatchCandidate extends NormBox {
  id: string;
  score: number;
  source: string;
  isExemplar: boolean;
  polygon?: [number, number][];
}

interface StaticCounterModalProps {
  open: boolean;
  onClose: () => void;
  onCaptureCameraFrame: () => string | null;
  trainerUrl?: string;
  onImportedToDataset?: (className: string, count: number) => void;
  onModelHotReload?: (modelUrl: string, classes: string[]) => Promise<void> | void;
}

type DrawMode = 'positive' | 'negative';

export const StaticCounterModal: React.FC<StaticCounterModalProps> = ({
  open,
  onClose,
  onCaptureCameraFrame,
  trainerUrl = 'http://127.0.0.1:8765',
  onImportedToDataset,
  onModelHotReload,
}) => {
  const [imageBase64, setImageBase64] = useState<string | null>(null);
  const [imageDims, setImageDims] = useState<{ w: number; h: number }>({ w: 0, h: 0 });
  const [drawMode, setDrawMode] = useState<DrawMode>('positive');
  const [positiveBoxes, setPositiveBoxes] = useState<NormBox[]>([]);
  const [negativeBoxes, setNegativeBoxes] = useState<NormBox[]>([]);
  const [candidates, setCandidates] = useState<StaticMatchCandidate[]>([]);
  const [exemplarPolygons, setExemplarPolygons] = useState<[number, number][][]>([]);
  const [threshold, setThreshold] = useState<number>(0.68);
  const [highPrecision, setHighPrecision] = useState<boolean>(true);
  const [showMasks, setShowMasks] = useState<boolean>(true);
  const [isMatching, setIsMatching] = useState<boolean>(false);
  const [matchStats, setMatchStats] = useState<{ prepareMs: number; matchMs: number; proposals: number } | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [importClassName, setImportClassName] = useState<string>('target_item');
  const [isImporting, setIsImporting] = useState<boolean>(false);
  const [isDistilling, setIsDistilling] = useState<boolean>(false);
  const [distillProgress, setDistillProgress] = useState<number>(0);
  const [showCenterDots, setShowCenterDots] = useState<boolean>(true);

  const [dragStart, setDragStart] = useState<{ x: number; y: number } | null>(null);
  const [dragCurrent, setDragCurrent] = useState<{ x: number; y: number } | null>(null);

  const stageRef = useRef<HTMLDivElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const filteredMatches = useMemo(
    () => candidates.filter((c) => c.score >= threshold),
    [candidates, threshold]
  );

  const runMatch = useCallback(
    async (img: string, pos: NormBox[], neg: NormBox[], hpOverride?: boolean) => {
      if (!img || pos.length === 0) {
        setCandidates([]);
        return;
      }
      setIsMatching(true);
      setErrorMsg(null);
      try {
        const resp = await fetch(`${trainerUrl}/api/static/match`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            imageBase64: img,
            positiveBoxes: pos,
            negativeBoxes: neg,
            minScoreFloor: 0.35,
            highPrecision: hpOverride ?? highPrecision,
          }),
        });
        const data = await resp.json();
        if (!resp.ok || !data.ok) {
          throw new Error(data.error || `HTTP ${resp.status}`);
        }
        setCandidates(data.candidates || []);
        setExemplarPolygons(data.exemplarPolygons || []);
        setMatchStats({
          prepareMs: data.prepareMs ?? 0,
          matchMs: data.matchMs ?? 0,
          proposals: data.proposalCount ?? 0,
        });
      } catch (err: any) {
        setErrorMsg(err?.message || '视觉特征匹配失败，请确认本地 Trainer 服务已启动');
      } finally {
        setIsMatching(false);
      }
    },
    [trainerUrl, highPrecision]
  );

  const loadImageDataUrl = useCallback((dataUrl: string) => {
    const img = new Image();
    img.onload = () => {
      setImageDims({ w: img.naturalWidth, h: img.naturalHeight });
      setImageBase64(dataUrl);
      setPositiveBoxes([]);
      setNegativeBoxes([]);
      setCandidates([]);
      setExemplarPolygons([]);
      setMatchStats(null);
      setErrorMsg(null);
      setStatusMsg('图片已加载，请在画面中框选 1 个目标物体以开始识别与计数');
    };
    img.src = dataUrl;
  }, []);

  const handleFileSelected = useCallback(
    (file: File | null) => {
      if (!file || !file.type.startsWith('image/')) return;
      const reader = new FileReader();
      reader.onload = () => {
        if (typeof reader.result === 'string') {
          loadImageDataUrl(reader.result);
        }
      };
      reader.readAsDataURL(file);
    },
    [loadImageDataUrl]
  );

  // Global Ctrl+V clipboard image paste while modal is open
  useEffect(() => {
    if (!open) return;
    const onPaste = (e: ClipboardEvent) => {
      const items = e.clipboardData?.items;
      if (!items) return;
      for (const item of items) {
        if (item.type.startsWith('image/')) {
          const blob = item.getAsFile();
          if (blob) {
            e.preventDefault();
            handleFileSelected(blob);
            break;
          }
        }
      }
    };
    window.addEventListener('paste', onPaste);
    return () => window.removeEventListener('paste', onPaste);
  }, [open, handleFileSelected]);

  const handlePasteButton = useCallback(async () => {
    try {
      if (!navigator.clipboard?.read) {
        setStatusMsg('请直接使用 Ctrl+V 粘贴剪贴板截图');
        return;
      }
      const items = await navigator.clipboard.read();
      for (const item of items) {
        const imgType = item.types.find((t) => t.startsWith('image/'));
        if (imgType) {
          const blob = await item.getType(imgType);
          handleFileSelected(new File([blob], 'clipboard.png', { type: imgType }));
          return;
        }
      }
      setErrorMsg('剪贴板中未检测到图片');
    } catch {
      setStatusMsg('请按 Ctrl+V 直接粘贴截图');
    }
  }, [handleFileSelected]);

  const handleCaptureCamera = useCallback(() => {
    const snap = onCaptureCameraFrame();
    if (!snap) {
      setErrorMsg('当前无法抓取摄像头画面，请确认摄像头已开启');
      return;
    }
    loadImageDataUrl(snap);
  }, [onCaptureCameraFrame, loadImageDataUrl]);

  const getNormalizedCoords = (clientX: number, clientY: number) => {
    const rect = stageRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0 || rect.height <= 0) return { x: 0, y: 0 };
    return {
      x: Math.max(0, Math.min(1, (clientX - rect.left) / rect.width)),
      y: Math.max(0, Math.min(1, (clientY - rect.top) / rect.height)),
    };
  };

  const handleMouseDown = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!imageBase64 || isMatching || e.button !== 0) return;
    // Ignore clicks on candidate action buttons
    if ((e.target as HTMLElement).closest('button[data-cand-action="true"]')) return;
    const pt = getNormalizedCoords(e.clientX, e.clientY);
    setDragStart(pt);
    setDragCurrent(pt);
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!dragStart) return;
    setDragCurrent(getNormalizedCoords(e.clientX, e.clientY));
  };

  const handleMouseUp = () => {
    if (!dragStart || !dragCurrent || !imageBase64) {
      setDragStart(null);
      setDragCurrent(null);
      return;
    }
    const x = Math.min(dragStart.x, dragCurrent.x);
    const y = Math.min(dragStart.y, dragCurrent.y);
    const width = Math.abs(dragCurrent.x - dragStart.x);
    const height = Math.abs(dragCurrent.y - dragStart.y);

    setDragStart(null);
    setDragCurrent(null);

    if (width < 0.012 || height < 0.012) return;

    const newBox: NormBox = { x, y, width, height };
    if (drawMode === 'positive') {
      const nextPos = [...positiveBoxes, newBox];
      setPositiveBoxes(nextPos);
      setStatusMsg(null);
      void runMatch(imageBase64, nextPos, negativeBoxes);
    } else {
      const nextNeg = [...negativeBoxes, newBox];
      setNegativeBoxes(nextNeg);
      if (positiveBoxes.length > 0) {
        void runMatch(imageBase64, positiveBoxes, nextNeg);
      }
    }
  };

  const handleExcludeCandidate = useCallback(
    (cand: StaticMatchCandidate) => {
      if (!imageBase64 || isMatching) return;
      const negBox: NormBox = {
        x: cand.x,
        y: cand.y,
        width: cand.width,
        height: cand.height,
      };
      const nextNeg = [...negativeBoxes, negBox];
      setNegativeBoxes(nextNeg);
      void runMatch(imageBase64, positiveBoxes, nextNeg);
    },
    [imageBase64, isMatching, negativeBoxes, positiveBoxes, runMatch]
  );

  const handleResetBoxes = () => {
    setPositiveBoxes([]);
    setNegativeBoxes([]);
    setCandidates([]);
    setExemplarPolygons([]);
    setMatchStats(null);
    setErrorMsg(null);
    setStatusMsg('已清空选框，请重新框选目标');
  };

  const handleExportAnnotatedImage = () => {
    if (!imageBase64) return;
    const img = new Image();
    img.onload = () => {
      const canvas = document.createElement('canvas');
      canvas.width = img.naturalWidth;
      canvas.height = img.naturalHeight;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.drawImage(img, 0, 0);

      const lineW = Math.max(2, Math.round(canvas.width / 400));
      const fontSize = Math.max(14, Math.round(canvas.width / 55));
      ctx.font = `bold ${fontSize}px sans-serif`;

      filteredMatches.forEach((m, idx) => {
        if (showMasks && m.polygon && m.polygon.length >= 3) {
          ctx.beginPath();
          m.polygon.forEach(([px, py], pi) => {
            if (pi === 0) ctx.moveTo(px * canvas.width, py * canvas.height);
            else ctx.lineTo(px * canvas.width, py * canvas.height);
          });
          ctx.closePath();
          ctx.fillStyle = 'rgba(16, 185, 129, 0.28)';
          ctx.fill();
          ctx.strokeStyle = '#34d399';
          ctx.lineWidth = Math.max(1.5, lineW * 0.8);
          ctx.stroke();
        }

        const bx = m.x * canvas.width;
        const by = m.y * canvas.height;
        const bw = m.width * canvas.width;
        const bh = m.height * canvas.height;
        ctx.strokeStyle = '#10b981';
        ctx.lineWidth = lineW;
        ctx.strokeRect(bx, by, bw, bh);

        const label = `#${idx + 1} ${(m.score * 100).toFixed(0)}%`;
        const tw = ctx.measureText(label).width + 10;
        const th = fontSize + 8;
        ctx.fillStyle = '#10b981';
        ctx.fillRect(bx, Math.max(0, by - th), tw, th);
        ctx.fillStyle = '#042f2e';
        ctx.fillText(label, bx + 5, Math.max(fontSize, by - 5));

        if (showCenterDots) {
          ctx.beginPath();
          ctx.arc(bx + bw / 2, by + bh / 2, Math.max(4, lineW * 1.8), 0, Math.PI * 2);
          ctx.fillStyle = '#facc15';
          ctx.fill();
        }
      });

      // Top-left count badge
      const badge = `EasyVision Count: ${filteredMatches.length}`;
      const bw = ctx.measureText(badge).width + 24;
      ctx.fillStyle = 'rgba(15, 23, 42, 0.85)';
      ctx.fillRect(16, 16, bw, fontSize + 18);
      ctx.fillStyle = '#34d399';
      ctx.fillText(badge, 28, 16 + fontSize + 4);

      const link = document.createElement('a');
      link.download = `easyvision-count-${filteredMatches.length}-${Date.now()}.png`;
      link.href = canvas.toDataURL('image/png');
      link.click();
    };
    img.src = imageBase64;
  };

  const handleExportJson = () => {
    const payload = {
      exportedAt: new Date().toISOString(),
      imageWidth: imageDims.w,
      imageHeight: imageDims.h,
      threshold,
      totalCount: filteredMatches.length,
      positiveExemplars: positiveBoxes,
      negativeExemplars: negativeBoxes,
      detections: filteredMatches.map((m, idx) => ({
        index: idx + 1,
        score: m.score,
        source: m.source,
        boxNormalized: { x: m.x, y: m.y, width: m.width, height: m.height },
      })),
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `easyvision-count-report-${Date.now()}.json`;
    link.click();
    URL.revokeObjectURL(url);
  };

  const handleImportToDataset = async () => {
    const cname = importClassName.trim();
    if (!imageBase64 || filteredMatches.length === 0 || !cname) return;
    setIsImporting(true);
    setErrorMsg(null);
    try {
      const resp = await fetch(`${trainerUrl}/api/samples`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          imageBase64,
          boxes: filteredMatches.map((m) => ({
            className: cname,
            x: m.x,
            y: m.y,
            width: m.width,
            height: m.height,
            isNegative: false,
          })),
        }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.error || `HTTP ${resp.status}`);
      }
      setStatusMsg(`已将 ${filteredMatches.length} 个「${cname}」标注框导入 EasyVision 微调样本集！`);
      onImportedToDataset?.(cname, filteredMatches.length);
    } catch (err: any) {
      setErrorMsg(err?.message || '导入样本集失败');
    } finally {
      setIsImporting(false);
    }
  };

  const handleSynthesizeAndDistill = async () => {
    const cname = importClassName.trim();
    if (!imageBase64 || filteredMatches.length === 0 || !cname) return;
    setIsDistilling(true);
    setDistillProgress(5);
    setErrorMsg(null);
    setStatusMsg('正在基于 SAM 2.1 分割掩码裂变合成 40 张多姿态样本...');
    try {
      const resp = await fetch(`${trainerUrl}/api/static/synthesize_distill`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          imageBase64,
          boxes: filteredMatches.map((m) => ({
            x: m.x,
            y: m.y,
            width: m.width,
            height: m.height,
            polygon: m.polygon || [],
          })),
          className: cname,
          synthCount: 40,
          autoTrain: true,
          epochs: 15,
        }),
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) {
        throw new Error(data.error || `HTTP ${resp.status}`);
      }

      onImportedToDataset?.(cname, data.synthesizedCount);
      if (!data.trainingStarted) {
        setStatusMsg(`已裂变合成 ${data.synthesizedCount} 张「${cname}」样本（后台已有训练任务运行中）`);
        setIsDistilling(false);
        return;
      }

      setStatusMsg(`已裂变合成 ${data.synthesizedCount} 张样本（${data.synthMs}ms），正在蒸馏 YOLO26n 端侧模型...`);

      // Poll /api/train/status until done or error
      const poll = async (): Promise<void> => {
        const stResp = await fetch(`${trainerUrl}/api/train/status`);
        const st = await stResp.json();
        if (typeof st.progress === 'number') {
          setDistillProgress(Math.max(5, Math.min(100, st.progress)));
        }
        if (st.status === 'training' || st.status === 'exporting') {
          setStatusMsg(st.message || '正在增量微调与导出 ONNX...');
          await new Promise((r) => setTimeout(r, 1500));
          return poll();
        }
        if (st.status === 'done') {
          setDistillProgress(100);
          if (onModelHotReload) {
            await onModelHotReload(`${trainerUrl}/api/custom-model`, st.classes || []);
            setStatusMsg(`✅ 蒸馏并热重载完成！主界面摄像头现已支持 60 FPS 实时识别「${cname}」`);
          } else {
            setStatusMsg(`✅ 「${cname}」YOLO26n 蒸馏微调完成！`);
          }
          return;
        }
        if (st.status === 'error') {
          throw new Error(st.error || st.message || '蒸馏训练失败');
        }
      };
      await poll();
    } catch (err: any) {
      setErrorMsg(err?.message || '掩码裂变蒸馏失败');
    } finally {
      setIsDistilling(false);
    }
  };

  if (!open) return null;

  const activeDragBox =
    dragStart && dragCurrent
      ? {
          x: Math.min(dragStart.x, dragCurrent.x),
          y: Math.min(dragStart.y, dragCurrent.y),
          width: Math.abs(dragCurrent.x - dragStart.x),
          height: Math.abs(dragCurrent.y - dragStart.y),
        }
      : null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 backdrop-blur-md p-4">
      <div className="relative flex flex-col w-full max-w-6xl h-[90vh] rounded-2xl border border-white/15 bg-slate-900/90 shadow-2xl overflow-hidden text-slate-100">
        {/* Header */}
        <div className="flex items-center justify-between px-5 py-3.5 border-b border-white/10 bg-white/[0.03]">
          <div className="flex items-center gap-3">
            <div className="p-2 rounded-xl bg-emerald-500/20 text-emerald-400 border border-emerald-500/30">
              <Crosshair className="w-5 h-5" />
            </div>
            <div>
              <h2 className="text-base font-semibold tracking-wide flex items-center gap-2">
                静态图框选识别与计数工作室
                <span className="text-[11px] font-mono px-2 py-0.5 rounded-full bg-emerald-500/15 text-emerald-300 border border-emerald-500/25">
                  SAM2.1 + DINOv2 + Tiling
                </span>
              </h2>
              <p className="text-xs text-slate-400">
                上传图片 / Ctrl+V 粘贴截图 / 抓取摄像头定格帧 · 框选 1 个目标即可自动匹配全图同类并精确计数
              </p>
            </div>
          </div>

          <button
            onClick={onClose}
            className="p-2 rounded-xl text-slate-400 hover:text-white hover:bg-white/10 transition"
            title="关闭"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Main Body */}
        <div className="flex-1 flex min-h-0">
          {/* Left Stage */}
          <div
            className="flex-1 relative flex items-center justify-center bg-black/40 p-4 overflow-hidden select-none"
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault();
              handleFileSelected(e.dataTransfer.files?.[0] ?? null);
            }}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(e) => handleFileSelected(e.target.files?.[0] ?? null)}
            />

            {!imageBase64 ? (
              <div className="flex flex-col items-center justify-center max-w-md text-center p-8 rounded-2xl border border-dashed border-white/20 bg-white/[0.03]">
                <ImagePlus className="w-12 h-12 text-emerald-400 mb-3 opacity-85" />
                <h3 className="text-base font-medium mb-1">加载静态页面或图片</h3>
                <p className="text-xs text-slate-400 mb-5">
                  支持拖拽图片到此区域、按 <kbd className="px-1.5 py-0.5 rounded bg-white/10">Ctrl+V</kbd> 粘贴截图，或使用下方按钮导入
                </p>
                <div className="flex flex-wrap items-center justify-center gap-2.5">
                  <button
                    onClick={() => fileInputRef.current?.click()}
                    className="flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-emerald-500 hover:bg-emerald-400 text-slate-950 text-xs font-semibold transition"
                  >
                    <Upload className="w-4 h-4" />
                    上传图片
                  </button>
                  <button
                    onClick={handlePasteButton}
                    className="flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-white/10 hover:bg-white/20 text-xs font-medium transition border border-white/10"
                  >
                    <Clipboard className="w-4 h-4" />
                    粘贴截图
                  </button>
                  <button
                    onClick={handleCaptureCamera}
                    className="flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-cyan-500/20 hover:bg-cyan-500/30 text-cyan-300 text-xs font-medium transition border border-cyan-500/30"
                  >
                    <Camera className="w-4 h-4" />
                    抓取当前摄像头画面
                  </button>
                </div>
              </div>
            ) : (
              <div className="relative flex items-center justify-center w-full h-full">
                {/* Floating Count HUD */}
                <div className="absolute top-2 left-2 z-20 flex items-center gap-3 px-4 py-2 rounded-2xl bg-slate-950/80 backdrop-blur-md border border-emerald-500/40 shadow-lg">
                  <span className="text-xs text-slate-300">识别数量</span>
                  <span className="text-2xl font-bold font-mono text-emerald-400 leading-none">
                    {filteredMatches.length}
                  </span>
                  {matchStats && (
                    <span className="text-[11px] font-mono text-slate-400 border-l border-white/10 pl-3">
                      提案 {matchStats.proposals} · {matchStats.matchMs}ms
                    </span>
                  )}
                </div>

                {isMatching && (
                  <div className="absolute inset-0 z-30 flex items-center justify-center bg-slate-950/45 backdrop-blur-[2px] rounded-xl">
                    <div className="flex items-center gap-2.5 px-4 py-2.5 rounded-xl bg-slate-900/95 border border-emerald-500/40 shadow-xl">
                      <Loader2 className="w-4 h-4 animate-spin text-emerald-400" />
                      <span className="text-xs font-medium text-emerald-200">
                        正在提取目标视觉特征并匹配全图同类...
                      </span>
                    </div>
                  </div>
                )}

                <div
                  ref={stageRef}
                  onMouseDown={handleMouseDown}
                  onMouseMove={handleMouseMove}
                  onMouseUp={handleMouseUp}
                  onMouseLeave={handleMouseUp}
                  className="relative inline-block max-w-full max-h-full cursor-crosshair shadow-2xl rounded-lg overflow-hidden border border-white/10"
                  style={{
                    aspectRatio: imageDims.w && imageDims.h ? `${imageDims.w} / ${imageDims.h}` : undefined,
                  }}
                >
                  <img
                    src={imageBase64}
                    alt="Static target"
                    draggable={false}
                    className="block max-w-full max-h-[74vh] w-auto h-auto pointer-events-none"
                  />

                  {/* SAM 2.1 Instance Segmentation Mask Overlay */}
                  {showMasks && (
                    <svg
                      viewBox="0 0 100 100"
                      preserveAspectRatio="none"
                      className="absolute inset-0 w-full h-full pointer-events-none"
                    >
                      {exemplarPolygons.map((poly, idx) =>
                        poly && poly.length >= 3 ? (
                          <polygon
                            key={`ex-poly-${idx}`}
                            points={poly.map(([px, py]) => `${(px * 100).toFixed(2)},${(py * 100).toFixed(2)}`).join(' ')}
                            fill="rgba(34, 211, 238, 0.22)"
                            stroke="rgba(34, 211, 238, 0.9)"
                            strokeWidth="0.35"
                            strokeDasharray="1 0.6"
                          />
                        ) : null
                      )}
                      {filteredMatches.map((m) =>
                        m.polygon && m.polygon.length >= 3 ? (
                          <polygon
                            key={`poly-${m.id}`}
                            points={m.polygon.map(([px, py]) => `${(px * 100).toFixed(2)},${(py * 100).toFixed(2)}`).join(' ')}
                            fill="rgba(16, 185, 129, 0.28)"
                            stroke="rgba(52, 211, 153, 0.95)"
                            strokeWidth="0.35"
                          />
                        ) : null
                      )}
                    </svg>
                  )}

                  {/* Positive user exemplars */}
                  {positiveBoxes.map((b, idx) => (
                    <div
                      key={`pos-${idx}`}
                      className="absolute border-2 border-dashed border-cyan-400 bg-cyan-400/10 pointer-events-none"
                      style={{
                        left: `${b.x * 100}%`,
                        top: `${b.y * 100}%`,
                        width: `${b.width * 100}%`,
                        height: `${b.height * 100}%`,
                      }}
                    >
                      <span className="absolute -top-5 left-0 px-1.5 py-0.5 text-[10px] font-mono rounded bg-cyan-500 text-slate-950 font-bold">
                        +样本{idx + 1}
                      </span>
                    </div>
                  ))}

                  {/* Negative user exemplars */}
                  {negativeBoxes.map((b, idx) => (
                    <div
                      key={`neg-${idx}`}
                      className="absolute border-2 border-dashed border-rose-500 bg-rose-500/15 pointer-events-none"
                      style={{
                        left: `${b.x * 100}%`,
                        top: `${b.y * 100}%`,
                        width: `${b.width * 100}%`,
                        height: `${b.height * 100}%`,
                      }}
                    >
                      <span className="absolute -top-5 left-0 px-1.5 py-0.5 text-[10px] font-mono rounded bg-rose-500 text-white font-bold">
                        -排除{idx + 1}
                      </span>
                    </div>
                  ))}

                  {/* Matched & Counted Candidates */}
                  {filteredMatches.map((m, idx) => (
                    <div
                      key={m.id}
                      className="group absolute border-2 border-emerald-400 bg-emerald-400/10 hover:bg-emerald-400/20 transition-colors"
                      style={{
                        left: `${m.x * 100}%`,
                        top: `${m.y * 100}%`,
                        width: `${m.width * 100}%`,
                        height: `${m.height * 100}%`,
                      }}
                    >
                      <div className="absolute -top-5 left-0 flex items-center gap-1 px-1.5 py-0.5 rounded bg-emerald-500 text-slate-950 text-[10px] font-mono font-bold shadow">
                        <span>#{idx + 1}</span>
                        <span className="opacity-80">{Math.round(m.score * 100)}%</span>
                      </div>

                      {!m.isExemplar && (
                        <button
                          data-cand-action="true"
                          onClick={(e) => {
                            e.stopPropagation();
                            handleExcludeCandidate(m);
                          }}
                          title="点选剔除此误检（作为负样本排除）"
                          className="opacity-0 group-hover:opacity-100 absolute -top-2.5 -right-2.5 w-5 h-5 rounded-full bg-rose-500 hover:bg-rose-400 text-white flex items-center justify-center shadow transition-opacity cursor-pointer"
                        >
                          <X className="w-3 h-3" />
                        </button>
                      )}

                      {showCenterDots && (
                        <div className="absolute left-1/2 top-1/2 -translate-x-1/2 -translate-y-1/2 w-2.5 h-2.5 rounded-full bg-amber-300 border border-slate-950 shadow pointer-events-none" />
                      )}
                    </div>
                  ))}

                  {/* Live Drag Box */}
                  {activeDragBox && (
                    <div
                      className={`absolute border-2 pointer-events-none ${
                        drawMode === 'positive'
                          ? 'border-cyan-400 bg-cyan-400/20'
                          : 'border-rose-500 bg-rose-500/20'
                      }`}
                      style={{
                        left: `${activeDragBox.x * 100}%`,
                        top: `${activeDragBox.y * 100}%`,
                        width: `${activeDragBox.width * 100}%`,
                        height: `${activeDragBox.height * 100}%`,
                      }}
                    />
                  )}
                </div>
              </div>
            )}
          </div>

          {/* Right Control Sidebar */}
          <div className="w-80 border-l border-white/10 bg-white/[0.02] p-4 flex flex-col gap-4 overflow-y-auto">
            {/* Image Input Switcher */}
            <div className="space-y-2">
              <div className="text-xs font-semibold text-slate-300 uppercase tracking-wider">1. 静态图像来源</div>
              <div className="grid grid-cols-3 gap-1.5">
                <button
                  onClick={() => fileInputRef.current?.click()}
                  className="flex flex-col items-center gap-1 py-2 px-1 rounded-xl bg-white/5 hover:bg-white/10 border border-white/10 text-[11px] transition"
                >
                  <Upload className="w-3.5 h-3.5 text-emerald-400" />
                  上传图片
                </button>
                <button
                  onClick={handlePasteButton}
                  className="flex flex-col items-center gap-1 py-2 px-1 rounded-xl bg-white/5 hover:bg-white/10 border border-white/10 text-[11px] transition"
                >
                  <Clipboard className="w-3.5 h-3.5 text-cyan-400" />
                  粘贴截图
                </button>
                <button
                  onClick={handleCaptureCamera}
                  className="flex flex-col items-center gap-1 py-2 px-1 rounded-xl bg-white/5 hover:bg-white/10 border border-white/10 text-[11px] transition"
                >
                  <Camera className="w-3.5 h-3.5 text-violet-400" />
                  抓取镜头
                </button>
              </div>
            </div>

            {/* Prompt Mode */}
            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-slate-300 uppercase tracking-wider">2. 框选与精修模式</span>
                {(positiveBoxes.length > 0 || negativeBoxes.length > 0) && (
                  <button
                    onClick={handleResetBoxes}
                    className="flex items-center gap-1 text-[11px] text-slate-400 hover:text-rose-400 transition"
                  >
                    <RotateCcw className="w-3 h-3" />
                    清空重框
                  </button>
                )}
              </div>
              <div className="grid grid-cols-2 gap-2">
                <button
                  onClick={() => setDrawMode('positive')}
                  className={`flex items-center justify-center gap-1.5 py-2 px-2.5 rounded-xl text-xs font-medium border transition ${
                    drawMode === 'positive'
                      ? 'bg-cyan-500/20 border-cyan-400 text-cyan-300'
                      : 'bg-white/5 border-white/10 text-slate-400 hover:bg-white/10'
                  }`}
                >
                  <PlusSquare className="w-3.5 h-3.5" />
                  +正样本 ({positiveBoxes.length})
                </button>
                <button
                  onClick={() => setDrawMode('negative')}
                  className={`flex items-center justify-center gap-1.5 py-2 px-2.5 rounded-xl text-xs font-medium border transition ${
                    drawMode === 'negative'
                      ? 'bg-rose-500/20 border-rose-400 text-rose-300'
                      : 'bg-white/5 border-white/10 text-slate-400 hover:bg-white/10'
                  }`}
                >
                  <MinusSquare className="w-3.5 h-3.5" />
                  -负样本 ({negativeBoxes.length})
                </button>
              </div>
              <p className="text-[11px] text-slate-400 leading-relaxed">
                提示：框选 1 个目标即可自动匹配全图。若存在漏检可补框「+正样本」；若存在误检可悬停结果框点击右上角 <span className="text-rose-400">×</span> 直接剔除。
              </p>
            </div>

            {/* Similarity Threshold Slider */}
            <div className="space-y-2 p-3 rounded-xl bg-white/[0.03] border border-white/10">
              <div className="flex items-center justify-between text-xs">
                <span className="text-slate-300 font-medium">视觉相似度阈值</span>
                <span className="font-mono text-emerald-400 font-bold">{Math.round(threshold * 100)}%</span>
              </div>
              <input
                type="range"
                min={0.35}
                max={0.92}
                step={0.01}
                value={threshold}
                onChange={(e) => setThreshold(parseFloat(e.target.value))}
                className="w-full accent-emerald-400 cursor-pointer"
              />
              <div className="flex items-center justify-between text-[10px] text-slate-500">
                <span>宽松召回 (35%)</span>
                <span>严格匹配 (92%)</span>
              </div>

              <label className="flex items-center justify-between pt-2 border-t border-white/10 text-xs text-slate-300 cursor-pointer">
                <span title="开启 2×2 重叠切片 + SAM2.1 前景抠图与旋转不变特征，显著提升小目标与复杂背景精度">
                  高精切片 + SAM2.1 去背景
                </span>
                <input
                  type="checkbox"
                  checked={highPrecision}
                  onChange={(e) => {
                    const next = e.target.checked;
                    setHighPrecision(next);
                    if (imageBase64 && positiveBoxes.length > 0) {
                      void runMatch(imageBase64, positiveBoxes, negativeBoxes, next);
                    }
                  }}
                  className="accent-emerald-400"
                />
              </label>

              <label className="flex items-center justify-between pt-2 border-t border-white/10 text-xs text-slate-300 cursor-pointer">
                <span>显示 SAM2.1 分割掩码</span>
                <input
                  type="checkbox"
                  checked={showMasks}
                  onChange={(e) => setShowMasks(e.target.checked)}
                  className="accent-emerald-400"
                />
              </label>

              <label className="flex items-center justify-between pt-2 border-t border-white/10 text-xs text-slate-300 cursor-pointer">
                <span>显示目标中心计数点</span>
                <input
                  type="checkbox"
                  checked={showCenterDots}
                  onChange={(e) => setShowCenterDots(e.target.checked)}
                  className="accent-emerald-400"
                />
              </label>
            </div>

            {/* Status / Error Banner */}
            {errorMsg && (
              <div className="p-2.5 rounded-xl bg-rose-500/15 border border-rose-500/30 text-xs text-rose-300 flex items-start gap-2">
                <Trash2 className="w-4 h-4 shrink-0 mt-0.5" />
                <span>{errorMsg}</span>
              </div>
            )}
            {statusMsg && !errorMsg && (
              <div className="p-2.5 rounded-xl bg-emerald-500/10 border border-emerald-500/25 text-xs text-emerald-300 flex items-start gap-2">
                <CheckCircle2 className="w-4 h-4 shrink-0 mt-0.5" />
                <span>{statusMsg}</span>
              </div>
            )}

            {/* Export & Dataset Integration */}
            <div className="mt-auto space-y-2.5 pt-3 border-t border-white/10">
              <div className="text-xs font-semibold text-slate-300 uppercase tracking-wider">3. 导出与自进化闭环</div>
              <div className="grid grid-cols-2 gap-2">
                <button
                  disabled={!imageBase64 || filteredMatches.length === 0}
                  onClick={handleExportAnnotatedImage}
                  className="flex items-center justify-center gap-1.5 py-2 px-2 rounded-xl bg-white/5 hover:bg-white/15 disabled:opacity-40 border border-white/10 text-xs transition"
                >
                  <Download className="w-3.5 h-3.5 text-emerald-400" />
                  导出标注图
                </button>
                <button
                  disabled={!imageBase64 || filteredMatches.length === 0}
                  onClick={handleExportJson}
                  className="flex items-center justify-center gap-1.5 py-2 px-2 rounded-xl bg-white/5 hover:bg-white/15 disabled:opacity-40 border border-white/10 text-xs transition"
                >
                  <FileJson className="w-3.5 h-3.5 text-cyan-400" />
                  导出报告
                </button>
              </div>

              <div className="p-3 rounded-xl bg-emerald-500/10 border border-emerald-500/25 space-y-2">
                <div className="flex items-center gap-1.5 text-xs font-medium text-emerald-300">
                  <Sparkles className="w-3.5 h-3.5" />
                  静态图 → 60 FPS 端侧模型蒸馏
                </div>
                <div className="flex gap-1.5">
                  <input
                    type="text"
                    value={importClassName}
                    onChange={(e) => setImportClassName(e.target.value)}
                    placeholder="输入目标类别名..."
                    className="flex-1 min-w-0 px-2.5 py-1.5 rounded-lg bg-slate-950/70 border border-white/15 text-xs text-white focus:outline-none focus:border-emerald-400"
                  />
                  <button
                    disabled={!imageBase64 || filteredMatches.length === 0 || !importClassName.trim() || isImporting || isDistilling}
                    onClick={handleImportToDataset}
                    title="仅保存当前原图标注框到微调样本库"
                    className="px-2.5 py-1.5 rounded-lg bg-white/10 hover:bg-white/20 disabled:opacity-40 text-slate-200 text-xs font-medium transition shrink-0"
                  >
                    {isImporting ? '保存中' : '仅存原图'}
                  </button>
                </div>
                <button
                  disabled={!imageBase64 || filteredMatches.length === 0 || !importClassName.trim() || isDistilling || isImporting}
                  onClick={handleSynthesizeAndDistill}
                  className="w-full flex items-center justify-center gap-1.5 py-2 px-3 rounded-lg bg-gradient-to-r from-emerald-500 to-cyan-500 hover:from-emerald-400 hover:to-cyan-400 disabled:opacity-40 text-slate-950 text-xs font-bold transition shadow-lg shadow-emerald-500/20"
                >
                  {isDistilling ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Zap className="w-3.5 h-3.5" />}
                  <span>
                    {isDistilling ? `蒸馏训练中 ${distillProgress}%...` : '掩码裂变 40 张 + 蒸馏 YOLO26'}
                  </span>
                </button>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
