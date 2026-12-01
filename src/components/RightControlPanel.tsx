import React, { useState } from 'react';
import {
  Camera,
  FlipHorizontal,
  Hand,
  Smile,
  Sparkles,
  Tag,
  Package,
  Mic,
  Sliders,
  ChevronDown,
  ChevronUp,
  Cpu,
  Gauge,
  Columns2,
  ScanSearch,
  Crosshair,
  Pointer,
} from 'lucide-react';
import { CameraDeviceInfo } from '../hooks/useCamera';
import { FaceRenderMode } from '../utils/drawing';
import { DetectorEngine, DetectorInfo, CompareDetectorInfo } from '../hooks/useMediaPipe';
import { PerformanceBadge } from './PerformanceBadge';

export interface RightControlPanelProps {
  devices: CameraDeviceInfo[];
  activeDeviceId: string;
  onSelectDevice: (deviceId: string) => void;
  mirrored: boolean;
  onToggleMirror: () => void;
  enableHands: boolean;
  onToggleHands: () => void;
  enableGestureRecognizer: boolean;
  onToggleGestureRecognizer: () => void;
  enableFace: boolean;
  onToggleFace: () => void;
  faceMode: FaceRenderMode;
  onToggleFaceMode: (mode: FaceRenderMode) => void;
  showOrganLabels: boolean;
  onToggleOrganLabels: () => void;
  enableObjectDetection: boolean;
  onToggleObjectDetection: () => void;
  detectorEngine: DetectorEngine;
  onSelectDetectorEngine: (engine: DetectorEngine) => void;
  splitCompareMode: boolean;
  onToggleSplitCompareMode: () => void;
  detectorInfo?: DetectorInfo;
  compareInfo?: CompareDetectorInfo;
  objectSensitivity: 'high' | 'medium' | 'low';
  onChangeObjectSensitivity: (mode: 'high' | 'medium' | 'low') => void;
  onOpenAnnotationStudio?: () => void;
  onOpenStaticCounter?: () => void;
  isUsingCustomYolo26?: boolean;
  enableVoicePointCapture?: boolean;
  onToggleVoicePointCapture?: () => void;
  layout?: 'vertical' | 'bottom';
  enableTranscriber: boolean;
  onToggleTranscriber: () => void;
  fps: number;
  latency: number;
}

const Switch: React.FC<{
  checked: boolean;
  onChange: () => void;
  activeColor?: string;
}> = ({ checked, onChange, activeColor = 'bg-emerald-500' }) => {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      onClick={(e) => {
        e.stopPropagation();
        onChange();
      }}
      className={`relative inline-flex h-5 w-9 shrink-0 cursor-pointer rounded-full border transition-colors duration-200 ease-in-out focus:outline-none ${
        checked
          ? `${activeColor} border-white/20 shadow-[0_0_12px_rgba(16,185,129,0.4)]`
          : 'bg-white/15 border-white/20'
      }`}
    >
      <span
        aria-hidden="true"
        className={`pointer-events-none inline-block h-4 w-4 transform rounded-full bg-white shadow-md ring-0 transition duration-200 ease-in-out ${
          checked ? 'translate-x-4' : 'translate-x-0.5'
        } mt-0.5`}
      />
    </button>
  );
};

const ENGINE_OPTIONS: Array<{ id: DetectorEngine; label: string; desc: string }> = [
  { id: 'yolo26', label: 'YOLO26n', desc: '最新端到端' },
  { id: 'rf-detr', label: 'RF-DETR', desc: 'Transformer' },
  { id: 'yolo-world', label: 'YOLO-World', desc: '60类开放词' },
  { id: 'mediapipe', label: 'MediaPipe', desc: '轻量级' },
];

export const RightControlPanel: React.FC<RightControlPanelProps> = ({
  devices,
  activeDeviceId,
  onSelectDevice,
  mirrored,
  onToggleMirror,
  enableHands,
  onToggleHands,
  enableGestureRecognizer,
  onToggleGestureRecognizer,
  enableFace,
  onToggleFace,
  faceMode,
  onToggleFaceMode,
  showOrganLabels,
  onToggleOrganLabels,
  enableObjectDetection,
  onToggleObjectDetection,
  detectorEngine,
  onSelectDetectorEngine,
  splitCompareMode,
  onToggleSplitCompareMode,
  detectorInfo,
  compareInfo,
  objectSensitivity,
  onChangeObjectSensitivity,
  onOpenAnnotationStudio,
  onOpenStaticCounter,
  isUsingCustomYolo26 = false,
  enableVoicePointCapture = false,
  onToggleVoicePointCapture,
  layout = 'vertical',
  enableTranscriber,
  onToggleTranscriber,
  fps,
  latency,
}) => {
  const [isCollapsed, setIsCollapsed] = useState(false);

  // Horizontal sleek frosted-glass studio dock for Split-Screen Mode
  if (layout === 'bottom') {
    return (
      <div className="w-full px-3 py-2 rounded-2xl bg-slate-900/25 backdrop-blur-2xl backdrop-saturate-150 border border-white/20 shadow-[inset_0_1px_0_rgba(255,255,255,0.22),0_12px_36px_rgba(0,0,0,0.35)] text-slate-100 [text-shadow:0_1px_2px_rgba(0,0,0,0.45)] flex flex-wrap items-center justify-between gap-2 select-none pointer-events-auto">
        {/* Left group: Camera + Mirror + Split Toggle */}
        <div className="flex items-center gap-2">
          {devices.length > 0 && (
            <div className="flex items-center gap-1.5 px-2.5 py-1 rounded-xl bg-white/[0.08] border border-white/15">
              <Camera className="w-3.5 h-3.5 text-sky-300 shrink-0" />
              <select
                value={activeDeviceId}
                onChange={(e) => onSelectDevice(e.target.value)}
                className="bg-transparent text-xs text-slate-100 font-medium cursor-pointer outline-none max-w-[130px] truncate"
              >
                {devices.map((d) => (
                  <option key={d.deviceId} value={d.deviceId} className="bg-slate-900 text-white">
                    {d.label}
                  </option>
                ))}
              </select>
            </div>
          )}

          <button
            onClick={onToggleMirror}
            title="镜像翻转画面"
            className={`flex items-center gap-1 px-2.5 py-1 rounded-xl text-xs font-medium border transition-all ${
              mirrored
                ? 'bg-sky-400/25 text-sky-200 border-sky-400/50'
                : 'bg-white/[0.08] text-slate-200 hover:bg-white/[0.14] hover:text-white border-white/15'
            }`}
          >
            <FlipHorizontal className="w-3.5 h-3.5" />
            <span>镜像</span>
          </button>

          <button
            onClick={onToggleSplitCompareMode}
            title="点击退出分屏对比，返回单屏模式"
            className="flex items-center gap-1.5 px-2.5 py-1 rounded-xl text-xs font-semibold bg-gradient-to-r from-emerald-500/30 to-purple-500/30 border border-emerald-400/50 text-white hover:brightness-110 transition-all"
          >
            <Columns2 className="w-3.5 h-3.5 text-emerald-300" />
            <span>分屏对比中</span>
          </button>
        </div>

        {/* Center group: Annotation Studio + Sensitivity + Perception Pills */}
        <div className="flex items-center gap-1.5 flex-wrap">
          {onOpenAnnotationStudio && (
            <button
              onClick={onOpenAnnotationStudio}
              className="flex items-center gap-1.5 px-3 py-1 rounded-xl bg-gradient-to-r from-sky-500/25 to-emerald-500/30 hover:from-sky-500/35 hover:to-emerald-500/40 border border-emerald-400/45 text-emerald-100 text-xs font-semibold transition-all"
            >
              <ScanSearch className="w-3.5 h-3.5 text-emerald-300" />
              <span>{isUsingCustomYolo26 ? '标定微调 (微调版)' : '抓拍标定 & 微调'}</span>
            </button>
          )}

          {onOpenStaticCounter && (
            <button
              onClick={onOpenStaticCounter}
              title="上传静态图片/粘贴截图/定格镜头，框选 1 个目标即可自动识别同类并计数"
              className="flex items-center gap-1.5 px-3 py-1 rounded-xl bg-gradient-to-r from-amber-500/20 to-emerald-500/25 hover:from-amber-500/35 hover:to-emerald-500/35 border border-amber-400/45 text-amber-100 text-xs font-semibold transition-all"
            >
              <Crosshair className="w-3.5 h-3.5 text-amber-300" />
              <span>静态图计数</span>
            </button>
          )}

          {onToggleVoicePointCapture && (
            <button
              onClick={onToggleVoicePointCapture}
              title="开启后用食指指向画面物体并说出「这是XX」或「不是XX」即可免鼠标极速采集"
              className={`flex items-center gap-1.5 px-3 py-1 rounded-xl text-xs font-semibold border transition-all ${
                enableVoicePointCapture
                  ? 'bg-gradient-to-r from-cyan-500/35 to-sky-500/35 border-cyan-300/60 text-cyan-100 shadow-sm shadow-cyan-500/20'
                  : 'bg-white/[0.08] border-white/15 text-slate-100 hover:bg-white/[0.14] hover:border-cyan-400/50 hover:text-cyan-100'
              }`}
            >
              <Pointer className="w-3.5 h-3.5 text-cyan-300" />
              <span>{enableVoicePointCapture ? '指点语音采集中' : '指点+语音采集'}</span>
            </button>
          )}

          <div className="flex items-center gap-1 px-1.5 py-0.5 rounded-xl bg-white/[0.08] border border-white/15 text-[11px]">
            <Gauge className="w-3 h-3 text-amber-300 ml-1" />
            {(['high', 'medium', 'low'] as const).map((lvl) => (
              <button
                key={lvl}
                onClick={() => onChangeObjectSensitivity(lvl)}
                className={`px-2 py-0.5 rounded-lg transition-all ${
                  objectSensitivity === lvl
                    ? 'bg-amber-500/80 text-white font-semibold'
                    : 'text-slate-200/80 hover:text-white'
                }`}
              >
                {lvl === 'high' ? '高' : lvl === 'medium' ? '中' : '低'}
              </button>
            ))}
          </div>

          <button
            onClick={onToggleHands}
            className={`flex items-center gap-1 px-2.5 py-1 rounded-xl text-xs border transition-all ${
              enableHands
                ? 'bg-cyan-500/25 border-cyan-400/50 text-cyan-200'
                : 'bg-white/[0.08] border-white/15 text-slate-200 hover:bg-white/[0.14] hover:text-white'
            }`}
          >
            <Hand className="w-3.5 h-3.5" />
            <span>骨骼</span>
          </button>

          <button
            onClick={onToggleGestureRecognizer}
            className={`flex items-center gap-1 px-2.5 py-1 rounded-xl text-xs border transition-all ${
              enableGestureRecognizer
                ? 'bg-emerald-500/25 border-emerald-400/50 text-emerald-200'
                : 'bg-white/[0.08] border-white/15 text-slate-200 hover:bg-white/[0.14] hover:text-white'
            }`}
          >
            <Sparkles className="w-3.5 h-3.5" />
            <span>手势</span>
          </button>

          <button
            onClick={onToggleFace}
            className={`flex items-center gap-1 px-2.5 py-1 rounded-xl text-xs border transition-all ${
              enableFace
                ? 'bg-purple-500/25 border-purple-400/50 text-purple-200'
                : 'bg-white/[0.08] border-white/15 text-slate-200 hover:bg-white/[0.14] hover:text-white'
            }`}
          >
            <Smile className="w-3.5 h-3.5" />
            <span>面部</span>
          </button>

          <button
            onClick={onToggleTranscriber}
            className={`flex items-center gap-1 px-2.5 py-1 rounded-xl text-xs border transition-all ${
              enableTranscriber
                ? 'bg-sky-500/25 border-sky-400/50 text-sky-200'
                : 'bg-white/[0.08] border-white/15 text-slate-200 hover:bg-white/[0.14] hover:text-white'
            }`}
          >
            <Mic className="w-3.5 h-3.5" />
            <span>语音</span>
          </button>
        </div>

        {/* Right group: FPS / Latency Badge */}
        <PerformanceBadge fps={fps} latency={latency} />
      </div>
    );
  }

  return (
    <div className="w-[320px] select-none pointer-events-auto transition-all duration-300">
      {/* Main Transparent Frosted Glass Overlay Card */}
      <div className="rounded-2xl bg-slate-900/25 backdrop-blur-2xl backdrop-saturate-150 border border-white/20 shadow-[inset_0_1px_0_rgba(255,255,255,0.22),0_16px_40px_rgba(0,0,0,0.35)] text-slate-100 [text-shadow:0_1px_2px_rgba(0,0,0,0.45)] overflow-hidden">
        {/* Panel Header */}
        <div
          onClick={() => setIsCollapsed((prev) => !prev)}
          className="flex items-center justify-between px-3.5 py-2.5 bg-white/[0.06] border-b border-white/15 cursor-pointer hover:bg-white/[0.11] transition-colors"
        >
          <div className="flex items-center gap-2">
            <div className="flex items-center justify-center w-6 h-6 rounded-lg bg-sky-400/20 border border-sky-300/40 text-sky-300">
              <Sliders className="w-3.5 h-3.5" />
            </div>
            <div className="flex flex-col">
              <span className="text-xs font-semibold tracking-wide text-white">控制中心</span>
              <span className="text-[10px] font-mono text-slate-200/75">VISION CONTROLS</span>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <PerformanceBadge fps={fps} latency={latency} />
            <button
              title={isCollapsed ? '展开面板' : '折叠面板'}
              className="p-1 rounded-lg hover:bg-white/15 text-slate-200 hover:text-white transition-colors"
            >
              {isCollapsed ? <ChevronDown className="w-4 h-4" /> : <ChevronUp className="w-4 h-4" />}
            </button>
          </div>
        </div>

        {/* Collapsible Content */}
        {!isCollapsed && (
          <div className="p-3.5 space-y-3 max-h-[calc(100vh-280px)] overflow-y-auto no-scrollbar">
            {/* 1. Camera & Viewport Bar */}
            <div className="flex items-center gap-2 p-1.5 rounded-xl bg-white/[0.08] border border-white/15">
              <Camera className="w-4 h-4 text-sky-300 shrink-0 ml-1.5" />
              <div className="flex-1 min-w-0">
                <select
                  value={activeDeviceId}
                  onChange={(e) => onSelectDevice(e.target.value)}
                  className="w-full bg-transparent text-xs text-slate-100 font-medium cursor-pointer outline-none truncate pr-1"
                >
                  {devices.map((d) => (
                    <option key={d.deviceId} value={d.deviceId} className="bg-slate-900 text-white">
                      {d.label}
                    </option>
                  ))}
                </select>
              </div>

              <button
                onClick={onToggleMirror}
                title={mirrored ? '关闭画面镜像' : '开启画面镜像'}
                className={`flex items-center gap-1 px-2 py-1 rounded-lg text-xs font-medium transition-all ${
                  mirrored
                    ? 'bg-sky-400/25 text-sky-200 border border-sky-300/50'
                    : 'bg-white/[0.08] text-slate-200 hover:bg-white/[0.15] hover:text-white border border-white/10'
                }`}
              >
                <FlipHorizontal className="w-3.5 h-3.5" />
                <span>镜像</span>
              </button>
            </div>

            {/* Section: Perception Toggles */}
            <div className="space-y-1.5 pt-1">
              <div className="text-[10px] font-bold uppercase tracking-wider text-slate-200/80 px-1">
                AI 视觉与交互感知
              </div>

              {/* Object Detection (YOLO26 vs RF-DETR Split-Screen + Single-Screen) */}
              <div className="rounded-xl bg-white/[0.07] border border-white/15 p-2.5 space-y-2.5">
                <div
                  onClick={onToggleObjectDetection}
                  className="flex items-center justify-between cursor-pointer"
                >
                  <div className="flex items-center gap-2.5">
                    <div className={`p-1.5 rounded-lg ${enableObjectDetection ? 'bg-amber-400/25 text-amber-200' : 'bg-white/10 text-slate-300'}`}>
                      <Package className="w-4 h-4" />
                    </div>
                    <div className="flex flex-col">
                      <span className="text-xs font-medium text-white">目标识别引擎</span>
                      <span className="text-[10px] text-slate-200/80">
                        {splitCompareMode ? '分屏对比: YOLO26n vs RF-DETR' : `单屏: ${detectorEngine.toUpperCase()}`}
                      </span>
                    </div>
                  </div>
                  <Switch checked={enableObjectDetection} onChange={onToggleObjectDetection} activeColor="bg-amber-500" />
                </div>

                {enableObjectDetection && (
                  <div className="space-y-2.5 pt-2 border-t border-white/15">
                    {/* Split-Screen Comparison Toggle */}
                    <div
                      onClick={(e) => {
                        e.stopPropagation();
                        onToggleSplitCompareMode();
                      }}
                      className={`flex items-center justify-between p-2 rounded-lg border cursor-pointer transition-all ${
                        splitCompareMode
                          ? 'bg-gradient-to-r from-emerald-500/20 via-white/5 to-purple-500/20 border-emerald-400/45'
                          : 'bg-white/[0.06] border-white/15 hover:bg-white/[0.11]'
                      }`}
                    >
                      <div className="flex items-center gap-2">
                        <Columns2 className={`w-3.5 h-3.5 ${splitCompareMode ? 'text-emerald-300' : 'text-slate-200'}`} />
                        <div className="flex flex-col">
                          <span className="text-[11px] font-semibold text-white">分屏对比模式</span>
                          <span className="text-[10px] text-slate-200/80">左 YOLO26n · 右 RF-DETR</span>
                        </div>
                      </div>
                      <Switch checked={splitCompareMode} onChange={onToggleSplitCompareMode} activeColor="bg-emerald-500" />
                    </div>

                    {/* Live Dual Status in Split Mode OR Engine Grid in Single Mode */}
                    {splitCompareMode ? (
                      <div className="grid grid-cols-2 gap-1.5 text-[10px] font-mono">
                        <div className="px-2 py-1.5 rounded-lg bg-emerald-500/15 border border-emerald-400/35 text-emerald-200">
                          <div className="font-bold truncate">YOLO26n</div>
                          <div className="text-emerald-100/90 mt-0.5">
                            {compareInfo?.left.backend === 'loading'
                              ? '加载中...'
                              : `${(compareInfo?.left.backend || 'wasm').toUpperCase()} · ${compareInfo?.left.latency || 0}ms`}
                          </div>
                        </div>
                        <div className="px-2 py-1.5 rounded-lg bg-purple-500/15 border border-purple-400/35 text-purple-200">
                          <div className="font-bold truncate">RF-DETR</div>
                          <div className="text-purple-100/90 mt-0.5">
                            {compareInfo?.right.backend === 'loading'
                              ? '加载中...'
                              : `${(compareInfo?.right.backend || 'wasm').toUpperCase()} · ${compareInfo?.right.latency || 0}ms`}
                          </div>
                        </div>
                      </div>
                    ) : (
                      <div className="space-y-1.5">
                        <div className="grid grid-cols-2 gap-1.5">
                          {ENGINE_OPTIONS.map((opt) => {
                            const active = detectorEngine === opt.id;
                            return (
                              <button
                                key={opt.id}
                                onClick={(e) => {
                                  e.stopPropagation();
                                  onSelectDetectorEngine(opt.id);
                                }}
                                className={`flex flex-col items-start px-2 py-1.5 rounded-lg border text-left transition-all ${
                                  active
                                    ? 'bg-emerald-500/25 border-emerald-400/55 text-white shadow-sm'
                                    : 'bg-white/[0.06] border-white/15 text-slate-200 hover:bg-white/[0.12] hover:text-white'
                                }`}
                              >
                                <span className="text-[11px] font-semibold flex items-center gap-1">
                                  <Cpu className={`w-3 h-3 ${active ? 'text-emerald-300' : 'text-slate-300'}`} />
                                  {opt.label}
                                </span>
                                <span className="text-[9px] text-slate-200/80">{opt.desc}</span>
                              </button>
                            );
                          })}
                        </div>
                        <div className="flex items-center justify-between px-2 py-1 rounded bg-black/20 border border-white/10 text-[10px] font-mono text-slate-200/85">
                          <span>当前后端</span>
                          <span className="text-emerald-300">
                            {detectorInfo?.backend?.toUpperCase() || 'WASM'} · {detectorInfo?.latency || 0}ms
                          </span>
                        </div>
                      </div>
                    )}

                    {/* Open Built-in Annotation & Local Fine-tuning Studio */}
                    {onOpenAnnotationStudio && (
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          onOpenAnnotationStudio();
                        }}
                        className="w-full flex items-center justify-center gap-1.5 py-1.5 rounded-lg bg-gradient-to-r from-sky-500/25 to-emerald-500/25 hover:from-sky-500/35 hover:to-emerald-500/35 border border-emerald-400/45 text-emerald-100 text-[11px] font-semibold transition-all"
                      >
                        <ScanSearch className="w-3.5 h-3.5 text-emerald-300" />
                        <span>
                          {isUsingCustomYolo26 ? '标定与微调 (已加载微调版)' : '抓拍标定 & 本地微调 YOLO26n'}
                        </span>
                      </button>
                    )}

                    {/* Open Static Image Visual Matching & Counting Studio */}
                    {onOpenStaticCounter && (
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          onOpenStaticCounter();
                        }}
                        className="w-full flex items-center justify-center gap-1.5 py-1.5 rounded-lg bg-gradient-to-r from-amber-500/20 to-emerald-500/25 hover:from-amber-500/35 hover:to-emerald-500/35 border border-amber-400/45 text-amber-100 text-[11px] font-semibold transition-all"
                      >
                        <Crosshair className="w-3.5 h-3.5 text-amber-300" />
                        <span>静态图框选识别 & 计数</span>
                      </button>
                    )}

                    {/* Multimodal Gesture Pointing + Voice Naming Capture */}
                    {onToggleVoicePointCapture && (
                      <div
                        onClick={(e) => {
                          e.stopPropagation();
                          onToggleVoicePointCapture();
                        }}
                        className={`flex items-center justify-between p-2 rounded-lg border cursor-pointer transition-all ${
                          enableVoicePointCapture
                            ? 'bg-cyan-500/25 border-cyan-300/60'
                            : 'bg-white/[0.06] border-white/15 hover:bg-white/[0.11] hover:border-cyan-400/40'
                        }`}
                      >
                        <div className="flex items-center gap-2">
                          <Pointer className={`w-3.5 h-3.5 ${enableVoicePointCapture ? 'text-cyan-200' : 'text-slate-200'}`} />
                          <div className="flex flex-col">
                            <span className="text-[11px] font-semibold text-white">手势指点 + 语音命名</span>
                            <span className="text-[9px] text-slate-200/80">指物体说「这是XX / 不是XX」</span>
                          </div>
                        </div>
                        <Switch
                          checked={enableVoicePointCapture}
                          onChange={onToggleVoicePointCapture}
                          activeColor="bg-cyan-500"
                        />
                      </div>
                    )}

                    {/* Sensitivity Segmented Selector */}
                    <div className="flex items-center justify-between text-xs">
                      <span className="text-[10px] text-slate-200/85 flex items-center gap-1">
                        <Gauge className="w-3 h-3 text-amber-300" />
                        灵敏度:
                      </span>
                      <div className="flex items-center p-0.5 rounded-lg bg-black/20 border border-white/15">
                        <button
                          onClick={(e) => {
                            e.stopPropagation();
                            onChangeObjectSensitivity('high');
                          }}
                          className={`px-2 py-0.5 rounded-md text-[10px] transition-all ${
                            objectSensitivity === 'high'
                              ? 'bg-amber-500/85 text-white font-medium shadow'
                              : 'text-slate-200/80 hover:text-white'
                          }`}
                        >
                          高
                        </button>
                        <button
                          onClick={(e) => {
                            e.stopPropagation();
                            onChangeObjectSensitivity('medium');
                          }}
                          className={`px-2 py-0.5 rounded-md text-[10px] transition-all ${
                            objectSensitivity === 'medium'
                              ? 'bg-amber-500/85 text-white font-medium shadow'
                              : 'text-slate-200/80 hover:text-white'
                          }`}
                        >
                          中
                        </button>
                        <button
                          onClick={(e) => {
                            e.stopPropagation();
                            onChangeObjectSensitivity('low');
                          }}
                          className={`px-2 py-0.5 rounded-md text-[10px] transition-all ${
                            objectSensitivity === 'low'
                              ? 'bg-amber-500/85 text-white font-medium shadow'
                              : 'text-slate-200/80 hover:text-white'
                          }`}
                        >
                          低
                        </button>
                      </div>
                    </div>
                  </div>
                )}
              </div>

              {/* Hand Landmarks */}
              <div
                onClick={onToggleHands}
                className="flex items-center justify-between p-2 rounded-xl bg-white/[0.06] border border-white/12 hover:bg-white/[0.12] cursor-pointer transition-colors"
              >
                <div className="flex items-center gap-2.5">
                  <div className={`p-1.5 rounded-lg ${enableHands ? 'bg-cyan-400/25 text-cyan-200' : 'bg-white/10 text-slate-300'}`}>
                    <Hand className="w-4 h-4" />
                  </div>
                  <div className="flex flex-col">
                    <span className="text-xs font-medium text-white">手势骨骼</span>
                    <span className="text-[10px] text-slate-200/80">21 节点 3D 手指连线</span>
                  </div>
                </div>
                <Switch checked={enableHands} onChange={onToggleHands} activeColor="bg-cyan-500" />
              </div>

              {/* Gesture HUD */}
              <div
                onClick={onToggleGestureRecognizer}
                className="flex items-center justify-between p-2 rounded-xl bg-white/[0.06] border border-white/12 hover:bg-white/[0.12] cursor-pointer transition-colors"
              >
                <div className="flex items-center gap-2.5">
                  <div className={`p-1.5 rounded-lg ${enableGestureRecognizer ? 'bg-emerald-400/25 text-emerald-200' : 'bg-white/10 text-slate-300'}`}>
                    <Sparkles className="w-4 h-4" />
                  </div>
                  <div className="flex flex-col">
                    <span className="text-xs font-medium text-white">手势识别 HUD</span>
                    <span className="text-[10px] text-slate-200/80">识别剪刀手/点赞/握拳等</span>
                  </div>
                </div>
                <Switch checked={enableGestureRecognizer} onChange={onToggleGestureRecognizer} activeColor="bg-emerald-500" />
              </div>

              {/* Face Landmarker */}
              <div className="rounded-xl bg-white/[0.06] border border-white/12 p-2 space-y-2">
                <div
                  onClick={onToggleFace}
                  className="flex items-center justify-between cursor-pointer"
                >
                  <div className="flex items-center gap-2.5">
                    <div className={`p-1.5 rounded-lg ${enableFace ? 'bg-purple-400/25 text-purple-200' : 'bg-white/10 text-slate-300'}`}>
                      <Smile className="w-4 h-4" />
                    </div>
                    <div className="flex flex-col">
                      <span className="text-xs font-medium text-white">面部 3D 网格</span>
                      <span className="text-[10px] text-slate-200/80">468 点五官精细追踪</span>
                    </div>
                  </div>
                  <Switch checked={enableFace} onChange={onToggleFace} activeColor="bg-purple-500" />
                </div>

                {enableFace && (
                  <div className="flex items-center justify-between pt-1.5 border-t border-white/12 text-xs">
                    <div className="flex items-center p-0.5 rounded-lg bg-black/20 border border-white/15">
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          onToggleFaceMode('contour');
                        }}
                        className={`px-2 py-0.5 rounded-md text-[11px] transition-all ${
                          faceMode === 'contour'
                            ? 'bg-purple-500/85 text-white font-medium shadow'
                            : 'text-slate-200/80 hover:text-white'
                        }`}
                      >
                        轮廓
                      </button>
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          onToggleFaceMode('mesh');
                        }}
                        className={`px-2 py-0.5 rounded-md text-[11px] transition-all ${
                          faceMode === 'mesh'
                            ? 'bg-purple-500/85 text-white font-medium shadow'
                            : 'text-slate-200/80 hover:text-white'
                        }`}
                      >
                        网格
                      </button>
                    </div>

                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        onToggleOrganLabels();
                      }}
                      className={`flex items-center gap-1 px-2 py-1 rounded-lg text-[11px] transition-all ${
                        showOrganLabels
                          ? 'bg-purple-400/25 text-purple-200 border border-purple-300/45'
                          : 'text-slate-200/80 hover:text-white'
                      }`}
                    >
                      <Tag className="w-3 h-3" />
                      <span>五官气泡</span>
                    </button>
                  </div>
                )}
              </div>

              {/* Audio Transcriber */}
              <div
                onClick={onToggleTranscriber}
                className="flex items-center justify-between p-2 rounded-xl bg-white/[0.06] border border-white/12 hover:bg-white/[0.12] cursor-pointer transition-colors"
              >
                <div className="flex items-center gap-2.5">
                  <div className={`p-1.5 rounded-lg ${enableTranscriber ? 'bg-sky-400/25 text-sky-200' : 'bg-white/10 text-slate-300'}`}>
                    <Mic className="w-4 h-4" />
                  </div>
                  <div className="flex flex-col">
                    <span className="text-xs font-medium text-white">语音转写看板</span>
                    <span className="text-[10px] text-slate-200/80">屏幕左侧实时字幕流</span>
                  </div>
                </div>
                <Switch checked={enableTranscriber} onChange={onToggleTranscriber} activeColor="bg-sky-500" />
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
