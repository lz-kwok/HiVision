import { useState, useEffect, useRef, useCallback } from 'react';
import { FilesetResolver, AudioTranscriber } from '@mediapipe/tasks-audio';
import { encodeChunksToWav16k } from '../utils/wavEncoder';

const LOCAL_ASR_BASE = 'http://127.0.0.1:8765';

export interface TranscriptItem {
  id: string;
  text: string;
  timestamp: string;
  rawTime: number;
}

export interface UseAudioTranscriberResult {
  isListening: boolean;
  isModelLoaded: boolean;
  liveText: string;
  history: TranscriptItem[];
  volume: number; // 0.0 - 1.0 for audio wave visualizer
  error: string | null;
  startListening: () => Promise<void>;
  stopListening: () => void;
  toggleListening: () => void;
  clearHistory: () => void;
}

export function useAudioTranscriber(autoStart: boolean = false): UseAudioTranscriberResult {
  const [isListening, setIsListening] = useState(false);
  const [isModelLoaded, setIsModelLoaded] = useState(false);
  const [liveText, setLiveText] = useState('');
  const [history, setHistory] = useState<TranscriptItem[]>([]);
  const [volume, setVolume] = useState(0);
  const [error, setError] = useState<string | null>(null);

  const mediaStreamRef = useRef<MediaStream | null>(null);
  const audioContextRef = useRef<AudioContext | null>(null);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const animationFrameRef = useRef<number | null>(null);
  const recognitionRef = useRef<any>(null);
  const transcriberRef = useRef<AudioTranscriber | null>(null);
  const isListeningRef = useRef(false);

  // Offline local ASR fallback refs (faster-whisper via 127.0.0.1:8765/api/asr)
  const offlineActiveRef = useRef(false);
  const scriptNodeRef = useRef<ScriptProcessorNode | null>(null);
  const muteGainRef = useRef<GainNode | null>(null);
  const retryTimerRef = useRef<number | null>(null);

  // 1. Initialize MediaPipe Audio Tasks WASM runtime
  useEffect(() => {
    let isCancelled = false;

    async function initMediaPipeAudio() {
      try {
        const audioFileset = await FilesetResolver.forAudioTasks('/models/wasm');
        if (isCancelled) return;

        try {
          const transcriber = await AudioTranscriber.createFromOptions(audioFileset, {
            baseOptions: {
              modelAssetPath: '/models/parakeet_tdt_0.6b_v3_5s_i8_stateful.litertlm',
            },
            sampleRateHz: 16000,
            enableInterimResults: true,
          });
          if (!isCancelled) {
            transcriberRef.current = transcriber;
          }
        } catch {
          console.info('[MediaPipe] 离线 litertlm 大模型未就绪，启用流式语音识别与本地 Whisper 容灾');
        }

        setIsModelLoaded(true);
      } catch (err: unknown) {
        console.warn('MediaPipe Audio 初始化警告:', err);
        setIsModelLoaded(true);
      }
    }

    initMediaPipeAudio();

    return () => {
      isCancelled = true;
      if (transcriberRef.current) {
        try {
          transcriberRef.current.close();
        } catch {}
        transcriberRef.current = null;
      }
    };
  }, []);

  const getFormattedTime = () => {
    const d = new Date();
    return `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}:${String(d.getSeconds()).padStart(2, '0')}`;
  };

  const pushTranscript = useCallback((text: string) => {
    const trimmed = text.trim();
    if (!trimmed) return;
    setHistory((prev) => [
      {
        id: `trans_${Date.now()}_${Math.random().toString(36).substring(2, 7)}`,
        text: trimmed,
        timestamp: getFormattedTime(),
        rawTime: Date.now(),
      },
      ...prev.slice(0, 49),
    ]);
  }, []);

  const cleanupOfflineNodes = useCallback(() => {
    offlineActiveRef.current = false;
    if (scriptNodeRef.current) {
      try {
        scriptNodeRef.current.onaudioprocess = null;
        scriptNodeRef.current.disconnect();
      } catch {}
      scriptNodeRef.current = null;
    }
    if (muteGainRef.current) {
      try {
        muteGainRef.current.disconnect();
      } catch {}
      muteGainRef.current = null;
    }
  }, []);

  // Activate 100% local offline faster-whisper ASR (VAD -> 16kHz WAV -> /api/asr)
  const startOfflineLocalAsr = useCallback(
    async (audioCtx: AudioContext, source: MediaStreamAudioSourceNode): Promise<boolean> => {
      if (offlineActiveRef.current || !isListeningRef.current) return offlineActiveRef.current;

      // Verify local trainer/ASR server is reachable
      try {
        const controller = new AbortController();
        const tid = window.setTimeout(() => controller.abort(), 1500);
        const res = await fetch(`${LOCAL_ASR_BASE}/api/health`, { signal: controller.signal });
        window.clearTimeout(tid);
        if (!res.ok) return false;
      } catch {
        return false;
      }

      if (!isListeningRef.current) return false;

      // Stop cloud SpeechRecognition cleanly so it doesn't fight with offline ASR
      if (recognitionRef.current) {
        try {
          recognitionRef.current.onend = null;
          recognitionRef.current.onerror = null;
          recognitionRef.current.stop();
        } catch {}
        recognitionRef.current = null;
      }

      cleanupOfflineNodes();
      offlineActiveRef.current = true;
      setError(null);
      setLiveText('🎙️ 本地离线语音引擎已接管（免联网）');

      const sampleRate = audioCtx.sampleRate || 48000;
      const bufferSize = 4096;
      const scriptNode = audioCtx.createScriptProcessor(bufferSize, 1, 1);
      const muteGain = audioCtx.createGain();
      muteGain.gain.value = 0; // Silent sink required so WebView2 pumps onaudioprocess

      let preRoll: Float32Array[] = [];
      let speechChunks: Float32Array[] = [];
      let isSpeaking = false;
      let speechStartMs = 0;
      let lastVoiceMs = 0;
      let noiseFloor = 0.008;
      let inFlight = false;

      const flushUtterance = async (chunksToSend: Float32Array[]) => {
        if (chunksToSend.length === 0 || !isListeningRef.current) return;
        const wavBlob = encodeChunksToWav16k(chunksToSend, sampleRate, 16000);
        if (wavBlob.size < 2000) return;

        inFlight = true;
        setLiveText('⏳ 本地离线识别中...');
        try {
          const resp = await fetch(`${LOCAL_ASR_BASE}/api/asr`, {
            method: 'POST',
            headers: { 'Content-Type': 'audio/wav' },
            body: wavBlob,
          });
          if (resp.ok) {
            const data = await resp.json();
            if (isListeningRef.current) {
              setError(null);
              if (data?.text) {
                pushTranscript(data.text);
              }
              setLiveText('');
            }
          } else if (isListeningRef.current) {
            setLiveText('');
          }
        } catch (err) {
          console.warn('[Offline ASR] 本地识别请求异常:', err);
          if (isListeningRef.current) {
            setLiveText('');
          }
        } finally {
          inFlight = false;
        }
      };

      scriptNode.onaudioprocess = (e: AudioProcessingEvent) => {
        if (!isListeningRef.current || !offlineActiveRef.current) return;
        const input = e.inputBuffer.getChannelData(0);
        const copy = new Float32Array(input.length);
        copy.set(input);

        let sumSq = 0;
        for (let i = 0; i < copy.length; i++) {
          sumSq += copy[i] * copy[i];
        }
        const rms = Math.sqrt(sumSq / copy.length);
        const now = performance.now();

        const threshold = Math.max(0.012, Math.min(0.045, noiseFloor * 2.4));

        if (!isSpeaking) {
          // Adapt ambient noise floor slowly while silent
          noiseFloor = noiseFloor * 0.94 + rms * 0.06;
          preRoll.push(copy);
          if (preRoll.length > 4) preRoll.shift(); // ~340ms pre-roll so first syllable isn't clipped

          if (rms > threshold) {
            isSpeaking = true;
            speechStartMs = now;
            lastVoiceMs = now;
            speechChunks = [...preRoll];
            preRoll = [];
            if (!inFlight) {
              setLiveText('🎤 正在聆听（本地离线）...');
            }
          }
        } else {
          speechChunks.push(copy);
          if (rms > threshold * 0.75) {
            lastVoiceMs = now;
          }

          const silenceMs = now - lastVoiceMs;
          const durationMs = now - speechStartMs;
          if (silenceMs >= 650 || durationMs >= 6000) {
            const toSend = speechChunks;
            speechChunks = [];
            isSpeaking = false;
            if (durationMs >= 260) {
              void flushUtterance(toSend);
            } else if (!inFlight) {
              setLiveText('');
            }
          }
        }
      };

      source.connect(scriptNode);
      scriptNode.connect(muteGain);
      muteGain.connect(audioCtx.destination);
      scriptNodeRef.current = scriptNode;
      muteGainRef.current = muteGain;

      // Clear banner after 2.5s if user hasn't spoken yet
      window.setTimeout(() => {
        if (isListeningRef.current && offlineActiveRef.current && !isSpeaking && !inFlight) {
          setLiveText((prev) => (prev.includes('已接管') ? '' : prev));
        }
      }, 2500);

      console.info('[Offline ASR] 云端网络不可达，已无缝切换本地 faster-whisper 离线识别');
      return true;
    },
    [cleanupOfflineNodes, pushTranscript]
  );

  // 2. Start Microphone Audio Capture and Speech Recognition
  const startListening = useCallback(async () => {
    if (isListeningRef.current) return;
    isListeningRef.current = true;
    try {
      setError(null);

      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
      mediaStreamRef.current = stream;

      const AudioCtx = window.AudioContext || (window as any).webkitAudioContext;
      const audioCtx = new AudioCtx();
      if (audioCtx.state === 'suspended') {
        await audioCtx.resume();
      }
      audioContextRef.current = audioCtx;

      const analyser = audioCtx.createAnalyser();
      analyser.fftSize = 64;
      analyserRef.current = analyser;

      const source = audioCtx.createMediaStreamSource(stream);
      source.connect(analyser);

      const dataArray = new Uint8Array(analyser.frequencyBinCount);
      const updateVolume = () => {
        if (!isListeningRef.current) return;
        analyser.getByteFrequencyData(dataArray);
        let sum = 0;
        for (let i = 0; i < dataArray.length; i++) {
          sum += dataArray[i];
        }
        const avg = sum / (dataArray.length * 255);
        setVolume(Math.min(1, avg * 2.2));
        animationFrameRef.current = requestAnimationFrame(updateVolume);
      };

      setIsListening(true);
      animationFrameRef.current = requestAnimationFrame(updateVolume);

      const SpeechRecognition =
        (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition;

      if (SpeechRecognition) {
        const recognition = new SpeechRecognition();
        recognition.continuous = true;
        recognition.interimResults = true;
        recognition.lang = 'zh-CN';

        let fatalError = false;
        let networkRetryCount = 0;

        recognition.onresult = (event: any) => {
          networkRetryCount = 0;
          setError(null);
          let currentInterim = '';
          for (let i = event.resultIndex; i < event.results.length; i++) {
            const transcript = event.results[i][0].transcript;
            if (event.results[i].isFinal) {
              pushTranscript(transcript);
              setLiveText('');
            } else {
              currentInterim += transcript;
            }
          }
          if (currentInterim) {
            setLiveText(currentInterim);
          }
        };

        recognition.onerror = async (event: any) => {
          const code = event?.error || 'unknown';
          if (code === 'no-speech' || code === 'aborted') return;
          console.warn('语音转录识别事件:', code);

          if (code === 'not-allowed' || code === 'service-not-allowed') {
            fatalError = true;
            setError(`语音识别权限/服务受限 (${code})，请检查系统麦克风权限`);
          } else if (code === 'network') {
            // Seamlessly fail over to local offline faster-whisper ASR (no cloud needed!)
            const switched = await startOfflineLocalAsr(audioCtx, source);
            if (switched) {
              fatalError = true; // Offline engine now owns transcription
              return;
            }
            // Local server unavailable: auto-retry with backoff instead of dying permanently
            networkRetryCount += 1;
            setError(`云端语音服务连接波动，正在自动重连 (${networkRetryCount})...`);
          } else if (code === 'audio-capture') {
            fatalError = true;
            setError('麦克风采集失败 (audio-capture)，请检查设备是否被占用');
          } else {
            setError(`语音识别异常 (${code})`);
          }
        };

        recognition.onend = () => {
          if (isListeningRef.current && !fatalError && !offlineActiveRef.current) {
            const delayMs = networkRetryCount > 0 ? Math.min(8000, 1500 * networkRetryCount) : 300;
            retryTimerRef.current = window.setTimeout(() => {
              if (
                isListeningRef.current &&
                !offlineActiveRef.current &&
                recognitionRef.current === recognition
              ) {
                try {
                  recognition.start();
                } catch {}
              }
            }, delayMs);
          }
        };

        recognitionRef.current = recognition;
        recognition.start();
      } else {
        const switched = await startOfflineLocalAsr(audioCtx, source);
        if (!switched) {
          setError('当前环境不支持 SpeechRecognition 且本地离线语音服务未启动');
        }
      }
    } catch (err: unknown) {
      console.error('麦克风开启失败:', err);
      const e = err as Error;
      setError(e.message || '麦克风权限被拒绝或设备不存在');
      setIsListening(false);
      isListeningRef.current = false;
    }
  }, [pushTranscript, startOfflineLocalAsr]);

  // 3. Stop Listening
  const stopListening = useCallback(() => {
    isListeningRef.current = false;
    setIsListening(false);
    setLiveText('');
    setVolume(0);

    if (retryTimerRef.current !== null) {
      window.clearTimeout(retryTimerRef.current);
      retryTimerRef.current = null;
    }

    if (animationFrameRef.current !== null) {
      cancelAnimationFrame(animationFrameRef.current);
      animationFrameRef.current = null;
    }

    cleanupOfflineNodes();

    if (recognitionRef.current) {
      try {
        recognitionRef.current.onend = null;
        recognitionRef.current.onerror = null;
        recognitionRef.current.stop();
      } catch {}
      recognitionRef.current = null;
    }

    if (audioContextRef.current) {
      try {
        audioContextRef.current.close();
      } catch {}
      audioContextRef.current = null;
    }

    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach((track) => track.stop());
      mediaStreamRef.current = null;
    }
  }, [cleanupOfflineNodes]);

  const toggleListening = useCallback(() => {
    if (isListening) {
      stopListening();
    } else {
      startListening();
    }
  }, [isListening, startListening, stopListening]);

  const clearHistory = useCallback(() => {
    setHistory([]);
    setLiveText('');
  }, []);

  useEffect(() => {
    if (autoStart) {
      startListening();
    }
    return () => {
      stopListening();
    };
  }, [autoStart, startListening, stopListening]);

  return {
    isListening,
    isModelLoaded,
    liveText,
    history,
    volume,
    error,
    startListening,
    stopListening,
    toggleListening,
    clearHistory,
  };
}
