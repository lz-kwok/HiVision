import { defineConfig, Plugin } from 'vite';
import react from '@vitejs/plugin-react';
import { viteStaticCopy } from 'vite-plugin-static-copy';
import { spawn, ChildProcess } from 'node:child_process';
import net from 'node:net';
import path from 'node:path';
import fs from 'node:fs';

function autoStartTrainerPlugin(): Plugin {
  let trainerProc: ChildProcess | null = null;
  let checked = false;

  const isPortOpen = (port: number) =>
    new Promise<boolean>((resolve) => {
      const sock = net.connect({ host: '127.0.0.1', port });
      sock.setTimeout(200);
      sock.once('connect', () => {
        sock.destroy();
        resolve(true);
      });
      sock.once('error', () => {
        sock.destroy();
        resolve(false);
      });
      sock.once('timeout', () => {
        sock.destroy();
        resolve(false);
      });
    });

  return {
    name: 'auto-start-local-trainer',
    configureServer(server) {
      if (checked) return;
      checked = true;

      isPortOpen(8765).then((open) => {
        if (open) return;
        const scriptPath = path.resolve(__dirname, 'trainer', 'server.py');
        if (!fs.existsSync(scriptPath)) return;
        const venvPy = 'J:\\Cache\\venvs\\mediapipe_env\\Scripts\\python.exe';
        const pyBin = fs.existsSync(venvPy) ? venvPy : 'python';

        trainerProc = spawn(pyBin, [scriptPath], {
          cwd: path.resolve(__dirname, 'trainer'),
          windowsHide: true,
          stdio: 'ignore',
          env: {
            ...process.env,
            YOLO_CONFIG_DIR: 'J:\\Cache\\ultralytics',
            TORCH_HOME: 'J:\\Cache\\torch',
            HF_HOME: 'J:\\Cache\\huggingface',
            TEMP: 'J:\\Cache\\tmp',
            TMP: 'J:\\Cache\\tmp',
          },
        });
        trainerProc.unref();
      });

      server.httpServer?.once('close', () => {
        if (trainerProc && !trainerProc.killed) {
          try {
            trainerProc.kill();
          } catch {}
        }
      });
    },
  };
}

export default defineConfig({
  plugins: [
    autoStartTrainerPlugin(),
    react(),
    viteStaticCopy({
      targets: [
        {
          src: 'node_modules/onnxruntime-web/dist/*.wasm',
          dest: 'ort-wasm',
          rename: { stripBase: true },
        },
        {
          src: 'node_modules/onnxruntime-web/dist/*.mjs',
          dest: 'ort-wasm',
          rename: { stripBase: true },
        },
      ],
    }),
  ],
  clearScreen: false,
  server: {
    port: 1420,
    strictPort: true,
    headers: {
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'require-corp',
    },
  },
  optimizeDeps: {
    exclude: ['onnxruntime-web'],
  },
  envPrefix: ['VITE_', 'TAURI_ENV_*'],
  build: {
    target: process.env.TAURI_ENV_PLATFORM == 'windows' ? 'chrome105' : 'safari13',
    minify: !process.env.TAURI_ENV_DEBUG ? 'esbuild' : false,
    sourcemap: !!process.env.TAURI_ENV_DEBUG,
  },
});
