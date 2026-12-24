import { defineConfig, loadEnv } from 'vite';
import react from '@vitejs/plugin-react';

// Vite config: React plugin, dev server on 5173, Vitest with jsdom.
// `/api` is proxied to the FastAPI backend (VITE_BACKEND_URL or localhost:8000)
// for both dev and preview so the frontend uses same-origin API-relative URLs.
export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), '');
  const backendUrl = (env.VITE_BACKEND_URL || 'http://localhost:8000').replace(/\/+$/, '');
  const proxy = {
    '/api': {
      target: backendUrl,
      changeOrigin: true,
    },
  };

  return {
    plugins: [react()],
    server: {
      port: 5173,
      host: '0.0.0.0',
      proxy,
    },
    preview: {
      port: 4173,
      host: '0.0.0.0',
      proxy,
    },
    test: {
      environment: 'jsdom',
      globals: true,
      setupFiles: ['./src/test/setup.ts'],
      css: false,
    },
  };
});
