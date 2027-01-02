import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import { fileURLToPath } from 'node:url';
import { resolve } from 'node:path';

const projectRoot = fileURLToPath(new URL('.', import.meta.url));

export default defineConfig({
  plugins: [react()],
  build: {
    outDir: resolve(
      projectRoot,
      'sharpie/webserver/experiment/static/experiment/dist'
    ),
    emptyOutDir: true,
    rollupOptions: {
      input: resolve(projectRoot, 'sharpie/frontend/src/main.jsx'),
      output: {
        entryFileNames: 'overview.js'
      }
    }
  }
});