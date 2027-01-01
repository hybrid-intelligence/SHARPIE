import { defineConfig } from 'vitest/config';

export default defineConfig({
  test: {
    environment: 'jsdom',
    include: ['tests/**/*.test.js'],
    clearMocks: true,
    restoreMocks: true,
    coverage: {
      provider: "v8",
      reporter: ["text", "html"],
      include: ["**/websocket.js", "**/inputListener.js"],
      exclude: ["**/*.test.js", "**/*.spec.js"],
    },
  },
});