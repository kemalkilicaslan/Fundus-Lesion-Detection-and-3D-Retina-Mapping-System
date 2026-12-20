import { defineConfig } from "vitest/config";

// base "./" keeps every URL relative, so the build works on GitHub Pages under /<repo>/ and anywhere else.
export default defineConfig({
  base: "./",
  build: { target: "es2022", chunkSizeWarningLimit: 1500 },
  optimizeDeps: { exclude: ["onnxruntime-web"] },
  test: { environment: "node", include: ["test/**/*.test.ts"] },
});
