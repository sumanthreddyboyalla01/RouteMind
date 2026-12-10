import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

export default defineConfig({
  base: "./",
  plugins: [react(), tailwindcss()],
  define: {
    "import.meta.env.VITE_DEMO_ONLY": JSON.stringify("true"),
  },
  build: {
    outDir: "dist-demo",
    emptyOutDir: true,
    rollupOptions: {
      output: {
        manualChunks: {
          vendor_charts: ["recharts"],
          vendor_icons: ["lucide-react"],
        },
      },
    },
  },
});
