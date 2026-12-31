import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
export default defineConfig({
  plugins: [react()],
  build: {
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (/node_modules\/(react|react-dom|scheduler)\//.test(id))
            return "react";
          if (id.includes("node_modules/antd/")) return "antd";
          if (id.includes("node_modules/@rc-component/")) return "antd";
        },
      },
    },
  },
  server: {
    proxy: {
      "/api": { target: "ws://127.0.0.1:8000", ws: true, changeOrigin: false },
    },
  },
});
