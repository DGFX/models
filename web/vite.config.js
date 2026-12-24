import { defineConfig, loadEnv } from "vite";

export default defineConfig(({ mode }) => {
  const { API_ORIGIN } = loadEnv(mode, "web", "API_ORIGIN");
  return {
    build: {
      chunkSizeWarningLimit: 1300,
      rolldownOptions: { checks: { moduleLevelDirective: false } },
    },
    server: {
      host: "127.0.0.1",
      proxy: API_ORIGIN && {
        "/api": {
          target: API_ORIGIN,
          changeOrigin: true,
          headers: { origin: API_ORIGIN },
        },
      },
    },
  };
});
