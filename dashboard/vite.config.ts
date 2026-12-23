import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The dashboard is a read-only client of the crucible API. In dev, proxy API
// calls to the FastAPI server so the SPA and API share an origin.
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      // Match the API's IPv4 bind; localhost can resolve to IPv6 (::1).
      "/runs": "http://127.0.0.1:8000",
      "/health": "http://127.0.0.1:8000",
    },
  },
});
