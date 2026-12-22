import { defineConfig } from "@playwright/test";

const url = "http://127.0.0.1:8163";
export default defineConfig({
  testDir: "tests",
  workers: 1,
  reporter: "list",
  webServer: {
    cwd: "..",
    command:
      ".venv/bin/python -m uvicorn rag.api:app --host 127.0.0.1 --port 8163",
    url: url + "/health",
    env: {
      RAG_DB: ".data/browser-" + process.pid + ".db",
      RAG_SEED_DEMO: "1",
      RAG_LLM_URL: "",
      RAG_LLM_MODEL: "",
      RAG_API_KEY: "",
      RAG_ALLOWED_HOSTS: "127.0.0.1",
    },
    timeout: 60000,
  },
  use: {
    baseURL: url,
    viewport: { width: 1440, height: 900 },
    launchOptions: { executablePath: process.env.CHROMIUM_PATH },
  },
});
