// pm2 process definition.
//   pm2 start deploy/ecosystem.config.js
//   pm2 save && pm2 startup     <- required, or the app will NOT survive a reboot
//
// `--interpreter none` matters: without it pm2 assumes a Node script and tries to
// run the uvicorn launcher through node, which fails immediately.

module.exports = {
  apps: [
    {
      name: "credit-risk-api",
      cwd: "/opt/credit-risk",
      script: "/opt/credit-risk/.venv/bin/uvicorn",
      interpreter: "none",
      args: [
        "src.api.main:app",
        "--host", "127.0.0.1",
        "--port", "8000",
        "--workers", "2",
        "--proxy-headers",
        "--forwarded-allow-ips", "127.0.0.1",
        "--timeout-keep-alive", "75",
      ].join(" "),

      // These override anything in .env (config.py loads dotenv with override=False),
      // so a stray dev .env copied to the server cannot re-enable the SSRF hole.
      env: {
        PUBLIC_BASE_URL: "https://itpl.texotic.in",
        MODEL_PATH: "/opt/credit-risk/model.pkl",
        OUTPUT_DIR: "/opt/credit-risk/outputs",
        ALLOW_PRIVATE_URLS: "0",
        OUTPUT_RETENTION_HOURS: "72",
        PYTHONUNBUFFERED: "1",
      },

      autorestart: true,
      max_restarts: 50,
      restart_delay: 3000,
      max_memory_restart: "900M",

      merge_logs: true,
      time: true,
      out_file: "/var/log/credit-risk/out.log",
      error_file: "/var/log/credit-risk/err.log",
    },
  ],
};
