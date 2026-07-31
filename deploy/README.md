# EC2 Deployment

Target: Ubuntu 22.04/24.04 on EC2, nginx terminating HTTPS on your own domain,
uvicorn on `127.0.0.1:8000` behind it, managed by systemd.

A `t3.small` is plenty — the model is ~1.3 MB and scores 6,000 rows in ~0.4 s. Use
`t3.small` rather than `t3.micro`: two uvicorn workers plus LightGBM need more than
1 GB during load.

## 1. Security group

| Type | Port | Source | Why |
|---|---|---|---|
| HTTP | 80 | 0.0.0.0/0 | certbot challenge + redirect to HTTPS |
| HTTPS | 443 | 0.0.0.0/0 | the evaluator must reach this |
| SSH | 22 | *your IP only* | admin |

Port 8000 stays closed — uvicorn binds to loopback only.

Point your domain's **A record** at the instance's Elastic IP. Allocate an
**Elastic IP** and associate it: a default public IP changes on stop/start, which
would silently break the endpoint mid-evaluation.

## 2. Install

```bash
sudo apt update && sudo apt install -y python3.11 python3.11-venv nginx git libgomp1
```

`libgomp1` is required — LightGBM links against OpenMP, and without it `import lightgbm`
fails with `libgomp.so.1: cannot open shared object file` on a minimal AMI.

```bash
sudo mkdir -p /opt/credit-risk && sudo chown ubuntu:ubuntu /opt/credit-risk
cd /opt/credit-risk
# copy the repo here (git clone, scp, or rsync)

python3.11 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
mkdir -p outputs
```

Files that must be present: `model.pkl`, `credit_risk_model.py` (the pickle imports it),
`src/`, `requirements.txt`.

Verify the artifact loads before wiring up the service:

```bash
.venv/bin/python -c "import joblib; m = joblib.load('model.pkl'); print(m)"
```

## 3. systemd

```bash
sudo cp deploy/credit-risk-api.service /etc/systemd/system/
sudo sed -i 's|https://your-domain.example.com|https://YOUR_REAL_DOMAIN|' \
    /etc/systemd/system/credit-risk-api.service
sudo systemctl daemon-reload
sudo systemctl enable --now credit-risk-api
sudo systemctl status credit-risk-api
curl -s localhost:8000/health
```

`enable` matters: it restarts the service on instance reboot, which is part of the
"available without manual intervention" criterion.

## 4. nginx + HTTPS

```bash
sudo cp deploy/nginx.conf /etc/nginx/sites-available/credit-risk
sudo sed -i 's|your-domain.example.com|YOUR_REAL_DOMAIN|g' /etc/nginx/sites-available/credit-risk
sudo ln -sf /etc/nginx/sites-available/credit-risk /etc/nginx/sites-enabled/
sudo rm -f /etc/nginx/sites-enabled/default
sudo nginx -t && sudo systemctl reload nginx

sudo apt install -y certbot python3-certbot-nginx
sudo certbot --nginx -d YOUR_REAL_DOMAIN --agree-tos -m you@example.com --redirect
sudo systemctl list-timers | grep certbot   # confirm auto-renewal is armed
```

## 5. Verify from outside the instance

```bash
curl -s https://YOUR_REAL_DOMAIN/health

curl -s -X POST https://YOUR_REAL_DOMAIN/predict \
  -H "Content-Type: application/json" \
  -d '{"inputFile":"https://raw.githubusercontent.com/.../test.csv"}'
```

Then **fetch the returned `outputFile` URL from a machine that is not the server** and
confirm it downloads. This is the step most likely to be missed: scoring can succeed
while `PUBLIC_BASE_URL` still points at `localhost`, producing a response that looks
correct but whose link the evaluator cannot open.

Full remote suite:

```bash
API_URL=https://YOUR_REAL_DOMAIN python tests/test_api.py
```

## 6. Keep it alive during evaluation

`Restart=always` covers process crashes. Add a cron watchdog for anything systemd
cannot see (a hung worker still holding the port):

```bash
*/5 * * * * curl -fsS --max-time 10 https://YOUR_REAL_DOMAIN/health > /dev/null \
    || systemctl restart credit-risk-api
```

Logs: `sudo journalctl -u credit-risk-api -f`

## Configuration reference

| Variable | Default | Notes |
|---|---|---|
| `PUBLIC_BASE_URL` | derived from request | **Set this.** Origin embedded in `outputFile`. |
| `MODEL_PATH` | `./model.pkl` | |
| `OUTPUT_DIR` | `./outputs` | Must be writable; `ReadWritePaths` in the unit. |
| `ALLOW_PRIVATE_URLS` | `0` | Keep `0` in production — SSRF guard for instance metadata. |
| `DOWNLOAD_TIMEOUT` | `60` | Seconds to fetch `inputFile`. |
| `MAX_DOWNLOAD_BYTES` | `268435456` | 256 MB cap. |
| `OUTPUT_RETENTION_HOURS` | `72` | Generated CSVs swept after this. |
