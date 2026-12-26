# Deploy LabhTex for free on an Oracle Cloud VM

This folder runs both projects on one small Linux VM behind Caddy with automatic HTTPS:

- **Sootra** (Project 2) → `https://<SOOTRA_HOST>`
- **Tantu** (Project 1) → `https://<TANTU_HOST>`

Caddy obtains and renews Let's Encrypt certificates automatically. The Groq API key is read from `deploy/.env` at runtime, passed only as an environment variable, and is never baked into an image or committed to git.

## Target hardware

Use an **Oracle Cloud Always Free Ampere A1** instance (ARM64):

| Resource | Always Free allowance | Suggested |
|---|---|---|
| Ampere A1 compute | 2 OCPU / 12 GB RAM in total (since 2026) | 2 OCPU / 8–12 GB RAM |
| Block storage | 200 GB in total | 50 GB boot volume |

Both apps are CPU-only. At runtime Sootra uses roughly 2 GB of RAM and Tantu roughly 2.5–3 GB, so an Always Free 1 GB micro instance is not enough. Linux ARM64 wheels exist for PyTorch, torchvision and FAISS — no GPU is required.

## 1. Create the VM

1. Sign up at <https://www.oracle.com/cloud/free/>. A credit/debit card is required for identity verification, but **Always Free** resources are not charged.
2. In the Oracle Cloud console, go to **Compute → Instances → Create instance**.
   - **Image:** Ubuntu 24.04 (or 22.04)
   - **Shape:** `VM.Standard.A1.Flex` (Ampere), e.g. 2 OCPU / 8–12 GB RAM (the Always Free Ampere allowance is 2 OCPU + 12 GB RAM in total)
   - **Networking:** assign a public IPv4 address and save/download the SSH key pair
3. Open the subnet's **Security List → Add Ingress Rules**:
   - Source `0.0.0.0/0`, IP protocol **TCP**, destination port **80**
   - Source `0.0.0.0/0`, IP protocol **TCP**, destination port **443**
   - Optional (HTTP/3): source `0.0.0.0/0`, IP protocol **UDP**, destination port **443**

Only Caddy is public. Do **not** open ports 7860, 8000 or 8010.

> If Oracle reports "Out of host capacity" when creating the Ampere instance, retry later or try another availability domain. Capacity varies by region.

## 2. Install Docker and Git

Connect to the VM and install Docker:

```bash
ssh -i <your-key>.key ubuntu@<PUBLIC_IP>

sudo apt-get update && sudo apt-get install -y git curl
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker "$USER"
newgrp docker
docker --version && docker compose version
```

## 3. Clone the repository and configure it

```bash
git clone https://github.com/PRABAKAR05/LabhTex-.git ~/LabhTex-
cd ~/LabhTex-/deploy
cp .env.example .env
chmod 600 .env
nano .env
```

Edit `.env` (replace the example IP `203.0.113.10` with the VM's public IPv4, with dots changed to dashes):

```dotenv
GROQ_API_KEY=gsk_your_real_key_here
SOOTRA_GROQ_MODEL=openai/gpt-oss-120b
SOOTRA_HOST=sootra.203-0-113-10.sslip.io
TANTU_HOST=tantu.203-0-113-10.sslip.io
```

`sslip.io` is a free wildcard DNS service: for a VM at `203.0.113.10`, `sootra.203-0-113-10.sslip.io` resolves to `203.0.113.10`. No DNS account or domain purchase is needed. Any other hostname whose A record points to the VM (for example a free DuckDNS subdomain) also works.

To check the VM's public IP from inside the VM:

```bash
curl -4 -s https://ifconfig.me; echo
```

## 4. Build and start

```bash
docker compose up -d --build
```

The first build installs the Python dependencies and CPU PyTorch wheels. On first start each app downloads its embedding models from Hugging Face and caches them in the `hf_cache` Docker volume:

- Sootra: `sentence-transformers/all-MiniLM-L6-v2` (~90 MB)
- Tantu: Marqo-FashionSigLIP and the OpenCLIP ViT-B/32 baseline (several hundred MB)

Watch progress and wait for the services to become healthy (first boot can take a few minutes):

```bash
docker compose ps
docker compose logs -f sootra
docker compose logs -f tantu
```

Then verify publicly (use your own hostnames):

```bash
curl -s https://sootra.203-0-113-10.sslip.io/api/health
curl -s https://tantu.203-0-113-10.sslip.io/api/health
```

Open the two URLs in a browser. Caddy issues the HTTPS certificate automatically on first request.

## Operations

Run these commands from `~/LabhTex-/deploy`:

| Task | Command |
|---|---|
| Status | `docker compose ps` |
| Logs | `docker compose logs -f` |
| Restart | `docker compose restart` |
| Update from GitHub | `cd ~/LabhTex- && git pull && cd deploy && docker compose up -d --build` |
| Stop everything | `docker compose down` |
| Change key or hostnames | edit `.env`, then `docker compose up -d` (and `docker compose restart caddy` after changing hostnames) |

Both app containers and Caddy use `restart: unless-stopped`, so the sites come back automatically when the VM reboots. Docker is enabled at boot by its install script; confirm with `sudo systemctl enable docker`.

## Notes and troubleshooting

- **API key safety:** `deploy/.env` is git-ignored. Do not force-add it; never put the Groq key in the image, Dockerfile or compose file. To rotate the key, edit `.env` and run `docker compose up -d sootra`.
- **Groq quota:** the Groq API is free but rate-limited per model per day. The default `openai/gpt-oss-120b` is the model used for the submitted evaluation; if its daily bucket is exhausted, set `SOOTRA_GROQ_MODEL=openai/gpt-oss-20b` in `.env` and run `docker compose up -d sootra` for demos.
- **First request slow / 502:** the apps need a few minutes on first boot to download model weights. Caddy returns 502 until an app is ready; follow `docker compose logs -f`. Later boots are faster because the model cache is kept in the `hf_cache` volume.
- **HTTPS certificate not issued:** make sure ports 80 and 443 are open in the Oracle Security List and in any firewall on the VM (`sudo ufw status`; Oracle's Ubuntu images normally leave iptables open). Also confirm the hostnames resolve to the VM's public IP, e.g. `nslookup sootra.203-0-113-10.sslip.io`.
- **Public IP changes:** Oracle keeps the public IPv4 for the instance lifetime, but if the instance is terminated/recreated the IP may change. Update `SOOTRA_HOST` and `TANTU_HOST` in `.env`, run `docker compose up -d`, and restart Caddy.
- **Rebuild after code changes:** `docker compose up -d --build` reuses cached layers.
- **Memory:** 8 GB RAM is comfortable for both apps together; 4 GB is the practical minimum. Do not run on a 1 GB instance.
