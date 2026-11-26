---
title: Gun Detect
emoji: 🚀
colorFrom: yellow
colorTo: yellow
sdk: streamlit
sdk_version: 1.37.0
app_file: app.py
pinned: false
license: mit
---

Check out the configuration reference at https://huggingface.co/docs/hub/spaces-config-reference

## Run locally

Install the dependencies and start the app from this folder:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Use the **Image**, **Video**, and **Live camera** tabs to select an input mode. Video detection analyzes each frame and may take some time. Live camera access requires browser permission and a secure context (localhost or HTTPS).

When opening the app from a phone, use a trusted HTTPS address. Browsers block live camera access on plain HTTP LAN addresses such as `http://192.168.x.x`; in that case, the Live camera tab offers a still-photo capture fallback.

### Enable live camera on a phone over Wi-Fi

On Windows, install [mkcert](https://github.com/FiloSottile/mkcert), then run these commands from the app folder (replace `192.168.1.3` with the computer's current LAN IP):

```powershell
mkcert -install
mkcert -cert-file local-cert.pem -key-file local-key.pem 192.168.1.3
mkcert -CAROOT
```

Install the `rootCA.pem` from the directory printed by `mkcert -CAROOT` on the phone as a trusted CA certificate. Keep `rootCA-key.pem` private. Then start the app with:

```powershell
python -m streamlit run app.py --server.address 0.0.0.0 --server.port 8503 --server.sslCertFile local-cert.pem --server.sslKeyFile local-key.pem
```

Open `https://192.168.1.3:8503` on the phone. The phone and computer must be on the same trusted network.
