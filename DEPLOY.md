# Deploy PedSafe publicly (website + installable app + Android APK)

## 1. Put the code on GitHub (5 min)
1. github.com → **New repository** → name `pedsafe` → Public → Create.
2. On the empty repo page click **uploading an existing file**, drag in everything inside the `pedsafe`
   folder (not the folder itself), **Commit changes**.
   (Or with git: `git init && git add . && git commit -m "PedSafe live" && git branch -M main &&
   git remote add origin https://github.com/<you>/pedsafe.git && git push -u origin main`)

## 2. Deploy on Render (5 min)
**Existing service (safewalk-bo09):** Settings →
* Repository: the repo above, branch `main`
* Build command: `pip install -r requirements-live.txt`
* Start command: `uvicorn app_live.server:app --host 0.0.0.0 --port $PORT`
* Health check path: `/api/health`
→ **Manual Deploy → Deploy latest commit**.

**Or a new one:** Render dashboard → **New → Blueprint** → pick the repo (it reads `render.yaml`).

Check: open `https://<your-app>.onrender.com/api/health` → `{"ok":true,...}`, then the home page.
Free plan note: the server sleeps after 15 min idle and takes ~1 min to wake; open it once before a demo.

## 3. People install it as an app (no store needed)
Share the link. On **Android (Chrome)** the home screen shows **Install PedSafe app** (or ⋮ → Install app).
On **iPhone (Safari)**: Share → Add to Home Screen. It opens full-screen with its own icon; long-press the
icon for **SOS** and **Share live location** shortcuts.

## 4. Downloadable Android APK (optional, 15 min)
1. Go to **pwabuilder.com**, paste `https://<your-app>.onrender.com`, **Start**.
2. **Package for stores → Android → Generate**. Download the zip; it contains a signed `.apk` (for direct
   install / sharing) and an `.aab` (for the Play Store) plus `signing.keystore`. **Keep the keystore safe.**
3. Put `assetlinks.json` from the zip into `app_live/static/.well-known/` and redeploy. The server already
   serves it at `/.well-known/assetlinks.json`, so the app opens without a browser address bar.
4. Share the `.apk` (Google Drive / GitHub Releases). Users allow "install unknown apps" once.
5. Play Store: Google Play Console developer account (one-time US$25), upload the `.aab`, use
   `https://<your-app>.onrender.com/privacy` as the privacy policy URL, declare location use.

## 5. Map
The map is MapLibre GL JS (bundled) with free OpenFreeMap vector tiles from OpenStreetMap: no API key,
no account, no request limits. "Open in Google Maps" navigation still works as a plain link (no key).

## 6. Keep community reports
Render free disks are wiped on redeploy. For permanent reports attach a disk (Starter plan) mounted at
`/var/data` and keep `PEDSAFE_DATA_DIR=/var/data/pedsafe`.

## 7. Turn on shared incident reports for the GitHub Pages site
Community reports and live-tracking links need the Python server (it stores them).
1. Deploy the server on Render (section 2: New -> Blueprint -> this repo). Note its URL,
   e.g. `https://pedsafe-live.onrender.com`, and check `/api/health`.
2. GitHub repo -> Settings -> Secrets and variables -> Actions -> **Variables** -> New repository variable:
   `PEDSAFE_API_URL` = that URL.
3. Actions -> Deploy PedSafe to GitHub Pages -> Run workflow.
The Pages site then shows the Reports chip, lets people report unsafe spots, and lowers route scores near
confirmed reports (always labelled "unverified"). Without it, everything else still works.
