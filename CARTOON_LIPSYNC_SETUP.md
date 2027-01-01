# Cartoon Lip Sync integration

The stickman renderer can optionally use the offline Cartoon Lip Sync CLI to analyse each dialogue audio track into continuous jaw/lip curves. Those curves drive the existing procedural Stickman mouth while the character body and scene animation remain in the current renderer.

## GitHub Actions test

Run **Actions → Cartoon Lip Sync Windows Test → Run workflow** on the `camping-cartoon-test` branch. The workflow downloads the official Windows x64 release, verifies its published SHA-256 digest, renders one Urdu scene, and uploads an MP4 artifact. YouTube upload is explicitly disabled.

## Run locally on Windows

Set the path to the portable app's executable in PowerShell before starting the project:

```powershell
$env:CARTOON_LIPSYNC_EXE = "C:\Path\To\CartoonLipSync.exe"
$env:CARTOON_LIPSYNC_REQUIRED = "true"
python main.py
```

If `CARTOON_LIPSYNC_EXE` is not set, the project safely keeps its built-in mouth animation. Set `CARTOON_LIPSYNC_REQUIRED=true` to make a test fail rather than silently fall back if the CLI cannot be run.

The CLI analyses audio into mouth-control curves; it does not directly lip-sync an arbitrary PixVerse MP4. The integration applies those curves to the project's own animated Stickman rig. Urdu pronunciation quality still needs a short visual test before relying on it for full videos.

Cartoon Lip Sync source/release: https://github.com/luna-park/Cartoon-Lip-Sync
