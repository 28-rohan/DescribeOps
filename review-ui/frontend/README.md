# DescribeOps review studio

Run the API and frontend as described in the [repository README](../../README.md). This is a trusted, single-user local tool. Use Node 22 or later. Run the following from this directory to check the web app.

```sh
npm ci
npm run lint
npm run build
```

## Live browser regression

Start the API at 127.0.0.1:8000 and the frontend at 127.0.0.1:3000. Install Chrome and the local models. Each test creates a fresh upload and run and uses the local GPU. The fixture is a 15-second, three-shot excerpt of the included Sintel clip (Blender Foundation, CC BY). The test assumes two scheduled lines. Different model generations may require different decisions.

In PowerShell, from this directory, run

```powershell
$env:STUDIO_CLIP = Join-Path $env:TEMP "describeops-studio-sintel.mp4"
ffmpeg -ss 44.5 -i ../../eval/golden/sintel_clip.mp4 -t 15 -vf scale=640:-2 -c:v libx264 -c:a aac $env:STUDIO_CLIP
npm run test:e2e
```

Set `STUDIO_RESULTS` to a local scratch directory to retain screenshots and the downloaded file. The test is skipped when `STUDIO_CLIP` is absent. CI checks lint, builds the frontend and runs API tests separately. The GPU workflow runs locally.

Use **Listen** for the selected draft. Use **Preview mix** for the saved video and voice mix. Playback may initially take time while the server renders audio. **Original** switches back to the uploaded soundtrack. Browser support for codecs other than H.264 video and AAC audio varies.
