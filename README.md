# VOX-DCS

VOX-DCS is a voice-controlled copilot for DCS World. The current beta is for
supervised testing in the F-14A and standard F-14B.

## Quick start

1. Download the latest beta ZIP from [GitHub Releases](https://github.com/MrFatball0819/VOX-DCS/releases)
   and extract it to a folder you can edit.
2. Use a Windows 10/11 64-bit PC with DCS World, an F-14A or standard F-14B,
   and a working microphone. Python is not required.
3. Install the included DCS Lua exporter by following the
   [beta guide](./V3/1.3/BETA-README.md). Back up your existing `Export.lua`;
   do not replace it.
4. For natural-language command fallback, install Ollama and download its
   model once:

   ```powershell
   ollama pull hf.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF:Q4_K_M
   ```

5. Start Ollama, then launch `VOX-DCS-Beta.exe`. On first launch, allow time
   for the speech-recognition model to download.
6. Configure your microphone and ICS/PTT binding in the app. In a low-risk
   F-14 mission, hold the configured PTT binding while speaking one command,
   then release it to submit.

This is a beta: test in a low-risk mission and do not rely on it for
mission-critical actions. See the [full beta guide](./V3/1.3/BETA-README.md)
for exporter installation, configuration, limitations, and troubleshooting.
