# VOX-DCS

VOX-DCS is a voice-operated excuting copilot for DCS World. The current beta is for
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

## Example phrases

You do not always need to repeat the menu label exactly. Try clear phrases
that include the action and the important details:

- “Navigate to waypoint 1” asks Jester to select destination steerpoint 1.
- For the AN/ARC-182, say “Jester, tune manual 251 point 500” in one go, or
  say “Jester, tune manual” first and then “251 point 500.”

Similar phrases can mean different things: “navigate to waypoint 1,” “restore
waypoint 1,” and “manually enter waypoint 1” refer to different actions.
“Waypoint 1” by itself may be ambiguous. If a command is misunderstood, try
again with the action and details stated more clearly.

This is a beta: test in a low-risk mission and do not rely on it for
mission-critical actions. See the [full beta guide](./V3/1.3/BETA-README.md)
for exporter installation, configuration, limitations, and troubleshooting.
