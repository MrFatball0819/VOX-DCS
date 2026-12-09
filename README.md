# VOX-DCS

VOX-DCS is a voice-operated copilot for DCS World. The current beta is intended
for supervised testing in the F-14A and standard F-14B. It recognizes spoken
commands and uses the aircraft's mapped controls and Jester menu to carry them
out. It is not a general-purpose voice assistant, and it should not be relied
on for mission-critical actions.

## What happens when you speak

1. **Record:** Hold the configured ICS/PTT input while saying a command, then
   release it to submit the recording. A pause while holding PTT does not end
   the recording or create another command. Recordings are transcribed in
   order, so a busy queue can delay later commands.
2. **Recognize speech:** The default speech-recognition backend is OpenAI
   Whisper `small.en`. The model downloads on first launch and is then cached
   locally. Recordings with very low audio levels may be skipped; loud
   background or game audio can also be mistaken for speech.
3. **Resolve the command:** VOX-DCS first tries its built-in phrase and menu
   resolver. It uses the spoken action, details such as numbers, and current
   menu context to find a mapped action. When a submenu is already open, you
   can often say just the option. Prefixing a mapped action with “Jester”
   directs menu navigation from the root and can resynchronize the tracked
   menu after manual use.
4. **Use the optional fallback:** If the built-in resolver cannot determine a
   plausible menu action, the app can ask a local Ollama model to choose from
   retrieved candidate actions. The model receives those candidates and their
   menu paths, not permission to invent arbitrary DCS commands. It can return
   “unclear” rather than guess. The fallback is not used for every utterance,
   does not replace speech recognition, and cannot correct a misheard
   transcript. Clear mapped phrases can work without Ollama.
5. **Send the action:** A resolved action is performed using the configured
   DCS key bindings and menu route. The Lua exporter supplies aircraft and
   mission telemetry used by supported state-aware behavior.

Use explicit action words and details. “Navigate to waypoint 1” asks Jester to
select destination steerpoint 1; “restore waypoint 1” and “manually enter
waypoint 1” describe different actions. “Waypoint 1” alone may not provide
enough information to choose between them.

## Quick start

1. Download the latest beta ZIP from
   [GitHub Releases](https://github.com/MrFatball0819/VOX-DCS/releases) and
   extract it to a folder where you can edit its files.
2. Use a Windows 10/11 64-bit PC with DCS World, an F-14A or standard F-14B,
   and a working microphone. Python and Python packages are not required.
3. Install the included DCS Lua exporter by following the
   [beta guide](./V3/1.3/BETA-README.md). Back up your existing `Export.lua`
   and merge/install the exporter as described; do not replace your existing
   file blindly.
4. Decide whether to use the natural-language fallback:
   - **With fallback:** Install [Ollama](https://ollama.com/) and download the
     model once:

     ```powershell
     ollama pull hf.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF:Q4_K_M
     ```

     Start Ollama before VOX-DCS, or enable **Start Ollama with VOX-DCS** in
     the app's Voice Recognition settings. The fallback is enabled by default;
     starting Ollama with the app is a separate setting and is off by default.
   - **Without fallback:** Leave Ollama uninstalled or turn off **Use Ollama
     LLM for ambiguous commands**. Built-in phrase matching remains available.
5. Launch `VOX-DCS-Beta.exe`. Allow time on first launch for the speech model
   to download. An internet connection is needed for that download.
6. Configure the microphone and the ICS/PTT input in the app. In a low-risk
   F-14 mission, hold the configured PTT input, speak one command clearly, and
   release to submit it. Confirm the recognized transcript and action in the
   app before relying on the behavior.

## Ollama fallback and settings

Ollama runs on your PC; VOX-DCS does not send audio or requests to a cloud
inference service. Install the Ollama model above before use, or enable
**Download intent model if missing** to let VOX-DCS fetch it. Model download
and loading may take time. In the app's Voice Recognition settings you can
also disable the fallback, choose whether Ollama runs CPU-only, and set its
CPU inference thread limit.

The fallback only helps with command interpretation after speech has been
transcribed. It is not invoked for unrelated utterances with too little
overlap with supported menu terms, and low-confidence matching does not
automatically select a guessed option. If the transcript itself is wrong,
repeat the command more clearly; for a recurring personal transcription error,
see the `voice_exceptions.json` instructions in the
[beta guide](./V3/1.3/BETA-README.md).

The app's configuration is saved locally in
`%LOCALAPPDATA%\VOX-DCS\config.json`. Disabling the fallback also stops an
Ollama server started and owned by VOX-DCS; a server that was already running
independently is left running.

## Example phrases

- “Navigate to waypoint 1” — asks Jester to select destination steerpoint 1.
- “Press 2” or “option 2” — sends the configured key for menu option 2 on the
  Jester page currently displayed. Use the number shown beside the option;
  supported numbered inputs are 1 through 8.
- For the mapped AN/ARC-182, use the previously tested two-step flow: say
  “Jester, tune manual” to open the frequency menu, then say “251 point 500.”
  The parser also accepts “Jester, tune manual 251 point 500” as one command,
  but that combined flow has not been confirmed in-game.
- If the Jester menu is on an unexpected page, say “Jester” followed by the
  intended mapped action to navigate from the root.
- To exit an open menu without selecting an action, say “close menu.”

### Manual menu selection

If you prefer to follow the Jester wheel one page at a time, look at the menu
currently displayed in DCS and say “press” followed by the number beside the
option (for example, “press 2”); “option 2” is also accepted. This sends the
configured key for that numbered option and does not require Ollama. Check the
visible menu before each selection, especially after navigating it manually.
To return to a known root menu and resynchronize VOX-DCS's tracked route, say
“Jester” followed by a mapped action.

Menu names and supported actions depend on the beta's F-14 mapping. State both
the action and its important details; do not rely on an isolated number or
ambiguous phrase. If no action is selected, check the transcript shown in the
app and retry with clearer wording.

## Limitations and data

- This beta supports the verified F-14A and standard F-14B menu mapping.
  F-14B(U) menu navigation and sequence-input menu handlers are not supported.
- Speech recognition and menu actions can be delayed by CPU load, model
  initialization, or queued recordings. CPU-only recognition is supported;
  a CUDA-capable GPU is optional.
- A voice command may be recognized but not carried out if the aircraft,
  binding, DCS focus, menu state, or required telemetry is not as expected.
  Validate each action in a low-risk mission.
- Recognition and debug logs may contain transcripts or mission context.
  Commands unresolved by the parser can also be retained locally with their
  audio for review. Review diagnostic files before sharing them; unresolved
  recordings are not uploaded.

For exporter installation, configuration options, the full list of current
limitations, and troubleshooting, see the
[full beta guide](./V3/1.3/BETA-README.md).
