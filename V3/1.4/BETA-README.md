# VOX-DCS 1.4.2-beta.1

This is a limited beta build for supervised testing with the DCS F-14A/B.
`VOX-DCS-Beta.exe` is a single-file Windows application with compiled
application code; it extracts its bundled runtime to a temporary folder when
launched. No `_internal` folder or Python source files are distributed. The
ZIP also contains an editable `voice_exceptions.json` beside the EXE, the
separate DCS Lua exporter, an optional notification hook, and this guide.
Extract the ZIP, install the exporter as described below, then launch the EXE
directly.

## Requirements on the tester's PC

- Windows 10/11 64-bit, DCS World, and an F-14A or standard F-14B module.
- Microsoft Visual C++ Redistributable for Visual Studio 2015–2022 (x64), if
  it is not already installed.
- A normal DCS Saved Games profile named `DCS` or `DCS.openbeta`; those are
  the profiles currently detected automatically for pilot keyboard diffs.
- A microphone and a working input device for the ICS/PTT binding configured
  in the app. Run the app as a normal desktop user; do not run it elevated
  unless DCS is also elevated.
- Internet access on first launch to download OpenAI Whisper's `small.en`
  speech-recognition model. The model is then cached locally.
- Ollama installed and running locally for the natural-language fallback.
  Fetch the model once with:

  ```powershell
  ollama pull hf.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF:Q4_K_M
  ```

No Python installation or Python packages are required: the application,
Python runtime, and its Python libraries are bundled in the EXE. Compiling the
application code makes casual source browsing harder, but does not prevent
reverse engineering or deliberate modification. The ICS/PTT setting is saved
separately at `%LOCALAPPDATA%\VOX-DCS\config.json` and is retained when the EXE
is replaced or moved. The default model uses no Ollama account or cloud inference.
When **Use Ollama LLM for ambiguous commands** is enabled, local Ollama is only
called when the built-in phrase resolver cannot map a command. Disable the
toggle to use phrase matching only; the setting is saved in
`%LOCALAPPDATA%\VOX-DCS\config.json`. Disabling it also stops an Ollama server
owned by VOX-DCS; an independently running server is left untouched. Exact
mapped phrases can work without Ollama.
Model-selected leaf actions also require transcript words to be supported by
the selected action's known phrases or menu path; other wording may be rejected.
The two identically labeled relative NAVGRID +180-degree options are treated as
equivalent: slot 1 is preferred, or slot 5 when slot 1 has no binding. This
equivalence still needs in-game confirmation.

The intent model is stored separately by Ollama. In **Voice Recognition**,
choose an installed model from **Ollama intent model**; the selection is saved
and applies to new commands without restarting. Use **Refresh** after starting
Ollama or installing another model. The saved selection remains available if
Ollama is offline or the model is missing. An Ollama-compatible Hugging Face
GGUF model can be selected once available to Ollama; a GGUF downloaded from a
GitHub release must first be imported as an Ollama model. Check the behavior and
privacy policy of any alternative model: an Ollama cloud model can send
transcripts to a remote service. The app does not download the experimental
Jester adapter or change the default model automatically.

For troubleshooting, add `"debug_logging": true` to that `config.json` and
restart VOX-DCS. The app appends UTC-timestamped state, voice, parser, and
lifecycle messages to `%LOCALAPPDATA%\VOX-DCS\debug.log`. Performance messages
include Whisper queue/transcription time, transcript-dispatch wait, and parser
handling time. New recognition records also capture the selected menu action,
resolution method, Ollama request time and CPU/GPU mode, ASR inference device,
and configured CPU inference-thread limit. Set the flag to `false` (or remove
it) to disable file logging.
The log can include recognized speech, so review it before sharing.

## Optional in-game unrecognized-command notice

The **Voice Recognition** tab offers **Show unrecognized command notice in
DCS**, off by default. When enabled, it shows a brief local message after the
final recognition attempt cannot match a command. It does not report blocked
commands, transcription errors, or Jester's response.

To use it, copy `vox_dcs_notifications.lua` from the build output (or
`Scripts\vox_dcs_notifications.lua` in the source tree) to your active Saved
Games profile's `Scripts\Hooks` directory, creating that directory if needed.
Leave existing hooks and the exporter untouched, then restart DCS. To remove
it, delete only `vox_dcs_notifications.lua` from `Scripts\Hooks` and restart
DCS. The toggle is saved in `%LOCALAPPDATA%\VOX-DCS\config.json`.

The hook listens on local UDP port 47871 only while a mission is running and
not paused, checking for events at most 36 times per second. It accepts only a
fixed event, never speech or executable commands; local processes can
nevertheless send that event because it is not authenticated.
Failures to reach the hook are reported in VOX-DCS's activity log. A basic
display prototype and a direct test event through the completed hook were
tested in one single-player session. Rudder sticking was reported with the
hook installed; the updated window lifecycle is experimental and needs
in-game testing. Full voice-to-display operation, multiplayer, VR, fullscreen
behavior, and integrity-check compatibility also require testing. A Saved
Games hook is not a guarantee of IC compatibility.

The ZIP contains a large single-file executable; first launch takes longer
because it extracts its runtime to a temporary folder. Allow additional disk
space for that temporary extraction and the Whisper and Ollama model
downloads. CPU-only speech recognition is supported; a CUDA-capable GPU is
optional.

The source currently defaults to `small.en` instead of `base.en` for improved
recognition at a higher CPU and memory cost. On CPU-only systems, expect slower
transcription; compare the added accuracy with the machine's response time
during testing.

Use the configured ICS/PTT binding as the command boundary: hold it while
speaking one command, then release. The microphone continues recording for
2 seconds after release for OpenAI Whisper and Sherpa-ONNX Jester Synthetic,
and 1 second for experimental Parakeet, before transcription. This adds the
tail duration to response latency and includes nearby speech or sounds during
that time. Faster-whisper submits immediately on release, so keep PTT held until
you finish speaking. Pressing PTT again during a tail submits
the previous recording early and starts a separate command. Pauses while holding
PTT do not split the audio into separate commands. Transcription remains
sequential, so later recordings may wait in the queue; an open-menu timeout is
suspended while PTT is held, the tail is recording, or voice work is queued
or processing.
Recordings below the -45 dBFS whole-recording RMS threshold are skipped before
transcription. Quiet speech or a short command surrounded by a long pause may
also fall below it, while microphone or game audio above it can still be
recognized as speech. Microphone boost affects the level used by this check.

## Development ASR comparison

The **Voice Recognition** tab offers Whisper `small.en`, **faster-whisper
medium.en (CPU)**, **Parakeet TDT V2 INT8 (experimental)**, and **Sherpa-ONNX
Jester Synthetic (experimental)**. When Whisper is selected, **Use faster-whisper**
switches between OpenAI Whisper and faster-whisper with the same `small.en`
model. Select **faster-whisper medium.en (CPU)** separately to try the larger
English model; it may be substantially slower and use more memory than small,
and is downloaded on first use if not already cached.
All speech-recognition backends are forced to CPU; faster-whisper uses int8.
The vocabulary prompt applies to either Whisper implementation. The selected
backend, prompt preference, and thread limit are saved in
`%LOCALAPPDATA%\VOX-DCS\config.json`. This is a development comparison, not a
claim that either Whisper implementation is more accurate.

Experimental Parakeet runs on CPU and downloads its pinned INT8 model from
Hugging Face on first use. The packaged app shows a loading status but no
download progress bar. Source runs require `requirements-sherpa-onnx.txt`
installed in the app environment. It uses static domain hotwords at a 1.5
boost; it does not use active-menu hints, phonetic boosts, or automatic
fuzzy corrections. Test it under supervision: recognition or subsequent command
matching may be wrong. The voice-correction editor applies to all backends,
including faster-whisper, so changes there are not isolated to Parakeet.

The Jester Synthetic option is also opt-in and does not replace the other
models. For source runs, install `requirements-sherpa-onnx.txt` in the app's
Python environment. Place the synthetic candidate's `encoder.onnx`, `decoder.onnx`,
`joiner.onnx`, `tokens.txt`, and matching `bpe.model` in
`%LOCALAPPDATA%\VOX-DCS\asr-sherpa\sherpa-onnx-jester-synthetic-experimental`.
It uses static and active-menu hotwords;
the additional shortlist used in offline experiments is not enabled. Missing
files produce an error rather than a fallback or download. The model was trained
on synthetic speech, not the user's recorded voice, and is not bundled.
Its small real-speaker evaluation does not establish reliable command execution;
test with supervision before relying on it.

Previously saved Streaming Zipformer or Jester Wheel selections migrate to
faster-whisper small.en (CPU), with a notice in the activity log.

The source tree also includes experimental full-wheel ASR tools under
`tools/`: `asr_wheel_inventory.py` exports parser-recognized wheel phrases,
`asr_wheel_corpus.py` generates local Piper recordings with separate training
and test voices, `asr_wheel_train.py` fine-tunes a separate Icefall
checkpoint, and `asr_wheel_evaluate.py` compares held-out transcripts.
Run each tool with `--help` for its inputs. These tools require a separate
training environment and do not replace the application's model. Their
synthetic 1.5-second silence tail is not the same as the live microphone tail.
The inventory does not enumerate arbitrary dynamic frequencies or codes.
Synthetic-only results do not establish accuracy on real speakers, microphones
or cockpit noise, or measure false actions. Check the licenses and attribution
of all source voice models before distributing any derived data or model.

Building this version requires faster-whisper and the Sherpa-ONNX dependencies
in the build Python environment. Install both
`requirements-faster-whisper.txt` and `requirements-sherpa-onnx.txt` before
running `Build-Beta.ps1`. The build targets a generic x86-64 instruction set
for compiled code and Zig's linked runtime, isolates the Zig cache, and verifies
the embedded application data to prevent stale executables. Bundled libraries
may have their own CPU requirements. To preserve an existing build, pass a
separate output directory with `-OutputDirectory`.

The **Build Windows beta** GitHub Actions workflow can also be started manually.
It uses the pinned Windows build requirements, runs focused tests, and uploads
a ZIP and SHA-256 checksum as a seven-day workflow artifact; it does not publish
a release. The workflow file must be present on the default branch before it
can be manually started. Select the intended source branch when starting it.
The artifact still requires testing on the target hardware.

faster-whisper uses
CTranslate2 with CPU int8 inference. The
application explicitly places every speech-recognition model on the CPU and
does not select CUDA for ASR.

The Voice Recognition tab has separate ASR and Ollama CPU thread limits,
each settable to 2, 4, 6, or 8. Both default to 4; existing configurations
retain their previous shared limit for both. These are separate inference
settings, not a combined CPU reservation or a guarantee against stuttering.
ASR thread changes take effect before the next transcription; a loaded
faster-whisper or Sherpa model is reloaded with the new limit when next used.
CPU-only Ollama uses its updated limit on its next request. The Configuration tab also
lets you choose an input microphone instead of following Windows' changing
default device. Microphone selection is saved in the same config file and takes
effect immediately. VOX-DCS keeps monitoring and retries if the selected
microphone disconnects. The device list includes one entry per
capture endpoint Windows reports as active; unavailable or disabled endpoints and
duplicate PortAudio aliases are omitted. Windows WASAPI inputs are disabled
for microphone capture; VOX-DCS uses DirectSound or MME aliases instead. A
saved selection is stored by device name and host API, not by PortAudio's
unstable numeric index. Saved WASAPI selections are remapped to another active
backend for the same microphone when available. Existing configs that only
stored a device index require selecting the microphone again once after
updating.
Choose **System Default** to follow Windows again.
The Voice Recognition tab also provides a 0–20 dB microphone boost. It
applies immediately, is saved in the same config file, and limits amplified
samples to the supported audio range; high boost can therefore distort loud
audio.

The faster-whisper backend uses CPU int8 inference and does not initialize or
probe CUDA. Existing configurations using the original CPU Whisper backend
are migrated once to faster-whisper; you can switch back to the original
backend in Voice Recognition settings.

Changing **Start Ollama with VOX-DCS** applies immediately: enabling it starts
or prepares Ollama, and disabling it stops an Ollama process tree owned by
VOX-DCS. Changing **Download intent model if missing** also applies
immediately. Closing the app terminates any owned Ollama process tree,
including its `llama-server` children. An Ollama server already running
independently is not terminated.

Each transcription attempt, including empty transcripts and transcription
errors, is appended as one JSON object per line to
`%LOCALAPPDATA%\VOX-DCS\transcription_results.jsonl`. Records include the
backend/model, Whisper prompt state and text, raw transcript, parser-normalized
text, telemetry context, action-result category, and parser/action logs.
Updated records also include structured command diagnostics and inference
resource settings.
Audio is not added to this file; unresolved-command recordings remain
separate. The JSONL file may contain recognized speech and mission context, so
review it before sharing.

## Voice recognition trade-off

Whisper receives a short, prioritized vocabulary prompt rather than every
label in every menu. The prompt reserves at most 88 Whisper tokens for
F-14-specific terms and broadly shared acoustic contrasts, including radar
abbreviations, Break/Brake Lock, TID/TLD Range, and Target Ahead variants.
Active-menu context is then added up to a 128-token total. When a submenu is
already active, its name and immediate options are added as recognition context.
Less common non-combat menu labels may be transcribed less reliably; pilots
can navigate those menus and speak the visible option. This avoids loading or
processing the entire menu vocabulary for every command and does not run an
extra recognition pass.
When a command clearly names a submenu and an exact option, the menu intent is
weighted above its option arguments and the matching leaf can be selected. If
weighted scoring leaves several similarly likely actions, the local intent
model receives only those candidate actions and their full menu paths. It must
interpret the operation semantically and report when the intent is unclear;
numbered options still have to match the transcript. Shared acoustic
contrasts in the prompt guide recognition but do not rewrite transcripts.
Transcript variants specific to a pilot's accent, microphone, or speech pattern
belong only in that pilot's `voice_exceptions.json`; the shared parser does not
maintain a growing list.

Menu intent resolution scores the transcript against menu-action phrases using
inverse-frequency word weights, so distinctive terms count more than common
words such as “radar” or “menu.” It combines weighted precision and recall,
adds a small active-menu context boost, and acts only when the best candidate
clears a confidence threshold and a margin over the runner-up. Ambiguous or
plausible paraphrased commands can continue to the local intent model when they have enough weighted
overlap with menu terms. Unrelated low-overlap transcripts skip model
inference, and low-confidence scores do not trigger guessed leaf selections.
“Waypoint” is normalized to “WPT” when retrieving Navigation candidates, so
unrelated numbered actions do not crowd out waypoint requests; the local model
still distinguishes the specific Navigation action.
For example, “navigate to waypoint 1” should select the destination steerpoint
candidate, while “restore waypoint 1” and “manually enter waypoint 1” refer to
different actions. “Waypoint 1” alone remains ambiguous when multiple paths
offer that option. The parser also recognizes “steer point” as “steerpoint”
and “way point” as “waypoint”.

The local candidate search also recognizes F-14 acronym expansions, including
TWS, RWS, HRWS (Hot RWS), STT, P-STT, PD-STT, VSL, TID, WPT, TACAN,
NAVGRID, BVR, WVR, IFF, RWR, WCS and NM. These aliases help find and explain
wheel candidates; they do not enable model inference for Jester shortcuts or
override shortcut bindings. A plain TWS mode selection defaults to TWS Auto;
explicit TWS Manual selects Manual. Recognized requests for the other TWS mode
and conflicting Auto/Manual requests are suppressed. For wheel intent, an
ambiguous request such as “radar auto” is suppressed unless the tracked active
menu identifies an option.
RWS and Hot RWS remain separate, and an unsupported qualifier such as “RWS
auto” is not silently discarded. Strict wheel intents still require their
option phrase, allowing equivalent acronym wording.
Generic on/off options require their specific menu context or an unambiguous
tracked active menu; “radar off” alone does not mean IFF off. A generic
submenu name also cannot override a conflicting spoken acronym, so “select
HRWS mode” does not open TACAN's Select Mode menu.

Recognized relative TID range requests such as “next higher TID range” are
suppressed, including in the active TID range menu, because the command
resolver has no verified current range. This guard runs before custom command
bindings. Say an explicit range or “TID range auto” instead.

For “eject one chaff” and “eject one flare”, candidate search interprets
“one” as the matching Single option and provides that quantity to both model
checks. The model and verifier must still accept the action; other quantities
are not inferred as Single.

The existing Ollama inference toggle controls the fallback; deterministic
commands are attempted first. A model-proposed action is checked in a separate
request to the same model, using the normalized command (without the Jester
wake word), selected action and active menu context. A mismatch, ambiguity,
timeout or invalid verification response prevents that inferred action. This
adds latency but does not load a second model. Negated or conflicting menu
requests are suppressed, numbered options and explicit on/off states must
agree, and menu bindings remain required.
Two checks by the same model can share errors; neither check can detect an ASR
transcript that contains the wrong value.

For dynamic lists or input wheels without a verified value-entry handler, an
inferred request can open the input menu but does not choose a list item or
enter a value. For example, “Data Link set host Hawkeye” leaves the host list
open for the pilot. Existing explicit frequency and coordinate handlers remain
separate.

### Keeping menu state synchronized

VOX-DCS tracks the menu route as it sends voice-command key presses. When a
submenu is known to be open, saying only one of its options selects that option
directly. A successful leaf selection is expected to close the menu and clears
the tracked route. Numbered fallback inputs follow the same menu tree: choosing
a submenu entry advances the tracked route, sequence-input entries keep their
route for further input, and terminal selections clear the route. Prefixing a
recognized mapped menu action with "Jester" forces navigation from the root:
VOX-DCS sends Close Menu, opens the Jester menu, then follows the action's
route.

If the menu appears stuck on the wrong page, you do not need to issue a
separate Exit first. Say "Jester" followed by the intended action; when that
intent is recognized as a mapped menu action, VOX-DCS closes and reopens the
menu at the root before navigating. This also resynchronizes after manual menu
use or a direct-key action. If Whisper misrecognizes the new command, the
wrong intent may still be selected; root navigation does not correct a bad
transcription. Say "close menu" separately when you only want to exit without
issuing another action. A recognized command that leaves a menu open starts or
refreshes a 20-second interaction timeout; a leaf action or explicit menu exit
ends it. If no further command is recognized, VOX-DCS sends the configured
Close Menu key when the timeout expires. The key is suppressed if DCS is not
the foreground application.

### Radar-track menu limitation

VOX-DCS cannot reliably detect or identify tracks in the F-14 TWS track file.
If the Jester menu changes while TWS is in use, the cause is unknown; a TWS
track acquisition is only a hypothesis and is not confirmed by the available
telemetry. TID range selections have a direct-key exception: bind the desired
`Radar - Range Auto/25/50/100/200/400` action(s) in the F-14 Pilot **keyboard**
controls. VOX-DCS reads these from the DCS `Keyboard.diff.lua` and, when it
recognizes a specific TID range intent, sends that keyboard binding instead of
navigating the wheel. HOTAS/joystick bindings cannot be sent by this feature.
Keyboard diffs are loaded when the F-14 telemetry first arrives and re-read at
each mission start, so edits made during a mission take effect on the next one.
If the matching keyboard binding is missing, the action is suppressed rather
than falling back to a possibly stale menu route. After using the direct
shortcut, issue Jester AI **Close Menu/Exit** (or say "close menu") before
continuing with menu navigation, then prefix the next menu intent with
"Jester". Other menu actions are not covered by this exception; for those,
close the menu and use the Jester AI shortcut directly. In close WVR, azimuth
and elevation scan commands are BVR procedures and are not a practical
recovery path.

### Additional Jester AI shortcuts

VOX-DCS reads discrete Jester AI keyboard shortcuts from the installed F-14
defaults and the active keyboard diff. Say the exact DCS command name to use
one, optionally preceded by "Jester". An exact shortcut takes priority over
wheel navigation. Unbound shortcuts are suppressed; directional menu and
context-sensitive press/hold shortcuts are excluded. Close the Jester menu
before using a shortcut. Break Lock additionally requires an active STT lock.
These shortcuts have not been verified in game. The LLM does not yet infer
these additional shortcuts.

### Catapult commands

Spaced-letter variants of known Jester menu and F-14 pilot-command acronyms,
such as "T I D" and "A F C S", are normalized automatically and do not need
entries on the corrections page. Existing aircraft, binding, and category
checks still apply.

In the F-14A/B, say "catapult hook up" to send `U`, or "catapult salute"
or "salute" to send `Left Shift+U`. These are separate one-shot commands,
not a toggle; the recognition variants "hooked up" and "salute" are exact
aliases and do not require Ollama.
VOX-DCS uses the active F-14 keyboard binding when it can read it from DCS;
if DCS keyboard defaults cannot be read, it falls back to the bindings in
`core/custom_commands.json`. If the DCS profile explicitly unbinds a catapult
action, VOX-DCS suppresses it.

### Additional pilot command categories

The Configuration tab can enable additional discrete F-14 Pilot keyboard
categories. Jester wheel actions and catapult commands remain available
regardless of these selections. The category list comes from the inherited DCS
and F-14 keyboard defaults, using the installed DCS English input translations
to match its English Controls screen. Previously selected untranslated category
names are migrated. An action listed in multiple categories is enabled by any
of those selections. Active `Keyboard.diff.lua` overrides are applied to the
key sent. Speak the English DCS action name exactly; untranslated source names
remain accepted. If the English translation catalog is unavailable, VOX-DCS
logs a warning and uses the untranslated names. Axis controls are excluded, and a control
without an active keyboard binding is suppressed. The Jester AI category is
handled by the existing Jester commands rather than duplicated here. After a
direct pilot command, say "close menu" before returning to Jester wheel
navigation if its in-game menu is still open. LLM intent fallback only
considers Jester menu actions and the two catapult actions; it never receives
the optional pilot-category commands as candidates.

### Manual radio frequency entry

For the mapped AN/ARC-182, say "Jester, tune manual" to open its frequency
wheel, then speak the frequency (for example, "251 point 500"). You can also
say "Jester, tune manual 251 point 500" as one command. VOX-DCS enters the
hundreds, tens, ones, and first decimal through the digit wheel. The final two
decimal digits are selected using the dedicated `00`, `25`, `50`, or `75` menu
option—not by typing them as a number. This matters for upper frequencies such
as 399.975 MHz, where entering the whole value numerically can stall at the
suffix. Frequencies must be between 30.000 and 399.975 MHz in 25 kHz steps.
The current menu mapping does not expose the legacy ARC-159 Tune Manual route.

### TACAN channel entry

Keep TACAN channel selection on its mapped Jester wheel. Do not send the
channel as a numeric keystroke sequence; direct numeric entry has caused
incorrect behavior in testing.

### Coordinate entry

After selecting a manual steerpoint or the Navgrid manual-reference wheel,
speak coordinates as hemisphere plus digits, for example
`N 19191 W 099111`. Latitude uses two degree digits and three minute-tenths
digits; longitude uses three degree digits and three minute-tenths digits.
VOX-DCS selects N/S, enters the five latitude digits, selects E/W, enters the
six longitude digits, then confirms. Digits 1-7 use their primary-wheel slots;
0, 8, and 9 open the digit sub-wheel and select slots 6, 8, and 7 respectively.
The sub-wheel returns to the primary wheel after digit selection. Coordinates
are sent to Jester after format validation; DCS/Jester handles geographic
range rejection and may respond "Negative" for invalid values.

Commands that reach the parser but match no action are saved locally for
review. Each failure has a JSON sidecar with the original transcript,
the parser-normalized text, and timestamp, plus its corresponding WAV clip.
The files are stored in
`%LOCALAPPDATA%\VOX-DCS\unresolved_commands`; the app retains only the newest
50 failures. Recordings are not uploaded. Review the transcript variants and
add only observed, pilot-specific corrections.

### Pilot-specific voice exceptions

If a recognizer repeatedly transcribes a word or short phrase incorrectly, open
**Voice Recognition > Edit voice corrections**. Enter the recognized phrase
and what you intended, then save. Existing entries can be edited or removed;
changes apply immediately. Corrections can match within any command, so prefer
specific phrases and check their effects in a safe situation, especially for
numbers. The original transcript and parser text remain separately logged.

The editor uses `core\voice_exceptions.json` for source runs or the included
`voice_exceptions.json` beside `VOX-DCS-Beta.exe` in a packaged release. The
build preserves an existing sidecar file on rebuild. Manual editing is also
supported with this format:

```json
{
  "words": {
    "jester": [
      "test to",
      "adjuster"
    ]
  }
}
```

Each key is the intended word or phrase; its array lists transcript variants
to replace with it before command parsing. For example, the entries turn
“test to break read the lock” and “adjuster break radar lock” into transcripts
starting with “jester.” Add only variants Whisper actually produces for that
pilot, then save the JSON file. Corrections apply after transcription for all
backends; they do not change ASR hotwords, train a model, use Whisper prompt
tokens, or define full command aliases. Restart VOX-DCS after *manual* file
edits. Keep the app in a
folder where the pilot can edit files; Windows protected install folders may
require administrator permission.

## DCS exporter installation (preserve existing exporters)

The ZIP contains `Scripts/vox_dcs_export.lua`, not a replacement `Export.lua`.
The DCS Saved Games `Scripts/Export.lua` is shared by other telemetry and
hardware tools, so **do not replace it** and do not paste the VOX exporter
contents over it.

1. Close DCS. In the active DCS Saved Games profile (normally
   `%USERPROFILE%\Saved Games\DCS\Scripts\Export.lua` or
   `%USERPROFILE%\Saved Games\DCS.openbeta\Scripts\Export.lua`), back up the
   existing `Export.lua` first.
2. Copy the included exporter to the matching profile's
   `Scripts\vox-dcs\vox_dcs_export.lua`, creating the `vox-dcs` folder if
   needed.
3. Append the following loader to the **end** of the existing `Export.lua`,
   after the other exporter `dofile` calls. If that file uses a different
   bootstrap structure, add the equivalent block at the end of its existing
   script list; retain every existing line.

   ```lua
   local vox_lfs = require("lfs")
   local vox_path = vox_lfs.writedir() .. "Scripts/vox-dcs/vox_dcs_export.lua"
   local vox_ok, vox_error = pcall(dofile, vox_path)
   if not vox_ok then
       print("[VOX-DCS] Exporter failed to load: " .. tostring(vox_error))
   end
   ```

4. Keep the VOX loader last so it can chain previously loaded
   `LuaExportStart`, `LuaExportBeforeNextFrame`, and `LuaExportStop` hooks. This
   exporter captures and calls the prior hooks, and protects the other scripts
   if VOX initialization or its telemetry callback errors. Do not load the VOX
   exporter twice.
5. Start the app before entering a mission. It receives UDP telemetry on
   `127.0.0.1:7788` and the Lua heartbeat on TCP `127.0.0.1:7889`; allow local
   loopback traffic if Windows Firewall asks. The Lua exporter uses DCS's
   bundled LuaSocket module and needs no extra Lua installation. It also exports
   cockpit argument 413 as `datalink_mode`: `1` is Tactical/Link 4A, `0` is Off,
   and `-1` is Fighter-to-Fighter/Link 4C. The state feed reports both the raw
   value and its decoded mode for in-mission verification.

Do not run a separate telemetry listener on these ports while beta testing.
That listener is a diagnostic tool and is not required by the application.

## First launch and beta validation

Start Ollama, then the VOX-DCS app, and enter a low-risk F-14A/B mission. Verify
aircraft detection, ordinary BVR menu navigation, STT activation from ANT_TRK
(11503), Break Lock, and restoration of the normal menu after ANT_TRK returns
to zero before relying on it. Verify Link 4 mode changes in the state feed
while asking Jester to switch between Tactical, Fighter-to-Fighter, and Off.
RDROT (11504) is displayed for diagnostics but does not determine lock state.
Allow local loopback traffic if Windows Firewall asks.

This beta supports the verified F-14A/B wheel mapping only. F-14B(U) menu
navigation and sequence-input menu handlers are not supported. In a dynamic
list such as Data Link > Set Host, select a visible numbered entry with
“press N”; dynamic list labels cannot be selected by name.
Voice recognition and menu selection have not been validated end-to-end in a
live DCS session. Do not use it for mission-critical actions.

## Package integrity

Compare the ZIP's SHA-256 value with the separately distributed checksum file
(`SHA256SUMS.txt` for a GitHub Actions artifact). MD5 may also be provided
for compatibility, but SHA-256 is the preferred integrity check. A checksum
only establishes integrity if the expected value itself came from a trusted
channel; it is not a digital signature and does not identify the publisher.
