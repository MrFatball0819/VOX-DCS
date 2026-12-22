
# VOX-DCS

Voice-operated Jester & F-14 Pilot control for DCS World—works standalone without VoiceAttack or VAICOM, or side-by-side with your existing VoiceAttack setup, with zero GPU overhead.

VOX-DCS combines a fast deterministic command matcher with a lightweight local LLM fallback (Qwen2.5-1.5B via Ollama). Clear, direct commands trigger instantly via built-in phrase rules; when your wording varies, the local LLM acts as a final gate to infer which Jester or catapult action you meant. By default, both speech recognition (faster-whisper / Whisper CPU) and LLM inference run 100% on your CPU, leaving your GPU and VRAM completely untouched for DCS and VR. It never modifies core DCS installation files, is 100% Multiplayer Integrity Check safe, and reads your existing F-14 keyboard bindings directly from your DCS profile.

## Why I Built This

I love flying the F-14 Tomcat, and I always thought it would be cool talking to Jester like a real RIO to get things done—instead of memorizing exact trigger phrases or wrestling with the Jester wheel in VR. The only well-known alternative I know of relies on invasive core file hooks that tend to break whenever DCS updates, so I built VOX-DCS for myself.

My goal was to follow Heatblur's designed Jester path rather than inventing a tool that breaks the intended simulation or hands you an omniscient "god mode." Shortcuts that bypass the real workflow take away the challenge and satisfaction of mastering a difficult jet—VOX-DCS simply lets you use your voice to ask Jester to do what he's already designed to do, without touching core DCS files.
I'm sharing it here as a free personal project to connect with fellow F-14 pilots who want that same backseat immersion. No commercial support desk here—just sharing something I built for my own cockpit with other Tomcat enthusiasts.

## Why Fly With VOX-DCS?

• Already Using VoiceAttack? Keep It: Verified running side-by-side with VoiceAttack with zero mic or input conflicts. Keep your existing profiles, macros, and non-F-14 commands untouched—just bind a separate PTT button for VOX-DCS to handle Jester.

• Zero GPU / VRAM Competition: Speech recognition and fallback LLM inference are forced to CPU by default—zero VRAM usage and no VR frame-time spikes.

• Auto-Reads Your DCS Keybinds: Enable discrete F-14 Pilot keyboard categories straight from the Configuration tab—VOX-DCS reads your Keyboard.diff.lua overrides automatically with zero re-mapping.

• Built-In Live Voice Correction Editor: Repeatedly misheard on a callsign or acronym? Open Voice Recognition → Edit voice corrections in the GUI to map your specific speech variants with immediate effect (saved to voice-exceptions.json, which you can easily share with other pilots).

• Patch-Resilient & Safe Alongside Other Sim Tools: Never touches core DCS files. Its Export.lua loader safely chains existing hooks (pcall-protected), coexisting cleanly with telemetry and hardware tools.

• Free & Standalone: Single-file Windows .exe with bundled Python runtime—no Python install, VoiceAttack license, or cloud accounts required.

## Battle-Tested Daily Driver in VR

VOX-DCS is my daily driver on my VR rig (Ryzen 7 7800X3D, 32 GB RAM, RTX 5070 Ti running Virtual Desktop at Godlike resolution with Quad-Views Foveated FFR, 200 Mbps AV1 10-bit over Ethernet at a locked 72 FPS) and is battle-tested running alongside VoiceAttack, Joystick Gremlin R16, OpenKneeboard, SteelSeries GG, and Moza Cockpit with no noticeable performance impact or input/audio conflicts.

# Quick Start


## 1. System Requirements

• Windows 10/11 (64-bit) with DCS World and the F-14A or standard F-14B (F-14B(U) not yet supported)

• Active DCS Saved Games profile named DCS or DCS.openbeta

• Working microphone and Microsoft Visual C++ Redistributable 2015–2022 (x64)

## 2. Download & Extract

• Download VOX-DCS-1.4.2-beta.1-x86-64.zip (or the latest release) from GitHub Releases and extract it to a user-writable folder (avoid Program Files so you can save voice corrections).

## 3. Install the DCS Export Script (Preserves Existing Exporters)

1. Close DCS and back up your existing Saved Games\DCS\Scripts\Export.lua (do not replace it).
2. Copy the included Scripts\vox_dcs_export.lua into Saved Games\DCS\Scripts\vox-dcs\vox_dcs_export.lua.
3. Paste the 6-line loader block from the Full Beta Guide at the very end of your Export.lua so it safely chains any existing mods.

## 4. Set Up Local Ollama Fallback (Optional, One-Time)

• Exact mapped commands work without Ollama. To enable natural-language fallback for ambiguous phrasing, install Ollama and pull the ~1 GB model once (or enable Download intent model if missing inside the app).

## 5. Launch & Fly

1. Launch VOX-DCS-Beta.exe (first launch takes a moment to extract its runtime and cache the small.en speech model).
2. In Configuration, select your microphone, bind your ICS/PTT button (use a separate PTT button if running alongside VoiceAttack), and optionally enable Start Ollama with VOX-DCS and any F-14 Pilot keyboard categories.
3. Load a low-risk F-14 mission, hold PTT while speaking one clear command, and release to execute.

# Command Examples & Tips

• Jester Menu: "Jester, navigate to waypoint 1" or "Jester, break lock". Prefixing with "Jester" always closes any open wheel and navigates fresh from root—great if the menu gets out of sync.

• AN/ARC-182 Radio: Say "Jester, tune manual 251 point 500" in one breath, or "Jester, tune manual" followed by "251 point 500".

• Catapult: "Catapult hook up" and "Catapult salute" (or "Salute").

• F-14 Pilot Controls: Enable a category in Configuration, then speak the exact DCS action name.

# For Fellow F-14 Enthusiasts & Beta Feedback

If you take VOX-DCS up for a sortie, I'd love to hear from you in GitHub Discussions, GitHub Issues, or on the ED Forums:

• Natural RIO Callouts & Workflows: What phrases do you naturally say to Jester during BVR intercepts, refueling, or Case I recoveries?

• Shareable voice-exceptions.json: Whenever speech-to-text mishears a word or accent quirk, map it in Voice Recognition → Edit voice corrections for immediate effect. Feel free to share your voice-exceptions.json files or mappings so other pilots can drop them straight into their setup—or open an Issue so we can improve default rules.

• Built-In Diagnostics: Unresolved commands (last 50 clips + transcripts) are saved locally in %LOCALAPPDATA%\VOX-DCS\unresolved_commands (never uploaded) to help you tune your exceptions.

• Tomcat & VR Shop Talk: Always happy to compare notes on F-14 cockpit setups, keybinds, and VR hardware.
