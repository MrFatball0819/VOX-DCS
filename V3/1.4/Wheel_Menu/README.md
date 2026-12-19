# Jester wheel mappings

Each subfolder contains menu trees for one verified wheel layout. Aircraft model
names from DCS telemetry are mapped to a folder by the application; only that
folder's JSON files are loaded.

- `F-14A-B/` contains the current shared F-14A and standard F-14B mapping.
- ARC-182 radio channel commands such as "Jester set radio channel 3" select
  channels 1–30 directly. Slots 1 and 2 are previous and next channel; the
  channel banks occupy slots 3–8, and each bank's five channels occupy slots
  1–5. Say "select channel radio" without a number to open the menu instead.
- Within its Radar tree, `radar_stt_active` variants are selected when ANT_TRK
  (11503) is greater than zero. RDROT (11504) remains diagnostic telemetry and
  does not affect lock state because it can pulse during an acquired lock. This
  exposes “Break Lock” at Radar > Air to Air > Beyond Visual Range > slot 2 and
  changes slot 1 to “To P-STT Radar.” This lock-state change is BVR-only; WVR
  has no STT-dependent menu variant.
- F-14B(U) remains unmapped until its wheel layout is checked.
- Future aircraft, such as the F-4, should get their own folder after their menu
  layout is verified, with their telemetry model names mapped to that folder.

Do not copy a mapping to another aircraft folder until its wheel routes have
been confirmed in DCS.
