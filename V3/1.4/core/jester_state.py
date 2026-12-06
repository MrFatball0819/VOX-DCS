class JesterStateEngine:
    def __init__(self, on_state_change=None, on_ui_update=None):
        self.on_state_change = on_state_change
        self.on_ui_update = on_ui_update
        
        self.state = {
            "aircraft": "None",
            "on_ground": True,
            "master_display_mode": "Cruise / Standby",
            "master_arm": "SAFE",
            "jester_state": "STBY",
            "ant_trk": 0.0,
            "rdrot": 0.0,
            "satrk": 0.0,
            "jat": 0.0,
            "irot": 0.0,
            "tid_trackhold": 0.0,
            "radar_lock_state": "OFF",
            "radar_mode": "UNKNOWN",
            "radar_mode_raw": {},
            "tid_range": "UNKNOWN",
            "tid_range_value": None,
            "tid_mode": "UNKNOWN",
            "tid_mode_value": None,
            "datalink_mode_value": None,
            "datalink_mode": "UNKNOWN"
        }
        self._last_state_summary = None

    def update_from_telemetry(self, data: dict):
        """Parses raw DCS telemetry, applies Jester lock logic, and maintains raw troubleshooting metrics."""
        try:
            # 1. Tracked Aircraft
            aircraft = data.get("aircraft", self.state["aircraft"])
            self.state["aircraft"] = aircraft

            # 2. Ground Status (Weight on Wheels)
            on_ground_val = data.get("on_ground")
            if on_ground_val is not None:
                self.state["on_ground"] = bool(on_ground_val)
            
            is_airborne = not self.state["on_ground"]

            # 3. Master Display Mode
            modes = data.get("modes", {})
            active_mode = "Cruise / Standby"
            
            if modes:
                if modes.get("aa", 0) > 0:
                    active_mode = "Air-to-Air (AA)"
                elif modes.get("ag", 0) > 0:
                    active_mode = "Air-to-Ground (AG)"
                elif modes.get("ldg", 0) > 0:
                    active_mode = "Landing (LDG)"
                elif modes.get("to", 0) > 0:
                    active_mode = "Takeoff (TO)"
                elif modes.get("cruise", 0) > 0:
                    active_mode = "Cruise"

            # ANT_TRK (11503) stays asserted for a lock; RDROT (11504) can pulse; SATRK (9370) pilot STT.
            ant_trk_available = "11503" in data or "ant_trk" in data
            if ant_trk_available:
                self.state["ant_trk"] = float(
                    data.get("11503", data.get("ant_trk", 0.0))
                )
            if "11504" in data or "rdrot" in data:
                self.state["rdrot"] = float(
                    data.get("11504", data.get("rdrot", 0.0))
                )
            if "9370" in data or "satrk" in data:
                self.state["satrk"] = float(
                    data.get("9370", data.get("satrk", 0.0))
                )
            if "11505" in data or "jat" in data:
                self.state["jat"] = float(
                    data.get("11505", data.get("jat", 0.0))
                )
            if "11506" in data or "irot" in data:
                self.state["irot"] = float(
                    data.get("11506", data.get("irot", 0.0))
                )
            if "6125" in data or "tid_trackhold" in data:
                self.state["tid_trackhold"] = float(
                    data.get("6125", data.get("tid_trackhold", 0.0))
                )

            # Radar Lock evaluation: ANT_TRK > 0 or HUD SATRK > 0
            has_lock = (self.state["ant_trk"] > 0) or (self.state["satrk"] > 0)
            self.state["radar_lock_state"] = "LOCKED" if has_lock else "OFF"

            # 4. Radar WCS Modes
            radar_modes = data.get("radar_modes")
            if isinstance(radar_modes, dict):
                self.state["radar_mode_raw"] = radar_modes
                is_tws_auto = (radar_modes.get("tws_auto", 0.0) > 0.5) or (radar_modes.get("light_tws_auto", 0.0) > 0.5)
                is_tws_man = (radar_modes.get("tws_man", 0.0) > 0.5) or (radar_modes.get("light_tws_man", 0.0) > 0.5)
                is_rws = (radar_modes.get("rws", 0.0) > 0.5) or (radar_modes.get("light_rws", 0.0) > 0.5)
                is_pdstt = (radar_modes.get("pdstt", 0.0) > 0.5) or (radar_modes.get("light_pdstt", 0.0) > 0.5)
                is_pstt = (radar_modes.get("pstt", 0.0) > 0.5) or (radar_modes.get("light_pstt", 0.0) > 0.5)
                is_pdsrch = (radar_modes.get("pdsrch", 0.0) > 0.5) or (radar_modes.get("light_pdsearch", 0.0) > 0.5)
                is_psrch = (radar_modes.get("psrch", 0.0) > 0.5) or (radar_modes.get("light_psearch", 0.0) > 0.5)

                if is_tws_auto:
                    active_radar_mode = "TWS AUTO"
                elif is_tws_man:
                    active_radar_mode = "TWS MAN"
                elif is_rws:
                    active_radar_mode = "RWS"
                elif is_pdstt:
                    active_radar_mode = "PD STT"
                elif is_pstt:
                    active_radar_mode = "P STT"
                elif is_pdsrch:
                    active_radar_mode = "PD SEARCH"
                elif is_psrch:
                    active_radar_mode = "P SEARCH"
                else:
                    active_radar_mode = None

                if active_radar_mode:
                    self.state["radar_mode"] = active_radar_mode

            # 5. TID Knobs (Mode & Range)
            tid_data = data.get("tid")
            if isinstance(tid_data, dict):
                if "range" in tid_data or "2006" in tid_data:
                    tr_val = float(tid_data.get("range", tid_data.get("2006", 0.0)))
                    self.state["tid_range_value"] = tr_val
                    if abs(tr_val - (-1.0)) < 0.15:
                        self.state["tid_range"] = "25 NM"
                    elif abs(tr_val - (-0.5)) < 0.15:
                        self.state["tid_range"] = "50 NM"
                    elif abs(tr_val - 0.0) < 0.15:
                        self.state["tid_range"] = "100 NM"
                    elif abs(tr_val - 0.5) < 0.15:
                        self.state["tid_range"] = "200 NM"
                    elif abs(tr_val - 1.0) < 0.15:
                        self.state["tid_range"] = "400 NM"
                    else:
                        self.state["tid_range"] = f"UNKNOWN ({tr_val:.2f})"

                if "mode" in tid_data or "2005" in tid_data:
                    tm_val = float(tid_data.get("mode", tid_data.get("2005", 0.0)))
                    self.state["tid_mode_value"] = tm_val
                    if abs(tm_val - 0.0) < 0.1:
                        self.state["tid_mode"] = "GROUND STAB"
                    elif abs(tm_val - 0.333) < 0.1:
                        self.state["tid_mode"] = "AIRCRAFT STAB"
                    elif abs(tm_val - 0.666) < 0.1:
                        self.state["tid_mode"] = "ATTK"
                    elif abs(tm_val - 1.0) < 0.1:
                        self.state["tid_mode"] = "TV"
                    else:
                        self.state["tid_mode"] = f"UNKNOWN ({tm_val:.2f})"

            if "datalink_mode" in data or "413" in data:
                datalink_mode_value = float(
                    data.get("413", data.get("datalink_mode"))
                )
                self.state["datalink_mode_value"] = datalink_mode_value
                if abs(datalink_mode_value - 1.0) <= 0.05:
                    datalink_mode = "TACTICAL (Link 4A)"
                elif abs(datalink_mode_value) <= 0.05:
                    datalink_mode = "OFF"
                elif abs(datalink_mode_value + 1.0) <= 0.05:
                    datalink_mode = "FIGHTER-TO-FIGHTER (Link 4C)"
                else:
                    datalink_mode = "UNKNOWN"
                self.state["datalink_mode"] = datalink_mode

            raw_ant = self.state["ant_trk"]
            raw_rd = self.state["rdrot"]

            # Force AA mode display context if radar lock is active
            if has_lock:
                active_mode = "Air-to-Air (AA)"

            self.state["master_display_mode"] = active_mode

            # 6. Dynamic Jester State Machine (Prioritizing Lock)
            if has_lock:
                j_state = "LOCKED"
            elif active_mode == "Air-to-Air (AA)":
                j_state = "BVR" if is_airborne else "STBY"
            elif active_mode == "Air-to-Ground (AG)":
                j_state = "AG_MODE"
            elif active_mode in ("Landing (LDG)", "Takeoff (TO)"):
                j_state = "NAV / LANDING"
            else:
                j_state = "STBY"

            self.state["jester_state"] = j_state

            # 7. Master Arm Switch & Cover States
            master_arm_data = data.get("master_arm", {})
            if master_arm_data:
                cover = master_arm_data.get("cover", 0)
                switch = master_arm_data.get("switch", 0)
                if cover > 0 and switch > 0:
                    arm_str = "ARMED"
                elif cover > 0:
                    arm_str = "COVER OPEN (SAFE)"
                else:
                    arm_str = "SAFE"
                self.state["master_arm"] = arm_str

            # Trigger UI updates with full raw state dictionary
            if self.on_ui_update:
                self.on_ui_update(self.state)

            # 8. Diagnostic Logging (Logs changes without spamming unchanged packets)
            t = data.get("time", 0.0)
            current_summary = self.get_current_context_summary()
            if current_summary != self._last_state_summary:
                self._last_state_summary = current_summary
                log_msg = f"[t={t:.1f}s] {current_summary}"
                if self.on_state_change:
                    self.on_state_change(log_msg)

        except Exception as e:
            if self.on_state_change:
                self.on_state_change(f"[StateEngine Error] Failed to parse telemetry: {e}")

    def get_current_context_summary(self) -> str:
        radar_lock = self.state.get("radar_lock_state", "OFF")
        ant_trk = self.state.get("ant_trk", 0.0)
        rdrot = self.state.get("rdrot", 0.0)
        satrk = self.state.get("satrk", 0.0)
        radar_mode = self.state.get("radar_mode", "UNKNOWN")
        tid_range = self.state.get("tid_range", "UNKNOWN")
        master_mode = self.state.get("master_display_mode", "UNKNOWN")
        jester_state = self.state.get("jester_state", "UNKNOWN")
        master_arm = self.state.get("master_arm", "UNKNOWN")
        datalink = self.state.get("datalink_mode", "UNKNOWN")
        aircraft = self.state.get("aircraft", "None")

        parts = [
            f"Aircraft: {aircraft}",
            f"Mode: {master_mode}",
            f"Radar Lock: {radar_lock} (ANT_TRK: {ant_trk:.2f}, RDROT: {rdrot:.2f}, SATRK: {satrk:.2f})",
            f"Radar WCS: {radar_mode}",
            f"TID Range: {tid_range}",
            f"Master Arm: {master_arm}",
            f"Link 4: {datalink}",
            f"Jester State: {jester_state}",
        ]
        return " | ".join(parts)