import customtkinter as ctk
import time
from tkinter import messagebox

from raw_input_listener import RawInputError, get_raw_input_listener
from audio_devices import (
    filter_active_input_devices,
    get_active_input_device_names,
    get_input_device_identity,
    resolve_active_input_device,
)

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")


class VoiceCorrectionsEditor(ctk.CTkToplevel):
    def __init__(self, master, corrections, load, save, delete):
        super().__init__(master)
        self.title("Voice corrections")
        self.geometry("760x560")
        self.minsize(600, 450)
        self.transient(master)
        self.load_corrections = load
        self.save_correction = save
        self.delete_correction = delete
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(5, weight=1)

        ctk.CTkLabel(
            self,
            text=(
                "Corrections replace recognized words before command parsing. "
                "They apply wherever the phrase appears, so use specific phrases "
                "and verify commands in a safe situation."
            ),
            wraplength=680,
            justify="left",
            anchor="w",
        ).grid(row=0, column=0, columnspan=2, padx=15, pady=(15, 8), sticky="ew")
        ctk.CTkLabel(self, text="Recognized phrase:").grid(
            row=1, column=0, padx=15, pady=5, sticky="w"
        )
        self.recognized_entry = ctk.CTkEntry(self)
        self.recognized_entry.grid(row=1, column=1, padx=15, pady=5, sticky="ew")
        ctk.CTkLabel(self, text="Intended phrase:").grid(
            row=2, column=0, padx=15, pady=5, sticky="w"
        )
        self.intended_entry = ctk.CTkEntry(self)
        self.intended_entry.grid(row=2, column=1, padx=15, pady=5, sticky="ew")
        ctk.CTkButton(self, text="Clear", command=self._clear).grid(
            row=3, column=0, padx=15, pady=8, sticky="w"
        )
        ctk.CTkButton(self, text="Save correction", command=self._save).grid(
            row=3, column=1, padx=15, pady=8, sticky="e"
        )
        self.status = ctk.CTkLabel(self, text="", text_color="gray", anchor="w")
        self.status.grid(row=4, column=0, columnspan=2, padx=15, sticky="ew")
        self.corrections_frame = ctk.CTkScrollableFrame(self, label_text="Saved corrections")
        self.corrections_frame.grid(
            row=5, column=0, columnspan=2, padx=15, pady=(5, 15), sticky="nsew"
        )
        self.corrections_frame.grid_columnconfigure(0, weight=1)
        self._render(corrections)

    def _render(self, corrections):
        for widget in self.corrections_frame.winfo_children():
            widget.destroy()
        if not corrections:
            ctk.CTkLabel(self.corrections_frame, text="No corrections saved.").grid(
                row=0, column=0, padx=5, pady=5, sticky="w"
            )
        for row, (recognized, intended) in enumerate(corrections):
            ctk.CTkLabel(
                self.corrections_frame,
                text=f"{recognized} -> {intended}",
                anchor="w",
                justify="left",
                wraplength=440,
            ).grid(row=row, column=0, padx=5, pady=3, sticky="ew")
            ctk.CTkButton(
                self.corrections_frame, text="Edit", width=60,
                command=lambda r=recognized, i=intended: self._edit(r, i),
            ).grid(row=row, column=1, padx=3, pady=3)
            ctk.CTkButton(
                self.corrections_frame, text="Remove", width=70,
                command=lambda r=recognized: self._remove(r),
            ).grid(row=row, column=2, padx=3, pady=3)

    def _edit(self, recognized, intended):
        self.recognized_entry.configure(state="normal")
        self.recognized_entry.delete(0, "end")
        self.recognized_entry.insert(0, recognized)
        self.recognized_entry.configure(state="disabled")
        self.intended_entry.delete(0, "end")
        self.intended_entry.insert(0, intended)
        self.status.configure(
            text="Change the intended phrase and save. To change the recognized phrase, remove and add it."
        )

    def _clear(self):
        self.recognized_entry.configure(state="normal")
        self.recognized_entry.delete(0, "end")
        self.intended_entry.delete(0, "end")
        self.status.configure(text="")

    def _refresh(self):
        self._render(self.load_corrections())

    def _save(self):
        try:
            self.save_correction(
                self.recognized_entry.get(),
                self.intended_entry.get(),
            )
            self._refresh()
        except (OSError, ValueError) as error:
            messagebox.showerror("Voice corrections", str(error), parent=self)
            return
        self._clear()
        self.status.configure(text="Saved. Corrections apply immediately.")

    def _remove(self, recognized):
        if not messagebox.askyesno(
            "Remove voice correction",
            f"Remove the correction for '{recognized}'?",
            parent=self,
        ):
            return
        try:
            self.delete_correction(recognized)
            self._refresh()
        except (OSError, ValueError) as error:
            messagebox.showerror("Voice corrections", str(error), parent=self)
            return
        self._clear()
        self.status.configure(text="Removed. Corrections apply immediately.")


class F14JesterGUI(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("F-14 Jester Assistant - Modular Control (Phase 1.4)")
        self.geometry("980x650")
        self.minsize(750, 500)

        self.raw_input_listener = None
        self.microphone_devices = {}
        self.microphone_device_info = {}
        self.microphone_device_index = None
        self.microphone_device_name = None
        self.microphone_device_host_api = None

        # State tracking for listening mode
        self.is_listening = False
        self.listen_start_time = 0

        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)

        # Tab View
        self.tab_view = ctk.CTkTabview(self)
        self.tab_view.grid(row=0, column=0, padx=15, pady=15, sticky="nsew")

        self.tab_status = self.tab_view.add("Status & Telemetry")
        self.tab_state = self.tab_view.add("State Engine")
        self.tab_config = self.tab_view.add("Configuration")
        self.tab_recognition = self.tab_view.add("Voice Recognition (DEV)")

        self._build_status_tab()
        self._build_state_tab()
        self._build_config_tab()
        self._build_recognition_tab()

    def _build_status_tab(self):
        self.tab_status.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(self.tab_status, text="DCS Process:", font=ctk.CTkFont(weight="bold")).grid(row=0, column=0, padx=15, pady=10, sticky="w")
        self.val_dcs_process = ctk.CTkLabel(self.tab_status, text="Checking...", text_color="orange")
        self.val_dcs_process.grid(row=0, column=1, padx=15, pady=10, sticky="w")

        ctk.CTkLabel(self.tab_status, text="Mission State:", font=ctk.CTkFont(weight="bold")).grid(row=1, column=0, padx=15, pady=10, sticky="w")
        self.val_mission_status = ctk.CTkLabel(self.tab_status, text="Waiting for cockpit...", text_color="orange")
        self.val_mission_status.grid(row=1, column=1, padx=15, pady=10, sticky="w")

        ctk.CTkLabel(self.tab_status, text="Server Export Status:", font=ctk.CTkFont(weight="bold")).grid(row=2, column=0, padx=15, pady=10, sticky="w")
        self.val_server_status = ctk.CTkLabel(self.tab_status, text="Standby", text_color="gray")
        self.val_server_status.grid(row=2, column=1, padx=15, pady=10, sticky="w")

        ctk.CTkLabel(self.tab_status, text="Architecture Mode:", font=ctk.CTkFont(weight="bold")).grid(row=3, column=0, padx=15, pady=10, sticky="w")
        self.val_mode = ctk.CTkLabel(self.tab_status, text="Pending Detection...", text_color="gray")
        self.val_mode.grid(row=3, column=1, padx=15, pady=10, sticky="w")

        ctk.CTkLabel(self.tab_status, text="Telemetry & Lifecycle Stream Log:", font=ctk.CTkFont(weight="bold")).grid(row=4, column=0, padx=15, pady=5, sticky="nw")
        self.txt_stream_log = ctk.CTkTextbox(self.tab_status, height=180)
        self.txt_stream_log.grid(row=5, column=0, columnspan=2, padx=15, pady=5, sticky="nsew")
        self.txt_stream_log.insert("0.0", "[System] Initialized modular UI architecture...\n")
        self.txt_stream_log.configure(state="disabled")

    def _build_state_tab(self):
        self.tab_state.grid_columnconfigure(0, weight=1)
        self.tab_state.grid_rowconfigure(2, weight=1)
        
        ctk.CTkLabel(self.tab_state, text="Deterministic State Tracker", font=ctk.CTkFont(size=16, weight="bold")).grid(row=0, column=0, padx=15, pady=10, sticky="w")
        
        # --- Dedicated Raw Radar & Aircraft Live Dashboard ---
        self.frame_jester = ctk.CTkFrame(self.tab_state, corner_radius=8, fg_color="#1a1c23")
        self.frame_jester.grid(row=1, column=0, padx=15, pady=(0, 10), sticky="ew")
        self.frame_jester.grid_columnconfigure((0, 1, 2, 3, 4, 5), weight=1)

        # Column 0: Jester State
        ctk.CTkLabel(self.frame_jester, text="JESTER STATE", font=ctk.CTkFont(size=11, weight="bold"), text_color="gray").grid(row=0, column=0, padx=8, pady=(10, 2))
        self.lbl_jester_state = ctk.CTkLabel(self.frame_jester, text="SEARCH", font=ctk.CTkFont(size=15, weight="bold"), text_color="#3B82F6")
        self.lbl_jester_state.grid(row=1, column=0, padx=8, pady=(0, 10))

        # Column 1: Radar WCS Mode (TWS AUTO, TWS MAN, RWS, STT)
        ctk.CTkLabel(self.frame_jester, text="RADAR WCS", font=ctk.CTkFont(size=11, weight="bold"), text_color="gray").grid(row=0, column=1, padx=8, pady=(10, 2))
        self.lbl_radar_mode = ctk.CTkLabel(self.frame_jester, text="UNKNOWN", font=ctk.CTkFont(size=15, weight="bold"), text_color="gray")
        self.lbl_radar_mode.grid(row=1, column=1, padx=8, pady=(0, 10))

        # Column 2: RAW ANT_TRK (11503)
        ctk.CTkLabel(self.frame_jester, text="RAW ANT_TRK (11503)", font=ctk.CTkFont(size=11, weight="bold"), text_color="gray").grid(row=0, column=2, padx=8, pady=(10, 2))
        self.lbl_ant_trk = ctk.CTkLabel(self.frame_jester, text="0.0000", font=ctk.CTkFont(size=15, weight="bold"), text_color="gray")
        self.lbl_ant_trk.grid(row=1, column=2, padx=8, pady=(0, 10))

        # Column 3: RAW RDROT (11504)
        ctk.CTkLabel(self.frame_jester, text="RAW RDROT (11504)", font=ctk.CTkFont(size=11, weight="bold"), text_color="gray").grid(row=0, column=3, padx=8, pady=(10, 2))
        self.lbl_rdrot = ctk.CTkLabel(self.frame_jester, text="0.0000", font=ctk.CTkFont(size=15, weight="bold"), text_color="gray")
        self.lbl_rdrot.grid(row=1, column=3, padx=8, pady=(0, 10))

        # Column 4: Display Mode
        ctk.CTkLabel(self.frame_jester, text="DISPLAY MODE", font=ctk.CTkFont(size=11, weight="bold"), text_color="gray").grid(row=0, column=4, padx=8, pady=(10, 2))
        self.lbl_display_mode = ctk.CTkLabel(self.frame_jester, text="Cruise / Standby", font=ctk.CTkFont(size=13, weight="bold"), text_color="white")
        self.lbl_display_mode.grid(row=1, column=4, padx=8, pady=(0, 10))

        # Column 5: Master Arm
        ctk.CTkLabel(self.frame_jester, text="MASTER ARM", font=ctk.CTkFont(size=11, weight="bold"), text_color="gray").grid(row=0, column=5, padx=8, pady=(10, 2))
        self.lbl_master_arm = ctk.CTkLabel(self.frame_jester, text="SAFE", font=ctk.CTkFont(size=13, weight="bold"), text_color="gray")
        self.lbl_master_arm.grid(row=1, column=5, padx=8, pady=(0, 10))
        # --------------------------------------------------------

        self.txt_state_log = ctk.CTkTextbox(self.tab_state)
        self.txt_state_log.grid(row=2, column=0, padx=15, pady=5, sticky="nsew")
        self.txt_state_log.insert("0.0", "[StateEngine] Standing by for aircraft sync...\n")
        self.txt_state_log.configure(state="disabled")

    def _build_config_tab(self):
        self.tab_config.grid_columnconfigure(1, weight=1)
        
        ctk.CTkLabel(self.tab_config, text="ICS PTT / Trigger Mapping", font=ctk.CTkFont(size=16, weight="bold")).grid(row=0, column=0, columnspan=3, padx=15, pady=10, sticky="w")
        ctk.CTkLabel(
            self.tab_config,
            text=(
                "Jester wheel and Catapult commands are always available. "
                "Select additional F-14 pilot categories to enable exact "
                "DCS action-name commands; axis controls are excluded."
            ),
            text_color="gray",
            anchor="w",
            justify="left",
            wraplength=680,
        ).grid(row=1, column=0, columnspan=3, padx=15, pady=(0, 8), sticky="ew")
        
        ctk.CTkLabel(self.tab_config, text="Active ICS Button/Key:", font=ctk.CTkFont(weight="bold")).grid(row=2, column=0, padx=15, pady=15, sticky="w")
        
        self.entry_ics = ctk.CTkEntry(
            self.tab_config,
            placeholder_text="Click to bind a HOTAS button",
        )
        self.entry_ics.grid(row=2, column=1, padx=5, pady=15, sticky="ew")

        # Click-to-Bind Button
        self.btn_bind = ctk.CTkButton(
            self.tab_config, 
            text="Click to Bind", 
            width=120,
            fg_color="#1f538d",
            hover_color="#14375e",
            command=self.start_hotas_listener
        )
        self.btn_bind.grid(row=2, column=2, padx=15, pady=15, sticky="e")

        ctk.CTkLabel(
            self.tab_config,
            text="Additional F-14 Pilot command categories:",
            font=ctk.CTkFont(weight="bold"),
        ).grid(row=3, column=0, columnspan=3, padx=15, pady=(10, 4), sticky="w")
        self.pilot_command_categories_frame = ctk.CTkScrollableFrame(
            self.tab_config,
            height=105,
        )
        self.pilot_command_categories_frame.grid(
            row=4,
            column=0,
            columnspan=3,
            padx=15,
            pady=(0, 10),
            sticky="ew",
        )
        self.pilot_command_category_checkboxes = {}
        self.pilot_command_categories_status = ctk.CTkLabel(
            self.pilot_command_categories_frame,
            text="Waiting for DCS control categories.",
            text_color="gray",
            anchor="w",
        )
        self.pilot_command_categories_status.grid(
            row=0,
            column=0,
            columnspan=3,
            padx=8,
            pady=6,
            sticky="w",
        )

        ctk.CTkLabel(
            self.tab_config,
            text="Microphone input",
            font=ctk.CTkFont(size=16, weight="bold"),
        ).grid(row=5, column=0, columnspan=3, padx=15, pady=(10, 10), sticky="w")
        ctk.CTkLabel(
            self.tab_config,
            text="Microphone boost:",
            font=ctk.CTkFont(weight="bold"),
        ).grid(row=6, column=0, padx=15, pady=10, sticky="w")
        microphone_boost_frame = ctk.CTkFrame(
            self.tab_config,
            fg_color="transparent",
        )
        microphone_boost_frame.grid(
            row=6, column=1, padx=15, pady=10, sticky="w"
        )
        self.microphone_boost_slider = ctk.CTkSlider(
            microphone_boost_frame,
            from_=0,
            to=20,
            number_of_steps=20,
            command=self._microphone_boost_changed,
            width=300,
        )
        self.microphone_boost_slider.grid(row=0, column=0, padx=(0, 12))
        self.microphone_boost_value = ctk.CTkLabel(
            microphone_boost_frame,
            text="0 dB",
            width=55,
        )
        self.microphone_boost_value.grid(row=0, column=1)
        ctk.CTkLabel(
            self.tab_config,
            text="Input device:",
            font=ctk.CTkFont(weight="bold"),
        ).grid(row=7, column=0, padx=15, pady=10, sticky="w")
        self.microphone_device_menu = ctk.CTkOptionMenu(
            self.tab_config,
            values=["System Default"],
            command=self._microphone_device_changed,
            width=420,
        )
        self.microphone_device_menu.grid(
            row=7, column=1, padx=15, pady=10, sticky="w"
        )
        self.lbl_microphone_status = ctk.CTkLabel(
            self.tab_config,
            text=(
                "Microphone changes apply immediately. If disconnected, "
                "VOX-DCS will keep monitoring and reconnect automatically."
            ),
            text_color="gray",
            anchor="w",
            justify="left",
            wraplength=680,
        )
        self.lbl_microphone_status.grid(
            row=8, column=0, columnspan=3, padx=15, pady=(0, 10), sticky="ew"
        )
        self.refresh_microphone_devices()

    def set_pilot_command_categories(
        self,
        available_categories,
        selected_categories,
    ):
        for checkbox in self.pilot_command_category_checkboxes.values():
            checkbox.destroy()
        self.pilot_command_category_checkboxes = {}
        self.pilot_command_categories_status.grid_forget()

        if available_categories is None:
            self.pilot_command_categories_status.configure(
                text=(
                    "DCS F-14 keyboard defaults were not found; additional "
                    "pilot categories are unavailable."
                )
            )
            self.pilot_command_categories_status.grid(
                row=0,
                column=0,
                columnspan=3,
                padx=8,
                pady=6,
                sticky="w",
            )
            return list(selected_categories)

        categories = sorted(set(available_categories), key=str.casefold)
        selected = set(selected_categories).intersection(categories)
        if not categories:
            self.pilot_command_categories_status.configure(
                text="No discrete keyboard-bound F-14 pilot categories found."
            )
            self.pilot_command_categories_status.grid(
                row=0,
                column=0,
                columnspan=3,
                padx=8,
                pady=6,
                sticky="w",
            )
            return []

        for index, category in enumerate(categories):
            checkbox = ctk.CTkCheckBox(
                self.pilot_command_categories_frame,
                text=category,
                command=self._pilot_command_categories_changed,
            )
            checkbox.grid(
                row=index // 3,
                column=index % 3,
                padx=8,
                pady=5,
                sticky="w",
            )
            if category in selected:
                checkbox.select()
            self.pilot_command_category_checkboxes[category] = checkbox

        self._update_pilot_command_categories_status(selected)
        return sorted(selected)

    def _pilot_command_categories_changed(self):
        selected = sorted(
            category
            for category, checkbox
            in self.pilot_command_category_checkboxes.items()
            if checkbox.get() == 1
        )
        self._update_pilot_command_categories_status(selected)
        self.on_pilot_command_categories_changed(selected)

    def _update_pilot_command_categories_status(self, selected):
        self.pilot_command_categories_status.configure(
            text=(
                "No extra categories enabled."
                if not selected
                else f"Enabled categories: {', '.join(selected)}"
            )
        )
        self.pilot_command_categories_status.grid(
            row=(len(self.pilot_command_category_checkboxes) + 2) // 3,
            column=0,
            columnspan=3,
            padx=8,
            pady=6,
            sticky="w",
        )

    def on_pilot_command_categories_changed(self, _categories):
        pass

    def _build_recognition_tab(self):
        self.tab_recognition.grid_rowconfigure(0, weight=1)
        self.tab_recognition.grid_columnconfigure(0, weight=1)
        content = ctk.CTkScrollableFrame(self.tab_recognition, fg_color="transparent")
        content.grid(row=0, column=0, sticky="nsew")
        content.grid_columnconfigure(1, weight=1)
        self.recognition_backend_labels = {
            "whisper_small_en": "Whisper small.en",
            "faster_whisper_medium_en": "faster-whisper medium.en (CPU)",
            "sherpa_parakeet_v2_int8": "Parakeet TDT V2 INT8 (experimental)",
            "sherpa_onnx_jester_synthetic": "Sherpa-ONNX Jester Synthetic (experimental)",
        }
        ctk.CTkLabel(
            content,
            text="Development ASR Candidate",
            font=ctk.CTkFont(size=16, weight="bold"),
        ).grid(row=0, column=0, padx=15, pady=(15, 10), sticky="w")
        ctk.CTkButton(
            content,
            text="Edit voice corrections",
            command=self._open_voice_corrections_editor,
        ).grid(row=0, column=1, padx=15, pady=(15, 10), sticky="e")

        ctk.CTkLabel(
            content,
            text="Transcription backend:",
            font=ctk.CTkFont(weight="bold"),
        ).grid(row=1, column=0, padx=15, pady=10, sticky="w")
        self.recognition_backend_menu = ctk.CTkOptionMenu(
            content,
            values=list(self.recognition_backend_labels.values()),
            command=self._recognition_backend_changed,
            width=310,
        )
        self.recognition_backend_menu.grid(
            row=1, column=1, padx=15, pady=10, sticky="w"
        )
        self.recognition_backend_menu.set(
            self.recognition_backend_labels["whisper_small_en"]
        )

        self.whisper_prompt_switch = ctk.CTkSwitch(
            content,
            text="Use Whisper vocabulary prompt",
            command=self._whisper_prompt_changed,
            onvalue=1,
            offvalue=0,
        )
        self.whisper_prompt_switch.grid(
            row=2, column=0, columnspan=2, padx=15, pady=10, sticky="w"
        )
        self.whisper_prompt_switch.select()

        self.faster_whisper_switch = ctk.CTkSwitch(
            content,
            text="Use faster-whisper (CPU)",
            command=self._faster_whisper_changed,
            onvalue=1,
            offvalue=0,
        )
        self.faster_whisper_switch.grid(
            row=3, column=0, columnspan=2, padx=15, pady=10, sticky="w"
        )

        self.ollama_cpu_only_switch = ctk.CTkSwitch(
            content,
            text="Run Ollama on CPU only",
            command=self._ollama_cpu_only_changed,
            onvalue=1,
            offvalue=0,
        )
        self.ollama_cpu_only_switch.grid(
            row=4, column=0, columnspan=2, padx=15, pady=10, sticky="w"
        )
        self.ollama_cpu_only_switch.select()

        thread_settings_frame = ctk.CTkFrame(
            content, fg_color="transparent"
        )
        thread_settings_frame.grid(
            row=5, column=0, columnspan=2, padx=15, pady=10, sticky="w"
        )
        ctk.CTkLabel(
            thread_settings_frame,
            text="ASR CPU thread limit:",
            font=ctk.CTkFont(weight="bold"),
        ).grid(row=0, column=0, padx=(0, 10), sticky="w")
        self.cpu_inference_threads_menu = ctk.CTkOptionMenu(
            thread_settings_frame,
            values=["2", "4", "6", "8"],
            command=self._cpu_inference_threads_changed,
            width=100,
        )
        self.cpu_inference_threads_menu.grid(
            row=0, column=1, padx=(0, 20), sticky="w"
        )
        self.cpu_inference_threads_menu.set("4")

        ctk.CTkLabel(
            thread_settings_frame,
            text="Ollama CPU thread limit:",
            font=ctk.CTkFont(weight="bold"),
        ).grid(row=0, column=2, padx=(0, 10), sticky="w")
        self.ollama_cpu_threads_menu = ctk.CTkOptionMenu(
            thread_settings_frame,
            values=["2", "4", "6", "8"],
            command=self._cpu_inference_threads_changed,
            width=100,
        )
        self.ollama_cpu_threads_menu.grid(
            row=0, column=3, sticky="w"
        )
        self.ollama_cpu_threads_menu.set("4")

        self.start_ollama_switch = ctk.CTkSwitch(
            content,
            text="Start Ollama with VOX-DCS",
            command=self._ollama_startup_settings_changed,
            onvalue=1,
            offvalue=0,
        )
        self.start_ollama_switch.grid(
            row=6, column=0, columnspan=2, padx=15, pady=10, sticky="w"
        )

        self.download_ollama_model_switch = ctk.CTkSwitch(
            content,
            text="Download intent model if missing",
            command=self._ollama_startup_settings_changed,
            onvalue=1,
            offvalue=0,
        )
        self.download_ollama_model_switch.grid(
            row=7, column=0, columnspan=2, padx=15, pady=10, sticky="w"
        )

        self.ollama_llm_fallback_switch = ctk.CTkSwitch(
            content,
            text="Use Ollama LLM for ambiguous commands",
            command=self._ollama_llm_fallback_changed,
            onvalue=1,
            offvalue=0,
        )
        self.ollama_llm_fallback_switch.grid(
            row=8, column=0, columnspan=2, padx=15, pady=10, sticky="w"
        )

        model_frame = ctk.CTkFrame(content, fg_color="transparent")
        model_frame.grid(
            row=9, column=0, columnspan=2, padx=15, pady=10, sticky="ew"
        )
        model_frame.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(
            model_frame,
            text="Ollama intent model:",
            font=ctk.CTkFont(weight="bold"),
        ).grid(row=0, column=0, padx=(0, 10), sticky="w")
        self.ollama_model_menu = ctk.CTkOptionMenu(
            model_frame,
            values=["Loading models..."],
            command=self._ollama_intent_model_changed,
            width=360,
            state="disabled",
        )
        self.ollama_model_menu.grid(row=0, column=1, padx=(0, 10), sticky="ew")
        self.ollama_model_refresh_button = ctk.CTkButton(
            model_frame,
            text="Refresh",
            width=90,
            command=self.on_refresh_ollama_models,
        )
        self.ollama_model_refresh_button.grid(row=0, column=2, sticky="e")
        self.ollama_model_status = ctk.CTkLabel(
            model_frame,
            text="Checking installed Ollama models...",
            text_color="gray",
            anchor="w",
            justify="left",
            wraplength=680,
        )
        self.ollama_model_status.grid(
            row=1, column=0, columnspan=3, pady=(5, 0), sticky="ew"
        )
        ctk.CTkLabel(
            model_frame,
            text="Model changes apply to new commands. Some models use remote services.",
            text_color="gray",
            anchor="w",
            justify="left",
            wraplength=680,
        ).grid(row=2, column=0, columnspan=3, pady=(2, 0), sticky="ew")

        self.training_recordings_switch = ctk.CTkSwitch(
            content,
            text="Record all voice samples for ASR training (success / failure)",
            command=self._training_recordings_changed,
            onvalue=1,
            offvalue=0,
        )
        self.training_recordings_switch.grid(
            row=10, column=0, columnspan=2, padx=15, pady=(10, 0), sticky="w"
        )

        ctk.CTkLabel(
            content,
            text=(
                "For best recognition, say the category first, then the "
                "command (for example: 'Radar, TID range 100' or "
                "'Data Link, set host')."
            ),
            text_color="gray",
            anchor="w",
            justify="left",
            wraplength=680,
        ).grid(
            row=11, column=0, columnspan=2, padx=15, pady=(10, 0), sticky="ew"
        )

        self.lbl_recognition_status = ctk.CTkLabel(
            content,
            text="Whisper small.en selected.",
            text_color="gray",
            anchor="w",
            justify="left",
            wraplength=680,
        )
        self.lbl_recognition_status.grid(
            row=12, column=0, columnspan=2, padx=15, pady=10, sticky="ew"
        )
        self.lbl_recognition_data = ctk.CTkLabel(
            content,
            text=(
                "Transcripts, prompt details, telemetry, and command logs are "
                "saved to "
                r"%LOCALAPPDATA%\VOX-DCS\transcription_results.jsonl. "
                "When enabled, audio training samples are saved under "
                r"%LOCALAPPDATA%\VOX-DCS\training_recordings\success "
                r"and %LOCALAPPDATA%\VOX-DCS\training_recordings\failure."
            ),
            text_color="gray",
            anchor="w",
            justify="left",
            wraplength=680,
        )
        self.lbl_recognition_data.grid(
            row=13, column=0, columnspan=2, padx=15, pady=(10, 5), sticky="ew"
        )
        self.dcs_notification_switch = ctk.CTkSwitch(
            content,
            text="Show unrecognized command notice in DCS (optional hook required)",
            command=self._dcs_notification_changed,
            onvalue=1,
            offvalue=0,
        )
        self.dcs_notification_switch.grid(
            row=14, column=0, columnspan=2, padx=15, pady=10, sticky="w"
        )

    def _open_voice_corrections_editor(self):
        editor = getattr(self, "voice_corrections_editor", None)
        if editor is not None and editor.winfo_exists():
            editor.lift()
            editor.focus()
            return
        try:
            corrections = self.on_list_voice_corrections()
        except (OSError, ValueError) as error:
            messagebox.showerror("Voice corrections", str(error), parent=self)
            return
        self.voice_corrections_editor = VoiceCorrectionsEditor(
            self, corrections, self.on_list_voice_corrections,
            self.on_save_voice_correction, self.on_delete_voice_correction,
        )

    def on_list_voice_corrections(self):
        return []

    def on_save_voice_correction(self, _recognized, _intended):
        pass

    def on_delete_voice_correction(self, _recognized):
        pass

    def refresh_microphone_devices(
        self,
        selected_device_index=None,
        selected_device_name=None,
        selected_device_host_api=None,
    ):
        import sounddevice as sd

        self.microphone_devices = {None: "System Default"}
        self.microphone_device_info = {}
        values = ["System Default"]
        devices = []
        active_devices = []
        host_apis = []
        self.lbl_microphone_status.configure(
            text=(
                "Microphone changes apply immediately. If disconnected, "
                "VOX-DCS will keep monitoring and reconnect automatically."
            ),
            text_color="gray",
        )
        try:
            devices = sd.query_devices()
            active_names = get_active_input_device_names()
            host_apis = sd.query_hostapis()
            active_devices = filter_active_input_devices(
                devices,
                active_names,
                host_apis,
            )
            for device_index, device in active_devices:
                label = f"{device_index}: {device['name']}"
                self.microphone_devices[device_index] = label
                self.microphone_device_info[device_index] = (
                    get_input_device_identity(device, host_apis)
                )
                values.append(label)
        except (OSError, sd.PortAudioError) as error:
            self.lbl_microphone_status.configure(
                text=f"Could not enumerate active microphone devices: {error}",
                text_color="#EF4444",
            )
            print(f"[AUDIO ERROR] Could not enumerate active input devices: {error}")

        saved_device_index = selected_device_index
        if selected_device_name and selected_device_host_api:
            selected_device_index = resolve_active_input_device(
                active_devices,
                host_apis,
                selected_device_name,
                selected_device_host_api,
            )
            if selected_device_index is None:
                message = (
                    f"Saved microphone '{selected_device_name}' "
                    f"({selected_device_host_api}) is unavailable. "
                    "Using System Default until you select an active device."
                )
                print(f"[AUDIO] {message}")
                self.lbl_microphone_status.configure(
                    text=message,
                    text_color="#EF4444",
                )
        elif selected_device_index is not None:
            print(
                "[AUDIO] Ignoring legacy saved microphone index because "
                "PortAudio device indices can change between runs. "
                "Select the microphone again to save its stable identity."
            )
            selected_device_index = None
        elif getattr(self, "microphone_selection_needs_reselect", False):
            self.lbl_microphone_status.configure(
                text=(
                    "Re-select your microphone to save it safely. "
                    "The previous saved device number may refer to another device."
                ),
                text_color="#F59E0B",
            )

        self.microphone_device_menu.configure(values=values)
        self.set_microphone_device(selected_device_index)
        if selected_device_index != saved_device_index:
            if selected_device_index is not None:
                print(
                    "[AUDIO] Updated saved microphone backend to "
                    f"{self.microphone_device_host_api}; WASAPI is disabled."
                )
            self.on_microphone_device_changed(selected_device_index)

    def set_microphone_device(self, device_index):
        self.microphone_device_index = device_index
        if device_index in self.microphone_device_info:
            (
                self.microphone_device_name,
                self.microphone_device_host_api,
            ) = self.microphone_device_info[device_index]
        elif device_index is None and not (
            self.microphone_device_name and self.microphone_device_host_api
        ):
            self.microphone_device_name = None
            self.microphone_device_host_api = None
        self.microphone_device_menu.set(
            self.microphone_devices.get(device_index, "System Default")
        )

    def _microphone_device_changed(self, selected_label):
        self.microphone_device_index = next(
            (
                device_index
                for device_index, label in self.microphone_devices.items()
                if label == selected_label
            ),
            None,
        )
        if self.microphone_device_index is None:
            self.microphone_device_name = None
            self.microphone_device_host_api = None
        self.on_microphone_device_changed(self.microphone_device_index)

    def _microphone_boost_changed(self, value):
        boost_db = round(value)
        self.microphone_boost_value.configure(text=f"{boost_db} dB")
        self.on_microphone_boost_changed(boost_db)

    def set_microphone_boost_db(self, boost_db):
        self.microphone_boost_slider.set(boost_db)
        self.microphone_boost_value.configure(text=f"{boost_db} dB")

    def on_microphone_device_changed(self, _device_index):
        pass

    def on_microphone_boost_changed(self, _boost_db):
        pass

    def _selected_recognition_backend(self):
        selected_label = self.recognition_backend_menu.get()
        backend_id = next(
            (
                key
                for key, label in self.recognition_backend_labels.items()
                if label == selected_label
            ),
            "whisper_small_en",
        )
        if (
            backend_id == "whisper_small_en"
            and self.faster_whisper_switch.get() == 1
        ):
            return "faster_whisper_small_en"
        return backend_id

    def _recognition_backend_changed(self, backend):
        backend_id = next(
            (
                key
                for key, label in self.recognition_backend_labels.items()
                if label == backend
            ),
            "whisper_small_en",
        )
        self.faster_whisper_switch.configure(
            state="normal" if backend_id == "whisper_small_en" else "disabled"
        )
        if backend_id != "whisper_small_en":
            self.faster_whisper_switch.deselect()
        self.whisper_prompt_switch.configure(
            state="normal"
            if backend_id in {"whisper_small_en", "faster_whisper_medium_en"}
            else "disabled"
        )
        self._notify_recognition_settings_changed()

    def _faster_whisper_changed(self):
        self._notify_recognition_settings_changed()

    def _whisper_prompt_changed(self):
        self._notify_recognition_settings_changed()

    def _ollama_cpu_only_changed(self):
        self._notify_recognition_settings_changed()

    def _cpu_inference_threads_changed(self, _value):
        self._notify_recognition_settings_changed()

    def _ollama_startup_settings_changed(self):
        self._notify_recognition_settings_changed()

    def _ollama_llm_fallback_changed(self):
        self.on_llm_intent_fallback_changed(
            self.ollama_llm_fallback_switch.get() == 1
        )

    def set_ollama_model_options(self, models, selected):
        values = [selected] + [model for model in models if model != selected]
        self.ollama_model_menu.configure(values=values, state="normal")
        self.ollama_model_menu.set(selected)

    def _ollama_intent_model_changed(self, model):
        self.on_ollama_intent_model_changed(model)

    def on_ollama_intent_model_changed(self, _model):
        pass

    def on_refresh_ollama_models(self):
        pass

    def _training_recordings_changed(self):
        self.on_training_recordings_changed(
            self.training_recordings_switch.get() == 1
        )

    def _dcs_notification_changed(self):
        self.on_dcs_notification_changed(
            self.dcs_notification_switch.get() == 1
        )

    def _notify_recognition_settings_changed(self):
        self.on_recognition_settings_changed(
            self._selected_recognition_backend(),
            self.whisper_prompt_switch.get() == 1,
            self.ollama_cpu_only_switch.get() == 1,
            self.start_ollama_switch.get() == 1,
            self.download_ollama_model_switch.get() == 1,
            int(self.cpu_inference_threads_menu.get()),
            self.ollama_llm_fallback_switch.get() == 1,
            self.training_recordings_switch.get() == 1,
            int(self.ollama_cpu_threads_menu.get()),
        )

    def on_recognition_settings_changed(
        self,
        backend,
        use_whisper_prompt,
        ollama_cpu_only,
        start_ollama_with_app,
        download_ollama_model,
        cpu_inference_threads=4,
        enable_ollama_intent_fallback=True,
        record_training_audio=False,
        ollama_cpu_threads=4,
    ):
        pass

    def on_llm_intent_fallback_changed(self, enabled):
        pass

    def on_training_recordings_changed(self, enabled):
        pass

    def on_dcs_notification_changed(self, enabled):
        pass

    def set_recognition_settings(
        self,
        backend,
        use_whisper_prompt,
        ollama_cpu_only,
        start_ollama_with_app,
        download_ollama_model,
        cpu_inference_threads=4,
        enable_ollama_intent_fallback=True,
        record_training_audio=False,
        ollama_cpu_threads=4,
    ):
        if backend not in {
            "whisper_small_en",
            "faster_whisper_small_en",
            "faster_whisper_medium_en",
            "sherpa_parakeet_v2_int8",
            "sherpa_onnx_jester_synthetic",
        }:
            backend = "whisper_small_en"
        use_faster_whisper = backend == "faster_whisper_small_en"
        whisper_backend = backend in {
            "whisper_small_en",
            "faster_whisper_small_en",
            "faster_whisper_medium_en",
        }
        backend = (
            "whisper_small_en"
            if backend == "faster_whisper_small_en"
            else backend
        )
        self.recognition_backend_menu.set(
            self.recognition_backend_labels[backend]
        )
        if use_faster_whisper:
            self.faster_whisper_switch.select()
        else:
            self.faster_whisper_switch.deselect()
        self.faster_whisper_switch.configure(
            state="normal" if backend == "whisper_small_en" else "disabled"
        )
        if use_whisper_prompt:
            self.whisper_prompt_switch.select()
        else:
            self.whisper_prompt_switch.deselect()
        self.whisper_prompt_switch.configure(
            state="normal" if whisper_backend else "disabled"
        )
        if ollama_cpu_only:
            self.ollama_cpu_only_switch.select()
        else:
            self.ollama_cpu_only_switch.deselect()
        if start_ollama_with_app:
            self.start_ollama_switch.select()
        else:
            self.start_ollama_switch.deselect()
        if download_ollama_model:
            self.download_ollama_model_switch.select()
        else:
            self.download_ollama_model_switch.deselect()
        cpu_threads = str(cpu_inference_threads)
        if cpu_threads not in {"2", "4", "6", "8"}:
            cpu_threads = "4"
        self.cpu_inference_threads_menu.set(cpu_threads)
        ollama_threads = str(ollama_cpu_threads)
        if ollama_threads not in {"2", "4", "6", "8"}:
            ollama_threads = "4"
        self.ollama_cpu_threads_menu.set(ollama_threads)
        if enable_ollama_intent_fallback:
            self.ollama_llm_fallback_switch.select()
        else:
            self.ollama_llm_fallback_switch.deselect()
        if record_training_audio:
            self.training_recordings_switch.select()
        else:
            self.training_recordings_switch.deselect()

    def update_recognition_status(self, message, color="gray"):
        self.after(
            0,
            lambda: self.lbl_recognition_status.configure(
                text=message,
                text_color=color,
            ),
        )

    def start_hotas_listener(self):
        """Main-thread listening loop using CustomTkinter .after() calls."""
        if self.is_listening:
            return

        try:
            self.raw_input_listener = get_raw_input_listener()
            self.raw_input_listener.start()
        except RawInputError as error:
            message = f"Input error: {error}"
            self.entry_ics.delete(0, "end")
            self.entry_ics.insert(0, message)
            return

        self.raw_input_listener.start_button_capture()

        self.is_listening = True
        self.listen_start_time = time.time()
        self.btn_bind.configure(text="Press HOTAS...", fg_color="orange")
        self.entry_ics.delete(0, "end")
        self.entry_ics.insert(0, "Listening (Press HOTAS button)...")

        # Start checking loop on the UI thread
        self._poll_hotas_input()

    def _poll_hotas_input(self):
        """Polls Raw Input events from the main GUI thread."""
        if not self.is_listening:
            return

        captured = None
        if self.raw_input_listener is not None:
            button_event = self.raw_input_listener.pop_button_down_event()
            if button_event is not None:
                device_name, button_index = button_event
                captured = f"{device_name} - button {button_index}"

        if captured:
            self.finish_binding(captured)
        elif time.time() - self.listen_start_time > 15:
            self.finish_binding("Timeout")
        else:
            self.after(30, self._poll_hotas_input)

    def finish_binding(self, key_str):
        self.is_listening = False
        if self.raw_input_listener is not None:
            self.raw_input_listener.stop_button_capture()
        self.entry_ics.delete(0, "end")
        self.entry_ics.insert(0, key_str)
        self.btn_bind.configure(text="Click to Bind", fg_color="#1f538d")

    # --- Thread-Safe Dynamic UI Updaters ---

    def update_jester_ui(self, state_dict: dict):
        """Updates the Jester state dashboard labels safely on the Tkinter main loop."""
        self.after(0, lambda: self._apply_jester_ui(state_dict))

    def _apply_jester_ui(self, state: dict):
        j_state = state.get("jester_state", "SEARCH")
        ant_trk = state.get("ant_trk", 0.0)
        rdrot = state.get("rdrot", 0.0)
        mode = state.get("master_display_mode", "Cruise / Standby")
        master_arm = state.get("master_arm", "SAFE")

        # Color-code Jester state
        if j_state == "LOCKED":
            j_color = "#EF4444"  # Red
        elif j_state == "TRACKING":
            j_color = "#F59E0B"  # Amber
        else:
            j_color = "#3B82F6"  # Blue

        self.lbl_jester_state.configure(text=j_state, text_color=j_color)

        radar_mode = state.get("radar_mode", "UNKNOWN")
        if radar_mode == "TWS AUTO":
            radar_color = "#3B82F6"  # Blue
        elif "STT" in radar_mode:
            radar_color = "#EF4444"  # Red
        elif radar_mode in ("TWS MAN", "RWS"):
            radar_color = "#10B981"  # Emerald
        else:
            radar_color = "gray"
        self.lbl_radar_mode.configure(text=radar_mode, text_color=radar_color)

        # Show EXACT float values for raw cockpit arguments 11503 and 11504
        self.lbl_ant_trk.configure(
            text=f"{ant_trk:.4f}",
            text_color="#10B981" if ant_trk > 0.01 else "gray"
        )
        self.lbl_rdrot.configure(
            text=f"{rdrot:.4f}",
            text_color="#10B981" if rdrot > 0.01 else "gray"
        )

        self.lbl_display_mode.configure(text=mode)
        
        arm_color = "#EF4444" if master_arm == "ARMED" else ("#F59E0B" if "COVER" in master_arm else "gray")
        self.lbl_master_arm.configure(text=master_arm, text_color=arm_color)

    def log_stream(self, message):
        """Thread-safe logging to Telemetry stream log."""
        self.after(0, lambda: self._append_text(self.txt_stream_log, message))

    def log_state(self, message):
        """Thread-safe logging to State Engine log."""
        self.after(0, lambda: self._append_text(self.txt_state_log, message))

    def _append_text(self, widget, message):
        widget.configure(state="normal")
        widget.insert("end", message + "\n")
        widget.see("end")
        widget.configure(state="disabled")

    def update_status_labels(self, dcs_text, dcs_color, mission_text, mission_color, server_text, server_color, mode_text, mode_color):
        """Thread-safe status label updater."""
        self.after(0, lambda: self._apply_status_labels(dcs_text, dcs_color, mission_text, mission_color, server_text, server_color, mode_text, mode_color))

    def _apply_status_labels(self, dcs_text, dcs_color, mission_text, mission_color, server_text, server_color, mode_text, mode_color):
        self.val_dcs_process.configure(text=dcs_text, text_color=dcs_color)
        self.val_mission_status.configure(text=mission_text, text_color=mission_color)
        self.val_server_status.configure(text=server_text, text_color=server_color)
        self.val_mode.configure(text=mode_text, text_color=mode_color)