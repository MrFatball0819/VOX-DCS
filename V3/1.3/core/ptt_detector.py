import pygame
import time
import json
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = SCRIPT_DIR / "ptt_config.json"

class PTTDetector:
    def __init__(self, config_path=DEFAULT_CONFIG_PATH):
        self.config_path = Path(config_path)
        self.vendor_id = None
        self.product_id = None
        self.ptt_button = None
        self.device_name = None
        self.joy = None

        pygame.init()
        pygame.joystick.init()

        # Try loading saved config with validation
        if self.config_path.exists():
            try:
                with open(self.config_path, "r") as f:
                    config = json.load(f)
                    self.vendor_id = int(config.get("vendor_id"), 0)
                    self.product_id = int(config.get("product_id"), 0)
                    self.ptt_button = config.get("ptt_button", 0)
                    self.device_name = config.get("device_name", "")

                # Bind joystick dynamically matching Vendor ID and Product ID
                self._bind_joystick_by_id()

                if self.joy:
                    print(f"[PTT] Loaded Device : {self.get_display_name()}")
                    return
                else:
                    print("[PTT] Configured hardware not found. Starting setup wizard...")
            except (FileNotFoundError, json.JSONDecodeError, ValueError) as e:
                print(f"[PTT] Error loading config ({e}). Starting wizard...")

        # Run setup wizard to detect device by physical button press
        self._auto_detect()

    def _bind_joystick_by_id(self) -> bool:
        """Finds and initializes the joystick matching target Vendor & Product ID."""
        for i in range(pygame.joystick.get_count()):
            try:
                j = pygame.joystick.Joystick(i)
                j.init()
                if j.get_vendor() == self.vendor_id and j.get_product() == self.product_id:
                    self.joy = j
                    self.device_name = j.get_name()
                    return True
            except pygame.error:
                continue
        self.joy = None
        return False

    def get_display_name(self) -> str:
        """Returns string formatted as 'Device Name - button X'."""
        name = self.device_name or (self.joy.get_name() if self.joy else "Unknown Device")
        return f"{name} - button {self.ptt_button}"

    def _auto_detect(self):
        count = pygame.joystick.get_count()

        if count == 0:
            print("[PTT] No joysticks detected. Connect your device and restart.")
            return

        # Initialize all available joysticks
        for i in range(count):
            try:
                j = pygame.joystick.Joystick(i)
                j.init()
            except pygame.error:
                pass

        print("\n================ PILOT ICS / PTT CONFIGURATION =================")
        print(f"Found {count} joystick(s):")
        for i in range(count):
            try:
                j = pygame.joystick.Joystick(i)
                print(f"  [{i}] {j.get_name()} (VID: {hex(j.get_vendor())}, PID: {hex(j.get_product())})")
            except pygame.error:
                continue

        print("\nPRESS AND HOLD YOUR ICS (JESTER) BUTTON ON YOUR THROTTLE NOW...")
        
        detected_joy = None
        detected_button = None

        # Flush queue before capturing inputs
        pygame.event.pump()
        pygame.event.clear()

        while detected_joy is None:
            time.sleep(0.01)
            for event in pygame.event.get():
                if event.type == pygame.JOYBUTTONDOWN:
                    # Retrieve the physical joystick instance triggering the event
                    detected_joy = pygame.joystick.Joystick(event.instance_id)
                    detected_button = event.button
                    break

        self.joy = detected_joy
        self.vendor_id = detected_joy.get_vendor()
        self.product_id = detected_joy.get_product()
        self.device_name = detected_joy.get_name()
        self.ptt_button = detected_button

        print(f"\n[PTT] Detected: {self.get_display_name()}")

        # Wait for release debounce
        print("Release your ICS button...")
        while self.joy.get_button(self.ptt_button):
            pygame.event.pump()
            time.sleep(0.05)

        time.sleep(0.2)

        # Save configuration using VID/PID identifiers
        config = {
            "device_name": self.device_name,
            "vendor_id": hex(self.vendor_id),
            "product_id": hex(self.product_id),
            "ptt_button": self.ptt_button
        }
        with open(self.config_path, "w") as f:
            json.dump(config, f, indent=2)
            
        print(f"[PTT] Config saved to {self.config_path.name}")

    def get_active_radio(self) -> int:
        pygame.event.pump()
        pygame.event.clear(pygame.JOYAXISMOTION) # Clear redundant events
        
        # Verify hardware instance mapping on active polling
        if self.joy is None or not self.joy.get_init():
            self._bind_joystick_by_id()

        if self.joy and self.ptt_button is not None:
            try:
                if self.joy.get_button(self.ptt_button):
                    return 1
            except pygame.error:
                # Handle hardware disconnection during runtime
                self.joy = None

        # Keyboard Fallback (LALT = ICS)
        keys = pygame.key.get_pressed()
        if keys[pygame.K_LALT]:
            return 1

        return 0