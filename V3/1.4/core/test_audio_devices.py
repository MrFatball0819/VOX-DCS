import unittest

from audio_devices import (
    filter_active_input_devices,
    get_input_device_aliases,
    get_input_device_identity,
    resolve_active_input_device,
    resolve_input_device_index,
)


class ActiveInputDeviceTests(unittest.TestCase):
    def test_filter_keeps_only_active_input_endpoints(self):
        devices = [
            {"name": "Inactive Mic", "max_input_channels": 1},
            {"name": "Active Mic", "max_input_channels": 1},
            {"name": "Active Output", "max_input_channels": 0},
        ]

        self.assertEqual(
            filter_active_input_devices(devices, ["active mic"]),
            [(1, devices[1])],
        )

    def test_filter_prefers_directsound_and_omits_wasapi_alias(self):
        devices = [
            {"name": "Active Mic", "max_input_channels": 1, "hostapi": 0},
            {"name": "Active Mic", "max_input_channels": 1, "hostapi": 1},
            {"name": "Active Mic", "max_input_channels": 1, "hostapi": 2},
        ]

        self.assertEqual(
            filter_active_input_devices(
                devices,
                ["Active Mic"],
                [
                    {"name": "Windows WASAPI"},
                    {"name": "Windows DirectSound"},
                    {"name": "MME"},
                ],
            ),
            [(1, devices[1])],
        )

    def test_filter_falls_back_when_wasapi_alias_is_not_an_input(self):
        devices = [
            {"name": "Active Mic", "max_input_channels": 1, "hostapi": 0},
            {"name": "Active Mic", "max_input_channels": 0, "hostapi": 1},
        ]

        self.assertEqual(
            filter_active_input_devices(
                devices,
                ["Active Mic"],
                [{"name": "Windows DirectSound"}, {"name": "Windows WASAPI"}],
            ),
            [(0, devices[0])],
        )

    def test_saved_device_identity_resolves_to_current_portaudio_index(self):
        devices = [
            {"name": "Other Mic", "max_input_channels": 1, "hostapi": 0},
            {"name": "Active Mic", "max_input_channels": 1, "hostapi": 1},
        ]
        active_devices = filter_active_input_devices(
            devices,
            ["Active Mic"],
            [
                {"name": "Windows MME"},
                {"name": "Windows DirectSound"},
                {"name": "Windows WASAPI"},
            ],
        )

        self.assertEqual(
            resolve_active_input_device(
                active_devices,
                [
                    {"name": "Windows MME"},
                    {"name": "Windows DirectSound"},
                    {"name": "Windows WASAPI"},
                ],
                "Active Mic",
                "Windows WASAPI",
            ),
            1,
        )

    def test_saved_wasapi_identity_resolves_to_non_wasapi_alias(self):
        devices = [
            {"name": "Active Mic", "max_input_channels": 1, "hostapi": 0},
            {"name": "Active Mic", "max_input_channels": 1, "hostapi": 1},
        ]
        host_apis = [
            {"name": "Windows WASAPI"},
            {"name": "Windows DirectSound"},
        ]
        active_devices = filter_active_input_devices(
            devices,
            ["Active Mic"],
            host_apis,
        )

        self.assertEqual(
            resolve_active_input_device(
                active_devices,
                host_apis,
                "Active Mic",
                "Windows WASAPI",
            ),
            1,
        )

    def test_device_identity_uses_name_and_host_api(self):
        device = {"name": "Active Mic", "hostapi": 0}
        self.assertEqual(
            get_input_device_identity(device, [{"name": "Windows WASAPI"}]),
            ("Active Mic", "Windows WASAPI"),
        )

    def test_runtime_resolution_ignores_stale_numeric_index(self):
        devices = [
            {"name": "Unrelated Mic", "hostapi": 3, "max_input_channels": 2},
            {"name": "Selected Mic", "hostapi": 1, "max_input_channels": 2},
            {"name": "Selected Mic", "hostapi": 2, "max_input_channels": 2},
        ]

        self.assertEqual(
            resolve_input_device_index(
                devices,
                [
                    {"name": "MME"},
                    {"name": "Windows DirectSound"},
                    {"name": "Windows WASAPI"},
                    {"name": "Windows WDM-KS"},
                ],
                "Selected Mic",
                "Windows WASAPI",
            ),
            1,
        )

    def test_backend_aliases_prefer_selected_backend_then_fallback_order(self):
        devices = [
            {"name": "Selected Mic", "hostapi": 0, "max_input_channels": 1},
            {"name": "Selected Mic", "hostapi": 1, "max_input_channels": 1},
            {"name": "Selected Mic", "hostapi": 2, "max_input_channels": 1},
            {"name": "Selected Mic", "hostapi": 3, "max_input_channels": 1},
        ]
        host_apis = [
            {"name": "MME"},
            {"name": "Windows DirectSound"},
            {"name": "Windows WASAPI"},
            {"name": "Windows WDM-KS"},
        ]

        aliases = get_input_device_aliases(
            devices,
            host_apis,
            "Selected Mic",
            "Windows WASAPI",
        )

        self.assertEqual(
            [(index, api) for index, _device, api in aliases],
            [
                (1, "Windows DirectSound"),
                (0, "MME"),
                (3, "Windows WDM-KS"),
            ],
        )
