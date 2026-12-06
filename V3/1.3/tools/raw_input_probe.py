import argparse
import ctypes
import os
import threading
import time
from ctypes import wintypes


if os.name != "nt":
    raise SystemExit("This probe is Windows-only.")


WM_INPUT = 0x00FF
WM_CLOSE = 0x0010
WM_DESTROY = 0x0002
RID_INPUT = 0x10000003
RIDI_DEVICENAME = 0x20000007
RIDI_PREPARSEDDATA = 0x20000005
RIM_TYPEKEYBOARD = 1
RIM_TYPEHID = 2
RIDEV_INPUTSINK = 0x00000100
RI_KEY_BREAK = 0x0001
USAGE_PAGE_GENERIC_DESKTOP = 0x01
USAGE_PAGE_CONSUMER = 0x0C
HIDP_STATUS_SUCCESS = 0x00110000
LAST_HID_REPORTS = {}
LAST_HID_PRINT_TIMES = {}
HID_DEVICE_INFO = {}
LAST_BUTTON_DATA_INDICES = {}
LAST_INPUT_VALUES = {}
LAST_INPUT_VALUE_PRINT_TIMES = {}

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
hid = ctypes.WinDLL("hid", use_last_error=True)

WNDPROC = ctypes.WINFUNCTYPE(
    ctypes.c_ssize_t,
    wintypes.HWND,
    wintypes.UINT,
    wintypes.WPARAM,
    wintypes.LPARAM,
)


class RawInputDevice(ctypes.Structure):
    _fields_ = [
        ("usage_page", wintypes.USHORT),
        ("usage", wintypes.USHORT),
        ("flags", wintypes.DWORD),
        ("target", wintypes.HWND),
    ]


class RawInputHeader(ctypes.Structure):
    _fields_ = [
        ("device_type", wintypes.DWORD),
        ("size", wintypes.DWORD),
        ("device", wintypes.HANDLE),
        ("wparam", wintypes.WPARAM),
    ]


class RawKeyboard(ctypes.Structure):
    _fields_ = [
        ("make_code", wintypes.USHORT),
        ("flags", wintypes.USHORT),
        ("reserved", wintypes.USHORT),
        ("virtual_key", wintypes.USHORT),
        ("message", wintypes.UINT),
        ("extra_information", wintypes.ULONG),
    ]


class HidpCaps(ctypes.Structure):
    _fields_ = [
        ("usage", wintypes.USHORT),
        ("usage_page", wintypes.USHORT),
        ("input_report_length", wintypes.USHORT),
        ("output_report_length", wintypes.USHORT),
        ("feature_report_length", wintypes.USHORT),
        ("reserved", wintypes.USHORT * 17),
        ("link_collection_nodes", wintypes.USHORT),
        ("input_button_caps", wintypes.USHORT),
        ("input_value_caps", wintypes.USHORT),
        ("input_data_indices", wintypes.USHORT),
        ("output_button_caps", wintypes.USHORT),
        ("output_value_caps", wintypes.USHORT),
        ("output_data_indices", wintypes.USHORT),
        ("feature_button_caps", wintypes.USHORT),
        ("feature_value_caps", wintypes.USHORT),
        ("feature_data_indices", wintypes.USHORT),
    ]


class HidpButtonRange(ctypes.Structure):
    _fields_ = [
        ("usage_min", wintypes.USHORT),
        ("usage_max", wintypes.USHORT),
        ("string_min", wintypes.USHORT),
        ("string_max", wintypes.USHORT),
        ("designator_min", wintypes.USHORT),
        ("designator_max", wintypes.USHORT),
        ("data_index_min", wintypes.USHORT),
        ("data_index_max", wintypes.USHORT),
    ]


class HidpButtonNotRange(ctypes.Structure):
    _fields_ = [
        ("usage", wintypes.USHORT),
        ("reserved1", wintypes.USHORT),
        ("string_index", wintypes.USHORT),
        ("reserved2", wintypes.USHORT),
        ("designator_index", wintypes.USHORT),
        ("reserved3", wintypes.USHORT),
        ("data_index", wintypes.USHORT),
        ("reserved4", wintypes.USHORT),
    ]


class HidpButtonUnion(ctypes.Union):
    _fields_ = [
        ("range", HidpButtonRange),
        ("not_range", HidpButtonNotRange),
    ]


class HidpButtonCaps(ctypes.Structure):
    _fields_ = [
        ("usage_page", wintypes.USHORT),
        ("report_id", ctypes.c_ubyte),
        ("is_alias", ctypes.c_ubyte),
        ("bit_field", wintypes.USHORT),
        ("link_collection", wintypes.USHORT),
        ("link_usage", wintypes.USHORT),
        ("link_usage_page", wintypes.USHORT),
        ("is_range", ctypes.c_ubyte),
        ("is_string_range", ctypes.c_ubyte),
        ("is_designator_range", ctypes.c_ubyte),
        ("is_absolute", ctypes.c_ubyte),
        ("report_count", wintypes.USHORT),
        ("reserved2", wintypes.USHORT),
        ("reserved", wintypes.ULONG * 9),
        ("data", HidpButtonUnion),
    ]


class HidpDataValue(ctypes.Union):
    _fields_ = [
        ("raw_value", wintypes.ULONG),
        ("on", ctypes.c_ubyte),
    ]


class HidpData(ctypes.Structure):
    _fields_ = [
        ("data_index", wintypes.USHORT),
        ("reserved", wintypes.USHORT),
        ("value", HidpDataValue),
    ]


class WindowClass(ctypes.Structure):
    _fields_ = [
        ("style", wintypes.UINT),
        ("window_proc", WNDPROC),
        ("class_extra", ctypes.c_int),
        ("window_extra", ctypes.c_int),
        ("instance", wintypes.HINSTANCE),
        ("icon", wintypes.HANDLE),
        ("cursor", wintypes.HANDLE),
        ("background", wintypes.HANDLE),
        ("menu_name", wintypes.LPCWSTR),
        ("class_name", wintypes.LPCWSTR),
    ]


class Message(ctypes.Structure):
    _fields_ = [
        ("hwnd", wintypes.HWND),
        ("message", wintypes.UINT),
        ("wparam", wintypes.WPARAM),
        ("lparam", wintypes.LPARAM),
        ("time", wintypes.DWORD),
        ("point_x", ctypes.c_long),
        ("point_y", ctypes.c_long),
        ("private", wintypes.DWORD),
    ]


user32.DefWindowProcW.argtypes = [
    wintypes.HWND,
    wintypes.UINT,
    wintypes.WPARAM,
    wintypes.LPARAM,
]
user32.DefWindowProcW.restype = ctypes.c_ssize_t
user32.RegisterClassW.argtypes = [ctypes.POINTER(WindowClass)]
user32.RegisterClassW.restype = wintypes.ATOM
user32.CreateWindowExW.argtypes = [
    wintypes.DWORD,
    wintypes.LPCWSTR,
    wintypes.LPCWSTR,
    wintypes.DWORD,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    wintypes.HWND,
    wintypes.HANDLE,
    wintypes.HINSTANCE,
    wintypes.LPVOID,
]
user32.CreateWindowExW.restype = wintypes.HWND
user32.RegisterRawInputDevices.argtypes = [
    ctypes.POINTER(RawInputDevice),
    wintypes.UINT,
    wintypes.UINT,
]
user32.RegisterRawInputDevices.restype = wintypes.BOOL
user32.GetRawInputData.argtypes = [
    wintypes.HANDLE,
    wintypes.UINT,
    wintypes.LPVOID,
    ctypes.POINTER(wintypes.UINT),
    wintypes.UINT,
]
user32.GetRawInputData.restype = wintypes.UINT
user32.GetRawInputDeviceInfoW.argtypes = [
    wintypes.HANDLE,
    wintypes.UINT,
    wintypes.LPVOID,
    ctypes.POINTER(wintypes.UINT),
]
user32.GetRawInputDeviceInfoW.restype = wintypes.UINT
user32.GetMessageW.argtypes = [
    ctypes.POINTER(Message),
    wintypes.HWND,
    wintypes.UINT,
    wintypes.UINT,
]
user32.GetMessageW.restype = ctypes.c_int
user32.TranslateMessage.argtypes = [ctypes.POINTER(Message)]
user32.DispatchMessageW.argtypes = [ctypes.POINTER(Message)]
user32.DestroyWindow.argtypes = [wintypes.HWND]
user32.PostMessageW.argtypes = [
    wintypes.HWND,
    wintypes.UINT,
    wintypes.WPARAM,
    wintypes.LPARAM,
]
kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
kernel32.GetModuleHandleW.restype = wintypes.HINSTANCE
hid.HidP_GetCaps.argtypes = [ctypes.c_void_p, ctypes.POINTER(HidpCaps)]
hid.HidP_GetCaps.restype = ctypes.c_long
hid.HidP_GetButtonCaps.argtypes = [
    ctypes.c_int,
    ctypes.POINTER(HidpButtonCaps),
    ctypes.POINTER(wintypes.USHORT),
    ctypes.c_void_p,
]
hid.HidP_GetButtonCaps.restype = ctypes.c_long
hid.HidP_GetData.argtypes = [
    ctypes.c_int,
    ctypes.POINTER(HidpData),
    ctypes.POINTER(wintypes.ULONG),
    ctypes.c_void_p,
    ctypes.c_void_p,
    wintypes.ULONG,
]
hid.HidP_GetData.restype = ctypes.c_long


def _device_name(device_handle):
    length = wintypes.UINT(0)
    user32.GetRawInputDeviceInfoW(
        device_handle,
        RIDI_DEVICENAME,
        None,
        ctypes.byref(length),
    )
    if not length.value:
        return "<unknown device>"
    name = ctypes.create_unicode_buffer(length.value)
    if (
        user32.GetRawInputDeviceInfoW(
            device_handle,
            RIDI_DEVICENAME,
            name,
            ctypes.byref(length),
        )
        == 0xFFFFFFFF
    ):
        return "<unknown device>"
    return name.value


def _read_raw_input(raw_input_handle):
    size = wintypes.UINT(0)
    header_size = ctypes.sizeof(RawInputHeader)
    result = user32.GetRawInputData(
        raw_input_handle,
        RID_INPUT,
        None,
        ctypes.byref(size),
        header_size,
    )
    if result == 0xFFFFFFFF or not size.value:
        return

    data = ctypes.create_string_buffer(size.value)
    result = user32.GetRawInputData(
        raw_input_handle,
        RID_INPUT,
        data,
        ctypes.byref(size),
        header_size,
    )
    if result == 0xFFFFFFFF:
        return

    header = RawInputHeader.from_buffer_copy(data)
    name = _device_name(header.device)
    payload_offset = ctypes.sizeof(RawInputHeader)

    if header.device_type == RIM_TYPEKEYBOARD:
        keyboard = RawKeyboard.from_buffer_copy(
            data, payload_offset
        )
        action = (
            "UP"
            if keyboard.flags & RI_KEY_BREAK
            else "DOWN"
        )
        print(
            f"[KEY {action}] {name} "
            f"VK=0x{keyboard.virtual_key:02X} "
            f"scan=0x{keyboard.make_code:02X} "
            f"flags=0x{keyboard.flags:02X}",
            flush=True,
        )
    elif header.device_type == RIM_TYPEHID:
        report_size = wintypes.DWORD.from_buffer(
            data, payload_offset
        ).value
        report_count = wintypes.DWORD.from_buffer(
            data, payload_offset + ctypes.sizeof(wintypes.DWORD)
        ).value
        reports_offset = payload_offset + 2 * ctypes.sizeof(wintypes.DWORD)
        reports_length = report_size * report_count
        reports = data.raw[reports_offset : reports_offset + reports_length]
        for report_index in range(report_count):
            start = report_index * report_size
            report = reports[start : start + report_size]
            _log_hid_change(header.device, name, report)


def _log_hid_change(device_handle, device_name, report):
    device_id = int(device_handle)
    report_id = report[0] if report else 0
    _log_button_changes(device_handle, device_id, device_name, report_id, report)

    report_key = (device_id, report_id)
    previous = LAST_HID_REPORTS.get(report_key)
    now = time.monotonic()
    if previous is None:
        LAST_HID_REPORTS[report_key] = report
        LAST_HID_PRINT_TIMES[report_key] = now
        print(
            f"[HID BASELINE] {device_name} report_id={report_id} "
            f"data={report.hex(' ')}",
            flush=True,
        )
        return

    if report == previous or now - LAST_HID_PRINT_TIMES[report_key] < 0.1:
        return

    changes = ", ".join(
        f"{index}:{old:02X}->{new:02X}"
        for index, (old, new) in enumerate(zip(previous, report))
        if old != new
    )
    LAST_HID_REPORTS[report_key] = report
    LAST_HID_PRINT_TIMES[report_key] = now
    print(
        f"[HID CHANGE {time.strftime('%H:%M:%S')}] {device_name} "
        f"report_id={report_id} bytes=[{changes}]",
        flush=True,
    )


def _log_button_changes(device_handle, device_id, device_name, report_id, report):
    device_info = HID_DEVICE_INFO.get(device_id)
    if device_info is None:
        device_info = _load_hid_device_info(device_handle, device_name)
        if device_info is None:
            return False
        HID_DEVICE_INFO[device_id] = device_info

    preparsed_data, button_map, input_data_count = device_info
    data_items = (HidpData * max(input_data_count, 1))()
    data_count = wintypes.ULONG(len(data_items))
    report_buffer = ctypes.create_string_buffer(report, len(report))
    status = hid.HidP_GetData(
        0,
        data_items,
        ctypes.byref(data_count),
        preparsed_data,
        report_buffer,
        len(report),
    )
    if status != HIDP_STATUS_SUCCESS:
        return False

    active_data_indices = set()
    for item in data_items[: data_count.value]:
        button_spec = button_map.get(item.data_index)
        if button_spec is not None and button_spec[0] in (0, report_id):
            if item.value.on:
                active_data_indices.add(item.data_index)
            continue

        value_key = (device_id, report_id, item.data_index)
        raw_value = item.value.raw_value
        previous_value = LAST_INPUT_VALUES.get(value_key)
        LAST_INPUT_VALUES[value_key] = raw_value
        now = time.monotonic()
        if (
            previous_value is not None
            and raw_value != previous_value
            and now - LAST_INPUT_VALUE_PRINT_TIMES.get(value_key, 0.0) >= 0.1
        ):
            LAST_INPUT_VALUE_PRINT_TIMES[value_key] = now
            print(
                f"[VALUE CHANGE {time.strftime('%H:%M:%S')}] {device_name} "
                f"report_id={report_id} data_index={item.data_index} "
                f"value={raw_value}",
                flush=True,
            )

    state_key = (device_id, report_id)
    is_initial_state = state_key not in LAST_BUTTON_DATA_INDICES
    previous = LAST_BUTTON_DATA_INDICES.get(state_key, set())
    if active_data_indices == previous:
        LAST_BUTTON_DATA_INDICES[state_key] = active_data_indices
        return True

    if is_initial_state:
        for data_index in sorted(active_data_indices):
            usage_page, usage = button_map[data_index][1:]
            print(
                f"[BUTTON ACTIVE AT START] {device_name} "
                f"report_id={report_id} usage_page=0x{usage_page:04X} "
                f"usage={usage} data_index={data_index}",
                flush=True,
            )
        LAST_BUTTON_DATA_INDICES[state_key] = active_data_indices
        return True

    for data_index in sorted(active_data_indices - previous):
        usage_page, usage = button_map[data_index][1:]
        print(
            f"[BUTTON DOWN] {device_name} report_id={report_id} "
            f"usage_page=0x{usage_page:04X} usage={usage} "
            f"data_index={data_index}",
            flush=True,
        )
    for data_index in sorted(previous - active_data_indices):
        usage_page, usage = button_map[data_index][1:]
        print(
            f"[BUTTON UP] {device_name} report_id={report_id} "
            f"usage_page=0x{usage_page:04X} usage={usage} "
            f"data_index={data_index}",
            flush=True,
        )
    LAST_BUTTON_DATA_INDICES[state_key] = active_data_indices
    return True


def _load_hid_device_info(device_handle, device_name):
    size = wintypes.UINT(0)
    user32.GetRawInputDeviceInfoW(
        device_handle,
        RIDI_PREPARSEDDATA,
        None,
        ctypes.byref(size),
    )
    if not size.value:
        return None

    preparsed_buffer = ctypes.create_string_buffer(size.value)
    result = user32.GetRawInputDeviceInfoW(
        device_handle,
        RIDI_PREPARSEDDATA,
        preparsed_buffer,
        ctypes.byref(size),
    )
    if result == 0xFFFFFFFF:
        return None

    preparsed_data = ctypes.cast(preparsed_buffer, ctypes.c_void_p)
    caps = HidpCaps()
    status = hid.HidP_GetCaps(preparsed_data, ctypes.byref(caps))
    if status != HIDP_STATUS_SUCCESS:
        return None

    caps_array = (HidpButtonCaps * caps.input_button_caps)()
    caps_count = wintypes.USHORT(caps.input_button_caps)
    if caps_count.value:
        status = hid.HidP_GetButtonCaps(
            0,
            caps_array,
            ctypes.byref(caps_count),
            preparsed_data,
        )
        if status != HIDP_STATUS_SUCCESS:
            return None

    button_map = {}
    for cap in caps_array[: caps_count.value]:
        if cap.is_range:
            usage_min = cap.data.range.usage_min
            data_index_min = cap.data.range.data_index_min
            count = (
                cap.data.range.usage_max - usage_min + 1
            )
            for offset in range(count):
                button_map[data_index_min + offset] = (
                    cap.report_id,
                    cap.usage_page,
                    usage_min + offset,
                )
        else:
            button_map[cap.data.not_range.data_index] = (
                cap.report_id,
                cap.usage_page,
                cap.data.not_range.usage,
            )

    print(
        f"[DEVICE] {device_name} "
        f"VID/PID from path; button usages={len(button_map)} "
        f"input_data_indices={caps.input_data_indices}",
        flush=True,
    )
    return preparsed_data, button_map, caps.input_data_indices


def run_probe(timeout_seconds):
    class_name = f"VOXDCSRawInputProbe_{os.getpid()}"
    instance = kernel32.GetModuleHandleW(None)

    def window_proc(hwnd, message, wparam, lparam):
        if message == WM_INPUT:
            _read_raw_input(wintypes.HANDLE(lparam))
            return user32.DefWindowProcW(hwnd, message, wparam, lparam)
        if message == WM_CLOSE:
            user32.DestroyWindow(hwnd)
            return 0
        if message == WM_DESTROY:
            user32.PostQuitMessage(0)
            return 0
        return user32.DefWindowProcW(hwnd, message, wparam, lparam)

    callback = WNDPROC(window_proc)
    window_class = WindowClass(
        0,
        callback,
        0,
        0,
        instance,
        None,
        None,
        None,
        None,
        class_name,
    )
    if not user32.RegisterClassW(ctypes.byref(window_class)):
        raise ctypes.WinError(ctypes.get_last_error())

    hwnd = user32.CreateWindowExW(
        0,
        class_name,
        "VOX-DCS Raw Input Probe",
        0,
        0,
        0,
        0,
        0,
        None,
        None,
        instance,
        None,
    )
    if not hwnd:
        raise ctypes.WinError(ctypes.get_last_error())

    flags = RIDEV_INPUTSINK
    devices = (RawInputDevice * 4)(
        RawInputDevice(USAGE_PAGE_GENERIC_DESKTOP, 0x06, flags, hwnd),
        RawInputDevice(USAGE_PAGE_GENERIC_DESKTOP, 0x04, flags, hwnd),
        RawInputDevice(USAGE_PAGE_GENERIC_DESKTOP, 0x05, flags, hwnd),
        RawInputDevice(USAGE_PAGE_CONSUMER, 0x01, flags, hwnd),
    )
    if not user32.RegisterRawInputDevices(
        devices,
        len(devices),
        ctypes.sizeof(RawInputDevice),
    ):
        user32.DestroyWindow(hwnd)
        raise ctypes.WinError(ctypes.get_last_error())

    print(
        "Listening for Raw Input keyboard, consumer-control, "
        "joystick, and gamepad reports.",
        flush=True,
    )
    print(
        "Press the USB control now. This probe only prints input reports; "
        "Ctrl+C stops it.",
        flush=True,
    )

    timer = threading.Timer(
        timeout_seconds,
        lambda: user32.PostMessageW(hwnd, WM_CLOSE, 0, 0),
    )
    timer.daemon = True
    timer.start()

    try:
        message = Message()
        while True:
            result = user32.GetMessageW(
                ctypes.byref(message), None, 0, 0
            )
            if result <= 0:
                break
            user32.TranslateMessage(ctypes.byref(message))
            user32.DispatchMessageW(ctypes.byref(message))
    except KeyboardInterrupt:
        user32.DestroyWindow(hwnd)
    finally:
        timer.cancel()


def main():
    parser = argparse.ArgumentParser(
        description="Read-only Windows Raw Input probe for local testing."
    )
    parser.add_argument(
        "--seconds",
        type=int,
        default=60,
        help="How long to listen before exiting (default: 60).",
    )
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error("--seconds must be a positive integer.")
    run_probe(args.seconds)


if __name__ == "__main__":
    main()
