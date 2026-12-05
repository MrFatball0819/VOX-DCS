import ctypes
import os
import queue
import threading
import uuid
from ctypes import wintypes


if os.name == "nt":
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    hid = ctypes.WinDLL("hid", use_last_error=True)
    setupapi = ctypes.WinDLL("setupapi", use_last_error=True)
    cfgmgr32 = ctypes.WinDLL("cfgmgr32", use_last_error=True)


WM_INPUT = 0x00FF
WM_CLOSE = 0x0010
WM_DESTROY = 0x0002
WM_INPUT_DEVICE_CHANGE = 0x00FE
RID_INPUT = 0x10000003
RIDI_DEVICENAME = 0x20000007
RIDI_PREPARSEDDATA = 0x20000005
RIM_TYPEHID = 2
RIDEV_INPUTSINK = 0x00000100
RIDEV_DEVNOTIFY = 0x00002000
RIDEV_REMOVE = 0x00000001
GIDC_REMOVAL = 2
HIDP_STATUS_SUCCESS = 0x00110000
ERROR_NO_MORE_ITEMS = 259
CR_SUCCESS = 0
CR_BUFFER_SMALL = 1
DEVPROP_TYPE_STRING = 0x00000012
DIGCF_PRESENT = 0x00000002
DIGCF_DEVICEINTERFACE = 0x00000010


class RawInputError(RuntimeError):
    pass


if os.name == "nt":
    WNDPROC = ctypes.WINFUNCTYPE(
        ctypes.c_ssize_t,
        wintypes.HWND,
        wintypes.UINT,
        wintypes.WPARAM,
        wintypes.LPARAM,
    )

    class Guid(ctypes.Structure):
        _fields_ = [
            ("data1", wintypes.DWORD),
            ("data2", wintypes.WORD),
            ("data3", wintypes.WORD),
            ("data4", ctypes.c_ubyte * 8),
        ]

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

    class DeviceInterfaceData(ctypes.Structure):
        _fields_ = [
            ("cb_size", wintypes.DWORD),
            ("interface_class_guid", Guid),
            ("flags", wintypes.DWORD),
            ("reserved", ctypes.c_size_t),
        ]

    class DeviceInfoData(ctypes.Structure):
        _fields_ = [
            ("cb_size", wintypes.DWORD),
            ("class_guid", Guid),
            ("dev_inst", wintypes.DWORD),
            ("reserved", ctypes.c_size_t),
        ]

    class DeviceInterfaceDetailData(ctypes.Structure):
        _fields_ = [
            ("cb_size", wintypes.DWORD),
            ("device_path", wintypes.WCHAR * 1),
        ]

    class DevicePropertyKey(ctypes.Structure):
        _fields_ = [
            ("fmtid", Guid),
            ("pid", wintypes.DWORD),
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

    hid.HidD_GetHidGuid.argtypes = [ctypes.POINTER(Guid)]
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

    setupapi.SetupDiGetClassDevsW.argtypes = [
        ctypes.POINTER(Guid),
        wintypes.LPCWSTR,
        wintypes.HWND,
        wintypes.DWORD,
    ]
    setupapi.SetupDiGetClassDevsW.restype = wintypes.HANDLE
    setupapi.SetupDiEnumDeviceInterfaces.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(DeviceInfoData),
        ctypes.POINTER(Guid),
        wintypes.DWORD,
        ctypes.POINTER(DeviceInterfaceData),
    ]
    setupapi.SetupDiEnumDeviceInterfaces.restype = wintypes.BOOL
    setupapi.SetupDiGetDeviceInterfaceDetailW.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(DeviceInterfaceData),
        wintypes.LPVOID,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.POINTER(DeviceInfoData),
    ]
    setupapi.SetupDiGetDeviceInterfaceDetailW.restype = wintypes.BOOL
    setupapi.SetupDiDestroyDeviceInfoList.argtypes = [wintypes.HANDLE]
    setupapi.SetupDiDestroyDeviceInfoList.restype = wintypes.BOOL

    cfgmgr32.CM_Get_Parent.argtypes = [
        ctypes.POINTER(wintypes.DWORD),
        wintypes.DWORD,
        wintypes.ULONG,
    ]
    cfgmgr32.CM_Get_Parent.restype = wintypes.ULONG
    cfgmgr32.CM_Get_DevNode_PropertyW.argtypes = [
        wintypes.DWORD,
        ctypes.POINTER(DevicePropertyKey),
        ctypes.POINTER(wintypes.ULONG),
        wintypes.LPVOID,
        ctypes.POINTER(wintypes.ULONG),
        wintypes.ULONG,
    ]
    cfgmgr32.CM_Get_DevNode_PropertyW.restype = wintypes.ULONG


def _guid(value):
    guid = Guid()
    ctypes.memmove(
        ctypes.byref(guid),
        uuid.UUID(value).bytes_le,
        ctypes.sizeof(guid),
    )
    return guid


GENERIC_DEVICE_NAMES = {
    "hid-compliant game controller",
    "usb input device",
}
if os.name == "nt":
    BUS_REPORTED_DESC_KEY = DevicePropertyKey(
        _guid("540B947E-8B40-45BC-A8A2-6A0B894CBDA2"),
        4,
    )
    FRIENDLY_NAME_KEY = DevicePropertyKey(
        _guid("A45C254E-DF1C-4EFD-8020-67D146A850E0"),
        14,
    )
    DEVICE_DESC_KEY = DevicePropertyKey(
        _guid("A45C254E-DF1C-4EFD-8020-67D146A850E0"),
        2,
    )


def _device_instance_name(device_path):
    if os.name != "nt":
        return None

    device_class = Guid()
    hid.HidD_GetHidGuid(ctypes.byref(device_class))
    device_set = setupapi.SetupDiGetClassDevsW(
        ctypes.byref(device_class),
        None,
        None,
        DIGCF_PRESENT | DIGCF_DEVICEINTERFACE,
    )
    if ctypes.cast(device_set, ctypes.c_void_p).value == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())

    try:
        index = 0
        while True:
            interface_data = DeviceInterfaceData()
            interface_data.cb_size = ctypes.sizeof(interface_data)
            if not setupapi.SetupDiEnumDeviceInterfaces(
                device_set,
                None,
                ctypes.byref(device_class),
                index,
                ctypes.byref(interface_data),
            ):
                error = ctypes.get_last_error()
                if error == ERROR_NO_MORE_ITEMS:
                    return None
                raise ctypes.WinError(error)

            required_size = wintypes.DWORD()
            device_info = DeviceInfoData()
            device_info.cb_size = ctypes.sizeof(device_info)
            setupapi.SetupDiGetDeviceInterfaceDetailW(
                device_set,
                ctypes.byref(interface_data),
                None,
                0,
                ctypes.byref(required_size),
                ctypes.byref(device_info),
            )
            if not required_size.value:
                index += 1
                continue

            detail_buffer = ctypes.create_string_buffer(required_size.value)
            detail = ctypes.cast(
                detail_buffer,
                ctypes.POINTER(DeviceInterfaceDetailData),
            )
            detail.contents.cb_size = 8 if ctypes.sizeof(ctypes.c_void_p) == 8 else 6
            device_info = DeviceInfoData()
            device_info.cb_size = ctypes.sizeof(device_info)
            if setupapi.SetupDiGetDeviceInterfaceDetailW(
                device_set,
                ctypes.byref(interface_data),
                detail_buffer,
                required_size.value,
                None,
                ctypes.byref(device_info),
            ):
                path_offset = DeviceInterfaceDetailData.device_path.offset
                interface_path = ctypes.wstring_at(
                    ctypes.addressof(detail.contents) + path_offset
                )
                if interface_path.casefold() == device_path.casefold():
                    return device_info.dev_inst
            index += 1
    finally:
        setupapi.SetupDiDestroyDeviceInfoList(device_set)


def _read_device_property(device_instance, property_key):
    property_type = wintypes.ULONG()
    property_size = wintypes.ULONG(1024)
    property_buffer = ctypes.create_string_buffer(property_size.value)
    result = cfgmgr32.CM_Get_DevNode_PropertyW(
        device_instance,
        ctypes.byref(property_key),
        ctypes.byref(property_type),
        property_buffer,
        ctypes.byref(property_size),
        0,
    )
    if result == CR_BUFFER_SMALL and property_size.value > len(property_buffer):
        property_buffer = ctypes.create_string_buffer(property_size.value)
        result = cfgmgr32.CM_Get_DevNode_PropertyW(
            device_instance,
            ctypes.byref(property_key),
            ctypes.byref(property_type),
            property_buffer,
            ctypes.byref(property_size),
            0,
        )
    if result != CR_SUCCESS or property_type.value != DEVPROP_TYPE_STRING:
        return None
    return ctypes.wstring_at(ctypes.cast(property_buffer, ctypes.c_void_p).value)


def _pnp_device_name(device_path):
    device_instance = _device_instance_name(device_path)
    if device_instance is None:
        return None

    device_instances = [device_instance]
    while True:
        parent = wintypes.DWORD()
        result = cfgmgr32.CM_Get_Parent(
            ctypes.byref(parent),
            device_instance,
            0,
        )
        if result != CR_SUCCESS:
            break
        device_instance = parent.value
        device_instances.append(device_instance)

    fallback_name = None
    for instance in device_instances:
        name = _read_device_property(instance, BUS_REPORTED_DESC_KEY)
        if name:
            if fallback_name is None:
                fallback_name = name
            if name.casefold() not in GENERIC_DEVICE_NAMES:
                return name

    for instance in device_instances:
        for property_key in (FRIENDLY_NAME_KEY, DEVICE_DESC_KEY):
            name = _read_device_property(instance, property_key)
            if not name:
                continue
            if fallback_name is None:
                fallback_name = name
            if name.casefold() not in GENERIC_DEVICE_NAMES:
                return name
    return fallback_name


class RawInputListener:
    def __init__(self):
        self._state_lock = threading.Lock()
        self._start_lock = threading.Lock()
        self._ready = threading.Event()
        self._window = None
        self._thread = None
        self._startup_error = None
        self._button_states = {}
        self._device_names = {}
        self._device_info = {}
        self._name_cache = {}
        self._button_down_events = queue.Queue()
        self._button_capture_enabled = False
        self._logged_errors = set()

    def start(self, timeout=5.0):
        if os.name != "nt":
            raise RawInputError("Raw Input is only available on Windows.")

        with self._start_lock:
            if self._thread is None or not self._thread.is_alive():
                self._ready.clear()
                self._startup_error = None
                self._thread = threading.Thread(
                    target=self._message_loop,
                    name="VOX-DCS Raw Input",
                    daemon=True,
                )
                self._thread.start()

        if not self._ready.wait(timeout):
            raise RawInputError("Timed out starting the Raw Input listener.")
        if self._startup_error is not None:
            raise RawInputError(
                f"Could not start Raw Input listener: {self._startup_error}"
            ) from self._startup_error

    def is_button_pressed(self, device_name, button_index):
        self.start()
        target_name = device_name.casefold()
        with self._state_lock:
            return any(
                name.casefold() == target_name
                and button_index in self._button_states.get(state_key, set())
                for state_key, name in self._device_names.items()
            )

    def clear_button_down_events(self):
        while True:
            try:
                self._button_down_events.get_nowait()
            except queue.Empty:
                return

    def start_button_capture(self):
        self.clear_button_down_events()
        with self._state_lock:
            self._button_capture_enabled = True

    def stop_button_capture(self):
        with self._state_lock:
            self._button_capture_enabled = False
        self.clear_button_down_events()

    def pop_button_down_event(self):
        self.start()
        try:
            return self._button_down_events.get_nowait()
        except queue.Empty:
            return None

    def _message_loop(self):
        registered = False
        class_name = f"VOXDCSRawInput_{os.getpid()}_{uuid.uuid4().hex}"
        instance = kernel32.GetModuleHandleW(None)

        def window_proc(hwnd, message, wparam, lparam):
            if message == WM_INPUT:
                try:
                    self._read_raw_input(wintypes.HANDLE(lparam))
                except Exception as error:
                    self._log_error(("callback",), f"Raw Input callback failed: {error}")
                return user32.DefWindowProcW(hwnd, message, wparam, lparam)
            if message == WM_INPUT_DEVICE_CHANGE and wparam == GIDC_REMOVAL:
                self._remove_device(int(lparam))
                return 0
            if message == WM_CLOSE:
                user32.DestroyWindow(hwnd)
                return 0
            if message == WM_DESTROY:
                user32.PostQuitMessage(0)
                return 0
            return user32.DefWindowProcW(hwnd, message, wparam, lparam)

        callback = WNDPROC(window_proc)
        try:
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
                "VOX-DCS Raw Input",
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
            self._window = hwnd

            flags = RIDEV_INPUTSINK | RIDEV_DEVNOTIFY
            devices = (RawInputDevice * 2)(
                RawInputDevice(0x01, 0x04, flags, hwnd),
                RawInputDevice(0x01, 0x05, flags, hwnd),
            )
            if not user32.RegisterRawInputDevices(
                devices,
                len(devices),
                ctypes.sizeof(RawInputDevice),
            ):
                raise ctypes.WinError(ctypes.get_last_error())
            registered = True
            self._ready.set()

            message = Message()
            while True:
                result = user32.GetMessageW(
                    ctypes.byref(message), None, 0, 0
                )
                if result <= 0:
                    if result < 0:
                        raise ctypes.WinError(ctypes.get_last_error())
                    break
                user32.TranslateMessage(ctypes.byref(message))
                user32.DispatchMessageW(ctypes.byref(message))
        except Exception as error:
            self._startup_error = error
            self._ready.set()
            if self._window:
                user32.DestroyWindow(self._window)
                self._window = None
        finally:
            with self._state_lock:
                self._button_states.clear()
                self._device_names.clear()
            if registered:
                devices = (RawInputDevice * 2)(
                    RawInputDevice(0x01, 0x04, RIDEV_REMOVE, None),
                    RawInputDevice(0x01, 0x05, RIDEV_REMOVE, None),
                )
                user32.RegisterRawInputDevices(
                    devices,
                    len(devices),
                    ctypes.sizeof(RawInputDevice),
                )

    def _read_raw_input(self, raw_input_handle):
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
            raise ctypes.WinError(ctypes.get_last_error())

        data = ctypes.create_string_buffer(size.value)
        result = user32.GetRawInputData(
            raw_input_handle,
            RID_INPUT,
            data,
            ctypes.byref(size),
            header_size,
        )
        if result == 0xFFFFFFFF:
            raise ctypes.WinError(ctypes.get_last_error())

        header = RawInputHeader.from_buffer_copy(data)
        if header.device_type != RIM_TYPEHID:
            return

        device_id = int(header.device)
        path = self._get_device_path(header.device)
        if not path:
            self._log_error((device_id, "path"), "Could not resolve Raw Input device path.")
            return
        device_name = self._get_device_name(path)
        payload_offset = ctypes.sizeof(RawInputHeader)
        report_size = wintypes.DWORD.from_buffer(
            data, payload_offset
        ).value
        report_count = wintypes.DWORD.from_buffer(
            data, payload_offset + ctypes.sizeof(wintypes.DWORD)
        ).value
        reports_offset = payload_offset + 2 * ctypes.sizeof(wintypes.DWORD)
        reports = data.raw[
            reports_offset : reports_offset + report_size * report_count
        ]

        for report_index in range(report_count):
            start = report_index * report_size
            report = reports[start : start + report_size]
            self._update_button_state(
                header.device,
                device_id,
                device_name,
                report[0] if report else 0,
                report,
            )

    def _get_device_path(self, device_handle):
        length = wintypes.UINT(0)
        user32.GetRawInputDeviceInfoW(
            device_handle,
            RIDI_DEVICENAME,
            None,
            ctypes.byref(length),
        )
        if not length.value:
            return None
        name = ctypes.create_unicode_buffer(length.value)
        result = user32.GetRawInputDeviceInfoW(
            device_handle,
            RIDI_DEVICENAME,
            name,
            ctypes.byref(length),
        )
        if result == 0xFFFFFFFF:
            raise ctypes.WinError(ctypes.get_last_error())
        return name.value

    def _get_device_name(self, device_path):
        name = self._name_cache.get(device_path)
        if name is not None:
            return name
        try:
            name = _pnp_device_name(device_path)
        except Exception as error:
            self._log_error(
                (device_path, "pnp"),
                f"Could not resolve PnP device name for {device_path}: {error}",
            )
            name = None
        if not name:
            self._log_info(
                (device_path, "pnp-name"),
                f"Windows did not provide a friendly name for {device_path}; "
                "using device path.",
            )
            name = device_path
        self._name_cache[device_path] = name
        return name

    def _update_button_state(
        self,
        device_handle,
        device_id,
        device_name,
        report_id,
        report,
    ):
        device_info = self._device_info.get(device_id)
        if device_info is None:
            device_info = self._load_device_info(device_handle, device_id)
            if device_info is None:
                return
            self._device_info[device_id] = device_info

        preparsed_data, button_map, data_count, _preparsed_buffer = device_info
        items = (HidpData * max(data_count, 1))()
        item_count = wintypes.ULONG(len(items))
        report_buffer = ctypes.create_string_buffer(report, len(report))
        status = hid.HidP_GetData(
            0,
            items,
            ctypes.byref(item_count),
            preparsed_data,
            report_buffer,
            len(report),
        )
        if status != HIDP_STATUS_SUCCESS:
            self._log_error(
                (device_id, report_id, "get-data"),
                f"HidP_GetData failed for {device_name}, "
                f"report {report_id} (status 0x{status & 0xFFFFFFFF:08X}).",
            )
            return

        active_indices = set()
        for item in items[: item_count.value]:
            button_spec = button_map.get(item.data_index)
            if button_spec is None or button_spec[0] not in (0, report_id):
                continue
            if item.value.on:
                active_indices.add(item.data_index)

        state_key = (device_id, report_id)
        with self._state_lock:
            previous = self._button_states.get(state_key)
            self._button_states[state_key] = active_indices
            self._device_names[state_key] = device_name
            capture_enabled = self._button_capture_enabled

        if previous is None:
            return
        if capture_enabled:
            for button_index in active_indices - previous:
                self._button_down_events.put((device_name, button_index))

    def _load_device_info(self, device_handle, device_id):
        size = wintypes.UINT(0)
        user32.GetRawInputDeviceInfoW(
            device_handle,
            RIDI_PREPARSEDDATA,
            None,
            ctypes.byref(size),
        )
        if not size.value:
            self._log_error(
                (device_id, "preparsed-data"),
                f"Could not read HID preparsed data for device {device_id}.",
            )
            return None

        preparsed_buffer = ctypes.create_string_buffer(size.value)
        result = user32.GetRawInputDeviceInfoW(
            device_handle,
            RIDI_PREPARSEDDATA,
            preparsed_buffer,
            ctypes.byref(size),
        )
        if result == 0xFFFFFFFF:
            self._log_error(
                (device_id, "preparsed-data"),
                f"Could not read HID preparsed data for device {device_id}: "
                f"{ctypes.WinError(ctypes.get_last_error())}",
            )
            return None

        preparsed_data = ctypes.cast(preparsed_buffer, ctypes.c_void_p)
        caps = HidpCaps()
        status = hid.HidP_GetCaps(preparsed_data, ctypes.byref(caps))
        if status != HIDP_STATUS_SUCCESS:
            self._log_error(
                (device_id, "caps"),
                f"HidP_GetCaps failed for device {device_id} "
                f"(status 0x{status & 0xFFFFFFFF:08X}).",
            )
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
                self._log_error(
                    (device_id, "button-caps"),
                    f"HidP_GetButtonCaps failed for device {device_id} "
                    f"(status 0x{status & 0xFFFFFFFF:08X}).",
                )
                return None

        button_map = {}
        for cap in caps_array[: caps_count.value]:
            if cap.is_range:
                usage_min = cap.data.range.usage_min
                data_index_min = cap.data.range.data_index_min
                count = cap.data.range.usage_max - usage_min + 1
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

        return (
            preparsed_data,
            button_map,
            caps.input_data_indices,
            preparsed_buffer,
        )

    def _remove_device(self, device_id):
        with self._state_lock:
            state_keys = [
                key for key in self._button_states if key[0] == device_id
            ]
            for key in state_keys:
                self._button_states.pop(key, None)
                self._device_names.pop(key, None)
        self._device_info.pop(device_id, None)

    def _log_error(self, key, message):
        if key in self._logged_errors:
            return
        self._logged_errors.add(key)
        print(f"[RAW INPUT ERROR] {message}")

    def _log_info(self, key, message):
        if key in self._logged_errors:
            return
        self._logged_errors.add(key)
        print(f"[RAW INPUT] {message}")


_listener = None
_listener_lock = threading.Lock()


def get_raw_input_listener():
    global _listener
    with _listener_lock:
        if _listener is None:
            _listener = RawInputListener()
        return _listener
