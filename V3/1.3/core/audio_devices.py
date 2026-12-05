import ctypes
import sys
import uuid
from ctypes import wintypes


_CLSCTX_ALL = 0x17
_COINIT_APARTMENTTHREADED = 0x2
_DEVICE_STATE_ACTIVE = 0x1
_E_DATA_FLOW_CAPTURE = 1
_PKEY_DEVICE_FRIENDLY_NAME = (
    "A45C254E-DF1C-4EFD-8020-67D146A850E0",
    14,
)


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", wintypes.DWORD),
        ("Data2", wintypes.WORD),
        ("Data3", wintypes.WORD),
        ("Data4", ctypes.c_ubyte * 8),
    ]

    @classmethod
    def from_string(cls, value):
        return cls.from_buffer_copy(uuid.UUID(value).bytes_le)


class _PROPERTYKEY(ctypes.Structure):
    _fields_ = [("fmtid", _GUID), ("pid", wintypes.DWORD)]


class _PROPVARIANT_VALUE(ctypes.Union):
    _fields_ = [("pwszVal", ctypes.c_wchar_p), ("pointer", ctypes.c_void_p)]


class _PROPVARIANT(ctypes.Structure):
    _fields_ = [
        ("vt", wintypes.USHORT),
        ("wReserved1", wintypes.USHORT),
        ("wReserved2", wintypes.USHORT),
        ("wReserved3", wintypes.USHORT),
        ("value", _PROPVARIANT_VALUE),
    ]


def _com_method(interface, index, restype, *argtypes):
    vtable = ctypes.cast(
        interface,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)),
    ).contents
    prototype = ctypes.WINFUNCTYPE(
        restype,
        ctypes.c_void_p,
        *argtypes,
    )
    return prototype(vtable[index])


def _check_hresult(result, operation):
    if result < 0:
        raise OSError(f"{operation} failed with HRESULT 0x{result & 0xFFFFFFFF:08X}")


def _release(interface):
    if interface:
        _com_method(interface, 2, wintypes.ULONG)(interface)


def _get_friendly_name(device, prop_variant_clear):
    property_store = ctypes.c_void_p()
    result = _com_method(
        device,
        4,
        ctypes.c_long,
        wintypes.DWORD,
        ctypes.POINTER(ctypes.c_void_p),
    )(device, 0, ctypes.byref(property_store))
    _check_hresult(result, "IMMDevice.OpenPropertyStore")

    variant = _PROPVARIANT()
    try:
        key = _PROPERTYKEY(
            _GUID.from_string(_PKEY_DEVICE_FRIENDLY_NAME[0]),
            _PKEY_DEVICE_FRIENDLY_NAME[1],
        )
        result = _com_method(
            property_store,
            5,
            ctypes.c_long,
            ctypes.POINTER(_PROPERTYKEY),
            ctypes.POINTER(_PROPVARIANT),
        )(
            property_store,
            ctypes.byref(key),
            ctypes.byref(variant),
        )
        _check_hresult(result, "IPropertyStore.GetValue")
        if variant.vt != 31 or not variant.value.pwszVal:
            raise OSError("Audio endpoint has no friendly-name property.")
        return variant.value.pwszVal
    finally:
        prop_variant_clear(ctypes.byref(variant))
        _release(property_store)


def get_active_input_device_names():
    """Return Windows Core Audio's active capture endpoint friendly names."""
    if sys.platform != "win32":
        raise OSError("Active microphone enumeration requires Windows Core Audio.")

    ole32 = ctypes.OleDLL("ole32")
    ole32.CoInitializeEx.argtypes = [ctypes.c_void_p, wintypes.DWORD]
    ole32.CoInitializeEx.restype = ctypes.c_long
    ole32.CoCreateInstance.argtypes = [
        ctypes.POINTER(_GUID),
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(_GUID),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    ole32.CoCreateInstance.restype = ctypes.c_long
    ole32.CoTaskMemFree.argtypes = [ctypes.c_void_p]
    ole32.PropVariantClear.argtypes = [ctypes.POINTER(_PROPVARIANT)]
    ole32.PropVariantClear.restype = ctypes.c_long

    initialized = ole32.CoInitializeEx(None, _COINIT_APARTMENTTHREADED)
    if initialized < 0 and initialized != -2147417850:
        _check_hresult(initialized, "CoInitializeEx")
    should_uninitialize = initialized in (0, 1)

    enumerator = ctypes.c_void_p()
    collection = ctypes.c_void_p()
    names = []
    try:
        clsid = _GUID.from_string("BCDE0395-E52F-467C-8E3D-C4579291692E")
        iid = _GUID.from_string("A95664D2-9614-4F35-A746-DE8DB63617E6")
        result = ole32.CoCreateInstance(
            ctypes.byref(clsid),
            None,
            _CLSCTX_ALL,
            ctypes.byref(iid),
            ctypes.byref(enumerator),
        )
        _check_hresult(result, "CoCreateInstance(MMDeviceEnumerator)")

        result = _com_method(
            enumerator,
            3,
            ctypes.c_long,
            ctypes.c_int,
            wintypes.DWORD,
            ctypes.POINTER(ctypes.c_void_p),
        )(
            enumerator,
            _E_DATA_FLOW_CAPTURE,
            _DEVICE_STATE_ACTIVE,
            ctypes.byref(collection),
        )
        _check_hresult(result, "IMMDeviceEnumerator.EnumAudioEndpoints")

        count = wintypes.UINT()
        result = _com_method(
            collection,
            3,
            ctypes.c_long,
            ctypes.POINTER(wintypes.UINT),
        )(collection, ctypes.byref(count))
        _check_hresult(result, "IMMDeviceCollection.GetCount")

        for index in range(count.value):
            device = ctypes.c_void_p()
            result = _com_method(
                collection,
                4,
                ctypes.c_long,
                wintypes.UINT,
                ctypes.POINTER(ctypes.c_void_p),
            )(collection, index, ctypes.byref(device))
            _check_hresult(result, "IMMDeviceCollection.Item")
            try:
                names.append(_get_friendly_name(device, ole32.PropVariantClear))
            finally:
                _release(device)
    finally:
        _release(collection)
        _release(enumerator)
        if should_uninitialize:
            ole32.CoUninitialize()

    return names


def filter_active_input_devices(devices, active_names, host_apis=None):
    """Keep one non-WASAPI PortAudio input per active Core Audio endpoint."""
    active_names = {name.casefold() for name in active_names}
    host_api_names = [
        host_api.get("name", "").casefold()
        for host_api in (host_apis or [])
    ]
    active_devices = {}
    for index, device in enumerate(devices):
        name = device["name"]
        normalized_name = name.casefold()
        if (
            device["max_input_channels"] < 1
            or normalized_name not in active_names
        ):
            continue
        host_api_index = device.get("hostapi")
        host_api_name = (
            host_api_names[host_api_index]
            if isinstance(host_api_index, int)
            and 0 <= host_api_index < len(host_api_names)
            else ""
        )
        if "wasapi" in host_api_name:
            continue
        priority = (
            0 if "directsound" in host_api_name
            else 1 if "mme" in host_api_name
            else 2 if "wdm-ks" in host_api_name
            else 3
        )
        existing = active_devices.get(normalized_name)
        if existing is None or priority < existing[0]:
            active_devices[normalized_name] = (priority, index, device)
    return [
        (index, device)
        for _priority, index, device in active_devices.values()
    ]


def get_input_device_identity(device, host_apis):
    host_api_index = device.get("hostapi")
    if (
        not isinstance(host_api_index, int)
        or host_api_index < 0
        or host_api_index >= len(host_apis)
    ):
        return device["name"], ""
    return device["name"], host_apis[host_api_index].get("name", "")


def resolve_input_device_index(devices, host_apis, name, host_api_name):
    aliases = get_input_device_aliases(
        devices,
        host_apis,
        name,
        host_api_name,
    )
    return aliases[0][0] if aliases else None


def get_input_device_aliases(devices, host_apis, name, preferred_host_api):
    if not name:
        return []

    normalized_name = name.casefold()
    preferred_api = (preferred_host_api or "").casefold()
    api_priority = ("directsound", "mme", "wdm-ks")
    aliases = []
    for index, device in enumerate(devices):
        if device.get("max_input_channels", 0) < 1:
            continue
        device_name, host_api_name = get_input_device_identity(
            device,
            host_apis,
        )
        if device_name.casefold() != normalized_name:
            continue
        normalized_host_api = host_api_name.casefold()
        if "wasapi" in normalized_host_api:
            continue
        if normalized_host_api == preferred_api:
            priority = -1
        else:
            priority = next(
                (
                    order
                    for order, api in enumerate(api_priority)
                    if api in normalized_host_api
                ),
                len(api_priority),
            )
        aliases.append((priority, index, device, host_api_name))
    aliases.sort(key=lambda alias: alias[0])
    return [
        (index, device, host_api_name)
        for _priority, index, device, host_api_name in aliases
    ]


def resolve_active_input_device(active_devices, host_apis, name, host_api_name):
    if not name or not host_api_name:
        return None

    normalized_name = name.casefold()
    normalized_host_api = host_api_name.casefold()
    name_match = None
    for index, device in active_devices:
        device_name, device_host_api = get_input_device_identity(
            device,
            host_apis,
        )
        if device_name.casefold() != normalized_name:
            continue
        if device_host_api.casefold() == normalized_host_api:
            return index
        if name_match is None:
            name_match = index
    return name_match
