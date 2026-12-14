from datetime import datetime
import os
from pathlib import Path
import re
import sys
import time

import numpy as np

from PySide6.QtCore import QEvent, Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QAbstractItemView,
    QApplication,
    QPlainTextEdit,
    QPushButton,
    QComboBox,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from tabs.line_geometry import LRP_SALS_DEFAULT_NAME, LineGeometrySelector, default_center_text
from tabs.ui_style import (
    BLOCK_SPACING,
    FILE_BROWSER_WIDTH,
    GROUP_BOX_MARGINS,
    GROUP_BOX_STYLE,
    PAGE_MARGINS,
    FlexibleDoubleSpinBox,
    emoji_icon,
    make_matplotlib_toolbar_block,
    set_matplotlib_toolbar_enabled,
    set_widget_enabled_with_opacity,
    style_matplotlib_toolbar_button,
)

QDoubleSpinBox = FlexibleDoubleSpinBox


class SMC100Device:
    DEFAULT_PORT = "" if sys.platform.startswith("win") else "/dev/cu.usbserial-130"
    BAUDRATE = 57600
    USB_SERIAL_IDS = ((0x067B, 0x2303), (0x0403, 0x6001))
    ARDUINO_VIDS = (0x2341, 0x2A03)
    SMC_NAME_KEYWORD_GROUPS = (
        ("prolific", "pl2303"),
        ("usb-to-serial", "usb serial", "usb-serial", "serial comm port"),
        ("ft232", "ftdi"),
    )
    STATUS_LABELS = {
        "0A": "not referenced after reset",
        "0B": "not referenced after homing",
        "0C": "not referenced after configuration",
        "0D": "not referenced after disable",
        "0E": "not referenced after ready",
        "0F": "not referenced after moving",
        "10": "configuration",
        "11": "homing",
        "14": "configuration",
        "1E": "homing",
        "28": "moving",
        "32": "ready after homing",
        "33": "ready after moving",
        "34": "ready after disable",
        "3C": "disabled after ready",
        "3D": "disabled after moving",
    }

    def __init__(self, port=None):
        self.port = port or self.detect_port()
        self.ser = None

    @staticmethod
    def available_port_descriptions():
        try:
            from serial.tools import list_ports
        except ImportError:
            return []

        descriptions = []
        for port in list_ports.comports():
            vid_pid = ""
            if port.vid is not None and port.pid is not None:
                vid_pid = f" VID:PID={port.vid:04X}:{port.pid:04X}"
            descriptions.append(f"{port.device} ({port.description}{vid_pid})")
        return descriptions

    @staticmethod
    def port_search_text(port):
        return f"{port.device} {port.name} {port.description} {port.hwid} {port.manufacturer}".lower()

    @staticmethod
    def is_arduino_port(port):
        text = SMC100Device.port_search_text(port)
        return port.vid in SMC100Device.ARDUINO_VIDS or "arduino" in text or "usbmodem" in text

    @staticmethod
    def detect_port():
        try:
            from serial.tools import list_ports
        except ImportError:
            list_ports = None

        if list_ports is not None:
            ports = list(list_ports.comports())
            for port in ports:
                if (port.vid, port.pid) in SMC100Device.USB_SERIAL_IDS and not SMC100Device.is_arduino_port(port):
                    return port.device

            for keyword_group in SMC100Device.SMC_NAME_KEYWORD_GROUPS:
                smc_ports = []
                for port in ports:
                    if SMC100Device.is_arduino_port(port):
                        continue
                    text = SMC100Device.port_search_text(port)
                    if any(keyword in text for keyword in keyword_group):
                        smc_ports.append(port.device)
                if smc_ports:
                    return sorted(smc_ports)[0]

        if not sys.platform.startswith("win"):
            usbserial_ports = sorted(str(path) for path in Path("/dev").glob("cu.usbserial-*"))
            if usbserial_ports:
                return usbserial_ports[0]
        return SMC100Device.DEFAULT_PORT

    def connect(self, port=None):
        try:
            import serial
        except ImportError:
            raise RuntimeError("pyserial is missing. Install the 'pyserial' dependency.") from exc

        requested_port = port or self.port or self.detect_port()
        if (
            requested_port == self.DEFAULT_PORT
            and requested_port.startswith("/dev/")
            and not Path(requested_port).exists()
        ):
            requested_port = self.detect_port()
        if not requested_port:
            available_ports = self.available_port_descriptions()
            suffix = ""
            if available_ports:
                suffix = " Available serial ports: " + "; ".join(available_ports)
            raise RuntimeError(
                "No SMC100 serial port detected. Select the SMC100 COM port manually "
                "or check the USB-RS232 driver." + suffix
            )
        self.port = requested_port
        self.ser = serial.Serial(
            self.port,
            self.BAUDRATE,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            timeout=1,
        )
        self.ser.reset_input_buffer()
        self.ser.reset_output_buffer()
        status = self.get_status()
        if not status:
            self.close()
            raise RuntimeError(
                f"No SMC100 reply on {self.port}. The USB serial adapter is detected, "
                "but the controller is not answering. Check RS-232 level/pinout, cable, "
                "power, and SMC100 serial connector."
            )

    def close(self):
        if self.ser is not None and self.ser.is_open:
            self.ser.close()

    def send(self, command):
        if self.ser is None or not self.ser.is_open:
            raise RuntimeError("SMC100 is not connected")

        self.ser.write((command + "\r\n").encode("ascii"))
        self.ser.flush()
        time.sleep(0.15)
        return self.ser.read_all().decode(errors="replace").strip()

    def get_position(self):
        return self.send("1TP?").replace("1TP", "").strip()

    def get_error(self):
        return self.send("1TE?")

    def get_status(self):
        return self.send("1TS?")

    def initialize(self):
        return self.send("1OR")

    def stop(self):
        return self.send("1ST")

    def move_absolute(self, position):
        return self.send(f"1PA{position}")

    def move_relative(self, distance):
        return self.send(f"1PR{distance}")

    def set_velocity(self, velocity):
        return self.send(f"1VA{velocity}")

    def set_origin(self):
        return self.send("1DH")


class ArduinoPositionDevice:
    DEFAULT_BAUDRATE = 57600
    DEFAULT_PORT = "COM1" if sys.platform.startswith("win") else "/dev/cu.usbmodem"

    def __init__(self, port=None):
        self.port = port or self.detect_port()
        self.ser = None

    @staticmethod
    def detect_port():
        try:
            from serial.tools import list_ports
        except ImportError:
            return ArduinoPositionDevice.DEFAULT_PORT

        for port in list_ports.comports():
            if port.vid == 0x2341:
                return port.device
            text = f"{port.device} {port.description} {port.hwid}".lower()
            if "arduino" in text or "uno wifi r4" in text or "usbmodem" in port.device.lower():
                return port.device
        return ArduinoPositionDevice.DEFAULT_PORT

    def connect(self, port=None):
        try:
            import serial
        except ImportError:
            raise RuntimeError("pyserial is missing. Install the 'pyserial' dependency.") from exc

        self.port = port or self.port or self.detect_port()
        self.ser = serial.Serial(self.port, self.DEFAULT_BAUDRATE, timeout=1, write_timeout=1)
        time.sleep(2.0)
        self.ser.reset_input_buffer()
        self.ser.reset_output_buffer()

    def close(self):
        if self.ser is not None and self.ser.is_open:
            self.ser.close()

    def send(self, command):
        if self.ser is None or not self.ser.is_open:
            raise RuntimeError("Arduino is not connected")

        self.ser.write((command + "\r\n").encode("ascii"))
        self.ser.flush()
        time.sleep(0.05)
        return self.ser.read_all().decode(errors="replace").strip()

    def get_position(self):
        reply = self.send("1TP")
        matches = re.findall(r"[-+]?(?:\d+(?:[.,]\d*)?|[.,]\d+)(?:[eE][-+]?\d+)?", reply)
        if matches:
            return matches[-1].replace(",", ".")
        return reply.replace("1TP", "").strip()

    def get_error(self):
        return self.send("1TS")

    def get_version(self):
        return self.send("1VE")

    def stop(self):
        return self.send("1ST")

    def move_absolute(self, position):
        return self.send(f"1PA {position}") or "sent"

    def move_relative(self, distance):
        return self.send(f"1PR {distance}") or "sent"

    def set_velocity(self, velocity):
        return self.send(f"1VA {velocity}") or "sent"

    def set_origin(self):
        return self.send("1OR") or "sent"


class VimbaCameraConnectionThread(QThread):
    progress = Signal(str)
    connected = Signal(object, object, str)
    failed = Signal(str)

    def __init__(self, identifiers, camera_id, path_configuration=None, parent=None):
        super().__init__(parent)
        self.identifiers = identifiers
        self.camera_id = camera_id
        self.path_configuration = path_configuration or []

    def run(self):
        vmb = None
        camera = None
        try:
            self.progress.emit("Loading VmbPy camera runtime...")
            self.prepare_platform_vmbpy()
            from vmbpy import VmbSystem

            self.progress.emit("Starting Vimba system...")
            vmb = VmbSystem.get_instance()
            if self.path_configuration:
                self.progress.emit(f"Using Vimba path configuration: {os.pathsep.join(self.path_configuration)}")
                vmb.set_path_configuration(*self.path_configuration)
            vmb.__enter__()

            self.progress.emit(f"Trying direct Vimba camera lookup: {', '.join(self.identifiers)}")
            camera = self.direct_camera(vmb)
            if camera is None:
                self.progress.emit("Discovering Vimba cameras...")
                cameras = self.discover_cameras(vmb)
                if not cameras:
                    cameras = self.poll_discover_cameras(vmb)
                if cameras:
                    self.progress.emit(f"Found {len(cameras)} Vimba camera(s). Selecting camera...")
                    camera = self.select_camera(cameras)
            if camera is None:
                diagnostic = self.vimba_runtime_diagnostic(vmb)
                raise RuntimeError(f"No Vimba camera detected by VmbPy.{diagnostic}")

            self.progress.emit("Opening Vimba camera...")
            camera.__enter__()
            self.connected.emit(vmb, camera, self.camera_label(camera))
        except ImportError:
            self.failed.emit(
                "VmbPy is missing. Reinstall or update LRPhoton with the bundled camera support."
            )
        except Exception as exc:
            diagnostic = self.vmbpy_diagnostic()
            if camera is not None:
                try:
                    camera.__exit__(None, None, None)
                except Exception:
                    pass
            if vmb is not None:
                try:
                    vmb.__exit__(None, None, None)
                except Exception:
                    pass
            self.failed.emit(f"{exc}{diagnostic}")

    def prepare_platform_vmbpy(self):
        """Prefer a platform-specific bundled VmbPy when LRPhoton ships one.

        This lets the Windows build use a Windows-compatible VmbPy without changing
        the macOS Python environment. If no bundled package exists, Python keeps
        using the normally installed vmbpy.
        """
        platform_folder = None
        if sys.platform.startswith("win"):
            platform_folder = "windows"
        elif sys.platform == "darwin":
            platform_folder = "macos"
        elif sys.platform.startswith("linux"):
            platform_folder = "linux"

        if not platform_folder:
            return

        candidates = [
            VimbaSALSWidget.APP_ROOT / "assets" / "vmbpy" / platform_folder,
            VimbaSALSWidget.APP_ROOT / "assets" / "camera" / "vmbpy" / platform_folder,
        ]
        for path in candidates:
            if path.exists():
                path_text = str(path.resolve())
                if path_text not in sys.path:
                    sys.path.insert(0, path_text)
                self.progress.emit(f"Using platform VmbPy folder: {path_text}")
                return

    def vmbpy_diagnostic(self):
        try:
            import vmbpy
        except Exception as exc:
            return f" Could not inspect VmbPy: {exc}."

        parts = []
        version = getattr(vmbpy, "__version__", "unknown")
        parts.append(f"VmbPy version={version}")
        package_file = getattr(vmbpy, "__file__", "")
        if package_file:
            parts.append(f"VmbPy path={package_file}")
        return " " + "; ".join(parts) + "."

    def direct_camera(self, vmb):
        for identifier in self.identifiers:
            try:
                return vmb.get_camera_by_id(identifier)
            except Exception:
                pass
        return None

    def discover_cameras(self, vmb):
        try:
            return list(vmb.get_all_cameras())
        except Exception:
            return []

    def poll_discover_cameras(self, vmb, attempts=12, delay_s=0.5):
        for attempt in range(1, attempts + 1):
            self.progress.emit(f"Waiting for GigE camera discovery... {attempt}/{attempts}")
            time.sleep(delay_s)
            camera = self.direct_camera(vmb)
            if camera is not None:
                return [camera]
            cameras = self.discover_cameras(vmb)
            if cameras:
                return cameras
        return []

    def select_camera(self, cameras):
        for camera in cameras:
            if camera.get_id() == self.camera_id:
                return camera
            text = f"{camera.get_id()} {getattr(camera, 'get_name', lambda: '')()}".lower()
            if "g419" in text or "mako" in text:
                return camera
        return cameras[0]

    def camera_label(self, camera):
        try:
            return camera.get_id()
        except Exception:
            return "Vimba camera"

    def vimba_runtime_diagnostic(self, vmb):
        details = []
        try:
            layers = list(vmb.get_all_transport_layers())
        except Exception:
            layers = []
        if layers:
            layer_names = []
            for layer in layers:
                layer_id = self.safe_vimba_text(layer, "get_id") or self.safe_vimba_text(layer, "get_name")
                if layer_id:
                    layer_names.append(str(layer_id))
            if layer_names:
                details.append(" Transport layers loaded: " + ", ".join(layer_names) + ".")
        gentl_path = os.environ.get("GENICAM_GENTL64_PATH", "")
        if gentl_path:
            details.append(f" GENICAM_GENTL64_PATH={gentl_path}.")
        return "".join(details)

    def safe_vimba_text(self, obj, method_name):
        try:
            return getattr(obj, method_name)()
        except Exception:
            return ""


class SALSPreviewToolbar(NavigationToolbar):
    def __init__(self, canvas, parent):
        super().__init__(canvas, parent)
        self.sals_widget = parent

    def home(self, *args):
        self.sals_widget.reset_preview_zoom()
        self.push_current()
        self.set_history_buttons()

    def release_pan(self, event):
        super().release_pan(event)
        self.sals_widget.sync_preview_limits_from_axes()

    def release_zoom(self, event):
        super().release_zoom(event)
        self.sals_widget.sync_preview_limits_from_axes()

    def back(self, *args):
        super().back(*args)
        self.sals_widget.sync_preview_limits_from_axes()

    def forward(self, *args):
        super().forward(*args)
        self.sals_widget.sync_preview_limits_from_axes()


class VimbaSALSWidget(QWidget):
    back_requested = Signal()
    FIELD_HEIGHT = 22
    FIELD_SPACING = 6
    POSITION_CONTROL_FIELD_HEIGHT = 30
    INNER_GROUP_MARGINS = (8, 10, 8, 8)
    CAMERA_SPIN_WIDTH = 70
    CAMERA_LABEL_WIDTH = 112
    CAMERA_SHORT_LABEL_WIDTH = 58
    CAMERA_OFFSET_LABEL_WIDTH = 66
    SALS_LABEL_WIDTH = 100
    APP_ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
    CAMERA_ID = "DEV_000F315BB2BF"
    CAMERA_MODEL = "Mako G-419B"
    DEFAULT_ROI_WIDTH = 796
    DEFAULT_ROI_HEIGHT = 796
    DEFAULT_PIXEL_FORMAT = "Mono12Packed"
    DEFAULT_OFFSET_X = 626
    DEFAULT_OFFSET_Y = 626
    DEFAULT_EXPOSURE_US = "100"
    DEFAULT_GAIN = "0"
    DEFAULT_PREVIEW_FPS = 26
    DEFAULT_ACQUISITION_FRAME_RATE = 26.36992
    DEFAULT_REVERSE_Y = False
    DEFAULT_CAMERA_IP = "169.254.242.220"
    DEFAULT_DISTANCE_M = "0,00483"
    DEFAULT_PIXEL_SIZE_M = "5,5e-6"
    DEFAULT_WAVELENGTH_M = "632,8e-9"
    PREVIEW_FALLBACK_PERCENTILES = (1.0, 99.0)
    VIMBA_RAINBOW_CMAP = LinearSegmentedColormap.from_list(
        "vimbamatlab_rainbow",
        (
            "#0000a8",
            "#004cff",
            "#00d8ff",
            "#00e070",
            "#ffff00",
            "#ff8000",
            "#ff0000",
        ),
        N=256,
    )
    VIMBA_SETTINGS_PATH = APP_ROOT / "assets" / "camera" / "settingsvimba.xml"
    DEFAULT_CAMERA_FEATURES = (
        ("Acquisition", "AcquisitionMode", "Continuous"),
        ("Acquisition", "AcquisitionFrameCount", 1),
        ("Acquisition", "AcquisitionFrameRate", DEFAULT_ACQUISITION_FRAME_RATE),
        ("Acquisition", "RecorderPreEventCount", 0),
        ("Acquisition / Trigger", "TriggerActivation", "RisingEdge"),
        ("Acquisition / Trigger", "TriggerDelayAbs", 0.0),
        ("Acquisition / Trigger", "TriggerMode", "On"),
        ("Acquisition / Trigger", "TriggerOverlap", "Off"),
        ("Acquisition / Trigger", "TriggerSelector", "FrameStart"),
        ("Acquisition / Trigger", "TriggerSource", "Freerun"),
        ("GigE", "BandwidthControlMode", "StreamBytesPerSecond"),
        ("GigE", "ChunkModeActive", False),
        ("GigE / GVCP", "GVCPCmdRetries", 5),
        ("GigE / GVCP", "GVCPCmdTimeout", 250),
        ("GigE / GVCP", "GevHeartbeatInterval", 1450),
        ("GigE / GVCP", "GevHeartbeatTimeout", 3000),
        ("GigE", "GevSCPSPacketSize", 8999),
        ("GigE", "StreamBytesPerSecond", 115000000),
        ("GigE", "StreamFrameRateConstrain", True),
        ("GigE / StreamHold", "StreamHoldEnable", "Off"),
        ("Controls / BlackLevel", "BlackLevel", 4.0),
        ("Controls / BlackLevel", "BlackLevelSelector", "All"),
        ("Controls / DSPSubregion", "DSPSubregionBottom", 796),
        ("Controls / DSPSubregion", "DSPSubregionLeft", 0),
        ("Controls / DSPSubregion", "DSPSubregionRight", 796),
        ("Controls / DSPSubregion", "DSPSubregionTop", 0),
        ("Controls", "DefectMaskEnable", True),
        ("Controls / Exposure", "ExposureAuto", "Off"),
        ("Controls / Exposure", "ExposureAutoAdjustTol", 5),
        ("Controls / Exposure", "ExposureAutoAlg", "Mean"),
        ("Controls / Exposure", "ExposureAutoMax", 500000),
        ("Controls / Exposure", "ExposureAutoMin", 60),
        ("Controls / Exposure", "ExposureAutoOutliers", 0),
        ("Controls / Exposure", "ExposureAutoRate", 100),
        ("Controls / Exposure", "ExposureAutoTarget", 50),
        ("Controls / Exposure", "ExposureMode", "Timed"),
        ("Controls / Exposure", "ExposureTimePWL1", 15000.0),
        ("Controls / Exposure", "ExposureTimePWL2", 15000.0),
        ("Controls / Exposure", "ThresholdPWL1", 63),
        ("Controls / Exposure", "ThresholdPWL2", 63),
        ("Controls / Gain", "GainAuto", "Off"),
        ("Controls / Gain", "GainAutoAdjustTol", 5),
        ("Controls / Gain", "GainAutoMax", 26.0),
        ("Controls / Gain", "GainAutoMin", 0.0),
        ("Controls / Gain", "GainAutoOutliers", 0),
        ("Controls / Gain", "GainAutoRate", 100),
        ("Controls / Gain", "GainAutoTarget", 50),
        ("Controls / Gain", "GainSelector", "All"),
        ("Controls", "Gamma", 1.0),
        ("Controls / LUT", "LUTEnable", False),
        ("Controls / LUT", "LUTIndex", 0),
        ("Controls / LUT", "LUTMode", "Luminance"),
        ("Controls / LUT", "LUTSelector", "LUT1"),
        ("Controls / LUT", "LUTValue", 4095),
        ("ImageMode", "DecimationHorizontal", 1),
        ("ImageMode", "DecimationVertical", 1),
        ("ImageMode", "ReverseX", False),
        ("ImageMode", "ReverseY", DEFAULT_REVERSE_Y),
        ("EventControl / EventData", "EventNotification", "Off"),
        ("EventControl / EventData", "EventSelector", "AcquisitionStart"),
        ("EventControl / EventData", "EventsEnable1", 0),
        ("Stream / Settings", "GVSPBurstSize", 1),
        ("Stream / Settings", "GVSPDriver", "Socket"),
        ("Stream / Settings", "GVSPHostReceiveBufferSize", 67108864),
        ("Stream / Settings", "GVSPHostReceiveBuffers", 512),
        ("Stream / Settings", "GVSPMaxLookBack", 30),
        ("Stream / Settings", "GVSPMaxRequests", 1),
        ("Stream / Settings", "GVSPMaxWaitSize", 100),
        ("Stream / Settings", "GVSPMissingSize", 256),
        ("Stream / Settings", "GVSPPacketSize", 1500),
        ("Stream / Settings", "GVSPProtocol", "UDP"),
        ("Stream / Settings", "GVSPTiltingSize", 100),
        ("Stream / Settings", "GVSPTimeout", 70),
        ("Stream / Multicast", "MulticastEnable", False),
        ("BufferHandlingControl", "StreamAnnouncedBufferCount", 7),
        ("BufferHandlingControl", "StreamBufferHandlingMode", "Default"),
        ("IO / Strobe", "StrobeDelay", 0),
        ("IO / Strobe", "StrobeDuration", 0),
        ("IO / Strobe", "StrobeDurationMode", "Source"),
        ("IO / Strobe", "StrobeSource", "FrameTrigger"),
        ("IO / SyncIn", "SyncInGlitchFilter", 0),
        ("IO / SyncIn", "SyncInSelector", "SyncIn1"),
        ("IO / SyncOut", "SyncOutPolarity", "Normal"),
        ("IO / SyncOut", "SyncOutSelector", "SyncOut1"),
        ("IO / SyncOut", "SyncOutSource", "Exposing"),
    )
    WINDOWS_CAMERA_FEATURE_OVERRIDES = {
        "GevSCPSPacketSize": 1500,
        "StreamBytesPerSecond": 60000000,
        "GVSPMaxRequests": 8,
        "GVSPTimeout": 200,
        "StreamAnnouncedBufferCount": 16,
    }
    CAMERA_SETTING_ALIASES = {
        "AcquisitionFrameRate": ("AcquisitionFrameRate", "AcquisitionFrameRateAbs"),
        "ExposureTime": ("ExposureTime", "ExposureTimeAbs"),
    }
    def __init__(self):
        super().__init__()
        self.vmb = None
        self.camera = None
        self.camera_connect_thread = None
        self.camera_connect_timed_out = False
        self.camera_connect_timeout_timer = QTimer(self)
        self.camera_connect_timeout_timer.setSingleShot(True)
        self.camera_connect_timeout_timer.timeout.connect(self.handle_camera_connect_timeout)
        self.current_frame = None
        self.frame_index = 0
        self.output_folder = Path.home() / "LRPhoton_SALS"
        self.current_geometry_name = LRP_SALS_DEFAULT_NAME
        self.is_closing = False
        self.is_grabbing_frame = False
        self.preview_xlim = None
        self.preview_ylim = None
        self.preview_hover_pixel = None
        self.preview_contrast_initialized = False
        self.preview_intensity_min = 0.0
        self.preview_intensity_max = 255.0
        self.preview_center_artists = []
        self.colorbar = None
        self.incomplete_frame_count = 0
        self.last_frame_status = ""
        self.is_recording_frames = False
        self.recording_started_at = None
        self.consecutive_frame_timeouts = 0
        self.consecutive_frame_internal_faults = 0
        self.live_active = False
        self.recording_frame_count = 0
        self.recording_output_folder = None
        self.smc = SMC100Device()
        self.arduino = ArduinoPositionDevice()
        self.smc_connected = False
        self.smc_origin_position = None

        self.live_timer = QTimer(self)
        self.live_timer.timeout.connect(self.grab_live_frame)
        self.record_timer = QTimer(self)
        self.record_timer.timeout.connect(self.record_current_frame)
        self.record_title_timer = QTimer(self)
        self.record_title_timer.timeout.connect(self.update_recording_title)
        self.smc_timer = QTimer(self)
        self.smc_timer.timeout.connect(self.refresh_smc_position)

        app = QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self.shutdown_camera)

        self.build_ui()
        self.update_connection_state(False)

    def build_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(*PAGE_MARGINS)
        main_layout.setSpacing(BLOCK_SPACING)

        body_layout = QHBoxLayout()
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(BLOCK_SPACING)
        main_layout.addLayout(body_layout, 1)

        controls_box = QGroupBox("SALS acquisition")
        controls_box.setAttribute(Qt.WA_LayoutUsesWidgetRect)
        controls_box.setStyleSheet(GROUP_BOX_STYLE)
        controls_box.setFixedWidth(FILE_BROWSER_WIDTH)
        controls_layout = QVBoxLayout(controls_box)
        controls_layout.setContentsMargins(*GROUP_BOX_MARGINS)
        controls_layout.setSpacing(self.FIELD_SPACING)
        body_layout.addWidget(controls_box, 0)

        self.connect_button = QPushButton("Connect camera")
        self.connect_button.setFixedHeight(self.FIELD_HEIGHT)
        self.connect_button.clicked.connect(self.connect_camera)
        controls_layout.addWidget(self.connect_button)

        live_buttons_layout = QHBoxLayout()
        live_buttons_layout.setContentsMargins(0, 0, 0, 0)
        live_buttons_layout.setSpacing(self.FIELD_SPACING)
        self.start_button = QPushButton("Start live")
        self.start_button.setFixedHeight(self.FIELD_HEIGHT)
        self.start_button.clicked.connect(self.start_live)
        live_buttons_layout.addWidget(self.start_button)

        self.stop_button = QPushButton("Stop live")
        self.stop_button.setFixedHeight(self.FIELD_HEIGHT)
        self.stop_button.clicked.connect(self.stop_live)
        live_buttons_layout.addWidget(self.stop_button)
        controls_layout.addLayout(live_buttons_layout)

        self.exposure_edit = QLineEdit(self.DEFAULT_EXPOSURE_US)
        self.exposure_edit.setToolTip("Vimba ExposureTime in microseconds when available.")
        self.gain_edit = QLineEdit(self.DEFAULT_GAIN)
        self.gain_edit.setPlaceholderText("auto/unchanged")
        self.width_spinbox = QSpinBox()
        self.width_spinbox.setRange(1, 10000)
        self.width_spinbox.setValue(self.DEFAULT_ROI_WIDTH)
        self.height_spinbox = QSpinBox()
        self.height_spinbox.setRange(1, 10000)
        self.height_spinbox.setValue(self.DEFAULT_ROI_HEIGHT)
        self.offset_x_spinbox = QSpinBox()
        self.offset_x_spinbox.setRange(0, 10000)
        self.offset_x_spinbox.setValue(self.DEFAULT_OFFSET_X)
        self.offset_y_spinbox = QSpinBox()
        self.offset_y_spinbox.setRange(0, 10000)
        self.offset_y_spinbox.setValue(self.DEFAULT_OFFSET_Y)
        self.pixel_format_combo = QComboBox()
        self.pixel_format_combo.setEditable(True)
        self.pixel_format_combo.setMaxVisibleItems(3)
        self.pixel_format_combo.addItems([
            "Mono12Packed",
            "Mono12",
            "Mono12p",
            "Mono16",
            "Mono8",
        ])
        self.pixel_format_combo.setCurrentText(self.DEFAULT_PIXEL_FORMAT)
        self.pixel_format_combo.setToolTip("Camera PixelFormat. Packed formats are converted internally for display.")
        self.pixel_format_combo.view().setStyleSheet("""
            QListView {
                background: #ffffff;
                border: 1px solid #d7d7d7;
            }
            QListView::item {
                min-height: 22px;
                padding: 1px 8px;
            }
        """)
        self.fps_spinbox = QSpinBox()
        self.fps_spinbox.setRange(1, 60)
        self.fps_spinbox.setValue(self.DEFAULT_PREVIEW_FPS)
        self.reverse_y_checkbox = QCheckBox("Reverse Y")
        self.reverse_y_checkbox.setChecked(self.DEFAULT_REVERSE_Y)
        self.camera_ip_edit = QLineEdit(self.DEFAULT_CAMERA_IP)
        self.camera_ip_edit.setToolTip(
            "Direct GigE camera IP. Useful on macOS when Wi-Fi prevents automatic Ethernet discovery."
        )
        self.style_acquisition_fields()

        camera_box = QGroupBox("Camera settings")
        camera_box.setStyleSheet(GROUP_BOX_STYLE)
        camera_layout = QVBoxLayout(camera_box)
        camera_layout.setContentsMargins(*self.INNER_GROUP_MARGINS)
        camera_layout.setSpacing(self.FIELD_SPACING)
        controls_layout.addWidget(camera_box)

        camera_layout.addLayout(self.camera_field_row("Camera IP", self.camera_ip_edit))
        camera_layout.addLayout(self.camera_field_row("Exposure (µs)", self.exposure_edit))
        camera_layout.addLayout(
            self.camera_double_field_row("Width", self.width_spinbox, "Offset X", self.offset_x_spinbox)
        )
        camera_layout.addLayout(
            self.camera_double_field_row("Height", self.height_spinbox, "Offset Y", self.offset_y_spinbox)
        )
        camera_layout.addLayout(self.camera_field_row("Pixel format", self.pixel_format_combo))
        camera_layout.addLayout(self.camera_field_row("Preview fps", self.fps_spinbox, add_stretch=True))

        camera_buttons_layout = QHBoxLayout()
        camera_buttons_layout.setContentsMargins(0, 0, 0, 0)
        camera_buttons_layout.setSpacing(self.FIELD_SPACING)
        self.camera_settings_button = QPushButton("All camera settings")
        self.camera_settings_button.setFixedHeight(self.FIELD_HEIGHT)
        self.camera_settings_button.clicked.connect(self.show_camera_settings_dialog)
        camera_buttons_layout.addWidget(self.camera_settings_button, 1)
        self.apply_camera_button = QPushButton("Apply settings")
        self.apply_camera_button.setFixedHeight(self.FIELD_HEIGHT)
        self.apply_camera_button.clicked.connect(self.apply_camera_settings)
        camera_buttons_layout.addWidget(self.apply_camera_button, 1)
        camera_layout.addLayout(camera_buttons_layout)

        file_box = QGroupBox("File settings")
        file_box.setStyleSheet(GROUP_BOX_STYLE)
        file_layout = QVBoxLayout(file_box)
        file_layout.setContentsMargins(*self.INNER_GROUP_MARGINS)
        file_layout.setSpacing(self.FIELD_SPACING)
        controls_layout.addWidget(file_box)

        output_layout = QHBoxLayout()
        output_layout.setContentsMargins(0, 0, 0, 0)
        output_layout.setSpacing(self.FIELD_SPACING)
        self.output_edit = QLineEdit(str(self.output_folder))
        self.output_edit.setFixedHeight(self.FIELD_HEIGHT)
        output_layout.addWidget(self.output_edit, 1)
        self.output_button = QPushButton("Browse")
        self.output_button.setFixedHeight(self.FIELD_HEIGHT)
        self.output_button.clicked.connect(self.choose_output_folder)
        output_layout.addWidget(self.output_button)
        file_layout.addWidget(self.section_label("Output folder"))
        file_layout.addLayout(output_layout)

        self.save_button = QPushButton("💾 Save current EDF")
        self.save_button.setFixedHeight(self.FIELD_HEIGHT)
        self.save_button.clicked.connect(self.save_current_edf)
        file_layout.addWidget(self.save_button)

        sals_box = QGroupBox("EDF header")
        sals_box.setStyleSheet(GROUP_BOX_STYLE)
        sals_layout = QGridLayout(sals_box)
        sals_layout.setContentsMargins(*self.INNER_GROUP_MARGINS)
        sals_layout.setHorizontalSpacing(self.FIELD_SPACING)
        sals_layout.setVerticalSpacing(self.FIELD_SPACING)
        sals_layout.setColumnStretch(1, 1)
        controls_layout.addWidget(sals_box)

        self.geometry_selector = LineGeometrySelector(self, LRP_SALS_DEFAULT_NAME, show_poni=False)
        self.geometry_selector.set_current_name(LRP_SALS_DEFAULT_NAME, explicit=True)
        self.geometry_selector.geometry_selected.connect(self.apply_line_geometry)

        self.distance_edit = QLineEdit("")
        self.pixel_x_edit = QLineEdit("")
        self.pixel_y_edit = QLineEdit("")
        self.wavelength_edit = QLineEdit("")
        self.sample_name_edit = QLineEdit("sals")
        self.center_x_edit = QLineEdit(self.default_center_text(self.DEFAULT_ROI_WIDTH))
        self.center_y_edit = QLineEdit(self.default_center_text(self.DEFAULT_ROI_HEIGHT))
        self.width_spinbox.valueChanged.connect(self.update_default_center_x)
        self.height_spinbox.valueChanged.connect(self.update_default_center_y)

        self.distance_edit.setPlaceholderText("m")
        self.pixel_x_edit.setPlaceholderText("m")
        self.pixel_y_edit.setPlaceholderText("m")
        self.wavelength_edit.setPlaceholderText("m")
        self.sample_name_edit.setPlaceholderText("Sample name")
        self.style_sals_fields()
        self.add_labeled_field(sals_layout, 0, "Ligne", self.geometry_selector)
        self.add_labeled_field(sals_layout, 1, "Sample name", self.sample_name_edit)
        self.add_labeled_field(sals_layout, 2, "Distance (m)", self.distance_edit)
        self.add_labeled_field(sals_layout, 3, "Pixel X (m)", self.pixel_x_edit)
        self.add_labeled_field(sals_layout, 4, "Pixel Y (m)", self.pixel_y_edit)
        self.add_labeled_field(sals_layout, 5, "Wavelength (m)", self.wavelength_edit)
        self.add_labeled_field(sals_layout, 6, "Center X", self.center_x_edit)
        self.add_labeled_field(sals_layout, 7, "Center Y", self.center_y_edit)
        self.apply_line_geometry(self.geometry_selector.current_name, self.geometry_selector.current_geometry())

        controls_layout.addStretch(1)

        # --- Start new preview area layout ---
        preview_column = QWidget()
        preview_column_layout = QVBoxLayout(preview_column)
        preview_column_layout.setContentsMargins(0, 0, 0, 0)
        preview_column_layout.setSpacing(BLOCK_SPACING)
        body_layout.addWidget(preview_column, 1)

        self.figure = Figure(figsize=(6, 5))
        self.figure.patch.set_alpha(0)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setAttribute(Qt.WA_TranslucentBackground, True)
        self.canvas.setStyleSheet("background: transparent;")
        self.canvas.setFocusPolicy(Qt.StrongFocus)
        self.canvas.setMouseTracking(True)
        self.canvas.grabGesture(Qt.PinchGesture)
        self.canvas.installEventFilter(self)
        self.canvas.mpl_connect("motion_notify_event", self.update_preview_coordinates)
        self.canvas.mpl_connect("figure_leave_event", self.clear_preview_coordinates)
        self.ax = self.figure.add_subplot(111)
        self.ax.set_facecolor("none")
        self.ax.set_axis_off()
        self.figure.subplots_adjust(left=0, right=1, top=1, bottom=0)
        self.image_artist = None
        self.toolbar = SALSPreviewToolbar(self.canvas, self)

        self.record_play_button = QToolButton(self)
        self.configure_record_toolbar_button(self.record_play_button, "▶")
        self.record_play_button.setToolTip("Start saving EDF frames at the selected preview fps")
        self.record_play_button.clicked.connect(self.start_recording_frames)

        self.record_stop_button = QToolButton(self)
        self.configure_record_toolbar_button(self.record_stop_button, "■")
        self.record_stop_button.setToolTip("Stop saving EDF frames")
        self.record_stop_button.clicked.connect(self.stop_recording_frames)

        self.status_label = QLabel("Vimba is not connected.")
        self.status_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.status_label.setMinimumWidth(280)
        self.status_label.setMinimumHeight(22)
        self.status_label.setWordWrap(False)
        self.status_label.setStyleSheet("""
            QLabel {
                background: transparent;
                color: #111111;
                padding: 0px 6px;
            }
        """)

        self.preview_colormap_combo = QComboBox()
        self.preview_colormap_combo.setToolTip("Colormap")
        self.preview_colormap_combo.setFixedWidth(125)
        self.preview_colormap_options = [
            ("Vimba Rainbow", "vimba_rainbow"),
            ("Gray", "gray"),
            ("Reversed Gray", "gray_r"),
            ("Red", "Reds"),
            ("Green", "Greens"),
            ("Blue", "Blues"),
            ("Viridis", "viridis"),
            ("Cividis", "cividis"),
            ("Magma", "magma"),
            ("Inferno", "inferno"),
            ("Plasma", "plasma"),
            ("Temperature", "turbo"),
            ("Jet", "jet"),
            ("Hsv", "hsv"),
        ]
        for label, cmap_name in self.preview_colormap_options:
            self.preview_colormap_combo.addItem(label, cmap_name)
        self.preview_colormap_combo.currentIndexChanged.connect(self.change_preview_colormap)

        toolbar_box, _, self.preview_save_button = make_matplotlib_toolbar_block(
            self,
            "",
            self.toolbar,
            option_widgets=[
                self.preview_colormap_combo,
                self.status_label,
                self.record_play_button,
                self.record_stop_button,
            ],
            save_callback=self.save_current_edf,
            save_tooltip="Save current EDF",
            toolbar_width=340,
            remove_customize=True,
        )
        self.preview_toolbar_box = toolbar_box
        toolbar_box.setTitle("Live EDF preview")
        preview_column_layout.addWidget(toolbar_box, 0)

        preview_box = QGroupBox("")
        preview_box.setStyleSheet(GROUP_BOX_STYLE)
        self.preview_box = preview_box
        preview_layout = QVBoxLayout(preview_box)
        preview_layout.setContentsMargins(*GROUP_BOX_MARGINS)
        preview_layout.setSpacing(BLOCK_SPACING)
        preview_column_layout.addWidget(preview_box, 1)

        preview_canvas_box = QGroupBox("")
        preview_canvas_box.setStyleSheet(GROUP_BOX_STYLE)
        preview_canvas_layout = QVBoxLayout(preview_canvas_box)
        preview_canvas_layout.setContentsMargins(*GROUP_BOX_MARGINS)
        preview_canvas_layout.setSpacing(BLOCK_SPACING)
        preview_layout.addWidget(preview_canvas_box, 1)

        preview_image_area = QHBoxLayout()
        preview_image_area.setContentsMargins(0, 0, 0, 0)
        preview_image_area.setSpacing(4)
        preview_image_area.addWidget(self.canvas, stretch=1)

        self.preview_slider_panel = QWidget()
        self.preview_slider_panel.setFixedWidth(110)
        self.preview_slider_panel.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Preferred)
        preview_slider_box = QVBoxLayout(self.preview_slider_panel)
        preview_slider_box.setContentsMargins(0, 0, 0, 0)
        preview_slider_box.setSpacing(2)

        self.preview_max_slider = QSlider(Qt.Vertical)
        self.preview_max_slider.setMinimum(0)
        self.preview_max_slider.setMaximum(1000)
        self.preview_max_slider.setValue(1000)
        self.preview_max_slider.valueChanged.connect(self.preview_vertical_sliders_changed)

        self.preview_min_slider = QSlider(Qt.Vertical)
        self.preview_min_slider.setMinimum(0)
        self.preview_min_slider.setMaximum(1000)
        self.preview_min_slider.setValue(0)
        self.preview_min_slider.valueChanged.connect(self.preview_vertical_sliders_changed)

        self.preview_vmin_spin = QDoubleSpinBox()
        self.preview_vmin_spin.setDecimals(4)
        self.preview_vmin_spin.setRange(-999999, 999999)
        self.preview_vmin_spin.setFixedWidth(90)
        self.preview_vmin_spin.setValue(0.0)
        self.preview_vmin_spin.valueChanged.connect(self.preview_spin_intensity_changed)

        self.preview_vmax_spin = QDoubleSpinBox()
        self.preview_vmax_spin.setDecimals(4)
        self.preview_vmax_spin.setRange(-999999, 999999)
        self.preview_vmax_spin.setFixedWidth(90)
        self.preview_vmax_spin.setValue(255.0)
        self.preview_vmax_spin.valueChanged.connect(self.preview_spin_intensity_changed)

        self.preview_autoscale_button = QPushButton("Auto")
        self.preview_autoscale_button.setFixedWidth(90)
        self.preview_autoscale_button.clicked.connect(self.auto_preview_intensity)

        preview_max_label = QLabel("Max:")
        preview_min_label = QLabel("Min:")
        preview_max_label.setAlignment(Qt.AlignCenter)
        preview_min_label.setAlignment(Qt.AlignCenter)

        preview_slider_box.addWidget(preview_max_label, alignment=Qt.AlignHCenter)
        preview_slider_box.addWidget(self.preview_vmax_spin, alignment=Qt.AlignHCenter)
        preview_slider_box.addWidget(self.preview_max_slider, alignment=Qt.AlignHCenter)
        preview_slider_box.addSpacing(8)
        preview_slider_box.addWidget(self.preview_min_slider, alignment=Qt.AlignHCenter)
        preview_slider_box.addWidget(preview_min_label, alignment=Qt.AlignHCenter)
        preview_slider_box.addWidget(self.preview_vmin_spin, alignment=Qt.AlignHCenter)
        preview_slider_box.addWidget(self.preview_autoscale_button, alignment=Qt.AlignHCenter)

        preview_image_area.addWidget(self.preview_slider_panel, stretch=0, alignment=Qt.AlignRight)
        preview_canvas_layout.addLayout(preview_image_area, 1)

        self.camera_help_label = QLabel("")
        self.camera_help_label.setWordWrap(True)
        self.camera_help_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.camera_help_label.setVisible(False)
        self.camera_help_label.setStyleSheet("""
            QLabel {
                background: #fff3f3;
                border: 1px solid #d88a8a;
                border-radius: 10px;
                padding: 10px 12px;
                color: #111111;
            }
        """)
        preview_canvas_layout.addWidget(self.camera_help_label, 0)

        self.preview_coordinate_label = QLabel("x = - | y = - | q = - | angle = - | I = -")
        self.preview_coordinate_label.setAlignment(Qt.AlignCenter)
        self.preview_coordinate_label.setFixedHeight(26)
        self.preview_coordinate_label.setStyleSheet("""
            QLabel {
                background: #f3f3f3;
                border: none;
                border-radius: 8px;
                padding: 3px 8px;
                color: #111111;
                font-family: Menlo, Consolas, monospace;
            }
        """)
        preview_layout.addWidget(self.preview_coordinate_label, 0)
        # --- End new preview area layout ---
        self.build_smc_controls(body_layout)

    def style_acquisition_fields(self):
        for widget in [
            self.camera_ip_edit,
            self.exposure_edit,
            self.width_spinbox,
            self.height_spinbox,
            self.offset_x_spinbox,
            self.offset_y_spinbox,
            self.fps_spinbox,
        ]:
            widget.setFixedHeight(self.FIELD_HEIGHT)
        for widget in [
            self.width_spinbox,
            self.height_spinbox,
            self.offset_x_spinbox,
            self.offset_y_spinbox,
            self.fps_spinbox,
        ]:
            widget.setMinimumWidth(self.CAMERA_SPIN_WIDTH)
        self.pixel_format_combo.setFixedHeight(self.FIELD_HEIGHT)

    def style_sals_fields(self):
        for widget in [
            self.distance_edit,
            self.pixel_x_edit,
            self.pixel_y_edit,
            self.wavelength_edit,
            self.center_x_edit,
            self.center_y_edit,
        ]:
            widget.setFixedHeight(self.FIELD_HEIGHT)
            widget.setMinimumWidth(0)
        self.geometry_selector.setMinimumWidth(0)
        self.geometry_selector.setFixedHeight(self.FIELD_HEIGHT)
        self.geometry_selector.combo.setMinimumWidth(0)
        self.geometry_selector.combo.setFixedHeight(self.FIELD_HEIGHT)
        self.geometry_selector.edit_button.setFixedHeight(self.FIELD_HEIGHT)
        self.geometry_selector.edit_button.setFixedWidth(54)

    def build_smc_controls(self, body_layout):
        smc_box = QGroupBox("Position control")
        smc_box.setAttribute(Qt.WA_LayoutUsesWidgetRect)
        smc_box.setStyleSheet(GROUP_BOX_STYLE)
        smc_box.setFixedWidth(260)
        smc_layout = QVBoxLayout(smc_box)
        smc_layout.setContentsMargins(*GROUP_BOX_MARGINS)
        smc_layout.setSpacing(self.FIELD_SPACING)
        body_layout.addWidget(smc_box, 0)

        self.position_controller_combo = QComboBox()
        self.position_controller_combo.addItems(["SMC100 - Single table", "ARDUINO - Double table"])
        self.position_controller_combo.setItemData(0, "Single table", Qt.ToolTipRole)
        self.position_controller_combo.setItemData(1, "Double table", Qt.ToolTipRole)
        self.position_controller_combo.setFixedHeight(self.POSITION_CONTROL_FIELD_HEIGHT)
        self.position_controller_combo.currentIndexChanged.connect(self.update_position_controller_mode)
        smc_layout.addLayout(self.smc_field_row("Controller", self.position_controller_combo, label_width=72))

        self.smc_status_label = QLabel()
        self.smc_status_label.setWordWrap(True)
        self.smc_position_label = QLabel()
        self.smc_position_label.setVisible(False)

        self.smc_port_edit = QLineEdit(SMC100Device.detect_port())
        self.smc_port_edit.setFixedHeight(self.POSITION_CONTROL_FIELD_HEIGHT)
        smc_layout.addLayout(self.smc_field_row("Port", self.smc_port_edit))

        smc_connection_layout = QHBoxLayout()
        smc_connection_layout.setContentsMargins(0, 0, 0, 0)
        smc_connection_layout.setSpacing(self.FIELD_SPACING)
        self.smc_connect_button = QPushButton("Connect")
        self.smc_connect_button.setFixedHeight(self.POSITION_CONTROL_FIELD_HEIGHT)
        self.smc_connect_button.clicked.connect(self.connect_smc)
        smc_connection_layout.addWidget(self.smc_connect_button)
        self.smc_disconnect_button = QPushButton("Disconnect")
        self.smc_disconnect_button.setFixedHeight(self.POSITION_CONTROL_FIELD_HEIGHT)
        self.smc_disconnect_button.clicked.connect(self.disconnect_smc)
        smc_connection_layout.addWidget(self.smc_disconnect_button)
        smc_layout.addLayout(smc_connection_layout)

        self.smc_position_label.setText("Absolute position: ---")
        self.smc_position_label.setAlignment(Qt.AlignCenter)
        self.smc_position_label.setFixedHeight(self.POSITION_CONTROL_FIELD_HEIGHT)
        self.smc_position_label.setVisible(True)
        self.smc_position_label.setStyleSheet("""
            QLabel {
                background: #f3f3f3;
                border: none;
                border-radius: 8px;
                padding: 4px 8px;
                color: #111111;
                font-family: Menlo, Consolas, monospace;
            }
        """)
        smc_layout.addWidget(self.smc_position_label)

        self.smc_velocity_edit = QLineEdit("1.4")
        self.smc_velocity_edit.setFixedHeight(self.POSITION_CONTROL_FIELD_HEIGHT)
        self.smc_velocity_edit.setPlaceholderText("mm/s")
        self.smc_velocity_button = QPushButton("Apply")
        self.smc_velocity_button.setFixedHeight(self.POSITION_CONTROL_FIELD_HEIGHT)
        self.smc_velocity_button.clicked.connect(self.set_smc_velocity)
        smc_layout.addWidget(self.section_label("Velocity (mm/s)"))
        smc_layout.addLayout(self.smc_field_with_button(self.smc_velocity_edit, self.smc_velocity_button))

        self.smc_position_edit = QLineEdit("0")
        self.smc_position_edit.setFixedHeight(self.POSITION_CONTROL_FIELD_HEIGHT)
        self.smc_position_edit.setPlaceholderText("units")
        self.smc_move_button = QPushButton("Go")
        self.smc_move_button.setFixedHeight(self.POSITION_CONTROL_FIELD_HEIGHT)
        self.smc_move_button.clicked.connect(self.move_smc_absolute)
        self.smc_absolute_label = self.section_label("Absolute (0-25)")
        smc_layout.addWidget(self.smc_absolute_label)
        smc_layout.addLayout(self.smc_field_with_button(self.smc_position_edit, self.smc_move_button))

        self.smc_step_edit = QLineEdit("0.1")
        self.smc_step_edit.setFixedHeight(self.POSITION_CONTROL_FIELD_HEIGHT)
        self.smc_step_edit.setPlaceholderText("positive step")
        step_buttons_layout = QHBoxLayout()
        step_buttons_layout.setContentsMargins(0, 0, 0, 0)
        step_buttons_layout.setSpacing(self.FIELD_SPACING)
        self.smc_step_plus_button = QPushButton("⬇ Down")
        self.smc_step_plus_button.setFixedHeight(self.POSITION_CONTROL_FIELD_HEIGHT)
        self.smc_step_plus_button.clicked.connect(lambda: self.move_smc_relative(1))
        step_buttons_layout.addWidget(self.smc_step_plus_button)
        self.smc_step_minus_button = QPushButton("⬆ Up")
        self.smc_step_minus_button.setFixedHeight(self.POSITION_CONTROL_FIELD_HEIGHT)
        self.smc_step_minus_button.clicked.connect(lambda: self.move_smc_relative(-1))
        step_buttons_layout.addWidget(self.smc_step_minus_button)
        smc_layout.addWidget(self.section_label("Relative"))
        smc_layout.addWidget(self.smc_step_edit)
        smc_layout.addLayout(step_buttons_layout)

        origin_buttons_layout = QHBoxLayout()
        origin_buttons_layout.setContentsMargins(0, 0, 0, 0)
        origin_buttons_layout.setSpacing(self.FIELD_SPACING)
        self.smc_set_origin_button = QPushButton("Set origin")
        self.smc_set_origin_button.setFixedHeight(self.POSITION_CONTROL_FIELD_HEIGHT)
        self.smc_set_origin_button.clicked.connect(self.set_smc_origin)
        self.smc_initialize_button = QPushButton("Initialize / home")
        self.smc_initialize_button.setFixedHeight(self.POSITION_CONTROL_FIELD_HEIGHT)
        self.smc_initialize_button.clicked.connect(self.initialize_smc)
        smc_layout.addWidget(self.section_label("Reference"))
        smc_layout.addWidget(self.smc_initialize_button)
        origin_buttons_layout.addWidget(self.smc_set_origin_button)
        self.smc_go_origin_button = QPushButton("Go back to origin")
        self.smc_go_origin_button.setFixedHeight(self.POSITION_CONTROL_FIELD_HEIGHT)
        self.smc_go_origin_button.clicked.connect(self.go_smc_origin)
        origin_buttons_layout.addWidget(self.smc_go_origin_button)
        smc_layout.addWidget(self.section_label("Origin"))
        smc_layout.addLayout(origin_buttons_layout)

        self.smc_stop_button = QPushButton("STOP")
        self.smc_stop_button.setFixedHeight(36)
        self.smc_stop_button.setStyleSheet("QPushButton { background: #c62828; color: white; font-weight: 600; }")
        self.smc_stop_button.clicked.connect(self.stop_smc)
        smc_layout.addWidget(self.smc_stop_button)
        smc_layout.addWidget(self.smc_status_label)

        smc_layout.addStretch(1)
        self.update_smc_controls(False)

    def smc_field_row(self, label_text, field, label_width=52):
        layout = QHBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(self.FIELD_SPACING)
        layout.addWidget(self.form_label(label_text, label_width))
        layout.addWidget(field, 1)
        return layout

    def smc_field_with_button(self, field, button):
        layout = QHBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(self.FIELD_SPACING)
        layout.addWidget(field, 1)
        layout.addWidget(button)
        return layout

    def configure_record_toolbar_button(self, button, symbol):
        button.setIcon(emoji_icon(symbol))
        button.setText("")
        style_matplotlib_toolbar_button(button)

    def form_label(self, text, minimum_width=0):
        label = QLabel(f"{text}:")
        label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        if minimum_width:
            label.setMinimumWidth(minimum_width)
            label.setMaximumWidth(minimum_width)
        return label

    def section_label(self, text):
        label = QLabel(text)
        label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        return label

    def camera_field_row(self, label_text, field, add_stretch=False):
        layout = QHBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(self.FIELD_SPACING)
        layout.addWidget(self.form_label(label_text, self.CAMERA_LABEL_WIDTH))
        layout.addWidget(field, 0 if add_stretch else 1)
        if add_stretch:
            layout.addStretch(1)
        return layout

    def camera_double_field_row(self, left_label_text, left_field, right_label_text, right_field):
        layout = QHBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(self.FIELD_SPACING)
        layout.addWidget(self.form_label(left_label_text, self.CAMERA_SHORT_LABEL_WIDTH))
        layout.addWidget(left_field)
        layout.addWidget(self.form_label(right_label_text, self.CAMERA_OFFSET_LABEL_WIDTH))
        layout.addWidget(right_field)
        layout.addStretch(1)
        return layout

    def add_labeled_field(self, layout, row, label_text, widget):
        label = self.form_label(label_text, self.SALS_LABEL_WIDTH)
        layout.addWidget(label, row, 0)
        layout.addWidget(widget, row, 1)

    def update_smc_controls(self, connected):
        self.smc_connected = connected
        controller_selected = self.is_position_controller_available()
        self.smc_status_label.setVisible(not self.is_arduino_controller_selected())
        self.position_controller_combo.setEnabled(not connected)
        self.smc_connect_button.setEnabled(controller_selected and not connected)
        self.smc_disconnect_button.setEnabled(controller_selected and connected)
        self.smc_port_edit.setEnabled(controller_selected and not connected)
        for widget in [
            self.smc_velocity_edit,
            self.smc_velocity_button,
            self.smc_position_edit,
            self.smc_move_button,
            self.smc_step_edit,
            self.smc_step_minus_button,
            self.smc_step_plus_button,
            self.smc_initialize_button,
            self.smc_set_origin_button,
            self.smc_stop_button,
        ]:
            widget.setEnabled(controller_selected and connected)
        self.smc_initialize_button.setEnabled(self.is_smc_controller_selected() and connected)
        self.smc_go_origin_button.setEnabled(controller_selected and connected and self.smc_origin_position is not None)

    def is_smc_controller_selected(self):
        return self.position_controller_combo.currentText().startswith("SMC100")

    def is_arduino_controller_selected(self):
        return self.position_controller_combo.currentText().startswith("ARDUINO")

    def is_position_controller_available(self):
        return self.is_smc_controller_selected() or self.is_arduino_controller_selected()

    def active_position_device(self):
        if self.is_arduino_controller_selected():
            return self.arduino
        return self.smc

    def update_position_controller_mode(self, *_):
        if self.smc_connected:
            return
        self.update_smc_controls(False)
        if self.is_smc_controller_selected():
            self.smc_absolute_label.setText("Absolute (0-25)")
            self.smc_port_edit.setText(SMC100Device.detect_port())
            self.smc_status_label.setText("Disconnected")
            self.smc_position_label.setText("Absolute position: ---")
            self.smc_position_label.setVisible(True)
        else:
            self.smc_absolute_label.setText("Absolute")
            self.smc_port_edit.setText(ArduinoPositionDevice.detect_port())
            self.smc_status_label.clear()
            self.smc_position_label.setText("Absolute position: ---")
            self.smc_position_label.setVisible(True)

    def connect_smc(self):
        if not self.is_position_controller_available():
            self.smc_status_label.setText("Select a position controller.")
            return
        try:
            device = self.active_position_device()
            if self.is_arduino_controller_selected():
                default_port = ArduinoPositionDevice.detect_port()
            else:
                default_port = SMC100Device.detect_port()
            device.connect(self.smc_port_edit.text().strip() or default_port)
            self.update_smc_controls(True)
            self.smc_status_label.setText(f"Connected: {device.port}")
            if self.is_arduino_controller_selected():
                self.smc_timer.start(250)
                self.refresh_smc_position()
            else:
                self.smc_timer.start(1000)
                self.refresh_smc_position()
                self.smc_status_label.setText(self.smc_diagnostic_text(f"Connected: {device.port}"))
        except Exception as exc:
            self.smc_status_label.setText(f"Connection error: {exc}")
            self.update_smc_controls(False)

    def disconnect_smc(self):
        self.shutdown_smc()
        self.smc_status_label.setText("Disconnected")
        self.smc_position_label.setText("Absolute position: ---")
        self.update_smc_controls(False)

    def stop_smc(self):
        self.run_smc_command(
            "STOP",
            self.active_position_device().stop,
            refresh=not self.is_arduino_controller_selected(),
        )

    def move_smc_absolute(self):
        position = self.smc_position_edit.text().strip().replace(",", ".")
        if not position:
            self.smc_status_label.setText("Absolute position is empty.")
            return
        current_position = None if self.is_arduino_controller_selected() else self.current_smc_position_value()
        target_position = self.optional_float(position)
        direction_text = ""
        if current_position is not None and target_position is not None:
            if target_position > current_position:
                direction_text = " - table moves down"
            elif target_position < current_position:
                direction_text = " - table moves up"
        self.run_smc_command(
            f"Absolute position {position}{direction_text}",
            lambda: self.move_active_position_absolute(position),
            refresh=not self.is_arduino_controller_selected(),
        )

    def move_smc_relative(self, direction):
        step = self.smc_step_edit.text().strip().replace(",", ".")
        if not step:
            self.smc_status_label.setText("Relative step is empty.")
            return
        try:
            distance = float(step) * direction
        except ValueError:
            self.smc_status_label.setText(f"Invalid relative step: {step}")
            return
        motion_text = "Down" if distance > 0 else "Up"
        command_distance = -distance if self.is_arduino_controller_selected() else distance
        self.run_smc_command(
            f"{motion_text} by {abs(distance):g}",
            lambda: self.move_active_position_relative(command_distance),
            refresh=not self.is_arduino_controller_selected(),
        )

    def set_smc_velocity(self):
        velocity = self.smc_velocity_edit.text().strip().replace(",", ".")
        if not velocity:
            self.smc_status_label.setText("Velocity is empty.")
            return
        self.run_smc_command(
            "Velocity",
            lambda: self.active_position_device().set_velocity(velocity),
            refresh=not self.is_arduino_controller_selected(),
        )

    def initialize_smc(self):
        if not self.is_smc_controller_selected():
            self.smc_status_label.setText("Initialize is only available for SMC100.")
            return
        self.run_smc_command(
            "Initialize / home",
            self.smc.initialize,
            refresh=True,
        )

    def set_smc_origin(self):
        try:
            device = self.active_position_device()
            if self.is_arduino_controller_selected():
                device.set_origin()
                self.smc_origin_position = "0"
                self.smc_go_origin_button.setEnabled(True)
                self.update_position_label("0")
                return
            reply = ""
            position = device.get_position().strip()
            if not position:
                self.smc_status_label.setText("Could not read the selected origin position.")
                return
            self.smc_origin_position = position
            self.smc_go_origin_button.setEnabled(True)
            reply_text = f" : {reply}" if reply else ""
            self.smc_status_label.setText(f"Origin set{reply_text} | pos {position}")
        except Exception as exc:
            self.smc_status_label.setText(f"Set origin error: {exc}")

    def go_smc_origin(self):
        if self.smc_origin_position is None:
            self.smc_status_label.setText("No origin selected.")
            return
        self.run_smc_command(
            f"Back to selected origin {self.smc_origin_position}",
            lambda: self.move_active_position_absolute(self.smc_origin_position),
            refresh=not self.is_arduino_controller_selected(),
        )

    def move_active_position_absolute(self, position):
        reply = self.active_position_device().move_absolute(position)
        return reply

    def move_active_position_relative(self, distance):
        return self.active_position_device().move_relative(f"{distance:g}")

    def refresh_smc_position(self):
        if not self.smc_connected:
            return
        try:
            position = self.active_position_device().get_position()
            self.smc_position_label.setText(f"Absolute position: {position or '---'}")
        except Exception as exc:
            if not self.is_arduino_controller_selected():
                self.smc_status_label.setText(f"Read error: {exc}")

    def current_smc_position_value(self):
        try:
            return self.optional_float(self.active_position_device().get_position())
        except Exception:
            return None

    def current_displayed_position_value(self):
        text = self.smc_position_label.text().replace("Absolute position:", "").strip()
        if text == "---":
            return None
        return self.optional_float(text)

    def update_position_label(self, position):
        self.smc_position_label.setText(f"Absolute position: {position or '---'}")

    def run_smc_command(self, label, callback, refresh=True):
        try:
            reply = callback()
            message = f"{label} : {reply or 'OK'}"
            if refresh:
                message = self.smc_diagnostic_text(message)
            self.smc_status_label.setText(message)
        except Exception as exc:
            self.smc_status_label.setText(f"{label} error: {exc}")

    def smc_diagnostic_text(self, prefix):
        details = []
        try:
            position = self.active_position_device().get_position()
            self.smc_position_label.setText(f"Absolute position: {position or '---'}")
            details.append(f"pos {position or '---'}")
        except Exception as exc:
            details.append(f"pos err {exc}")
        try:
            if self.is_smc_controller_selected():
                status = self.active_position_device().get_status()
                details.append(self.smc_status_detail(status))
            error = self.active_position_device().get_error()
            if error:
                status_label = "TS" if self.is_arduino_controller_selected() else "TE"
                details.append(f"{status_label} {error}")
        except Exception:
            pass
        return f"{prefix} | {' | '.join(details)}"

    def smc_status_detail(self, status):
        status = (status or "").strip()
        code = status[-2:] if len(status) >= 2 else ""
        label = SMC100Device.STATUS_LABELS.get(code)
        if label:
            return f"TS {status} ({label})"
        return f"TS {status or '---'}"

    def shutdown_smc(self):
        self.smc_timer.stop()
        self.smc_connected = False
        for device in (self.smc, self.arduino):
            try:
                device.close()
            except Exception:
                pass

    def update_connection_state(self, connected):
        has_frame = self.current_frame is not None
        self.connect_button.setEnabled(not connected)
        self.start_button.setEnabled(connected and not self.live_active)
        self.stop_button.setEnabled(connected and self.live_active)
        self.apply_camera_button.setEnabled(connected)
        self.save_button.setEnabled(has_frame)
        set_matplotlib_toolbar_enabled(getattr(self, "toolbar", None), has_frame)
        if hasattr(self, "preview_save_button"):
            set_widget_enabled_with_opacity(self.preview_save_button, has_frame)
        if hasattr(self, "record_play_button"):
            set_widget_enabled_with_opacity(self.record_play_button, has_frame and not self.is_recording_frames)
        if hasattr(self, "record_stop_button"):
            set_widget_enabled_with_opacity(self.record_stop_button, has_frame and self.is_recording_frames)
        if hasattr(self, "camera_help_label") and connected:
            self.camera_help_label.setVisible(False)
            self.camera_help_label.clear()

    def request_back(self):
        if self.live_timer.isActive():
            self.stop_live()
        self.back_requested.emit()

    def connect_camera(self):
        if self.camera_connect_thread is not None and self.camera_connect_thread.isRunning():
            if self.camera_connect_timed_out:
                self.status_label.setText(
                    "Previous Vimba connection is still waiting inside the camera runtime. "
                    "Restart LRPhoton after closing Vimba X Viewer, then retry."
                )
            else:
                self.status_label.setText("Camera connection already in progress...")
            return
        self.status_label.setText("Connecting to Vimba camera...")
        self.connect_button.setEnabled(False)
        QApplication.processEvents()

        self.camera_connect_timed_out = False
        self.camera_connect_thread = VimbaCameraConnectionThread(
            self.direct_camera_identifiers(),
            self.CAMERA_ID,
            self.vimba_path_configuration(),
            self,
        )
        self.camera_connect_thread.progress.connect(self.status_label.setText)
        self.camera_connect_thread.connected.connect(self.handle_camera_connected)
        self.camera_connect_thread.failed.connect(self.handle_camera_connect_failed)
        self.camera_connect_thread.finished.connect(self.cleanup_camera_connect_thread)
        self.camera_connect_timeout_timer.start(15000)
        self.camera_connect_thread.start()

    def handle_camera_connected(self, vmb, camera, camera_id):
        if self.camera_connect_timed_out:
            try:
                camera.__exit__(None, None, None)
            except Exception:
                pass
            try:
                vmb.__exit__(None, None, None)
            except Exception:
                pass
            return

        self.camera_connect_timeout_timer.stop()
        self.vmb = vmb
        self.camera = camera
        try:
            self.status_label.setText("Applying camera settings...")
            QApplication.processEvents()
            self.apply_camera_settings()
            self.sync_fields_from_camera()
            self.set_camera_message(f"Connected: {camera_id}", clear_help=True)
            self.update_connection_state(True)
        except Exception as exc:
            self.disconnect_camera()
            self.update_connection_state(False)
            self.status_label.setText(f"Camera connection failed: {exc}")

    def handle_camera_connect_failed(self, message):
        if self.camera_connect_timed_out:
            return
        self.camera_connect_timeout_timer.stop()
        self.disconnect_camera()
        self.update_connection_state(False)
        self.show_camera_error_help(message)

    def handle_camera_connect_timeout(self):
        self.camera_connect_timed_out = True
        self.update_connection_state(False)
        camera_ip = ""
        if getattr(self, "camera_ip_edit", None) is not None:
            camera_ip = self.camera_ip_edit.text().strip()
        camera_ip = camera_ip or self.DEFAULT_CAMERA_IP
        windows_hint = ""
        if sys.platform.startswith("win"):
            windows_hint = (
                " On Windows, also check that Python/LRPhoton is allowed through Windows Firewall "
                "and that the Ethernet adapter is on the same subnet as the camera."
            )
        self.show_camera_error_help(
            f"Camera connection timeout after 15 s. Close Vimba X Viewer, check that Camera IP is {camera_ip}, "
            f"then retry.{windows_hint}"
        )

    def cleanup_camera_connect_thread(self):
        if self.camera_connect_thread is not None:
            self.camera_connect_thread.deleteLater()
            self.camera_connect_thread = None

    def direct_camera_identifiers(self):
        identifiers = []
        ip_text = getattr(self, "camera_ip_edit", None)
        if ip_text is not None:
            value = ip_text.text().strip()
            if value:
                identifiers.append(value)
        identifiers.append(self.CAMERA_ID)
        return list(dict.fromkeys(identifiers))

    def vimba_path_configuration(self):
        configured = os.environ.get("LRPHOTON_VIMBA_PATH_CONFIGURATION", "").strip()
        if configured:
            return [value for value in configured.split(os.pathsep) if value]

        paths = []
        if sys.platform.startswith("win"):
            vimba_home_text = os.environ.get("VIMBA_X_HOME", "").strip()
            vimba_home = Path(vimba_home_text) if vimba_home_text else Path("C:/Program Files/Allied Vision/Vimba X")
            paths.append(vimba_home / "cti")
        elif sys.platform == "darwin":
            paths.extend([
                Path("/Library/Application Support/Allied Vision/Vimba X/cti"),
                self.APP_ROOT / "assets" / "vimbax" / "cti",
            ])

        return [str(path.resolve()) for path in paths if path.exists()]

    def connect_direct_vimba_camera(self):
        if self.vmb is None:
            return None

        last_error = None
        for identifier in self.direct_camera_identifiers():
            try:
                camera = self.vmb.get_camera_by_id(identifier)
                self.status_label.setText(f"Direct Vimba lookup succeeded: {identifier}")
                return camera
            except Exception as exc:
                last_error = exc

        if last_error is not None:
            self.status_label.setText(f"Direct Vimba lookup failed: {last_error}")
        return None

    def discover_vimba_cameras(self):
        if self.vmb is None:
            return []
        try:
            return list(self.vmb.get_all_cameras())
        except Exception:
            return []

    def no_vimba_camera_message(self):
        gentl_paths = self.vimba_gentl_paths_text()
        transport_layers = self.vimba_transport_layers_text()
        camera_ip = ""
        if getattr(self, "camera_ip_edit", None) is not None:
            camera_ip = self.camera_ip_edit.text().strip()
        camera_ip = camera_ip or self.DEFAULT_CAMERA_IP
        message = "No Vimba camera detected. Quit Vimba X Viewer, unplug/replug the camera, then retry."
        if sys.platform.startswith("win"):
            message += (
                f" On Windows, IP connection may fail depending on the Vimba/GigE network setup. "
                f"Check that Camera IP is {camera_ip}, that the Ethernet adapter is on the same subnet, "
                "and that Windows Firewall allows LRPhoton/Python private-network access. "
                "If direct IP still fails, use automatic camera discovery from Vimba X Viewer / VmbPy instead of forcing the IP."
            )
        elif sys.platform == "darwin":
            message += (
                " On macOS with a GigE camera, allow LRPhoton/Python in System Settings > Privacy & Security "
                "> Local Network. If Wi-Fi interferes with GigE discovery, keep the Camera IP field set to the "
                "Force IP address shown in Vimba X Viewer."
            )
        else:
            message += f" Check that Camera IP is {camera_ip} and that the Ethernet adapter is on the same subnet."
        if transport_layers:
            message += f" Transport layers loaded: {transport_layers}."
        if gentl_paths:
            message += f" GENICAM_GENTL64_PATH={gentl_paths}."
        return message

    def set_camera_message(self, message, clear_help=False):
        self.status_label.setText(message)
        if clear_help and hasattr(self, "camera_help_label"):
            self.camera_help_label.setVisible(False)
            self.camera_help_label.clear()

    def show_camera_error_help(self, message):
        if self.is_invalid_vimbc_version_error(message):
            self.show_vimbc_version_error_help(message)
            return

        details = self.no_vimba_camera_message()
        full_message = f"Camera connection failed: {message} {details}".strip()
        self.status_label.setText("Camera connection failed. See details below the preview.")
        if not hasattr(self, "camera_help_label"):
            return
        self.camera_help_label.setText(
            "<b>Vimba camera communication error</b><br>"
            f"{self.escape_html(full_message)}<br><br>"
            "<b>What to try</b><br>"
            "• Close Vimba X Viewer, unplug/replug the camera, then retry.<br>"
            "• Check camera power and the USB/GigE cable.<br>"
            "• On Windows, allow LRPhoton/Python through Windows Firewall on private networks.<br>"
            "• Check that the Ethernet adapter is on the same subnet as the camera.<br>"
            "• If direct IP works on macOS but not Windows, leave the IP field empty or use Vimba automatic discovery instead of forcing the IP."
        )
        self.camera_help_label.setVisible(True)

    def is_invalid_vimbc_version_error(self, message):
        text = str(message).lower()
        return "invalid vmbc version" in text or ("expected:" in text and "found:" in text and "vmbc" in text)

    def show_vimbc_version_error_help(self, message):
        self.status_label.setText("Vimba runtime version mismatch. See details below the preview.")
        if not hasattr(self, "camera_help_label"):
            return
        self.camera_help_label.setText(
            "<b>Vimba runtime version mismatch</b><br>"
            f"{self.escape_html(message)}<br><br>"
            "The camera is detected in Vimba X Viewer, so this is not a firewall or IP problem. "
            "LRPhoton is loading a VmbPy runtime that expects another Vimba C / CTI version.<br><br>"
            "<b>What to do on Windows</b><br>"
            "• LRPhoton can use a Windows-only bundled VmbPy if it is placed in assets/vmbpy/windows, without changing the macOS setup.<br>"
            "• Install or bundle a VmbPy version matching your installed Vimba X version, or install the Vimba X version expected by the bundled VmbPy.<br>"
            "• If LRPhoton was packaged with an old VmbPy, rebuild the Windows package after updating/bundling the Windows VmbPy folder.<br>"
            "• Avoid mixing several camera SDKs in PATH / GENICAM_GENTL64_PATH. Keep Allied Vision Vimba X first and remove old Vimba/Basler paths if needed.<br>"
            "• Restart LRPhoton after changing Vimba X, VmbPy, PATH, or GENICAM_GENTL64_PATH.<br><br>"
            f"<b>Current GENICAM_GENTL64_PATH</b><br>{self.escape_html(self.vimba_gentl_paths_text() or 'empty')}"
        )
        self.camera_help_label.setVisible(True)

    def escape_html(self, text):
        return (
            str(text)
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;")
        )

    def vimba_transport_layers_text(self):
        if self.vmb is None:
            return ""
        try:
            layers = list(self.vmb.get_all_transport_layers())
        except Exception:
            return ""
        layer_ids = []
        for layer in layers:
            try:
                layer_ids.append(Path(str(layer.get_id())).name)
            except Exception:
                pass
        return ", ".join(layer_ids)

    def vimba_gentl_paths_text(self):
        paths = os.environ.get("GENICAM_GENTL64_PATH", "")
        if not paths:
            return ""
        return os.pathsep.join(
            str(Path(path).expanduser().resolve())
            for path in paths.split(os.pathsep)
            if path
        )

    def select_mako_camera(self, cameras):
        for camera in cameras:
            if camera.get_id() == self.CAMERA_ID:
                return camera
            text = f"{camera.get_id()} {getattr(camera, 'get_name', lambda: '')()}".lower()
            if "g419" in text or "mako" in text:
                return camera
        return cameras[0]

    def apply_camera_settings(self):
        if self.camera is None:
            return
        loaded_settings = self.load_vimba_settings_file()
        if not loaded_settings:
            self.apply_default_camera_features()
        self.apply_windows_stream_stability_settings()
        self.set_camera_feature("ReverseY", self.reverse_y_checkbox.isChecked())
        self.set_camera_feature("Width", self.width_spinbox.value())
        self.set_camera_feature("Height", self.height_spinbox.value())
        self.set_camera_feature("OffsetX", self.offset_x_spinbox.value())
        self.set_camera_feature("OffsetY", self.offset_y_spinbox.value())
        requested_pixel_format = self.pixel_format_combo.currentText().strip()
        self.set_camera_feature("PixelFormat", requested_pixel_format)
        exposure = self.optional_float(self.exposure_edit.text())
        self.set_camera_feature("ExposureTime", exposure)
        self.set_camera_feature("ExposureTimeAbs", exposure)
        self.set_camera_feature("Gain", self.optional_float(self.gain_edit.text()))
        self.set_camera_feature("AcquisitionFrameRate", self.DEFAULT_ACQUISITION_FRAME_RATE)
        self.set_camera_feature("AcquisitionFrameRateAbs", self.DEFAULT_ACQUISITION_FRAME_RATE)

    def load_vimba_settings_file(self):
        if self.camera is None or not self.VIMBA_SETTINGS_PATH.exists():
            return False
        try:
            from vmbpy import ModulePersistFlags, PersistType

            persist_flags = (
                ModulePersistFlags.LocalDevice
                | ModulePersistFlags.RemoteDevice
                | ModulePersistFlags.Streams
            )
            self.camera.load_settings(
                str(self.VIMBA_SETTINGS_PATH),
                PersistType.NoLUT,
                persist_flags,
                max_iterations=10,
            )
            return True
        except Exception as exc:
            if not self.is_closing:
                self.status_label.setText(f"Could not load Vimba settings XML: {exc}")
            return False

    def camera_default_features(self):
        if not sys.platform.startswith("win"):
            return self.DEFAULT_CAMERA_FEATURES

        features = []
        for section, name, value in self.DEFAULT_CAMERA_FEATURES:
            features.append((section, name, self.WINDOWS_CAMERA_FEATURE_OVERRIDES.get(name, value)))
        return tuple(features)

    def apply_windows_stream_stability_settings(self):
        if not sys.platform.startswith("win"):
            return
        for name, value in self.WINDOWS_CAMERA_FEATURE_OVERRIDES.items():
            self.set_camera_feature(name, value)

    def apply_default_camera_features(self):
        for _, name, value in self.camera_default_features():
            self.set_first_available_camera_feature(self.CAMERA_SETTING_ALIASES.get(name, (name,)), value)

    def show_camera_settings_dialog(self):
        if self.camera is None:
            self.connect_camera()

        dialog = QDialog(self)
        dialog.setWindowTitle("Réglages caméra")
        dialog.resize(980, 760)

        layout = QVBoxLayout(dialog)
        title = QLabel(self.camera_settings_title())
        title.setStyleSheet("font-weight: 600;")
        layout.addWidget(title)

        filter_layout = QHBoxLayout()
        filter_layout.addWidget(QLabel("Filter pattern:"))
        filter_edit = QLineEdit()
        filter_edit.setFixedHeight(self.FIELD_HEIGHT)
        filter_edit.setPlaceholderText("Example: Gain|Width")
        filter_layout.addWidget(filter_edit, 1)
        search_button = QPushButton("Search")
        search_button.setFixedHeight(self.FIELD_HEIGHT)
        filter_layout.addWidget(search_button)
        layout.addLayout(filter_layout)

        tree = QTreeWidget(dialog)
        tree.setColumnCount(2)
        tree.setHeaderLabels(["Feature", "Value"])
        tree.setAlternatingRowColors(True)
        tree.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        tree.setSortingEnabled(False)
        self.populate_camera_settings_tree(tree)

        header = tree.header()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        layout.addWidget(tree, 1)

        show_description_checkbox = QCheckBox("Show Description")
        show_description_checkbox.setChecked(True)
        layout.addWidget(show_description_checkbox)

        description_edit = QPlainTextEdit()
        description_edit.setReadOnly(True)
        description_edit.setMinimumHeight(60)
        description_edit.setMaximumHeight(90)
        layout.addWidget(description_edit)

        message_label = QLabel("")
        message_label.setWordWrap(True)
        layout.addWidget(message_label)

        apply_button = QPushButton("Appliquer à la caméra Vimba")
        apply_button.setFixedHeight(self.FIELD_HEIGHT)
        apply_button.clicked.connect(lambda: self.apply_camera_settings_tree(tree, message_label))
        layout.addWidget(apply_button)
        search_button.clicked.connect(lambda: self.filter_camera_settings_tree(tree, filter_edit.text()))
        filter_edit.returnPressed.connect(search_button.click)
        tree.currentItemChanged.connect(
            lambda current, previous: self.update_camera_feature_description(
                current,
                description_edit,
                show_description_checkbox.isChecked(),
            )
        )
        show_description_checkbox.toggled.connect(
            lambda checked: self.update_camera_feature_description(tree.currentItem(), description_edit, checked)
        )

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)

        dialog.exec()

    def populate_camera_settings_tree(self, tree):
        group_items = {}
        rows = self.vimba_camera_feature_rows() or self.camera_settings_rows()
        root_item = QTreeWidgetItem(tree.invisibleRootItem(), ["Camera", ""])
        root_item.setFlags(root_item.flags() & ~Qt.ItemIsEditable)
        group_items["Camera"] = root_item
        for section, name, value, feature in rows:
            parent = self.camera_settings_group_item(tree, group_items, section)
            item = QTreeWidgetItem(parent, [name, ""])
            item.setData(0, Qt.UserRole, name)
            item.setData(0, Qt.UserRole + 1, feature)
            item.setFlags(item.flags() & ~Qt.ItemIsEditable)
            self.set_camera_feature_value_widget(tree, item, feature, value)
        root_item.setExpanded(True)

    def camera_settings_group_item(self, tree, group_items, section):
        parent = group_items["Camera"]
        path = ["Camera"]
        for part in [item.strip() for item in section.split("/") if item.strip()]:
            path.append(part)
            key = " / ".join(path)
            if key not in group_items:
                group_item = QTreeWidgetItem(parent, [part, ""])
                group_item.setFlags(group_item.flags() & ~Qt.ItemIsEditable)
                group_items[key] = group_item
            parent = group_items[key]
        return parent

    def camera_settings_title(self):
        if self.camera is None:
            return "Controller for Mako G-419B"
        camera_id = self.safe_call(self.camera, "get_id") or self.CAMERA_ID
        camera_name = self.safe_call(self.camera, "get_name") or self.CAMERA_MODEL
        return f"Controller for {camera_name} ({camera_id})"

    def vimba_camera_feature_rows(self):
        if self.camera is None:
            return []
        rows = []
        for container_name, container in self.vimba_feature_containers():
            try:
                features = list(container.get_all_features())
            except Exception:
                continue
            for feature in features:
                name = self.safe_call(feature, "get_name")
                if not name:
                    continue
                category = self.safe_call(feature, "get_category") or ""
                category = str(category).strip().strip("/")
                if container_name:
                    category = f"{container_name} / {category}" if category else container_name
                rows.append((category, name, self.vimba_feature_value(feature), feature))
        rows.sort(key=lambda row: (row[0].lower(), row[1].lower()))
        return rows

    def vimba_feature_containers(self):
        if self.camera is None:
            return []
        containers = [("", self.camera)]
        try:
            streams = list(self.camera.get_streams())
        except Exception:
            streams = []
        for index, stream in enumerate(streams, start=1):
            containers.append((f"Stream {index}", stream))
        return containers

    def set_camera_feature_value_widget(self, tree, item, feature, value):
        if self.vimba_feature_is_command(feature):
            button = QPushButton("Command")
            button.setFixedHeight(self.FIELD_HEIGHT)
            button.setEnabled(self.vimba_feature_writeable(feature))
            button.clicked.connect(lambda: self.run_camera_command_feature(feature))
            tree.setItemWidget(item, 1, button)
            return

        if self.vimba_feature_is_enum(feature):
            widget = QComboBox()
            widget.setFixedHeight(self.FIELD_HEIGHT)
            values = self.vimba_enum_values(feature)
            if values:
                widget.addItems(values)
            current = str(value)
            if widget.findText(current) < 0:
                widget.addItem(current)
            widget.setCurrentText(current)
        else:
            widget = QLineEdit(str(value))
            widget.setFixedHeight(self.FIELD_HEIGHT)
        widget.setEnabled(feature is None or self.vimba_feature_writeable(feature))
        tree.setItemWidget(item, 1, widget)

    def camera_settings_rows(self):
        rows = [
            ("ImageFormat", "Width", self.width_spinbox.value(), None),
            ("ImageFormat", "Height", self.height_spinbox.value(), None),
            ("ImageFormat", "OffsetX", self.offset_x_spinbox.value(), None),
            ("ImageFormat", "OffsetY", self.offset_y_spinbox.value(), None),
            ("ImageFormat", "PixelFormat", self.pixel_format_combo.currentText().strip(), None),
            ("ImageMode", "ReverseY", self.reverse_y_checkbox.isChecked(), None),
            ("Controls / Exposure", "ExposureTime", self.exposure_edit.text().strip(), None),
            ("Controls / Gain", "Gain", self.gain_edit.text().strip(), None),
            ("Acquisition", "Preview fps", self.fps_spinbox.value(), None),
        ]
        for section, name, value in self.camera_default_features():
            rows.append((section, name, value, None))
        rows.extend([
            ("ImageMode", "SensorWidth", 2048, None),
            ("ImageMode", "SensorHeight", 2048, None),
            ("Info", "DeviceModelName", self.CAMERA_MODEL, None),
            ("Info", "SensorBits", 12, None),
            ("SavedUserSets", "UserSetDefaultSelector", "Default", None),
            ("SavedUserSets", "UserSetSelector", "Default", None),
        ])
        return rows

    def apply_camera_settings_tree(self, tree, message_label):
        values = self.camera_settings_tree_values(tree)

        self.apply_camera_settings_to_ui(values)
        if self.camera is None:
            self.connect_camera()
            self.apply_camera_settings_to_ui(values)
            if self.camera is None:
                message_label.setText("Impossible de connecter la caméra. Les valeurs de l'interface ont été mises à jour.")
                self.update_connection_state(False)
                return

        failures = []
        for name, raw_value in self.ordered_camera_settings(values):
            if name == "Preview fps":
                continue
            value = self.camera_setting_value(name, raw_value)
            feature_names = self.CAMERA_SETTING_ALIASES.get(name, (name,))
            if not self.set_first_available_camera_feature(feature_names, value):
                failures.append(name)

        self.sync_fields_from_camera()
        if failures:
            message_label.setText(
                f"Réglages envoyés. Non acceptés par Vimba: {', '.join(failures[:8])}"
                + ("..." if len(failures) > 8 else "")
            )
        else:
            message_label.setText("Réglages appliqués à la caméra Vimba.")

    def camera_settings_tree_values(self, tree):
        values = {}

        def collect(item):
            name = item.data(0, Qt.UserRole)
            if name:
                value_widget = tree.itemWidget(item, 1)
                feature = item.data(0, Qt.UserRole + 1)
                if feature is not None and self.vimba_feature_is_command(feature):
                    pass
                elif feature is not None and not self.vimba_feature_writeable(feature):
                    pass
                elif isinstance(value_widget, QComboBox):
                    values[str(name)] = value_widget.currentText().strip()
                elif value_widget is not None:
                    values[str(name)] = value_widget.text().strip()
                else:
                    values[str(name)] = item.text(1).strip()
            for child_index in range(item.childCount()):
                collect(item.child(child_index))

        root = tree.invisibleRootItem()
        for index in range(root.childCount()):
            collect(root.child(index))
        return values

    def filter_camera_settings_tree(self, tree, pattern):
        pattern = pattern.strip()
        root = tree.invisibleRootItem()
        if not pattern:
            self.set_tree_item_hidden_recursive(root, False)
            return
        try:
            import re

            matcher = re.compile(pattern, re.IGNORECASE)
            matches = lambda text: bool(matcher.search(text))
        except Exception:
            lowered = pattern.lower()
            matches = lambda text: lowered in text.lower()

        def update(item):
            own_match = matches(item.text(0)) or matches(self.camera_tree_item_value_text(tree, item))
            child_match = False
            for child_index in range(item.childCount()):
                if update(item.child(child_index)):
                    child_match = True
            visible = own_match or child_match
            item.setHidden(not visible)
            if child_match:
                item.setExpanded(True)
            return visible

        for index in range(root.childCount()):
            update(root.child(index))

    def camera_tree_item_value_text(self, tree, item):
        widget = tree.itemWidget(item, 1)
        if isinstance(widget, QComboBox):
            return widget.currentText()
        if isinstance(widget, QLineEdit):
            return widget.text()
        if isinstance(widget, QPushButton):
            return widget.text()
        return item.text(1)

    def set_tree_item_hidden_recursive(self, item, hidden):
        for child_index in range(item.childCount()):
            child = item.child(child_index)
            child.setHidden(hidden)
            self.set_tree_item_hidden_recursive(child, hidden)

    def update_camera_feature_description(self, item, description_edit, show_description):
        if not show_description or item is None:
            description_edit.clear()
            return
        feature = item.data(0, Qt.UserRole + 1)
        if feature is None:
            description_edit.setPlainText(item.text(0))
            return
        lines = [
            self.safe_call(feature, "get_display_name") or self.safe_call(feature, "get_name") or "",
            self.safe_call(feature, "get_tooltip") or "",
            self.safe_call(feature, "get_description") or "",
        ]
        access = self.safe_call(feature, "get_access_mode")
        visibility = self.safe_call(feature, "get_visibility")
        if access is not None:
            lines.append(f"Access: {access}")
        if visibility is not None:
            lines.append(f"Visibility: {visibility}")
        description_edit.setPlainText("\n".join(str(line) for line in lines if line))

    def vimba_feature_value(self, feature):
        if feature is None or not self.vimba_feature_readable(feature) or self.vimba_feature_is_command(feature):
            return ""
        try:
            value = feature.get()
        except Exception:
            return ""
        if hasattr(value, "get_name"):
            try:
                return value.get_name()
            except Exception:
                return str(value)
        return value

    def vimba_feature_readable(self, feature):
        if feature is None:
            return True
        try:
            return feature.is_readable()
        except Exception:
            return False

    def vimba_feature_writeable(self, feature):
        if feature is None:
            return True
        try:
            return feature.is_writeable()
        except Exception:
            return False

    def vimba_feature_is_enum(self, feature):
        return feature is not None and feature.__class__.__name__ == "EnumFeature"

    def vimba_feature_is_command(self, feature):
        return feature is not None and feature.__class__.__name__ == "CommandFeature"

    def vimba_enum_values(self, feature):
        try:
            entries = feature.get_available_entries()
        except Exception:
            return []
        values = []
        for entry in entries:
            if hasattr(entry, "get_name"):
                try:
                    values.append(entry.get_name())
                    continue
                except Exception:
                    pass
            values.append(str(entry))
        return values

    def run_camera_command_feature(self, feature):
        try:
            feature.run()
            self.status_label.setText(f"Command sent: {feature.get_name()}")
        except Exception as exc:
            self.status_label.setText(f"Command failed: {exc}")

    def safe_call(self, obj, method_name):
        try:
            return getattr(obj, method_name)()
        except Exception:
            return None

    def apply_camera_settings_to_ui(self, values):
        if "Width" in values:
            self.width_spinbox.setValue(self.int_camera_setting(values["Width"], self.width_spinbox.value()))
        if "Height" in values:
            self.height_spinbox.setValue(self.int_camera_setting(values["Height"], self.height_spinbox.value()))
        if "OffsetX" in values:
            self.offset_x_spinbox.setValue(self.int_camera_setting(values["OffsetX"], self.offset_x_spinbox.value()))
        if "OffsetY" in values:
            self.offset_y_spinbox.setValue(self.int_camera_setting(values["OffsetY"], self.offset_y_spinbox.value()))
        if "PixelFormat" in values:
            self.set_pixel_format_text(values["PixelFormat"])
        if "ReverseY" in values:
            self.reverse_y_checkbox.setChecked(self.bool_camera_setting(values["ReverseY"], self.reverse_y_checkbox.isChecked()))
        if "ExposureTime" in values:
            self.exposure_edit.setText(values["ExposureTime"])
        if "Gain" in values:
            self.gain_edit.setText(values["Gain"])
        if "Preview fps" in values:
            self.fps_spinbox.setValue(self.int_camera_setting(values["Preview fps"], self.fps_spinbox.value()))

    def ordered_camera_settings(self, values):
        ordered_names = [
            "AcquisitionMode",
            "ExposureAuto",
            "GainAuto",
            "PixelFormat",
            "Width",
            "Height",
            "OffsetX",
            "OffsetY",
            "ExposureTime",
            "Gain",
        ]
        ordered_names.extend(name for _, name, _ in self.camera_default_features() if name not in ordered_names)
        ordered_names.extend(name for name in values if name not in ordered_names)
        for name in ordered_names:
            if name in values:
                yield name, values[name]

    def camera_setting_value(self, name, raw_value):
        raw_value = str(raw_value).strip()
        if raw_value.lower() in {"true", "on", "yes", "1"} and self.boolean_camera_setting(name):
            return True
        if raw_value.lower() in {"false", "off", "no", "0"} and self.boolean_camera_setting(name):
            return False
        numeric_defaults = self.camera_setting_numeric_defaults()
        if name not in numeric_defaults:
            return raw_value
        default_value = numeric_defaults[name]
        number = self.optional_float(raw_value)
        if number is None:
            return raw_value
        if isinstance(default_value, int) and not isinstance(default_value, bool):
            return int(round(number))
        return number

    def camera_setting_numeric_defaults(self):
        defaults = {
            "Width": self.DEFAULT_ROI_WIDTH,
            "Height": self.DEFAULT_ROI_HEIGHT,
            "OffsetX": self.DEFAULT_OFFSET_X,
            "OffsetY": self.DEFAULT_OFFSET_Y,
            "Preview fps": self.DEFAULT_PREVIEW_FPS,
            "ExposureTime": float(self.DEFAULT_EXPOSURE_US),
            "Gain": float(self.DEFAULT_GAIN),
        }
        defaults.update({name: value for _, name, value in self.camera_default_features() if isinstance(value, (int, float))})
        return defaults

    def boolean_camera_setting(self, name):
        for _, feature_name, value in self.camera_default_features():
            if feature_name == name:
                return isinstance(value, bool)
        return False

    def int_camera_setting(self, raw_value, fallback):
        value = self.optional_float(raw_value)
        if value is None:
            return fallback
        return int(round(value))

    def bool_camera_setting(self, raw_value, fallback):
        value = str(raw_value).strip().lower()
        if value in {"1", "true", "yes", "on"}:
            return True
        if value in {"0", "false", "no", "off"}:
            return False
        return fallback

    def set_camera_feature(self, name, value):
        if value is None:
            return False
        for _, container in self.vimba_feature_containers():
            try:
                feature = container.get_feature_by_name(name)
                feature.set(value)
                return True
            except Exception:
                continue
        return False

    def set_first_available_camera_feature(self, names, value):
        for name in names:
            if self.set_camera_feature(name, value):
                return True
        return False

    def sync_fields_from_camera(self):
        width = self.camera_feature_value("Width")
        height = self.camera_feature_value("Height")
        offset_x = self.camera_feature_value("OffsetX")
        offset_y = self.camera_feature_value("OffsetY")
        pixel_format = self.camera_feature_value("PixelFormat")
        reverse_y = self.camera_feature_value("ReverseY")
        exposure = self.camera_feature_value_any(("ExposureTime", "ExposureTimeAbs"))
        gain = self.camera_feature_value("Gain")
        fps = self.camera_feature_value_any(("AcquisitionFrameRate", "AcquisitionFrameRateAbs"))
        self.refresh_pixel_format_choices()

        if width is not None:
            self.width_spinbox.setValue(int(width))
        if height is not None:
            self.height_spinbox.setValue(int(height))
        if offset_x is not None:
            self.offset_x_spinbox.setValue(int(offset_x))
        if offset_y is not None:
            self.offset_y_spinbox.setValue(int(offset_y))
        if pixel_format is not None:
            self.set_pixel_format_text(str(pixel_format))
        if reverse_y is not None:
            self.reverse_y_checkbox.setChecked(bool(reverse_y))
        if exposure is not None:
            self.exposure_edit.setText(f"{float(exposure):.10g}")
        if gain is not None:
            self.gain_edit.setText(f"{float(gain):.10g}")
        if fps is not None:
            self.fps_spinbox.setValue(max(1, min(60, int(round(float(fps))))))

    def camera_feature_value(self, name):
        if self.camera is None:
            return None
        try:
            feature = self.camera.get_feature_by_name(name)
            return feature.get()
        except Exception:
            return None

    def camera_feature_value_any(self, names):
        for name in names:
            value = self.camera_feature_value(name)
            if value is not None:
                return value
        return None

    def refresh_pixel_format_choices(self):
        if self.camera is None:
            return
        current_text = self.pixel_format_combo.currentText().strip() or self.DEFAULT_PIXEL_FORMAT
        try:
            formats = [str(pixel_format) for pixel_format in self.camera.get_pixel_formats()]
        except Exception:
            return
        if not formats:
            return
        self.pixel_format_combo.blockSignals(True)
        self.pixel_format_combo.clear()
        for pixel_format in formats:
            self.pixel_format_combo.addItem(pixel_format)
        if current_text in formats:
            self.pixel_format_combo.setCurrentText(current_text)
        elif self.DEFAULT_PIXEL_FORMAT in formats:
            self.pixel_format_combo.setCurrentText(self.DEFAULT_PIXEL_FORMAT)
        else:
            self.pixel_format_combo.setCurrentIndex(0)
        self.pixel_format_combo.blockSignals(False)

    def set_pixel_format_text(self, text):
        if self.pixel_format_combo.findText(text) < 0:
            self.pixel_format_combo.addItem(text)
        self.pixel_format_combo.setCurrentText(text)

    def apply_line_geometry(self, name, geometry):
        self.current_geometry_name = name
        self.center_x_edit.setText(str(geometry.get("center_x", "")))
        self.center_y_edit.setText(str(geometry.get("center_y", "")))
        self.pixel_x_edit.setText(str(geometry.get("pixel_x_m", "")))
        self.pixel_y_edit.setText(str(geometry.get("pixel_y_m", "")))
        distance_m = self.DEFAULT_DISTANCE_M if name == LRP_SALS_DEFAULT_NAME else geometry.get("distance_m", "")
        self.distance_edit.setText(str(distance_m))
        self.wavelength_edit.setText(str(geometry.get("wavelength_m", "")))
        if self.current_frame is not None:
            self.update_preview()

    def update_default_center_x(self, value):
        if self.current_geometry_name == LRP_SALS_DEFAULT_NAME:
            self.center_x_edit.setText(self.default_center_text(value))

    def update_default_center_y(self, value):
        if self.current_geometry_name == LRP_SALS_DEFAULT_NAME:
            self.center_y_edit.setText(self.default_center_text(value))

    def start_live(self):
        if self.camera is None:
            self.connect_camera()
        if self.camera is None:
            return
        self.apply_camera_settings()
        interval_ms = max(1, int(1000 / max(1, self.fps_spinbox.value())))
        self.live_active = True
        self.live_timer.start(interval_ms)
        self.status_label.setText("Live acquisition running.")
        self.update_connection_state(True)

    def stop_live(self, update_status=True):
        self.live_active = False
        self.live_timer.stop()
        if update_status and not self.is_closing:
            self.status_label.setText("Live acquisition stopped.")
        # Update the controls before touching the camera: stopping a Vimba
        # stream can briefly block while a pending frame is released.
        if self.camera is not None:
            self.update_connection_state(True)
        if self.is_recording_frames:
            self.stop_recording_frames(update_status=False)
        # Stopping the preview timer alone leaves the Vimba acquisition running.
        # Stop the camera stream as well so "Stop live" really stops the live
        # acquisition, not just the GUI refresh.
        self.stop_camera_acquisition()
        self.current_frame = None
        self.canvas.setVisible(False)
        if self.camera is None:
            self.update_connection_state(False)

    def grab_live_frame(self):
        if self.is_closing or not self.live_active:
            return
        if self.camera is None:
            self.stop_live(update_status=False)
            return
        self.is_grabbing_frame = True
        try:
            try:
                # Keep the GUI responsive when a GigE packet is lost. A long
                # synchronous timeout makes the preview look frozen on Windows.
                frame = self.camera.get_frame(timeout_ms=250)
            except Exception as first_error:
                # VmbPy can retain a stream handle without an announced frame
                # after a previous tab/session transition. Releasing that
                # stream lets the synchronous convenience call recreate it.
                if "notfound" not in str(first_error).lower() and "not found" not in str(first_error).lower():
                    raise
                self.stop_camera_acquisition()
                frame = self.camera.get_frame(timeout_ms=250)
            if self.is_closing:
                return
            self.consecutive_frame_timeouts = 0
            self.consecutive_frame_internal_faults = 0
            frame_status = self.frame_status_text(frame)
            frame_is_complete = self.frame_status_is_complete(frame_status)
            self.last_frame_status = frame_status
            if not frame_is_complete:
                self.incomplete_frame_count += 1
                # Never display a partially received GigE frame. On Windows
                # these buffers can contain black horizontal bands even though
                # the rest of the image looks valid.
                return
            image = np.asarray(self.frame_to_numpy(frame))
            if image.ndim == 3 and image.shape[-1] == 1:
                image = image[:, :, 0]
            elif image.ndim == 3:
                image = image.mean(axis=2)
            image = np.flipud(image)
            self.current_frame = np.array(image, copy=True)
            self.frame_index += 1
            self.update_preview()
            self.update_connection_state(self.camera is not None)
        except Exception as exc:
            if not self.is_closing and self.live_active:
                error_text = str(exc)
                is_timeout = "timed out" in error_text.lower() or "timeout" in error_text.lower()
                is_internal_fault = (
                    "internalfault" in error_text.lower()
                    or "internal fault" in error_text.lower()
                    or "vmberror.internalfault" in error_text.lower()
                )
                if is_timeout:
                    self.consecutive_frame_timeouts += 1
                    if self.consecutive_frame_timeouts >= 3:
                        # A stale VmbPy stream can keep returning timeouts. Reset
                        # it so the next get_frame() can establish a fresh stream.
                        self.stop_camera_acquisition()
                        self.status_label.setText(
                            "Vimba stream timeout; stream reset, retrying acquisition..."
                        )
                        self.consecutive_frame_timeouts = 0
                    # Do not surface isolated Windows GigE timeouts: a valid
                    # frame usually arrives on the next poll and clears the
                    # counter. Keep the normal live status visible.
                elif is_internal_fault:
                    self.consecutive_frame_internal_faults += 1
                    # InternalFault is commonly a transient stale GigE stream
                    # on Windows. Do not overwrite the live UI on every poll.
                    if self.consecutive_frame_internal_faults >= 3:
                        self.stop_camera_acquisition()
                        self.status_label.setText(
                            "Vimba stream recovered after a Windows GigE error."
                        )
                        self.consecutive_frame_internal_faults = 0
                else:
                    self.status_label.setText(f"Frame grab failed: {exc}")
        finally:
            self.is_grabbing_frame = False

    def frame_status_text(self, frame):
        for method_name in ("get_status", "get_receive_status"):
            try:
                value = getattr(frame, method_name)()
            except Exception:
                continue
            return str(getattr(value, "name", value))

        for attr_name in ("receive_status", "receiveStatus", "status"):
            value = getattr(frame, attr_name, None)
            if value is not None:
                return str(getattr(value, "name", value))
        return "Complete"

    def frame_status_is_complete(self, status_text):
        text = str(status_text).strip().lower()
        if not text:
            return True
        if text in {"0", "complete", "framestatus.complete", "vmbframestatuscomplete"}:
            return True
        if "incomplete" in text or "too_small" in text or "toosmall" in text or "invalid" in text:
            return False
        return "complete" in text

    def frame_to_numpy(self, frame):
        source_format = frame.get_pixel_format()
        source_name = str(source_format)
        if "Packed" in source_name or source_name.endswith("p"):
            return self.convert_frame_to_numpy(frame, source_format)

        try:
            return np.array(frame.as_numpy_ndarray(), copy=True)
        except Exception as error:
            if "PixelFormat" not in str(error):
                raise

        return self.convert_frame_to_numpy(frame, source_format)

    def convert_frame_to_numpy(self, frame, source_format):
        from vmbpy import PixelFormat

        convertible = source_format.get_convertible_formats()
        preferred_formats = (PixelFormat.Mono16, PixelFormat.Mono12, PixelFormat.Mono8)
        for target_format in preferred_formats:
            if target_format not in convertible:
                continue
            try:
                converted_frame = frame.convert_pixel_format(target_format)
                return np.array(converted_frame.as_numpy_ndarray(), copy=True)
            except Exception:
                continue

        raise ValueError(f"PixelFormat {source_format} cannot be converted to Mono16, Mono12 or Mono8.")

    def update_preview(self):
        if self.current_frame is None:
            return
        self.canvas.setVisible(True)
        image = np.asarray(self.current_frame, dtype=float)
        display_image, default_vmin, default_vmax = self.preview_display_image(image)
        self.initialize_preview_contrast(display_image, default_vmin, default_vmax)
        vmin, vmax = self.current_preview_display_limits()
        if self.image_artist is None:
            self.ax.clear()
            self.figure.patch.set_alpha(0)
            self.ax.set_facecolor("none")
            self.image_artist = self.ax.imshow(
                display_image,
                cmap=self.current_preview_colormap(),
                origin="upper",
                vmin=vmin,
                vmax=vmax,
            )
            self.colorbar = self.figure.colorbar(
                self.image_artist,
                ax=self.ax,
                fraction=0.046,
                pad=0.04,
            )
            self.figure.subplots_adjust(left=0.0, right=0.92, top=1.0, bottom=0.0)
        else:
            self.image_artist.set_data(display_image)
            self.image_artist.set_cmap(self.current_preview_colormap())
            self.image_artist.set_clim(vmin, vmax)
        center_x = self.optional_float(self.center_x_edit.text())
        center_y = self.optional_float(self.center_y_edit.text())
        if center_x is None:
            center_x = (image.shape[1] - 1.0) / 2.0
        if center_y is None:
            center_y = (image.shape[0] - 1.0) / 2.0
        self.draw_preview_center_cross(center_x, center_y)
        self.ax.set_axis_off()
        self.apply_preview_zoom(image.shape)
        self.refresh_preview_coordinate_label()
        self.canvas.draw_idle()

    def current_preview_colormap(self):
        combo = getattr(self, "preview_colormap_combo", None)
        if combo is None:
            return self.VIMBA_RAINBOW_CMAP
        cmap_name = combo.currentData()
        if cmap_name == "vimba_rainbow" or not cmap_name:
            return self.VIMBA_RAINBOW_CMAP
        return cmap_name

    def change_preview_colormap(self, *args):
        if self.image_artist is not None:
            self.image_artist.set_cmap(self.current_preview_colormap())
            if self.colorbar is not None:
                self.colorbar.update_normal(self.image_artist)
            self.canvas.draw_idle()

    def draw_preview_center_cross(self, center_x, center_y):
        for artist in self.preview_center_artists:
            try:
                artist.remove()
            except Exception:
                pass
        self.preview_center_artists = [
            self.ax.axvline(center_x, color="white", linewidth=0.8, alpha=0.9),
            self.ax.axhline(center_y, color="white", linewidth=0.8, alpha=0.9),
        ]

    def initialize_preview_contrast(self, display_image, default_vmin, default_vmax):
        if self.preview_contrast_initialized:
            return
        finite_values = display_image[np.isfinite(display_image)]
        if finite_values.size:
            self.preview_intensity_min = float(np.nanmin(finite_values))
            self.preview_intensity_max = float(np.nanmax(finite_values))
        else:
            self.preview_intensity_min = float(default_vmin)
            self.preview_intensity_max = float(default_vmax)
        if self.preview_intensity_max <= self.preview_intensity_min:
            self.preview_intensity_max = self.preview_intensity_min + 1.0

        vmin = float(default_vmin)
        vmax = float(default_vmax)
        if vmax <= vmin:
            vmax = vmin + 1.0
        self.set_preview_contrast_controls(vmin, vmax)
        self.preview_contrast_initialized = True

    def current_preview_display_limits(self):
        vmin = self.preview_vmin_spin.value()
        vmax = self.preview_vmax_spin.value()
        if vmax <= vmin:
            vmax = vmin + 1.0
        return vmin, vmax

    def preview_value_to_slider(self, value):
        span = self.preview_intensity_max - self.preview_intensity_min
        if span <= 0:
            return 0
        slider_value = int(1000 * (value - self.preview_intensity_min) / span)
        return max(0, min(1000, slider_value))

    def preview_slider_to_value(self, value):
        return self.preview_intensity_min + (
            value / 1000.0
        ) * (self.preview_intensity_max - self.preview_intensity_min)

    def set_preview_contrast_controls(self, vmin, vmax):
        self.preview_vmin_spin.blockSignals(True)
        self.preview_vmax_spin.blockSignals(True)
        self.preview_min_slider.blockSignals(True)
        self.preview_max_slider.blockSignals(True)

        self.preview_vmin_spin.setValue(vmin)
        self.preview_vmax_spin.setValue(vmax)
        self.preview_min_slider.setValue(self.preview_value_to_slider(vmin))
        self.preview_max_slider.setValue(self.preview_value_to_slider(vmax))

        self.preview_vmin_spin.blockSignals(False)
        self.preview_vmax_spin.blockSignals(False)
        self.preview_min_slider.blockSignals(False)
        self.preview_max_slider.blockSignals(False)

    def auto_preview_intensity(self):
        if self.current_frame is None:
            return
        image = np.asarray(self.current_frame, dtype=float)
        display_image, _, _ = self.preview_display_image(image)
        finite_values = display_image[np.isfinite(display_image)]
        if finite_values.size == 0:
            return

        vmin, vmax = np.nanpercentile(finite_values, self.PREVIEW_FALLBACK_PERCENTILES)
        if vmax <= vmin:
            vmax = vmin + 1.0

        self.preview_intensity_min = float(np.nanmin(finite_values))
        self.preview_intensity_max = float(np.nanmax(finite_values))
        if self.preview_intensity_max <= self.preview_intensity_min:
            self.preview_intensity_max = self.preview_intensity_min + 1.0

        self.set_preview_contrast_controls(float(vmin), float(vmax))
        self.update_preview()

    def preview_vertical_sliders_changed(self):
        vmin = self.preview_slider_to_value(self.preview_min_slider.value())
        vmax = self.preview_slider_to_value(self.preview_max_slider.value())
        if vmin >= vmax:
            return
        self.preview_vmin_spin.blockSignals(True)
        self.preview_vmax_spin.blockSignals(True)
        self.preview_vmin_spin.setValue(vmin)
        self.preview_vmax_spin.setValue(vmax)
        self.preview_vmin_spin.blockSignals(False)
        self.preview_vmax_spin.blockSignals(False)
        self.update_preview()

    def preview_spin_intensity_changed(self):
        vmin, vmax = self.current_preview_display_limits()
        current_min = min(vmin, self.preview_intensity_min)
        current_max = max(vmax, self.preview_intensity_max)
        if current_max > current_min:
            self.preview_intensity_min = current_min
            self.preview_intensity_max = current_max

        self.preview_min_slider.blockSignals(True)
        self.preview_max_slider.blockSignals(True)
        self.preview_min_slider.setValue(self.preview_value_to_slider(vmin))
        self.preview_max_slider.setValue(self.preview_value_to_slider(vmax))
        self.preview_min_slider.blockSignals(False)
        self.preview_max_slider.blockSignals(False)
        self.update_preview()

    def eventFilter(self, obj, event):
        if obj is self.canvas and self.current_frame is not None:
            if event.type() == QEvent.NativeGesture:
                try:
                    gesture_type = event.gestureType()
                    value = event.value()
                    if gesture_type == Qt.ZoomNativeGesture and value != 0:
                        scale = 1.0 / (1.0 + value) if value > -0.95 else 1.25
                        self.zoom_preview_at(event.position(), scale)
                        event.accept()
                        return True
                    if gesture_type == Qt.SmartZoomNativeGesture:
                        self.reset_preview_zoom()
                        event.accept()
                        return True
                except Exception:
                    pass
            if event.type() == QEvent.Gesture:
                gesture = event.gesture(Qt.PinchGesture)
                if gesture is not None:
                    scale = gesture.scaleFactor()
                    last_scale = gesture.lastScaleFactor()
                    if last_scale > 0:
                        scale = scale / last_scale
                    if scale > 0:
                        self.zoom_preview_at(self.pinch_gesture_position(gesture), 1.0 / scale)
                    return True
            if event.type() == QEvent.Wheel:
                delta = event.pixelDelta()
                if delta.isNull():
                    angle_delta = event.angleDelta()
                    delta_x = angle_delta.x() / 8.0
                    delta_y = angle_delta.y() / 8.0
                else:
                    delta_x = delta.x()
                    delta_y = delta.y()
                if delta_x or delta_y:
                    if event.modifiers() & (Qt.ControlModifier | Qt.MetaModifier):
                        if delta_y:
                            scale = 0.88 if delta_y > 0 else 1.14
                            self.zoom_preview_at(event.position(), scale)
                    else:
                        self.pan_preview_by(delta_x, delta_y)
                    return True
        return super().eventFilter(obj, event)

    def zoom_preview_at(self, qt_position, scale):
        if self.current_frame is None:
            return
        image_shape = np.asarray(self.current_frame).shape
        if len(image_shape) < 2:
            return

        self.apply_preview_zoom(image_shape)
        if self.preview_xlim is None or self.preview_ylim is None:
            xlim, ylim = self.full_preview_limits(image_shape)
        else:
            xlim, ylim = self.preview_xlim, self.preview_ylim

        x_data, y_data = self.preview_data_position(qt_position)
        if not np.isfinite(x_data) or not np.isfinite(y_data):
            x_data = (xlim[0] + xlim[1]) / 2.0
            y_data = (ylim[0] + ylim[1]) / 2.0

        full_xlim, full_ylim = self.full_preview_limits(image_shape)
        full_width = abs(full_xlim[1] - full_xlim[0])
        full_height = abs(full_ylim[1] - full_ylim[0])
        new_width = min(full_width, abs(xlim[1] - xlim[0]) * scale)
        new_height = min(full_height, abs(ylim[1] - ylim[0]) * scale)

        if new_width >= full_width * 0.995 and new_height >= full_height * 0.995:
            self.reset_preview_zoom(draw=False)
            self.canvas.draw_idle()
            return

        x_fraction = 0.5 if xlim[1] == xlim[0] else (x_data - xlim[0]) / (xlim[1] - xlim[0])
        y_fraction = 0.5 if ylim[1] == ylim[0] else (y_data - ylim[0]) / (ylim[1] - ylim[0])
        new_xlim = (x_data - new_width * x_fraction, x_data + new_width * (1.0 - x_fraction))
        new_ylim = (y_data - (ylim[1] - ylim[0]) / abs(ylim[1] - ylim[0]) * new_height * y_fraction,
                    y_data + (ylim[1] - ylim[0]) / abs(ylim[1] - ylim[0]) * new_height * (1.0 - y_fraction))

        self.preview_xlim = self.clamp_axis_limits(new_xlim, full_xlim)
        self.preview_ylim = self.clamp_axis_limits(new_ylim, full_ylim)
        self.apply_preview_zoom(image_shape)
        self.canvas.draw_idle()

    def pan_preview_by(self, delta_x, delta_y):
        if self.current_frame is None:
            return
        image_shape = np.asarray(self.current_frame).shape
        if len(image_shape) < 2:
            return
        self.apply_preview_zoom(image_shape)
        if self.preview_xlim is None or self.preview_ylim is None:
            xlim, ylim = self.full_preview_limits(image_shape)
        else:
            xlim, ylim = self.preview_xlim, self.preview_ylim

        bbox = self.ax.bbox
        if bbox.width <= 0 or bbox.height <= 0:
            return
        dx = -delta_x * abs(xlim[1] - xlim[0]) / bbox.width
        dy = delta_y * (ylim[1] - ylim[0]) / bbox.height
        full_xlim, full_ylim = self.full_preview_limits(image_shape)
        self.preview_xlim = self.clamp_axis_limits((xlim[0] + dx, xlim[1] + dx), full_xlim)
        self.preview_ylim = self.clamp_axis_limits((ylim[0] + dy, ylim[1] + dy), full_ylim)
        self.apply_preview_zoom(image_shape)
        self.canvas.draw_idle()

    def preview_data_position(self, qt_position):
        x = qt_position.x()
        y = self.canvas.height() - qt_position.y()
        return self.ax.transData.inverted().transform((x, y))

    def update_preview_coordinates(self, event):
        if self.current_frame is None or event.inaxes is not self.ax or event.xdata is None or event.ydata is None:
            self.clear_preview_coordinates()
            return
        image = np.asarray(self.current_frame)
        if image.ndim < 2:
            self.clear_preview_coordinates()
            return
        height, width = image.shape[:2]
        x_index = int(round(event.xdata))
        y_index = int(round(event.ydata))
        if x_index < 0 or x_index >= width or y_index < 0 or y_index >= height:
            self.clear_preview_coordinates()
            return
        self.preview_hover_pixel = (x_index, y_index)
        self.refresh_preview_coordinate_label()

    def clear_preview_coordinates(self, event=None):
        self.preview_hover_pixel = None
        if hasattr(self, "preview_coordinate_label"):
            self.preview_coordinate_label.setText("x = - | y = - | q = - | angle = - | I = -")

    def refresh_preview_coordinate_label(self):
        if self.current_frame is None or self.preview_hover_pixel is None or not hasattr(self, "preview_coordinate_label"):
            return
        image = np.asarray(self.current_frame)
        if image.ndim < 2:
            self.clear_preview_coordinates()
            return
        height, width = image.shape[:2]
        x_index, y_index = self.preview_hover_pixel
        if x_index < 0 or x_index >= width or y_index < 0 or y_index >= height:
            self.clear_preview_coordinates()
            return

        value = np.asarray(image[y_index, x_index]).squeeze()
        if value.size == 1:
            intensity = float(value)
        else:
            intensity = float(np.nanmean(value))
        intensity_text = self.format_preview_value(intensity)
        q_value, angle_value = self.calculate_preview_q_angle(x_index, y_index, image.shape)
        q_text = "-" if q_value is None else f"{q_value:.5g} nm⁻¹"
        angle_text = "-" if angle_value is None else f"{angle_value:.2f}°"
        self.preview_coordinate_label.setText(
            f"x = {x_index + 1} | y = {y_index + 1} | q = {q_text} | angle = {angle_text} | I = {intensity_text}"
        )

    def calculate_preview_q_angle(self, x_index, y_index, image_shape):
        height, width = image_shape[:2]
        center_x = self.optional_float(self.center_x_edit.text())
        center_y = self.optional_float(self.center_y_edit.text())
        if center_x is None:
            center_x = (width - 1.0) / 2.0
        if center_y is None:
            center_y = (height - 1.0) / 2.0

        dx_pixels = x_index - center_x
        dy_pixels = y_index - center_y
        angle = (np.degrees(np.arctan2(dy_pixels, dx_pixels)) + 360.0) % 360.0

        distance_m = self.optional_float(self.distance_edit.text())
        pixel_x_m = self.optional_float(self.pixel_x_edit.text())
        pixel_y_m = self.optional_float(self.pixel_y_edit.text())
        wavelength_m = self.optional_float(self.wavelength_edit.text())
        if (
            distance_m is None or distance_m <= 0
            or pixel_x_m is None or pixel_x_m <= 0
            or pixel_y_m is None or pixel_y_m <= 0
            or wavelength_m is None or wavelength_m <= 0
        ):
            return None, angle

        radius_m = np.hypot(dx_pixels * pixel_x_m, dy_pixels * pixel_y_m)
        two_theta = np.arctan2(radius_m, distance_m)
        wavelength_nm = wavelength_m * 1e9
        q_nm = (4.0 * np.pi / wavelength_nm) * np.sin(two_theta / 2.0)
        return q_nm, angle

    def format_preview_value(self, value):
        if not np.isfinite(value):
            return "-"
        if abs(value - round(value)) < 1e-9:
            return str(int(round(value)))
        return f"{value:.6g}"

    def pinch_gesture_position(self, gesture):
        try:
            return gesture.centerPoint()
        except Exception:
            pass
        try:
            return self.canvas.mapFromGlobal(gesture.hotSpot().toPoint())
        except Exception:
            return self.canvas.rect().center()

    def full_preview_limits(self, image_shape):
        height, width = image_shape[:2]
        return (-0.5, width - 0.5), (height - 0.5, -0.5)

    def apply_preview_zoom(self, image_shape):
        if self.preview_xlim is None or self.preview_ylim is None:
            xlim, ylim = self.full_preview_limits(image_shape)
        else:
            xlim = self.preview_xlim
            ylim = self.preview_ylim
        self.ax.set_xlim(*xlim)
        self.ax.set_ylim(*ylim)

    def sync_preview_limits_from_axes(self):
        if self.current_frame is None:
            return
        self.preview_xlim = tuple(self.ax.get_xlim())
        self.preview_ylim = tuple(self.ax.get_ylim())

    def reset_preview_zoom(self, draw=True):
        self.preview_xlim = None
        self.preview_ylim = None
        if self.current_frame is not None:
            self.apply_preview_zoom(np.asarray(self.current_frame).shape)
        if draw:
            self.canvas.draw_idle()

    def clamp_axis_limits(self, limits, full_limits):
        start, end = limits
        full_start, full_end = full_limits
        direction = 1.0 if full_end >= full_start else -1.0
        width = min(abs(end - start), abs(full_end - full_start))
        low = min(full_start, full_end)
        high = max(full_start, full_end)
        center = (start + end) / 2.0
        center = min(max(center, low + width / 2.0), high - width / 2.0)
        return center - direction * width / 2.0, center + direction * width / 2.0

    def preview_display_image(self, image):
        finite = np.isfinite(image)
        if np.any(finite):
            finite_values = image[finite]
            display_image = self.preview_matlab_uint8_image(image, finite_values)
            if display_image is not image:
                vmin, vmax = 0.0, 255.0
            else:
                vmin, vmax = np.nanpercentile(finite_values, self.PREVIEW_FALLBACK_PERCENTILES)
            if vmax <= vmin:
                vmax = vmin + 1
        else:
            display_image = image
            vmin, vmax = 0, 1
        return display_image, vmin, vmax

    def preview_matlab_uint8_image(self, image, finite_values):
        if finite_values.size == 0:
            return image

        sensor_max = self.preview_sensor_max(finite_values)
        if sensor_max is None or sensor_max <= 0:
            return image

        return np.round(np.clip(image, 0.0, sensor_max) * (255.0 / sensor_max)).astype(np.uint8)

    def preview_sensor_max(self, finite_values):
        pixel_format = ""
        if hasattr(self, "pixel_format_combo"):
            pixel_format = self.pixel_format_combo.currentText().lower()

        if "mono8" in pixel_format:
            return 255.0
        if "mono10" in pixel_format:
            return 1023.0
        if "mono12" in pixel_format:
            return 4095.0
        if "mono14" in pixel_format:
            return 16383.0
        if "mono16" in pixel_format:
            data_max = float(np.nanmax(finite_values))
            if data_max <= 4095.0:
                return 4095.0
            return 65535.0

        return None

    def choose_output_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Choose EDF output folder", self.output_edit.text())
        if folder:
            self.output_folder = Path(folder)
            self.output_edit.setText(str(self.output_folder))

    def start_recording_frames(self):
        if self.is_recording_frames:
            return
        if self.camera is None:
            self.connect_camera()
        if self.camera is None:
            return
        if not self.live_timer.isActive():
            self.start_live()
        if self.camera is None:
            return

        self.is_recording_frames = True
        self.recording_started_at = datetime.now()
        self.recording_frame_count = 0
        self.recording_output_folder = self.create_recording_output_folder(self.recording_started_at)
        interval_ms = max(1, int(1000 / max(1, self.fps_spinbox.value())))
        self.record_timer.start(interval_ms)
        self.record_title_timer.start(250)
        self.update_recording_title()
        self.update_connection_state(True)
        self.status_label.setText(
            f"Recording EDF frames at {self.fps_spinbox.value()} fps in {self.recording_output_folder.name}."
        )
        if self.current_frame is not None:
            self.record_current_frame()

    def stop_recording_frames(self, update_status=True):
        if not self.is_recording_frames and not self.record_timer.isActive():
            return
        self.record_timer.stop()
        self.record_title_timer.stop()
        self.is_recording_frames = False
        saved_count = self.recording_frame_count
        output_folder = self.recording_output_folder
        self.recording_started_at = None
        self.recording_output_folder = None
        self.update_recording_title()
        self.update_connection_state(self.camera is not None)
        if update_status and not self.is_closing:
            folder_text = f" in {output_folder}" if output_folder is not None else ""
            self.status_label.setText(f"Recording stopped. Saved {saved_count} EDF frame(s){folder_text}.")

    def update_recording_title(self):
        if not hasattr(self, "preview_box"):
            return
        if not self.is_recording_frames or self.recording_started_at is None:
            self.preview_box.setTitle("Live EDF preview")
            return
        elapsed = datetime.now() - self.recording_started_at
        total_seconds = max(0, int(elapsed.total_seconds()))
        minutes, seconds = divmod(total_seconds, 60)
        hours, minutes = divmod(minutes, 60)
        self.preview_box.setTitle(
            f"Live EDF preview - REC {hours:02d}:{minutes:02d}:{seconds:02d}"
        )

    def record_current_frame(self):
        if not self.is_recording_frames or self.current_frame is None:
            return
        try:
            self.recording_frame_count += 1
            output_path = self.write_current_edf_file(record_index=self.recording_frame_count)
            self.status_label.setText(
                f"Recording EDF: {self.recording_frame_count} frame(s) saved - {output_path.name}"
            )
        except Exception as exc:
            self.stop_recording_frames(update_status=False)
            self.status_label.setText(f"Recording stopped: {exc}")

    def create_recording_output_folder(self, started_at):
        base_folder = Path(self.output_edit.text()).expanduser()
        sample_name = self.sample_name_edit.text().strip() or "sals"
        prefix = self.filename_prefix_from_sample_name(sample_name)
        timestamp = started_at.strftime("%Y%m%d_%H%M%S")
        folder = base_folder / f"{prefix}_recording_{timestamp}"
        suffix = 2
        while folder.exists():
            folder = base_folder / f"{prefix}_recording_{timestamp}_{suffix}"
            suffix += 1
        folder.mkdir(parents=True, exist_ok=False)
        return folder

    def save_current_edf(self):
        if self.current_frame is None:
            self.status_label.setText("No live frame to save.")
            return
        try:
            output_path = self.write_current_edf_file()
        except ImportError:
            self.status_label.setText("fabio EDF support is not available.")
            return
        except Exception as exc:
            self.status_label.setText(f"Save EDF failed: {exc}")
            return
        self.status_label.setText(f"Saved EDF: {output_path.name}")

    def write_current_edf_file(self, record_index=None):
        try:
            from fabio.edfimage import EdfImage
        except ImportError:
            raise

        if record_index is not None and self.recording_output_folder is not None:
            folder = self.recording_output_folder
        else:
            folder = Path(self.output_edit.text()).expanduser()
        folder.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        sample_name = self.sample_name_edit.text().strip() or "sals"
        prefix = self.filename_prefix_from_sample_name(sample_name)
        record_suffix = f"_rec{record_index:06d}" if record_index is not None else ""
        output_path = folder / f"{prefix}_{timestamp}{record_suffix}.edf"

        image = np.asarray(self.current_frame)
        header = self.edf_header(image, timestamp)
        try:
            edf = EdfImage(data=image, header=header)
            edf.write(str(output_path))
        except TypeError:
            edf = EdfImage(data=image)
            edf.header.update(header)
            edf.write(str(output_path))
        return output_path

    def edf_header(self, image, timestamp):
        ny, nx = image.shape[:2]
        distance_m = self.optional_float(self.distance_edit.text())
        pixel_x_m = self.optional_float(self.pixel_x_edit.text())
        pixel_y_m = self.optional_float(self.pixel_y_edit.text())
        wavelength_m = self.optional_float(self.wavelength_edit.text())
        center_x = self.optional_float(self.center_x_edit.text())
        center_y = self.optional_float(self.center_y_edit.text())
        sample_name = self.sample_name_edit.text().strip()
        header = {
            "HeaderID": "EH:000001:000000:000000",
            "Image": str(self.frame_index),
            "ByteOrder": "LowByteFirst",
            "DataType": self.edf_data_type(image),
            "Dim_1": str(nx),
            "Dim_2": str(ny),
            "Camera": f"Allied Vision {self.CAMERA_MODEL}",
            "CameraID": self.CAMERA_ID,
            "PixelFormat": self.pixel_format_combo.currentText().strip(),
            "VimbaFrameStatus": self.last_frame_status,
            "IncompleteFrames": str(self.incomplete_frame_count),
            "ROIWidth": str(nx),
            "ROIHeight": str(ny),
            "OffsetX": str(self.offset_x_spinbox.value()),
            "OffsetY": str(self.offset_y_spinbox.value()),
            "AcquisitionDate": timestamp,
            "ExposureTime": self.exposure_edit.text().strip(),
            "Gain": self.gain_edit.text().strip(),
            "SampleName": sample_name,
            "LRPhotonModule": "VimbaSALS",
            "LineGeometry": self.current_geometry_name,
            "SampleDistance": self.format_header_number(distance_m),
            "PSize_1": self.format_header_number(pixel_x_m),
            "PSize_2": self.format_header_number(pixel_y_m),
            "Wavelength": self.format_header_number(wavelength_m),
            "Center_1": self.format_header_number(center_x),
            "Center_2": self.format_header_number(center_y),
            "YReversed": "1" if self.reverse_y_checkbox.isChecked() else "0",
        }
        return {key: value for key, value in header.items() if value not in {None, ""}}

    def filename_prefix_from_sample_name(self, sample_name):
        text = str(sample_name).strip() or "sals"
        text = re.sub(r"\s+", "_", text)
        text = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", text)
        text = text.strip("._")
        return text or "sals"

    def edf_data_type(self, image):
        dtype = np.asarray(image).dtype
        if dtype == np.dtype("uint16"):
            return "UnsignedShort"
        if dtype == np.dtype("int16"):
            return "SignedShort"
        if dtype == np.dtype("uint32"):
            return "UnsignedInteger"
        if dtype == np.dtype("int32"):
            return "SignedInteger"
        if dtype == np.dtype("uint8"):
            return "UnsignedByte"
        if dtype == np.dtype("int8"):
            return "SignedByte"
        if dtype == np.dtype("float32"):
            return "FloatValue"
        if dtype == np.dtype("float64"):
            return "DoubleValue"
        return str(dtype)

    def format_header_number(self, value):
        if value is None:
            return ""
        return f"{value:.12g}"

    def optional_float(self, text):
        text = str(text).strip().replace(",", ".")
        if not text:
            return None
        try:
            return float(text)
        except ValueError:
            return None

    def scaled_optional_float(self, text, scale):
        value = self.optional_float(text)
        if value is None:
            return None
        return value * scale

    def default_center_text(self, size):
        return default_center_text(size)

    def shutdown_camera(self):
        self.is_closing = True
        self.shutdown_smc()
        self.disconnect_camera(closing=True)

    def disconnect_camera(self, closing=False):
        if closing:
            self.is_closing = True
        if self.is_recording_frames:
            self.stop_recording_frames(update_status=False)
        self.live_timer.stop()
        if closing:
            QApplication.processEvents()
        if self.camera is not None:
            self.stop_camera_acquisition()
            try:
                self.camera.__exit__(None, None, None)
            except Exception:
                pass
            self.camera = None
        if self.vmb is not None:
            try:
                self.vmb.__exit__(None, None, None)
            except Exception:
                pass
            self.vmb = None
        if not closing:
            self.update_connection_state(False)

    def stop_camera_acquisition(self):
        if self.camera is None:
            return False
        try:
            if self.camera.is_streaming():
                self.camera.stop_streaming()
        except Exception:
            pass
        # Do not run AcquisitionStop here. VmbPy's synchronous get_frame()
        # owns the acquisition lifecycle and recreates its announced buffers
        # when the next live session starts.
        return True

    def closeEvent(self, event):
        self.shutdown_camera()
        super().closeEvent(event)
