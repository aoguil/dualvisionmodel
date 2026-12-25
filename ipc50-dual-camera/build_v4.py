#!/usr/bin/env python3
"""Offline builder: Board #3 (armv7l) FIT image dual-camera-v4.
Patches Board #3's verified v2/stock FIT backup to:
  1) Replace CSI1 (i2c@21130000) 2-lane gc2093@37 with 4-lane imx415@37 (keeping CSI0 gc8613@31 & sc530ai@32).
  2) Enable /serial@20810000 (/dev/ttyS0) cleanly for J1 3-pin STM32 AA55 UART:
     - Disable /fiq-debugger (which shares 0x20810000)
     - Strip earlycon=uart8250,mmio32,0x20810000 and console=ttyFIQ0 from /chosen/bootargs
       (prevents unclocked 0x20810000 APB hang on close(/dev/ttyS0))
     - Delete dmas on /serial@20810000 (clean FIFO/PIO mode at 115200 baud)
     - Delete pinctrl-0/pinctrl-names on /serial@20810000 so Linux keeps U-Boot's J1
       UART0_M2 mux (GPIO0_B3/B4) untouched and never collides with SDMMC0 (GPIO2_A0/A1).
Kernel & resource payloads remain byte-for-byte identical.
"""
import hashlib
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

FDTGET = "/opt/homebrew/bin/fdtget"
FDTPUT = "/opt/homebrew/bin/fdtput"
DTC = "/opt/homebrew/bin/dtc"
DUMPIMAGE = "/opt/homebrew/bin/dumpimage"


def run(*args):
    return subprocess.check_output(args, text=True).strip()


def get(f, node, prop, kind="x"):
    return run(FDTGET, "-t", kind, str(f), node, prop)


def put(f, node, prop, kind, *values):
    run(FDTPUT, "-t", kind, str(f), node, prop, *(str(v) for v in values))


def delete_prop(f, node, prop):
    run(FDTPUT, "-d", str(f), node, prop)


def create(f, node):
    run(FDTPUT, "-c", "-p", str(f), node)


def cells(f, node, prop, *values):
    put(f, node, prop, "x", *(hex(v) for v in values))


def text(f, node, prop, value):
    put(f, node, prop, "s", value)


def digest(data):
    return hashlib.sha256(data).digest()


def digest_property(f, node):
    return bytes(int(c, 16) for c in get(f, node, "value", "bx").split())


def align512(n):
    return (n + 511) & ~511


def patch_v4(dtb: Path):
    i2c1 = "/i2c@21130000"
    phy1 = "/csi2-dphy3/ports/port@0/endpoint@1"

    # Verify expected CSI1 v2 topology before patching
    assert get(dtb, i2c1 + "/gc2093@37/port/endpoint", "phandle") == "1d"
    assert get(dtb, phy1, "phandle") == "ab"
    assert get(dtb, "/pinctrl/cam_clk1/cam-clk1-pins", "phandle") == "122"

    # Remove old 2-lane gc2093@37 on CSI1
    run(FDTPUT, "-r", str(dtb), i2c1 + "/gc2093@37")

    # Add 4-lane imx415@37 on CSI1
    cam1 = i2c1 + "/imx415@37"
    create(dtb, cam1)
    for k, v in {
        "compatible": "sony,imx415",
        "status": "okay",
        "clock-names": "xvclk",
        "pinctrl-names": "default",
        "rockchip,camera-module-facing": "back",
        "rockchip,camera-module-name": "default",
        "rockchip,camera-module-lens-name": "default",
    }.items():
        text(dtb, cam1, k, v)
    for k, v in {
        "reg": (0x37,),
        "clocks": (0x02, 0x6E),        # CLK_MIPI1_OUT2IO
        "pinctrl-0": (0x122,),         # cam-clk1-pins (GPIO4_B0 mux 3)
        "reset-gpios": (0x9F, 2, 1),   # GPIO4_A2 active low
        "power-gpios": (0xA0, 15, 0),  # GPIO1_B7 active high
        "rockchip,camera-module-index": (1,),
    }.items():
        cells(dtb, cam1, k, *v)

    ep1 = cam1 + "/port/endpoint"
    create(dtb, ep1)
    cells(dtb, ep1, "phandle", 0x1D)
    cells(dtb, ep1, "remote-endpoint", 0xAB)
    cells(dtb, ep1, "data-lanes", 1, 2, 3, 4)
    cells(dtb, phy1, "data-lanes", 1, 2, 3, 4)

    # Disable fiq-debugger (shares 0x20810000 with /serial@20810000)
    assert get(dtb, "/fiq-debugger", "status", "s") in ("disabled", "okay")
    text(dtb, "/fiq-debugger", "status", "disabled")

    # Replace earlycon/console=ttyFIQ0 with console=null so Linux does NOT fall back
    # to binding ttyS0 as the default kernel console when fiq-debugger is disabled.
    old_args = get(dtb, "/chosen", "bootargs", "s")
    kept = [
        tok for tok in old_args.split()
        if not tok.startswith("earlycon=") and not tok.startswith("console=")
    ]
    kept.insert(0, "console=null")
    new_args = " ".join(kept)
    assert "0x20810000" not in new_args and "ttyFIQ" not in new_args and "console=null" in new_args
    assert "root=" in new_args
    text(dtb, "/chosen", "bootargs", new_args)

    # Enable /serial@20810000 (/dev/ttyS0) in clean PIO mode, preserving U-Boot's J1 UART0_M2 mux
    # (GPIO0_B3/B4) and avoiding SDMMC0 GPIO2_A0/A1 collision.
    assert get(dtb, "/serial@20810000", "status", "s") in ("disabled", "okay")
    text(dtb, "/serial@20810000", "status", "okay")
    delete_prop(dtb, "/serial@20810000", "dmas")
    delete_prop(dtb, "/serial@20810000", "pinctrl-0")
    delete_prop(dtb, "/serial@20810000", "pinctrl-names")

    # Sanity-check CSI0 + CSI1 + UART0 + console invariants
    assert get(dtb, ep1, "remote-endpoint") == get(dtb, phy1, "phandle")
    assert get(dtb, phy1, "remote-endpoint") == get(dtb, ep1, "phandle")
    assert get(dtb, "/i2c@21120000/gc8613@31/port/endpoint", "remote-endpoint") == "a6"
    assert get(dtb, "/i2c@21120000/sc530ai@32/port/endpoint", "remote-endpoint") == "a4"
    assert get(dtb, "/fiq-debugger", "status", "s") == "disabled"
    assert get(dtb, "/serial@20810000", "status", "s") == "okay"
    assert "earlycon=" not in get(dtb, "/chosen", "bootargs", "s")


def build(src_fit: Path, out_fit: Path, out_dts: Path, out_dtb: Path):
    original = src_fit.read_bytes()
    with tempfile.TemporaryDirectory(prefix="b3-v4-") as td:
        tmp = Path(td)
        head_size = struct.unpack_from(">I", original, 4)[0]
        assert head_size == 0x600
        header = tmp / "header.dtb"
        header.write_bytes(original[:head_size])

        parts = {}
        for img in ("fdt", "kernel", "resource"):
            node = "/images/" + img
            at = int(get(header, node, "data-position"), 16)
            sz = int(get(header, node, "data-size"), 16)
            data = original[at:at + sz]
            assert digest(data) == digest_property(header, node + "/hash")
            parts[img] = data

        dtb = tmp / "patched.dtb"
        dtb.write_bytes(parts["fdt"])
        patch_v4(dtb)

        c_dts = tmp / "c.dts"
        c_dtb = tmp / "c.dtb"
        run(DTC, "-q", "-I", "dtb", "-O", "dts", "-o", str(c_dts), str(dtb))
        run(DTC, "-q", "-I", "dts", "-O", "dtb", "-o", str(c_dtb), str(c_dts))
        dtb = c_dtb

        fdt_slot = len(parts["fdt"])
        print(f"Compacted DTB size: {dtb.stat().st_size} B (slot: {fdt_slot} B)")
        assert dtb.stat().st_size <= fdt_slot, f"DTB {dtb.stat().st_size} > slot {fdt_slot}"

        padded_dtb = tmp / "patched-slot.dtb"
        run(DTC, "-q", "-I", "dtb", "-O", "dtb", "-S", str(fdt_slot), "-o", str(padded_dtb), str(dtb))
        parts["fdt"] = padded_dtb.read_bytes()
        assert len(parts["fdt"]) == fdt_slot

        image = bytearray(len(original))
        at = 0x800
        for name, data in parts.items():
            node = "/images/" + name
            cells(header, node, "data-position", at)
            cells(header, node, "data-size", len(data))
            put(header, node + "/hash", "value", "bx", *(f"{b:02x}" for b in digest(data)))
            image[at:at + len(data)] = data
            at = align512(at + len(data))

        cells(header, "/", "totalsize", at + 1024)
        assert at + 1024 <= len(original)
        padded_hdr = tmp / "header-padded.dtb"
        run(DTC, "-q", "-I", "dtb", "-O", "dtb", "-S", str(head_size), "-o", str(padded_hdr), str(header))
        image[:head_size] = padded_hdr.read_bytes()

        out_fit.write_bytes(image)
        for idx, (name, expected) in enumerate(parts.items()):
            ex = tmp / f"ex-{name}"
            run(DUMPIMAGE, "-T", "flat_dt", "-p", str(idx), "-o", str(ex), str(out_fit))
            assert ex.read_bytes() == expected
            assert digest(expected) == digest_property(out_fit, "/images/" + name + "/hash")

        out_dts.write_bytes(c_dts.read_bytes())
        out_dtb.write_bytes(parts["fdt"])
        print(f"SUCCESS: {out_fit} (sha256={hashlib.sha256(image).hexdigest()})")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit("Usage: build_v4.py <board3_boot_v2_backup.fit> <out_fit> [out_dts] [out_dtb]")
    src = Path(sys.argv[1])
    out_fit = Path(sys.argv[2])
    here = Path(__file__).resolve().parent
    out_dts = Path(sys.argv[3]) if len(sys.argv) > 3 else (here / "dual-camera-v4.dts")
    out_dtb = Path(sys.argv[4]) if len(sys.argv) > 4 else (here / "dual-camera-v4.dtb")
    build(src, out_fit, out_dts, out_dtb)
