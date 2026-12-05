#!/usr/bin/env python3
"""Offline only: build a CSI0/CSI1 test FIT from this IPC50's verified boot backup."""
import hashlib
from pathlib import Path
import struct
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
STOCK = '19ec9124e3e814f16a61f76752d8eebae5958f843e46a283afa5d802ceb03f5a'


def run(*args):
    return subprocess.check_output(args, text=True).strip()


def get(f, node, prop, kind='x'):
    return run('fdtget', '-t', kind, f, node, prop)


def put(f, node, prop, kind, *values):
    run('fdtput', '-t', kind, f, node, prop, *(str(v) for v in values))


def create(f, node):
    run('fdtput', '-c', '-p', f, node)


def cells(f, node, prop, *values):
    put(f, node, prop, 'x', *(hex(v) for v in values))


def text(f, node, prop, value):
    put(f, node, prop, 's', value)


def digest(data):
    return hashlib.sha256(data).digest()


def digest_property(f, node):
    return bytes(int(cell, 16) for cell in get(f, node, 'value', 'bx').split())


def align512(n):
    return (n + 511) & ~511


def endpoint(f, node, own, remote):
    create(f, node)
    cells(f, node, 'phandle', own)
    cells(f, node, 'remote-endpoint', remote)


def patch_camera(f):
    i2c = '/i2c@21130000'
    sensor = i2c + '/gc2093@37'
    phy = '/csi2-dphy3/ports/port@0/endpoint@1'
    clk = '/pinctrl/cam_clk1/cam-clk1-pins'
    # Stock CSI1 uses the RK628's endpoint 0x1d. Reuse it for the 2-lane GC2093.
    run('fdtput', '-r', f, i2c + '/rk628-csi@50')
    # Keep all four evaluation candidates on CSI0. Remove only the two unused
    # alternatives and their graph leaves so the FDT fits the stock U-Boot reservation.
    for name, index in (('sc450ai@30', 1), ('sc235hai@30', 6)):
        run('fdtput', '-r', f, '/i2c@21120000/' + name)
        run('fdtput', '-r', f, f'/csi2-dphy0/ports/port@0/endpoint@{index}')
    create(f, clk)
    cells(f, clk, 'phandle', 0x122)
    cells(f, clk, 'rockchip,pins', 4, 8, 3, 0x10a)  # GPIO4_B0 mux 3, pull-none
    create(f, sensor)
    for key, value in {
        'compatible': 'galaxycore,gc2093', 'status': 'okay', 'clock-names': 'xvclk',
        'pinctrl-names': 'default', 'rockchip,camera-module-facing': 'front',
        'rockchip,camera-module-name': 'default', 'rockchip,camera-module-lens-name': 'default',
    }.items():
        text(f, sensor, key, value)
    for key, value in {
        'reg': (0x37,), 'clocks': (0x02, 110), 'pinctrl-0': (0x122,),
        'reset-gpios': (0x9f, 2, 1),   # GPIO4_A2 active low
        'pwdn-gpios': (0xa0, 15, 1),  # GPIO1_B7 active low, as on the stock GC2093
        'rockchip,camera-module-index': (1,),
    }.items():
        cells(f, sensor, key, *value)
    out = sensor + '/port/endpoint'
    endpoint(f, out, 0x1d, 0xab)
    cells(f, out, 'data-lanes', 1, 2)
    cells(f, phy, 'data-lanes', 1, 2)

    # Use the same second CIF → ISP vir1 → VPSS vir1 topology as Rockchip's dual-camera DTS.
    cif = '/rkcif-mipi-lvds2-sditf'
    isp = '/rkisp-vir1'
    isp_out = '/rkisp-vir1-sditf'
    vpss = '/rkvpss-vir1'
    for node, compatible, ref, handle in (
        (cif, 'rockchip,rkcif-sditf', 'rockchip,cif', 0x3c),
        (isp_out, 'rockchip,rkisp-sditf', 'rockchip,isp', 0x43),
        (vpss, 'rockchip,rkvpss-vir', 'rockchip,hw', 0x4b),
    ):
        create(f, node)
        text(f, node, 'compatible', compatible)
        text(f, node, 'status', 'okay')
        cells(f, node, ref, handle)
    text(f, isp, 'status', 'okay')
    endpoint(f, cif + '/port/endpoint', 0x123, 0x124)
    endpoint(f, isp + '/port/endpoint@0', 0x124, 0x123)
    cells(f, isp + '/port', '#address-cells', 1)
    cells(f, isp + '/port', '#size-cells', 0)
    cells(f, isp + '/port/endpoint@0', 'reg', 0)
    endpoint(f, isp_out + '/port/endpoint', 0x125, 0x126)
    endpoint(f, vpss + '/port/endpoint', 0x126, 0x125)

    for a, b in ((out, phy), (cif + '/port/endpoint', isp + '/port/endpoint@0'),
                 (isp_out + '/port/endpoint', vpss + '/port/endpoint')):
        assert get(f, a, 'remote-endpoint') == get(f, b, 'phandle')
        assert get(f, b, 'remote-endpoint') == get(f, a, 'phandle')
    assert get(f, '/i2c@21120000/sc530ai@32/port/endpoint', 'remote-endpoint') == 'a4'


def build(original, outdir):
    with tempfile.TemporaryDirectory(prefix='ipc50-fit-build-') as temp:
        tmp = Path(temp)
        original_head_size = struct.unpack_from('>I', original, 4)[0]
        assert original_head_size == 0x600
        header = tmp / 'header.dtb'
        header.write_bytes(original[:original_head_size])
        parts = {}
        for image in ('fdt', 'kernel', 'resource'):
            node = '/images/' + image
            at = int(get(header, node, 'data-position'), 16)
            size = int(get(header, node, 'data-size'), 16)
            data = original[at:at + size]
            assert digest(data) == digest_property(header, node + '/hash')
            parts[image] = data
        assert 'value' not in run('fdtget', '-p', header, '/configurations/conf/signature').split()
        dtb = tmp / 'patched.dtb'
        dtb.write_bytes(parts['fdt'])
        patch_camera(dtb)
        fdt_slot_size = len(parts['fdt'])
        assert dtb.stat().st_size <= fdt_slot_size, 'DTB exceeds stock U-Boot reservation'
        padded_camera = tmp / 'patched-slot.dtb'
        run('dtc', '-q', '-I', 'dtb', '-O', 'dtb', '-S', str(fdt_slot_size), '-o', padded_camera, dtb)
        parts['fdt'] = padded_camera.read_bytes()
        assert len(parts['fdt']) == fdt_slot_size
        assert struct.unpack_from('>I', parts['fdt'], 4)[0] == fdt_slot_size
        image = bytearray(len(original))
        at = 0x800
        for name, data in parts.items():
            node = '/images/' + name
            cells(header, node, 'data-position', at)
            cells(header, node, 'data-size', len(data))
            put(header, node + '/hash', 'value', 'bx', *(f'{byte:02x}' for byte in digest(data)))
            assert at + len(data) <= len(original)
            image[at:at + len(data)] = data
            at = align512(at + len(data))
        # Stock Rockchip metadata reserves 1024 bytes after the aligned payloads.
        cells(header, '/', 'totalsize', at + 1024)
        assert at + 1024 <= len(original)
        padded = tmp / 'header-padded.dtb'
        run('dtc', '-q', '-I', 'dtb', '-O', 'dtb', '-S', str(original_head_size), '-o', padded, header)
        prefix = padded.read_bytes()
        assert len(prefix) == original_head_size
        image[:original_head_size] = prefix
        candidate = tmp / 'candidate.fit'
        candidate.write_bytes(image)
        for index, (name, expected) in enumerate(parts.items()):
            extracted = tmp / f'extracted-{name}'
            run('dumpimage', '-T', 'flat_dt', '-p', str(index), '-o', extracted, candidate)
            assert extracted.read_bytes() == expected
            assert digest(expected) == digest_property(candidate, '/images/' + name + '/hash')
        dts = tmp / 'dual-camera.dts'
        run('dtc', '-q', '-I', 'dtb', '-O', 'dts', '-o', dts, dtb)
        (outdir / 'dual-camera-v2.dts').write_bytes(dts.read_bytes())
        (outdir / 'dual-camera-v2.dtb').write_bytes(parts['fdt'])
        with (outdir / 'boot-dual-camera-v2.fit').open('xb') as f:
            f.write(image)
        print('Verified DTB, all FIT hashes, and unchanged kernel/resource payloads.')


if __name__ == '__main__':
    stock = (HERE / 'boot-original.fit').read_bytes()
    if digest(stock).hex() != STOCK:
        raise SystemExit('Stock image checksum mismatch; do not reuse this build for another firmware.')
    build(stock, HERE)
