"""CPU-only packaging selection checks; never load native code or CUDA."""

import hashlib
import importlib.util
from pathlib import Path
import struct
import json

import pytest

pytest.importorskip("hatchling")


spec = importlib.util.spec_from_file_location("ddo_test_build_hook", Path(__file__).resolve().parents[1] / "hatch_build.py")
hook = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hook)


def pe_bytes(machine=0x8664, characteristics=0x2000):
    data = bytearray(128)
    data[:2] = b"MZ"
    struct.pack_into("<I", data, 0x3C, 64)
    data[64:68] = b"PE\0\0"
    struct.pack_into("<H", data, 68, machine)
    struct.pack_into("<H", data, 86, characteristics)
    return bytes(data)


def test_accepts_hash_selected_amd64_dll(tmp_path):
    path = tmp_path / "test.dll"
    data = pe_bytes()
    path.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    assert hook.validate_windows_artifact(path, digest.upper()) == digest


def elf_bytes(machine=62, elf_type=3, elf_class=2, endian=1):
    data = bytearray(64)
    data[:7] = bytes([0x7F, 69, 76, 70, elf_class, endian, 1])
    struct.pack_into("<HHI", data, 16, elf_type, machine, 1)
    return bytes(data)


def test_accepts_hash_selected_linux_elf(tmp_path):
    path = tmp_path / "test.so"
    path.write_bytes(elf_bytes())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert hook.validate_linux_artifact(path, digest.upper()) == digest


@pytest.mark.parametrize("data", [b"invalid", elf_bytes(machine=183), elf_bytes(elf_type=2),
                                 elf_bytes(elf_class=1), elf_bytes(endian=2)])
def test_rejects_wrong_elf_architecture_format_or_type(tmp_path, data):
    path = tmp_path / "test.so"
    path.write_bytes(data)
    with pytest.raises(ValueError):
        hook.validate_linux_artifact(path, hashlib.sha256(data).hexdigest())


def test_linux_wheel_has_host_platform_tag_and_manifest(tmp_path, monkeypatch):
    path = tmp_path / "existing.so"
    path.write_bytes(elf_bytes())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setenv("DDO_VMM_WHEEL_LIBRARY", str(path))
    monkeypatch.setenv("DDO_VMM_WHEEL_SHA256", digest)
    monkeypatch.delenv("DDO_VMM_WHEEL_ABI_REPORT", raising=False)
    builder, data = build_hook(tmp_path), {}
    try:
        builder.initialize("standard", data)
        assert data["tag"] == "py3-none-linux_x86_64"
        assert data["pure_python"] is False
        sources = {destination: Path(source) for source, destination in data["force_include"].items()}
        manifest = json.loads(sources["ddo_vmm_allocator/native/linux/artifact.json"].read_text())
        assert manifest["sha256"] == digest and manifest["platform"] == "linux_x86_64"
        assert sources["ddo_vmm_allocator/native/linux/libddo_vmm.so"].read_bytes() == elf_bytes()
    finally:
        builder.finalize("standard", data, "unused.whl")


@pytest.mark.parametrize("data", [b"not a dll", pe_bytes(0x14C), pe_bytes(characteristics=0), b"MZ" + bytes(62)])
def test_rejects_non_dll_wrong_architecture_and_malformed_headers(tmp_path, data):
    path = tmp_path / "test.dll"
    path.write_bytes(data)
    with pytest.raises(ValueError):
        hook.validate_windows_artifact(path, hashlib.sha256(data).hexdigest())


@pytest.mark.parametrize("expected", ["", "abc", "z" * 64, "0" * 64])
def test_refuses_missing_invalid_or_mismatched_hash(tmp_path, expected):
    path = tmp_path / "test.dll"
    path.write_bytes(pe_bytes())
    with pytest.raises(ValueError):
        hook.validate_windows_artifact(path, expected)


def build_hook(tmp_path, target="wheel"):
    return hook.CustomBuildHook(str(tmp_path), {}, None, None, str(tmp_path), target)


def test_plain_wheel_and_sdist_are_unchanged(tmp_path, monkeypatch):
    monkeypatch.delenv("DDO_VMM_WHEEL_LIBRARY", raising=False)
    monkeypatch.delenv("DDO_VMM_WHEEL_SHA256", raising=False)
    data = {"pure_python": True}
    build_hook(tmp_path).initialize("standard", data)
    assert data == {"pure_python": True}
    monkeypatch.setenv("DDO_VMM_WHEEL_LIBRARY", "does-not-exist.dll")
    build_hook(tmp_path, "sdist").initialize("standard", data)
    assert data == {"pure_python": True}


@pytest.mark.parametrize("variable", ["DDO_VMM_WHEEL_LIBRARY", "DDO_VMM_WHEEL_SHA256"])
def test_native_assembly_requires_paired_selection(tmp_path, monkeypatch, variable):
    monkeypatch.delenv("DDO_VMM_WHEEL_LIBRARY", raising=False)
    monkeypatch.delenv("DDO_VMM_WHEEL_SHA256", raising=False)
    monkeypatch.setenv(variable, "selected")
    with pytest.raises(ValueError, match="requires both"):
        build_hook(tmp_path).initialize("standard", {})


def bridge_files(tmp_path, **overrides):
    module = tmp_path / "ddo_vmm_torch_bridge.cp312-win_amd64.pyd"
    module.write_bytes(pe_bytes())
    identity = {"abi": 1, "torch_version": "2.12.1+cu132", "torch_git": "7269437", "python": "cp312",
                "platform": "win32", "module": module.name, "sha256": hashlib.sha256(pe_bytes()).hexdigest()}
    identity.update(overrides)
    path = tmp_path / "bridge.json"
    path.write_text(json.dumps(identity))
    return module, path


def select_native(tmp_path, monkeypatch):
    binary = tmp_path / "existing.dll"
    binary.write_bytes(pe_bytes())
    monkeypatch.setenv("DDO_VMM_WHEEL_LIBRARY", str(binary))
    monkeypatch.setenv("DDO_VMM_WHEEL_SHA256", hashlib.sha256(pe_bytes()).hexdigest())
    monkeypatch.delenv("DDO_VMM_WHEEL_ABI_REPORT", raising=False)


def test_windows_wheel_includes_a_hash_selected_torch_bridge(tmp_path, monkeypatch):
    select_native(tmp_path, monkeypatch)
    module, identity = bridge_files(tmp_path)
    monkeypatch.setenv("DDO_VMM_WHEEL_TORCH_BRIDGE", str(module))
    monkeypatch.setenv("DDO_VMM_WHEEL_TORCH_BRIDGE_IDENTITY", str(identity))
    builder, data = build_hook(tmp_path), {}
    try:
        builder.initialize("standard", data)
        sources = {destination: Path(source) for source, destination in data["force_include"].items()}
        assert sources[f"ddo_vmm_allocator/native/win32/{module.name}"].read_bytes() == pe_bytes()
        recorded = json.loads(sources["ddo_vmm_allocator/native/win32/ddo_vmm_torch_bridge.json"].read_text())
        assert recorded["torch_git"] == "7269437" and recorded["module"] == module.name
    finally:
        builder.finalize("standard", data, "unused.whl")


def test_windows_wheel_without_bridge_selection_is_unchanged(tmp_path, monkeypatch):
    select_native(tmp_path, monkeypatch)
    monkeypatch.delenv("DDO_VMM_WHEEL_TORCH_BRIDGE", raising=False)
    monkeypatch.delenv("DDO_VMM_WHEEL_TORCH_BRIDGE_IDENTITY", raising=False)
    builder, data = build_hook(tmp_path), {}
    try:
        builder.initialize("standard", data)
        assert sorted(data["force_include"].values()) == ["ddo_vmm_allocator/native/win32/artifact.json",
                                                          "ddo_vmm_allocator/native/win32/ddo_vmm.dll"]
    finally:
        builder.finalize("standard", data, "unused.whl")


def linux_bridge_files(tmp_path, **overrides):
    module = tmp_path / "ddo_vmm_torch_bridge.cpython-312-x86_64-linux-gnu.so"
    module.write_bytes(elf_bytes())
    identity = {"abi": 1, "torch_version": "2.12.1+cu132", "torch_git": "7269437", "python": "cp312",
                "platform": "linux", "module": module.name, "sha256": hashlib.sha256(elf_bytes()).hexdigest()}
    identity.update(overrides)
    path = tmp_path / "bridge.json"
    path.write_text(json.dumps(identity))
    return module, path


def select_linux_native(tmp_path, monkeypatch):
    binary = tmp_path / "existing.so"
    binary.write_bytes(elf_bytes())
    monkeypatch.setenv("DDO_VMM_WHEEL_LIBRARY", str(binary))
    monkeypatch.setenv("DDO_VMM_WHEEL_SHA256", hashlib.sha256(elf_bytes()).hexdigest())
    monkeypatch.delenv("DDO_VMM_WHEEL_ABI_REPORT", raising=False)


def test_linux_wheel_includes_a_hash_selected_torch_bridge(tmp_path, monkeypatch):
    select_linux_native(tmp_path, monkeypatch)
    module, identity = linux_bridge_files(tmp_path)
    monkeypatch.setenv("DDO_VMM_WHEEL_TORCH_BRIDGE", str(module))
    monkeypatch.setenv("DDO_VMM_WHEEL_TORCH_BRIDGE_IDENTITY", str(identity))
    builder, data = build_hook(tmp_path), {}
    try:
        builder.initialize("standard", data)
        sources = {destination: Path(source) for source, destination in data["force_include"].items()}
        assert sources[f"ddo_vmm_allocator/native/linux/{module.name}"].read_bytes() == elf_bytes()
        recorded = json.loads(sources["ddo_vmm_allocator/native/linux/ddo_vmm_torch_bridge.json"].read_text())
        assert recorded["platform"] == "linux" and recorded["module"] == module.name
    finally:
        builder.finalize("standard", data, "unused.whl")


@pytest.mark.parametrize("files, overrides", [
    ("linux", {"platform": "win32"}),                          # identity of another platform
    ("linux", {"module": "ddo_vmm_torch_bridge.cp312-win_amd64.pyd"}),  # Windows module name
    ("windows", {"platform": "linux", "module": "ddo_vmm_torch_bridge.cpython-312-x86_64-linux-gnu.so"}),
])
def test_torch_bridge_of_another_platform_is_refused_for_a_linux_wheel(tmp_path, monkeypatch, files, overrides):
    select_linux_native(tmp_path, monkeypatch)
    if files == "linux":
        module, identity = linux_bridge_files(tmp_path, **overrides)
    else:
        module = tmp_path / overrides["module"]
        module.write_bytes(pe_bytes())
        identity = tmp_path / "bridge.json"
        identity.write_text(json.dumps({"abi": 1, "torch_version": "2.12.1+cu132", "torch_git": "7269437",
                                        "python": "cp312", "sha256": hashlib.sha256(pe_bytes()).hexdigest(),
                                        **overrides}))
    monkeypatch.setenv("DDO_VMM_WHEEL_TORCH_BRIDGE", str(module))
    monkeypatch.setenv("DDO_VMM_WHEEL_TORCH_BRIDGE_IDENTITY", str(identity))
    builder = build_hook(tmp_path)
    try:
        with pytest.raises(ValueError):
            builder.initialize("standard", {})
    finally:
        builder.finalize("standard", {}, "unused.whl")


def test_windows_bridge_identity_is_refused_for_a_windows_wheel_with_a_linux_module(tmp_path, monkeypatch):
    select_native(tmp_path, monkeypatch)
    module, identity = linux_bridge_files(tmp_path)
    monkeypatch.setenv("DDO_VMM_WHEEL_TORCH_BRIDGE", str(module))
    monkeypatch.setenv("DDO_VMM_WHEEL_TORCH_BRIDGE_IDENTITY", str(identity))
    builder = build_hook(tmp_path)
    try:
        with pytest.raises(ValueError):
            builder.initialize("standard", {})
    finally:
        builder.finalize("standard", {}, "unused.whl")


@pytest.mark.parametrize("overrides, only", [({"sha256": "0" * 64}, None), ({"torch_git": ""}, None),
                                             ({"module": "other.pyd"}, None), ({}, "module"), ({}, "identity")])
def test_torch_bridge_selection_is_refused_when_incomplete_or_mismatched(tmp_path, monkeypatch, overrides, only):
    select_native(tmp_path, monkeypatch)
    module, identity = bridge_files(tmp_path, **overrides)
    monkeypatch.setenv("DDO_VMM_WHEEL_TORCH_BRIDGE", str(module))
    monkeypatch.setenv("DDO_VMM_WHEEL_TORCH_BRIDGE_IDENTITY", str(identity))
    if only == "module":
        monkeypatch.delenv("DDO_VMM_WHEEL_TORCH_BRIDGE_IDENTITY")
    if only == "identity":
        monkeypatch.delenv("DDO_VMM_WHEEL_TORCH_BRIDGE")
    builder = build_hook(tmp_path)
    try:
        with pytest.raises(ValueError):
            builder.initialize("standard", {})
    finally:
        builder.finalize("standard", {}, "unused.whl")


def test_native_assembly_snapshots_binary_and_records_platform(tmp_path, monkeypatch):
    binary = tmp_path / "existing.dll"
    original = pe_bytes()
    binary.write_bytes(original)
    digest = hashlib.sha256(original).hexdigest()
    monkeypatch.setenv("DDO_VMM_WHEEL_LIBRARY", str(binary))
    monkeypatch.setenv("DDO_VMM_WHEEL_SHA256", digest)
    builder = build_hook(tmp_path)
    data = {}
    try:
        builder.initialize("standard", data)
        assert data["tag"] == "py3-none-win_amd64"
        assert data["pure_python"] is False
        sources = {destination: Path(source) for source, destination in data["force_include"].items()}
        snapshot = sources["ddo_vmm_allocator/native/win32/ddo_vmm.dll"]
        binary.write_bytes(b"changed after selection")
        assert snapshot.read_bytes() == original
        manifest = json.loads(sources["ddo_vmm_allocator/native/win32/artifact.json"].read_text())
        assert manifest["sha256"] == digest
        assert manifest["platform"] == "win_amd64"
    finally:
        builder.finalize("standard", data, "unused.whl")
    assert not snapshot.exists()
